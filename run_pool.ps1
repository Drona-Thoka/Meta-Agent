<#
  run_pool.ps1 - work-pool runner for a full model sweep.
  Keeps -Max python workers busy: the moment any job finishes, the next queued
  shard starts, so no worker sits idle while work remains. Jobs are resumable
  (already-logged scenarios are skipped) and auto-restart if killed, up to
  -Retries times. Phase 2 (selection family + analyzers) runs afterwards, but
  only once all 5 baselines are complete.

  Usage (from repo root):
      powershell -ExecutionPolicy Bypass -File .
un_pool.ps1 -Model flash
      powershell -ExecutionPolicy Bypass -File .
un_pool.ps1 -Model deepseek -Max 3
      powershell -ExecutionPolicy Bypass -File .
un_pool.ps1 -Model o4mini

  Gemini via Vertex needs a project id: pass -GcpProject, or set $env:GCP_PROJECT
  before running.

  Per-job stdout/stderr -> baselines\<log-subdir>\pool\<label>.out/.err
  Ctrl-C stops the dispatcher; running children keep going until they exit.
#>
param(
    [ValidateSet("flash","deepseek","o4mini")]
    [string]$Model      = "flash",
    [int]$Max           = 3,
    [int]$Retries       = 5,
    [string]$GcpProject = $env:GCP_PROJECT
)
# -Max 3: eight concurrent workers blew the Vertex Flash-Lite quota (HTTP 429
# RESOURCE_EXHAUSTED) and every baseline job died after its retries. query_model now
# backs off and retries on 429, so 3 workers self-throttle. Raise only if 429s stay absent.

Set-Location $PSScriptRoot

# --- per-model run env; children inherit these ---
$env:HF_HUB_OFFLINE = "1"
switch ($Model) {
    "flash" {
        $env:MODEL_NAME       = "google/gemini-3.1-flash-lite"
        $env:REASONING_EFFORT = "low"
        $env:LOG_SUBDIR       = "logs_flash"
        # Vertex AI (ADC) path so calls bill GCP credits. Omit GcpProject to use
        # the AI Studio GEMINI_API_KEY path instead.
        if ($GcpProject) {
            $env:GCP_PROJECT  = $GcpProject
            $env:GCP_LOCATION = "global"
        }
    }
    "deepseek" {
        $env:MODEL_NAME = "deepseek-v4-pro"
        $env:THREADS    = "50"   # 50-wide per process; -Max 3 => ~150 concurrent (DeepSeek cap 500)
        $env:LOG_SUBDIR = "logs_deepseek"
    }
    "o4mini" {
        $env:MODEL_NAME           = "o4-mini"
        $env:REASONING_EFFORT     = "low"
        $env:OPENAI_SERVICE_TIER  = "flex"
        $env:LOG_SUBDIR           = "logs"
    }
}
$logSub = $env:LOG_SUBDIR

$outDir = Join-Path $PSScriptRoot "baselines\$logSub\pool"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# Heaviest arms sharded (MedQA halves + NEJM_Ext), light arms whole, heaviest first so
# the long poles start early. Shards that are already done exit fast.
# The param cannot be named $args: it is a reserved automatic variable in PowerShell, so
# the array does not bind and $job.args comes back empty (exit 2).
function Job($label, [string[]]$jobArgs) { @{ label=$label; args=$jobArgs; tries=0 } }

$queue = [System.Collections.Generic.Queue[object]]::new()
@(
    (Job "redundant_MedQA_a"   @("baselines/redundant.py","--dataset","MedQA","--start","0","--end","107")),
    (Job "redundant_MedQA_b"   @("baselines/redundant.py","--dataset","MedQA","--start","107","--end","214")),
    (Job "redundant_NEJM"      @("baselines/redundant.py","--dataset","NEJM_Ext")),
    (Job "handoff_MedQA_a"     @("baselines/handoff.py","--dataset","MedQA","--start","0","--end","107")),
    (Job "handoff_MedQA_b"     @("baselines/handoff.py","--dataset","MedQA","--start","107","--end","214")),
    (Job "handoff_NEJM"        @("baselines/handoff.py","--dataset","NEJM_Ext")),
    (Job "hierarchical_NEJM"   @("baselines/hierarchical.py","--dataset","NEJM_Ext")),
    (Job "hierarchical_MedQA"  @("baselines/hierarchical.py","--dataset","MedQA")),
    (Job "adversarial_MedQA"   @("baselines/adversarial.py","--dataset","MedQA")),
    (Job "adversarial_NEJM"    @("baselines/adversarial.py","--dataset","NEJM_Ext")),
    (Job "solo_MedQA"          @("baselines/solo.py","--dataset","MedQA")),
    (Job "solo_NEJM"           @("baselines/solo.py","--dataset","NEJM_Ext")),
    # orchestration arms: mid-weight, sharded like the heavy arms
    (Job "reconfiguration_MedQA_a"      @("orchestration/reconfiguration.py","--dataset","MedQA","--start","0","--end","107")),
    (Job "reconfiguration_MedQA_b"      @("orchestration/reconfiguration.py","--dataset","MedQA","--start","107","--end","214")),
    (Job "reconfiguration_NEJM"         @("orchestration/reconfiguration.py","--dataset","NEJM_Ext")),
    (Job "generate_MedQA_a"   @("orchestration/generate.py","--dataset","MedQA","--start","0","--end","107")),
    (Job "generate_MedQA_b"   @("orchestration/generate.py","--dataset","MedQA","--start","107","--end","214")),
    (Job "generate_NEJM"      @("orchestration/generate.py","--dataset","NEJM_Ext"))
) | ForEach-Object { $queue.Enqueue($_) }

$running = @{}   # pid -> @{ job; proc }

# .NET Process + cmd shell-level redirection. Start-Process -PassThru does not reliably
# populate .ExitCode (it returns null even after a nonzero exit), which makes every
# finished job look killed and requeue forever. cmd /c returns the real exit code, and
# file redirection avoids draining pipes. Env is inherited via UseShellExecute=$false.
function Start-PoolJob($job) {
    $job.tries++
    $out = Join-Path $outDir ($job.label + ".out")
    $err = Join-Path $outDir ($job.label + ".err")
    # Absolute path: Set-Location does not change [Environment]::CurrentDirectory, so a
    # relative "baselines/x.py" resolves against the wrong cwd, python finds no file and
    # (with console stdin) drops into a REPL that hangs forever.
    $scriptAbs = Join-Path $PSScriptRoot $job.args[0]
    $rest = if ($job.args.Count -gt 1) { $job.args[1..($job.args.Count-1)] } else { @() }
    $cmd = 'python "' + $scriptAbs + '"'
    if ($rest.Count -gt 0) { $cmd += ' ' + (($rest | ForEach-Object { '"' + $_ + '"' }) -join ' ') }
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName         = "cmd.exe"
    # '< NUL' feeds EOF on stdin: a misfire exits immediately instead of hanging in a REPL.
    $psi.Arguments        = '/c ' + $cmd + ' < NUL > "' + $out + '" 2> "' + $err + '"'
    $psi.WorkingDirectory = $PSScriptRoot
    $psi.UseShellExecute  = $false
    $psi.CreateNoWindow   = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $running[$p.Id] = @{ job=$job; proc=$p }
    "{0}  START  {1}  (try {2}, pid {3})" -f (Get-Date -Format HH:mm:ss), $job.label, $job.tries, $p.Id | Write-Host
}

Write-Host ("Pool: {0} workers, {1} jobs queued, {2} retries each. Ctrl-C to stop dispatch.`n" -f $Max, $queue.Count, $Retries)

while ($queue.Count -gt 0 -or $running.Count -gt 0) {
    while ($running.Count -lt $Max -and $queue.Count -gt 0) { Start-PoolJob $queue.Dequeue() }

    Start-Sleep -Seconds 5

    foreach ($id in @($running.Keys)) {
        $entry = $running[$id]
        if ($entry.proc.HasExited) {
            $code = $entry.proc.ExitCode
            $job  = $entry.job
            $running.Remove($id)
            if ($code -eq 0) {
                "{0}  DONE   {1}" -f (Get-Date -Format HH:mm:ss), $job.label | Write-Host
            } elseif ($job.tries -le $Retries) {
                "{0}  KILLED {1} (exit {2}) -> requeue" -f (Get-Date -Format HH:mm:ss), $job.label, $code | Write-Host
                $queue.Enqueue($job)
            } else {
                "{0}  GAVEUP {1} (exit {2}, {3} tries)" -f (Get-Date -Format HH:mm:ss), $job.label, $code, $job.tries | Write-Host
            }
        }
    }
}

Write-Host "`nAll pool jobs drained (baselines + orchestration)."

# ============================================================================
#  PHASE 2 - selection family + analysis. Runs sequentially, and only once all 5
#  baselines are complete: selection routes over the baseline logs, so partial data
#  gives wrong numbers. If anything is short it reports what is missing instead.
# ============================================================================
function Run-Seq($label, [string[]]$jobArgs) {
    $out = Join-Path $outDir ($label + ".out")
    $err = Join-Path $outDir ($label + ".err")
    $scriptAbs = Join-Path $PSScriptRoot $jobArgs[0]
    $rest = if ($jobArgs.Count -gt 1) { $jobArgs[1..($jobArgs.Count-1)] } else { @() }
    $cmd = 'python "' + $scriptAbs + '"'
    if ($rest.Count -gt 0) { $cmd += ' ' + (($rest | ForEach-Object { '"' + $_ + '"' }) -join ' ') }
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName="cmd.exe"; $psi.Arguments='/c '+$cmd+' < NUL > "'+$out+'" 2> "'+$err+'"'
    $psi.WorkingDirectory=$PSScriptRoot; $psi.UseShellExecute=$false; $psi.CreateNoWindow=$true
    $p=[System.Diagnostics.Process]::Start($psi); $p.WaitForExit()
    "{0}  PHASE2 {1}  exit={2}" -f (Get-Date -Format HH:mm:ss), $label, $p.ExitCode | Write-Host
}
function Logged-Count($path) {
    if (-not (Test-Path $path)) { return 0 }
    # Guards against a momentary file lock (AV or indexer) reporting a false low count
    # and skipping selection after a long run.
    for ($i=0; $i -lt 5; $i++) {
        try { return @(Get-Content $path -Raw | ConvertFrom-Json).Count } catch { Start-Sleep -Seconds 1 }
    }
    return -1
}
$bl = Join-Path $PSScriptRoot "baselines\$logSub"
$need = @(
    @("MedQA_Minimalist_log.json",214),   @("NEJM_Ext_Minimalist_log.json",120),
    @("MedQA_adversarial_log.json",214),  @("NEJM_Ext_adversarial_log.json",120),
    @("MedQA_handoff_log.json",214),      @("NEJM_Ext_handoff_log.json",120),
    @("MedQA_hierarchical_log.json",214), @("NEJM_Ext_hierarchical_log.json",120),
    @("MedQA_redundant_log.json",214),    @("NEJM_Ext_redundant_log.json",120)
)
$incomplete = @()
foreach ($n in $need) { $c = Logged-Count (Join-Path $bl $n[0]); if ($c -lt $n[1]) { $incomplete += ("   {0}  {1}/{2}" -f $n[0], $c, $n[1]) } }

if ($incomplete.Count -gt 0) {
    Write-Host "`n[PHASE 2 SKIPPED] baselines not complete:"
    $incomplete | ForEach-Object { Write-Host $_ }
    Write-Host "Re-run this script (resumable) to finish them; selection will then run automatically."
} else {
    Write-Host "`n[PHASE 2] all baselines complete -> selection family + analysis"
    Run-Seq "dynamic_selection" @("orchestration/dynamic_selection.py","--dataset","all")
    Run-Seq "oracle_selection"  @("orchestration/oracle_selection.py","--dataset","all")
    Run-Seq "random_selection"  @("orchestration/random_selection.py","--dataset","all")
    Run-Seq "analyze_solo"          @("baselines/analyze_solo.py")
    Run-Seq "analyze_handoff"       @("baselines/analyze_handoff.py")
    Run-Seq "analyze_hierarchical"  @("baselines/analyze_hierarchical.py")
    Run-Seq "analyze_redundant"     @("baselines/analyze_redundant.py")
    Run-Seq "analyze_adversarial"   @("baselines/analyze_adversarial.py")
    Run-Seq "analyze_tokens"        @("analyze_tokens.py")
    Write-Host "`n=== ALL DONE: baselines + orchestration + selection + analysis complete. ==="
    Write-Host "Analysis output is in baselines\$logSub\pool\analyze_*.out"
}
