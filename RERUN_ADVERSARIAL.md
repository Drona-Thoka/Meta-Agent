# Adversarial re-run — 10/5 → 20/20 turn parity

## Why

`baselines/adversarial.py` ran with `TOTAL_INFERENCES = 10` and `CONSULTATION_TURNS = 5`
while every other baseline used 20/20. The cap was binding: across all three models and all
334 scenarios, every single adversarial run asked exactly 10 questions and none stopped
early. The arm was cut off at half the information-gathering the others got, so its position
in the ranking is confounded with its budget — and that ranking is what claim E rests on.

Constants are now 20/20 (`baselines/adversarial.py:36-37`). `CRITIC_TURNS` stays 3.

**Not affected, verified:** `orchestration/reconfiguration.py` (overrides the constants per
scenario; picked 15/20/25 when it chose adversarial), `orchestration/generate.py` (imports
adversarial only for agents and helpers, sets its own `TOTAL_INFERENCES = 20`), and the three
selection routers' prompts (describe adversarial qualitatively, never mention turn counts, so
no router decision depends on the cap).

## Throughput — use THREADS, not more terminals

This work is latency-bound (waiting on the API), not CPU-bound, so one process with N threads
beats N terminals at a fraction of the RAM. `THREADS` (`baselines/adversarial.py:11`) is
generic, not DeepSeek-specific, and defaults to 1 — which is why the earlier runs were slow.
The whole path is already thread-safe: `_LOG_LOCK` around an atomic log write, `_BERT_LOCK`
around the lazy SentenceTransformer init and every encode, `_TOK_LOCK` around token
accounting, `_CACHE_LOCK` around the shared NEJM test cache, and `_get_client()` pre-warmed
before the pool opens.

Measured wall-clock of the OLD 10/5 run, from log timestamps (334 scenarios, both datasets):

| model | old span | THREADS then | suggested now |
|---|---|---|---|
| DeepSeek | ~1 h | 50 | 50 (proven) |
| o4-mini | ~26 h | 1 | 8–16 (flex tier adds latency) |
| Flash-Lite | ~94 h | 1 | 10–20 (Vertex throttles first) |

New config is ~2.3x the call volume, so scale accordingly. Sharding with `--start/--end`
stays available as a fallback if one process becomes unstable; it is no longer the first move.

## Step 1 — pilot, to replace the runbook's +-2x estimate with a measurement

Writes to its own log dir, so nothing existing is disturbed.

```powershell
$env:HF_HUB_OFFLINE="1"
$env:MODEL_NAME="deepseek-v4-pro"; $env:THREADS="50"
$env:LOG_SUBDIR="logs_pilot20"

Measure-Command { python baselines/adversarial.py --dataset MedQA --start 0 --end 10 }
python analyze_tokens.py
```

Sanity check against the old config: mean dialogue entries per scenario should rise from ~37
to ~86. If it is still ~37 the new constants are not reaching the run — stop and debug before
spending anything.

## Step 2 — archive the 10-turn logs, then run

Order is DeepSeek first: it is both the fastest arm to complete and a strong model, so it
answers "does claim E survive" before two more nights are committed.

Move rather than delete: the old logs are a free 10-vs-20 turn-budget ablation on identical
scenarios. They must be moved, not copied — the runner resumes by skipping scenario IDs
already present, so leaving them in place makes the re-run a no-op.

```powershell
# --- Night 1: DeepSeek (~2-3 h expected) ---
$env:MODEL_NAME="deepseek-v4-pro"; $env:THREADS="50"; $env:LOG_SUBDIR="logs_deepseek"
cd baselines/logs_deepseek
Rename-Item MedQA_adversarial_log.json       MedQA_adversarial_t10_log.json
Rename-Item NEJM_Ext_adversarial_log.json    NEJM_Ext_adversarial_t10_log.json
Rename-Item adversarial_testing_summary.json adversarial_testing_summary_t10.json
cd ../..
python baselines/adversarial.py --dataset all

# --- Night 2: o4-mini ---
$env:MODEL_NAME="o4-mini"; $env:REASONING_EFFORT="low"; $env:OPENAI_SERVICE_TIER="flex"
$env:THREADS="12"; $env:LOG_SUBDIR="logs"
# (same three Rename-Item lines in baselines/logs, then:)
python baselines/adversarial.py --dataset all

# --- Night 3: Flash-Lite (the long one) ---
$env:MODEL_NAME="google/gemini-3.1-flash-lite"; $env:REASONING_EFFORT="low"
$env:GCP_PROJECT="YOUR_GCP_PROJECT_ID"; $env:GCP_LOCATION="global"
$env:THREADS="16"; $env:LOG_SUBDIR="logs_flash"
# (same three Rename-Item lines in baselines/logs_flash, then:)
python baselines/adversarial.py --dataset all
```

Resumable: a run that does not finish overnight picks up where it stopped when you re-run the
exact same command.

## Step 3 — recompute (no model calls)

```powershell
python baselines/analyze_adversarial.py
python resummarize_selection.py            # to be written; see below
```

The three selection arms must NOT be re-run. Their routers' choices are independent of the
cap, so re-running would resample nondeterministic router calls and blur the comparison.
`resummarize_selection.py` keeps every recorded `selected_architecture` and only re-derives
`is_correct`, `correct_architectures`, and the `*_selection_testing_summary.json` stats from
the new adversarial log. (`_figdata.router_entries()` already joins choices to the baseline
logs by `(selected_architecture, scenario_id)`, so the figures pick up the new numbers on
their own; the summaries are the only stale artifact.)

## Step 4 — rebuild assets

`make_figures.py`, `make_tables.py`, `make_appendix_a.py`, `make_appendix_e.py`,
`make_exhibits.py`, `build_paper_assets.py`, `build_gallery.py`, `gen_results_report.py`.

## Step 5 — paper (NeurIPS repo)

Claim E, the prior-Table-6 comparison (`_figdata.py:478`, adversarial was **first** at 64.67
Top-1 there), the variance partition, and a methods line giving the per-arm budgets.

Note for that methods line: 20/20 makes the *declared* caps uniform, not the realized ones.
handoff averages 63.6 questions per scenario and hierarchical 40.0, because their counters
restart per doctor. This fix removes an unintended asymmetry; it does not create parity.

## Baseline for comparison — Top-1 / Top-7 under the old 10/5 config

| model | Minimalist | handoff | redundant | hierarchical | adversarial |
|---|---|---|---|---|---|
| o4-mini | 38.3 / 59.0 | 47.6 / 65.3 | 53.3 / 69.5 | 52.1 / 73.7 | 46.7 / 64.7 |
| Flash-Lite | 47.9 / 68.6 | 24.3 / 32.0 | 41.3 / 53.0 | 5.4 / 15.6 | 43.7 / 65.0 |
| DeepSeek | 48.2 / 71.0 | 47.0 / 64.1 | 50.6 / 63.2 | 46.1 / 77.5 | 46.4 / 64.7 |
