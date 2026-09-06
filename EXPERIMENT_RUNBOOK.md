# Experiment Runbook — o4-mini reasoning tier

> **2026-08-31 — adversarial turn-budget fix.** `baselines/adversarial.py` ran at
> `TOTAL_INFERENCES=10` / `CONSULTATION_TURNS=5` while every other arm used 20/20, and the
> cap bound in all 334 runs on all three models. Constants are now 20/20; the affected arm
> is being re-run. See `RERUN_ADVERSARIAL.md` before using any adversarial numbers.

All scripts are **resumable**: each skips scenario IDs already present in its log, so an
interrupted run continues cleanly on relaunch. Run these in your own terminal (PowerShell),
not via an assistant background task.

## 0. One-time setup

Confirm `.env` has `OPENAI_API_KEY` (already present). Then set the session environment
(PowerShell — re-run in every new terminal you open):

```powershell
$env:MODEL_NAME        = "o4-mini"
$env:OPENAI_SERVICE_TIER = "flex"   # 50% discount; omit for faster/pricier default tier
$env:REASONING_EFFORT  = "low"      # main cost dial: hidden reasoning bills as output
$env:HF_HUB_OFFLINE    = "1"        # use the local SentenceTransformer cache
```

Model swap is just `$env:MODEL_NAME` — `gemini-3-flash` (needs `GEMINI_API_KEY` in `.env`),
any Groq model (keeps `QWEN_*`), etc. The compat layer routes provider + params automatically.

> **Flash-Lite re-run:** paste-ready commands are in `RUN_COMMANDS.txt`
> (`gemini-3.1-flash-lite`, full 8 arms). Every `query_model` now logs `response.usage` to
> `*/logs/token_usage.jsonl`; run `python analyze_tokens.py` for measured cost. The 5 baselines'
> `log_scenario_data` is now atomic + retry-safe (was racy under sharding), and
> `analyze_solo.py` is implemented (was empty).

## 1. Archive pre-existing logs (once, before baselines)

Existing baseline logs predate the bug-fixes AND the model, so regenerate from scratch:

```powershell
if (Test-Path baselines/logs) { Rename-Item baselines/logs ("baselines/logs_pre_o4mini_" + (Get-Date -Format yyyyMMdd)) }
if (Test-Path orchestration/logs)  { Rename-Item orchestration/logs  ("orchestration/logs_pre_o4mini_"  + (Get-Date -Format yyyyMMdd)) }
```

## 2. Baselines — builds the grid (run these first)

Each does both MedQA + NEJM (324 scenarios each), resumable. The five are independent, so
run them in **five separate terminals** for ~5x wall-clock speedup (each writes its own log):

```powershell
python baselines/solo.py         --dataset all
python baselines/handoff.py      --dataset all
python baselines/redundant.py    --dataset all
python baselines/hierarchical.py --dataset all
python baselines/adversarial.py  --dataset all
```

**Grid size:** `--dataset all` = MedQA (214) + NEJM_Ext (120) = **334 scenarios per architecture**.
`NEJM_Ext` (`agentclinic_nejm_extended.jsonl`, 120 cases) replaced the old `NEJM` set (26 cases),
which was below the "min 50 per dataset" bar. Plain `--dataset NEJM` still works for the old 26.

Wall-clock note: handoff/hierarchical are the slow arms (hundreds of sequential calls/scenario)
and set the critical path. With the five baselines in five terminals, total wall-clock is
approximately **handoff alone (~93 hrs)** — the other four arms plus both orchestration arms fit
underneath it. See the estimate tables below. If that's too slow, ask for the `--start/--end`
scenario-shard flag to split handoff across several processes (saves ~2 nights).

## 3. Dynamics — live meta-architectures (after or alongside baselines)

```powershell
python orchestration/reconfiguration.py     --dataset all   # Dynamic-Alteration: controller picks + tunes a baseline
python orchestration/generate.py  --dataset all   # Dynamic-Generation: LLM designs a novel pipeline
```

## 4. Selection family — reads the grid (run AFTER all 5 baselines finish)

These need every baseline log present; they make 1 router call/scenario (grid, oracle) or none
(random), then look up outcomes. Fast and cheap.

```powershell
python orchestration/dynamic_selection.py    --dataset all   # blind LLM router
python orchestration/oracle_selection.py  --dataset all   # router sees the answer (upper bound)
python orchestration/random_selection.py  --dataset all   # uniform random (floor)
```

## 5. Analysis

```powershell
python baselines/analyze_solo.py
python baselines/analyze_handoff.py
python baselines/analyze_hierarchical.py
python baselines/analyze_redundant.py
python baselines/analyze_adversarial.py
```
Summaries also land in `*/logs/*_testing_summary.json`.

## Notes

- **Cost (o4-mini-flex, full 334-scenario study, all arms):** ~$260–360, reasoning-token
  dominated. Lower `REASONING_EFFORT` or trim `CONSULTATION_TURNS` to cut it.

### Estimated work per arm (334 scenarios each)

| Arm | ~hrs | | Arm | ~hrs |
|---|---|---|---|---|
| solo | 16 | | handoff | **93** (critical path) |
| adversarial | 24 | | adjust | 67 |
| redundant | 35 | | generator | 52 |
| hierarchical | 67 | | selection x3 | ~1 |

Total work ≈ **354 machine-hours**.

### Wall-clock by running pattern

| Pattern | machine-hrs | @8h/night | @10h/night | continuous |
|---|---|---|---|---|
| 1 terminal (serial) | ~354 | ~44 nights | ~35 nights | ~15 days |
| 5 parallel terminals | ~93 | ~12 nights | **~9 nights** | ~4 days |
| 5 terminals + handoff sharded | ~71 | ~9 nights | ~7 nights | ~3 days |

These are estimates (+-2x); the dominant unknown is how early doctors stop asking questions.
Run `python calibrate_runtime.py` to replace them with measured numbers.

Pessimistic branch (8s/call + max specialist switching): handoff ~233 hrs, full suite ~890
machine-hrs -> ~23 nights at 10h/night, ~$400-550. Cost scales less than time, because slow
calls cost the same as fast ones -- latency inflates the clock, not the bill.

## Sharding (`--start` / `--end`)

Splits ONE architecture across parallel processes. Indices are 0-based, `--end` exclusive.
Each process owns a disjoint slice, so they never collide, and resume logic still works.
Only worth it for handoff/hierarchical -- they set the critical path.

```powershell
# handoff (334 scenarios) split 4 ways, one per terminal
python baselines/handoff.py --dataset all --start 0   --end 84
python baselines/handoff.py --dataset all --start 84  --end 167
python baselines/handoff.py --dataset all --start 167 --end 250
python baselines/handoff.py --dataset all --start 250 --end 334
```

Omit both flags for the full range (default, unchanged behaviour).

## RAM budget

Measured, per python process: **~433 MB physical (working set), ~1.78 GB commit**.
This machine: 16 GB RAM, 42.7 GB commit limit (26.6 GB pagefile).

| Processes | Physical | Commit | Verdict |
|---|---|---|---|
| 3 | 1.3 GB | 5.3 GB | safe even with Chrome open |
| 5 | 2.2 GB | 8.9 GB | fine with Chrome closed |
| 8 | 3.5 GB | 14.2 GB | fine with Chrome closed |
| 9 | 3.9 GB | 16.0 GB | at the commit ceiling |
| 10+ | 4.3 GB+ | 17.8 GB+ | **exceeds commit -- do not** |

**Hard ceiling ~9 processes** (commit-bound). Practical max **8**. Chrome typically holds
~4.6 GB; close it before running more than ~5. Watch Task Manager -> Performance -> Memory
and keep "Available" above ~1 GB; if it dips, drop a process (everything is resumable).
- **Resuming:** just re-run the same command; completed scenarios are skipped.
- **NEJM test-name cache:** `cache/nejm_tests.json` is written once and reused across all runs.
- **Second model tier:** re-run steps 1–4 with a different `$env:MODEL_NAME` (logs are per-run;
  archive between models as in step 1 to keep them separate).
```
