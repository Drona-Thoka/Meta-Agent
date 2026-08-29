# Meta-Agent

Code and analysis for *An Empirical Evaluation of LLM Multi-Agent System Architecture
Synchronization and Orchestration for Clinical Diagnosis*.

The study evaluates five **static** multi-agent architectures and three **orchestrating**
architectures (plus three routing ablations) on clinical diagnosis, across three model
families and two datasets — 334 scenarios per architecture per model.

## Layout

```
baselines/        the 5 static architectures + their analyzers
orchestration/    the 3 orchestrating architectures + the routing ablations
figures/          built exhibits (PDF for the manuscript, PNG for preview)
*.jsonl           AgentClinic scenario data (MedQA, NEJM, NEJM-Extended)
```

### Architectures

| Script | Paper name | Notes |
|---|---|---|
| `baselines/solo.py` | Solo Baseline | AgentClinic minus the measurement and specialist agents |
| `baselines/handoff.py` | Handoff Baseline | doctor→specialist handoff on low confidence, max 3 switches |
| `baselines/hierarchical.py` | Hierarchical Baseline | coordinator + 2 parallel workers |
| `baselines/redundant.py` | Redundant Baseline | 2 independent doctors + tiebreaker vote |
| `baselines/adversarial.py` | Adversarial Baseline | critic reviews the doctor's reasoning |
| `orchestration/dynamic_selection.py` | Dynamic Selection | blind LLM controller routes each case to one baseline |
| `orchestration/reconfiguration.py` | Reconfiguration | controller routes *and* tunes the chosen baseline's hyper-parameters |
| `orchestration/generate.py` | Generating | LLM designs a novel pipeline; deterministic builder repairs it |
| `orchestration/oracle_selection.py` | Oracle Selection | ablation: router is shown the ground truth (upper bound) |
| `orchestration/random_selection.py` | Random Selection | ablation: uniform random routing (floor) |

**Naming note.** Log filenames and figure basenames keep the identifiers the runs were
executed under, which is also what the manuscript's appendix tables use. The mapping is:
`Minimalist` → solo, `grid_selection` → Dynamic Selection, `adjust` → Reconfiguration,
`generate` → Generating. Renaming the log files would invalidate the three completed model
runs, so the indirection lives in `_figdata.py` (`BASE_ARMS` / `DYN_ARMS`) instead.

**Each runner is self-contained.** The provider/compat layer, the scenario classes, the shared
agent classes and the logging and scoring helpers are duplicated in every runner rather than
imported from a common package. This is deliberate: these files produced the numbers in the
paper, so they are kept exactly as they ran. Read any one of them top to bottom without
chasing imports, but note that a change to a shared helper has to be made in each copy.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env    # then fill in the key for whichever provider you run
```

`MODEL_NAME` selects the provider automatically:

| `MODEL_NAME` | Provider | Needs |
|---|---|---|
| `o4-mini` | OpenAI | `OPENAI_API_KEY` (+ optional `OPENAI_SERVICE_TIER=flex`) |
| `google/gemini-3.1-flash-lite` | Vertex AI | `GCP_PROJECT` + `gcloud auth application-default login` |
| `gemini-*` | AI Studio | `GEMINI_API_KEY` (leave `GCP_PROJECT` unset) |
| `deepseek-v4-pro` | DeepSeek | `DEEPSEAK_API_KEY` |
| anything else | any OpenAI-compatible host | `QWEN_API_KEY`, `QWEN_BASE_URL` |

`LOG_SUBDIR` gives each model its own log tree (`logs`, `logs_flash`, `logs_deepseek`);
unset, everything writes to `logs/`.

## Running

Every runner is **resumable** — it skips scenario IDs already present in its log, so an
interrupted run continues on relaunch.

One architecture:

```bash
python baselines/solo.py --dataset all
python orchestration/reconfiguration.py --dataset MedQA --start 0 --end 107   # shard
```

A full model sweep (Windows), which also runs the routing ablations and analyzers once all
five baselines are complete:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_pool.ps1 -Model flash -GcpProject YOUR_PROJECT_ID
```

The routing architectures read the static baselines' logs, so **the five baselines must
finish first**. Paste-ready per-model command sequences are in `RUN_COMMANDS.txt`;
`EXPERIMENT_RUNBOOK.md` has the cost and wall-clock notes.

## Rebuilding the figures and tables

No model calls — everything reads the existing logs.

```bash
python make_figures.py       # F01-F29 appendix pool
python make_exhibits.py      # claim exhibits + heatmap tables
python make_appendix_a.py    # prior-work replication tables
python make_appendix_e.py    # architecture flow diagrams
python extract_prompts.py    # APPENDIX_F_PROMPTS.md, via AST
python gen_results_report.py # cross-model results tables
python build_gallery.py      # self-contained HTML preview of everything
```

`_figdata.py` is the single data layer (log loading, arm alignment, the compute proxy, and
the inferential statistics); `_figstyle.py` holds the shared palette and table renderer.

## Cost

`analyze_tokens.py` reports measured tokens and dollars from the `token_usage.jsonl` each
run writes. Set `PRICE_IN_PER_M` / `PRICE_OUT_PER_M` for the model you ran, and
`PRICE_CACHED_IN_PER_M` if its cache discount is not the default quarter of the input rate.
Cached prompt tokens matter: the DeepSeek run cached 75% of its 1.38B prompt tokens, so
pricing them at the full input rate overstates that run's cost by roughly 85%.

## License

See `LICENSE`.
