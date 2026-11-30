# Meta-Agent

Code, data, and analysis for *An Evaluation of Synchronization and Adaptive Routing Performance
in LLM Multi-Agent Systems for Clinical Diagnosis* (Workshop on Evaluation of Interactive Agents
@ NeurIPS 2026).

**[Project page](https://evaluation-of-routing-llm-mas-clinical.github.io)** (interactive
architecture diagrams, every case's transcript, results explorer) ·
**[Paper](https://openreview.net/forum?id=KBFxkm2o7e)** ·
**[Run logs](https://github.com/Drona-Thoka/Meta-Agent/releases/tag/v1.0)**

The study evaluates five **static** multi-agent architectures and three **orchestrating**
architectures on clinical diagnosis, against three routing ablations, across three model
families and two datasets — 334 scenarios per architecture per model, ~$1,400 of inference.
Ten of the arms are runnable scripts; the theoretical routing limit is computed from the
static baselines' logs rather than run.

## What the code shows

The headline results are negative, and the code is arranged so each one can be checked
independently:

- **No router beats the best single architecture.** Blind, answer-informed (oracle), and
  uniform-random routing all land at the mean architecture, well below the best arm and far
  below the case-wise ceiling.
- **The architectures are complementary, but only shallowly.** Two arms already cover ~85-90%
  of what all five cover; the slice of cases solved by exactly one architecture — the only
  slice a router could exploit — is thin.
- **They share their blind spots.** Every pairwise φ correlation-of-correctness is positive:
  architectures fail on the same cases rather than complementing each other.
- **Nothing is stably best.** The Top-1 ranking crosses in every model × dataset cell,
  inverting the prior work's ordering (which had adversarial on top; here it is redundant).
- **Stronger models make routing *less* useful.** The oracle-minus-random gain falls to zero
  or negative as capability rises, and the LLM asked to design architectures mode-collapses.

## Reproducibility status — read this first

| | Included | Size |
|---|---|---|
| Runner code, analysis, figure builders | ✅ | ~1 MB |
| Scenario data (MedQA, NEJM, NEJM-Extended) | ✅ | 648 KB |
| Built figures — the 59 PDFs the manuscript includes | ✅ | 1.6 MB |
| **Raw per-scenario run logs** | 📦 [v1.0 release](https://github.com/Drona-Thoka/Meta-Agent/releases/tag/v1.0) | 179 MB zipped, ~800 MB unpacked |
| Figure PNG previews, `gallery.html` | ❌ regenerable | 11 MB |

**The raw logs are a release download, not part of the repo.** Every number, table, and figure
in the paper is derived from the per-scenario JSON logs under `baselines/logs*/` and
`orchestration/logs*/`, which are gitignored. A fresh clone cannot rebuild the figures until
they are in place: download `Meta-Agent-logs-v1.0.zip` from the
[v1.0 release](https://github.com/Drona-Thoka/Meta-Agent/releases/tag/v1.0) and unzip it at the
repository root. Its `README.txt` maps each folder to its model. The archive also holds the
adversarial arm's first run at 10/5 turns (`*_adversarial_t10_log.json`) as a turn-budget
ablation; the paper reports the 20/20 run.

The alternative is to re-run the suite (see [Reproducing from scratch](#reproducing-from-scratch)
— budget ~$1,400 and several days).

The project page is generated from the same logs by `python build_site.py --out <site checkout>`;
its hand-written source is in `site_src/`.

Two further caveats on exact reproduction:

- **The models are non-deterministic and the study used a single seed.** Re-running will not
  reproduce the paper's numbers exactly. The reported effects are large relative to the
  differences at stake; per-case verdicts are not.
- **Three of the models are proprietary and versioned by the provider.** `o4-mini`,
  `gemini-3.1-flash-lite`, and `deepseek-v4-pro` may change or be retired underneath the code.

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env             # fill in the key for whichever provider you run
export MODEL_NAME=o4-mini        # PowerShell: $env:MODEL_NAME="o4-mini"
python baselines/solo.py --dataset MedQA --start 0 --end 5
```

That runs five scenarios end to end and writes `baselines/logs/MedQA_Minimalist_log.json`.
Runners are **resumable**: they skip scenario IDs already in the log, so a re-launch continues
rather than restarting.

## Layout

```
baselines/        the 5 static architectures + their per-arm analyzers
orchestration/    the 3 orchestrating architectures + the routing ablations
figures/          built exhibits (PDF for the manuscript, PNG previews are gitignored)
*.jsonl           AgentClinic scenario data (MedQA, NEJM, NEJM-Extended)
_figdata.py       the single analysis layer: log loading, arm alignment, statistics
_figstyle.py      shared palette + the heatmap-table renderer
run_pool.ps1      Windows work-pool runner for a full model sweep
RUN_COMMANDS.txt  paste-ready per-model command sequences
STATS_METHODS.md  the statistical protocol behind Appendix A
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
| `orchestration/generate.py` | Generating | LLM designs a novel pipeline; a deterministic builder repairs it |
| `orchestration/oracle_selection.py` | Oracle Selection | ablation: router is shown the ground truth (upper bound) |
| `orchestration/random_selection.py` | Random Selection | ablation: uniform random routing (floor) |

The five static baselines are reproductions of the architectures described by Liu et al.
(MultiARC); the three orchestrating architectures and the ablations are this study's.

## Configuration

`MODEL_NAME` selects the provider automatically:

| `MODEL_NAME` | Provider | Needs |
|---|---|---|
| `o4-mini` | OpenAI | `OPENAI_API_KEY` (+ optional `OPENAI_SERVICE_TIER=flex`) |
| `google/gemini-3.1-flash-lite` | Vertex AI | `GCP_PROJECT` + `gcloud auth application-default login` |
| `gemini-*` | AI Studio | `GEMINI_API_KEY` (leave `GCP_PROJECT` unset) |
| `deepseek-v4-pro` | DeepSeek | `DEEPSEAK_API_KEY` |
| anything else | any OpenAI-compatible host | `QWEN_API_KEY`, `QWEN_BASE_URL` |

`LOG_SUBDIR` gives each model its own log tree (`logs`, `logs_flash`, `logs_deepseek`); unset,
everything writes to `logs/`. `THREADS` runs scenarios concurrently within one process.
All 16 variables are documented in `.env.example`.

## Reproducing from scratch

**Order matters.** The routing architectures do not re-run anything: they read the five static
baselines' logs and look up the chosen arm's cached result. **All five baselines must finish
before any routing arm will produce correct numbers**, and `run_pool.ps1` enforces this,
refusing to start phase 2 on partial data.

One architecture, or one shard of it:

```bash
python baselines/solo.py --dataset all
python orchestration/reconfiguration.py --dataset MedQA --start 0 --end 107
```

A full model sweep on Windows, which shards the heavy arms, restarts killed jobs, and then
runs the routing ablations and analyzers:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_pool.ps1 -Model flash -GcpProject YOUR_PROJECT_ID
```

### Cost and wall-clock

Measured per-arm serial hours over the full 334-scenario grid, and the actual per-model spend
for the complete suite:

| Arm | Calls/scenario | Serial hours |
|---|---|---|
| redundant | 173 | ~31 |
| handoff | 167 | ~27 |
| hierarchical | 171 | ~26 |
| solo | 42 | ~6 |
| adversarial | 41 | ~6 |
| routing arms (all) | 1 | ~1 total |

| Model | Full suite |
|---|---|
| o4-mini | $1,010 |
| Gemini-3.1-Flash-Lite | $110 |
| deepseek-v4-pro | $299 |

With `run_pool.ps1 -Max 3` the sweep lands at ~18-24 hours wall-clock per model. Raise `-Max`
cautiously: eight concurrent workers exhausted the Vertex Flash-Lite quota and killed every
job.

## Rebuilding the figures and tables

No model calls — these read the logs only, so they need the log trees described above.

```bash
python make_figures.py       # F01-F29 appendix pool
python make_exhibits.py      # claim exhibits + heatmap tables
python make_appendix_a.py    # prior-work replication tables
python make_appendix_e.py    # architecture flow diagrams
python extract_prompts.py    # APPENDIX_F_PROMPTS.md, via AST (no logs needed)
python gen_results_report.py # cross-model results tables
python build_gallery.py      # self-contained HTML preview of everything
```

Both figure builders accept a subset (`python make_figures.py 5 18`,
`python make_exhibits.py B1 E2`).

### Main-text exhibits

| Paper | Exhibit | Command |
|---|---|---|
| Table 1 | static-baseline averages | `make_exhibits.py J1` |
| Table 2 | routing results | `make_exhibits.py B1` |
| Figure 1 | coverage curve + routable slice | `make_exhibits.py A1` and `make_figures.py 13` |
| Figure 2 | generating-architecture deficit | `make_exhibits.py H1` |
| Figure 3 | rank bump chart | `make_exhibits.py E2` |
| Figure 4 | φ correlation matrix | `make_exhibits.py I1` |
| Figure 5 | capability capture | `make_exhibits.py F1` |
| Figure 6 | forest plot, Wilson CIs | `make_figures.py 28` |

`PAPER_ASSETS.md` maps every appendix exhibit the same way, and `figures/INDEX.md` lists all
F01-F29 with captions.

## Analysis conventions

Three conventions are load-bearing for anyone re-deriving the numbers:

- **`is_correct` in the logs equals Top-7**, not Top-1. Router-vs-baseline comparisons use
  Top-7 as the matched metric for that reason. Top-1/3/5 are stored separately per scenario.
- **Scenarios are aligned across arms** (identical case IDs), so all arm comparisons are
  **paired** — McNemar and Cochran's Q rather than unpaired tests. See `STATS_METHODS.md`.
- **Per-architecture dollar costs do not exist.** Token usage was logged per model, not per
  arm, so compute is reported as a proxy: utterances per case, measured from the logs and
  proportional to model calls. Dollars are reported only at the model level.

`analyze_tokens.py` reports measured tokens and dollars from the `token_usage.jsonl` each run
writes. Set `PRICE_IN_PER_M` / `PRICE_OUT_PER_M` for the model you ran, and
`PRICE_CACHED_IN_PER_M` if its cache discount is not the default quarter of the input rate.
Cached prompt tokens matter: the DeepSeek run cached 75% of its 1.38B prompt tokens, so
pricing them at the full input rate overstates that run's cost by roughly 85%.

## Data

`agentclinic_medqa.jsonl`, `agentclinic_nejm.jsonl`, and `agentclinic_nejm_extended.jsonl` are
the scenario sets, taken from **AgentClinic** (Schmidgall et al.) and used unmodified. MedQA
derives from USMLE-style questions (Jin et al.); the NEJM set derives from Massachusetts
General Hospital case records, and this study uses AgentClinic's text summarization of the
originally multi-modal cases rather than the images.

The code, the logs, and the analysis use **214 MedQA and 120 NEJM-Extended** scenarios. Every
arm logs all of them and they align across arms with nothing dropped, so each model × dataset
cell is a complete paired design. (The manuscript's methods section states 213 and 119; the
analysis layer's counts are the ones above.)

Please cite AgentClinic and the original dataset sources if you use these files, and observe
their terms — the MIT license below covers this repository's own code, not the upstream data.

## Two deliberate oddities

**Log filenames keep their original identifiers.** Log and figure basenames use the names the
runs executed under, which is also what the manuscript's appendix tables use:
`Minimalist` → solo, `grid_selection` → Dynamic Selection, `adjust` → Reconfiguration.
Renaming them would invalidate three completed model runs, so the indirection lives in
`_figdata.py` (`BASE_ARMS` / `DYN_ARMS`) instead.

**Each runner is self-contained.** The provider/compat layer, scenario classes, shared agent
classes, and logging and scoring helpers are duplicated in every runner rather than imported
from a common package. This is deliberate: these files produced the published numbers and are
kept exactly as they ran. Read any one of them top to bottom without chasing imports, but note
that a change to a shared helper has to be made in each copy.

## License

MIT — see `LICENSE`. Upstream datasets carry their own terms; see [Data](#data).
