# Codebase cleanup plan (pre-release)

Goal: a clean repo suitable for zipping as the paper's code artifact.
Audit 2026-08-23 against `main` @ 67265a2. §1, §3, §4, §5, §6, §7, §9 executed 2026-08-28;
§8 executed 2026-08-29.

Status: `[x]` done · `[ ]` todo · `[-]` decided against

**Nothing remaining. §2 (the refactor) was declined: the duplication stays.**

---

## 1. Zip safety — DONE

- [x] `.gitignore` rewritten. `__pycache__/*` → `__pycache__/` (the slash anchored it to the
      repo root, so `baselines/__pycache__/` was never ignored); `.pyc` → `*.pyc`; dropped the
      stale `entrust` / `sandbox` / `results/*` entries.
- [x] `.env.example` added, documenting all 16 env vars the code actually reads.
- [x] `baselines/o4mini_openai_usage_export.csv`, `calibration_results.txt`, the
      paper-resources PDF, and `finish_phase2.sh` moved out of the repo to `../_meta-agent-attic/`.
- [x] Hardcoded GCP project id `project-03037688-...` scrubbed from the run docs and
      `run_pool.ps1`; now a `-GcpProject` parameter / `YOUR_GCP_PROJECT_ID` placeholder.
- [x] Personal absolute paths (`C:\Users\Thoka\...`) scrubbed from all docs.
- [x] Tracked tree is now **105 files / 3.0 MB** (was ~700 MB of working directory).

**Still true, and the one rule that matters:** `.env` holds live keys. It is gitignored, so
`git archive` is clean — but a filesystem zip of the project directory ships them.
**Build the release zip with `git archive`, never from the filesystem.**

## 2. ~50% of the runner code is copy-paste — DECLINED

Measured across the 8 runner files: **2,770 of 5,501 non-comment lines appear in 5 or more of
the 8 files.** Each independently redefines the provider layer (`_use_vertex` … `query_model`,
~130 lines x 8), the scenario classes (~100 x 8), the agent classes (~180 x 6), and the
logging/metric helpers.

`orchestration/dynamic_selection.py` (677 lines) and `orchestration/oracle_selection.py` (694)
differ on only 141 lines — one file with a swapped Controller class.

The copies have already drifted (docstring present in one `grade_diagnoses`, absent in another;
differing comment text and whitespace). Nothing is broken, but a reviewer cannot tell which copy
is canonical, and any post-submission fix must be applied 8x.

**Decision 2026-08-29: not doing this.** The runners produced the published numbers, so the
refactor's only upside is reviewer legibility, and its downside is a chance of silently changing
results. Shipping eight honest copies beats shipping one clean abstraction nobody re-validated.
The README documents that the runners are self-contained.

- [-] Extract shared modules (no behavior change):
      ```
      common/llm.py        provider routing, query_model, token logging
      common/scenarios.py  BaseScenario, ScenarioMedQA, ScenarioNEJM, ScenarioLoader
      common/agents.py     Agent, Patient, Doctor, Measurement, Specialist
      common/logging.py    get_log_file, log_scenario_data, get_completed_scenarios, _shard_range
      common/metrics.py    grade_diagnoses, embeddings, info-density, analyze_consultation
      ```
      Each runner then holds only its architecture-unique agent + orchestration loop:
      ~1,100 lines → ~250.
- [-] `baselines/analyze_*.py` (5 files, 125–190 lines) — same problem, smaller scale.
- [-] `extract_prompts.py` works around the duplication ("extracted once from a canonical
      file"). That workaround is now permanent, not a stopgap.

## 3. requirements.txt — DONE

- [x] Rewritten and pinned to the versions the reported runs used. `openai==0.28.0` was the
      headline bug: the code calls `openai.OpenAI(...)` and `openai.RateLimitError`, which
      need `>=1.0`, so a reviewer's first command failed. Now `openai==1.93.0`.
- [x] Removed `argparse` (stdlib), `replicate`, `datasets`, `anthropic`, `transformers`,
      `langchain-core` (the last two arrive transitively via sentence-transformers/langgraph).
- [x] Added the four that were missing: `python-dotenv`, `sentence-transformers`, `matplotlib`,
      `numpy` — plus `scipy`, which the original audit missed (`_figdata.py:306` imports it
      lazily inside a function).

## 4. Documentation — DONE

- [x] `README.md` rewritten (2 lines → 107): what the repo is, layout, the architecture table
      with paper-name mapping, install, the `MODEL_NAME`-to-provider table, how to run one arm
      and a full sweep, how to rebuild every figure, cost.
- [x] `RUN_COMMANDS.txt` and `RUN_COMMANDS_FLASH.txt` collapsed into one model-agnostic
      `RUN_COMMANDS.txt` with a per-model STEP 1 env block. Dropped the stale run-diary state
      ("ALREADY DONE 2026-07-23. SKIP THIS", "NEJM 88/120"); kept the auth setup, sharding
      rules, measured per-arm hours, and monitoring commands.

## 5. Dead / orphan files — DONE

- [x] `graphics/graphs.py` (0 bytes, tracked, unreferenced) + its directory — deleted.
- [x] `archive/logs_old_20260723/` and the empty root `logs/` — deleted.
- [x] `run_pool.ps1` + `run_pool_deepseek.ps1` merged into one `run_pool.ps1` with
      `-Model flash|deepseek|o4mini`, `-Max`, `-Retries`, `-GcpProject`. All `logs_flash`
      hardcoding replaced by `$logSub`. Verified it parses.
- [x] `finish_phase2.sh` and `calibration_results.txt` moved to the attic.

## 6. Code hygiene — DONE

- [x] 125 commented-out `print()` statements deleted (adversarial 48, handoff 53,
      hierarchical 6, redundant 7, reconfiguration 11). All files re-parse.
- [x] Unused imports removed: `glob` from all 5 baselines, `FancyBboxPatch` from `_figstyle.py`,
      `Path` from `make_appendix_e.py`, `Patch` from `make_exhibits.py`.
- [x] `.gitattributes` added (`* text=auto`, LF for `.py`/`.sh`, CRLF for `.ps1`), fixing the
      9 CRLF-vs-LF tracked files that made plain `diff` report the two `.ps1` files as 100%
      different.
- [-] **`DEEPSEAK_API_KEY` typo — not renamed.** It is consistent across the code, `.env`, and
      every run script, so renaming is cosmetic but touches a live credential path. Documented
      as intentional in `.env.example`. With §2 declined there is no natural moment to change
      it; it stays.

## 7. Paper tooling committed — DONE

- [x] All 15 previously-untracked files staged: `_figdata.py`, `_figstyle.py`, `make_figures.py`,
      `make_exhibits.py`, `make_appendix_a.py`, `make_appendix_e.py`, `build_gallery.py`,
      `build_paper_assets.py`, `extract_prompts.py`, `gen_results_report.py`, and the five
      generated `.md` references.
- [x] `figures/`: the **59 PDFs** the manuscript includes are tracked (1.6 MB). The PNG previews
      (4.7 MB) and `gallery.html` (6.6 MB of embedded data URIs) are gitignored as regenerable,
      with the rebuild command in the ignore comment.

## 8. Comment style reads as AI-authored — DONE

Done 2026-08-29 without §2, so each shared block was edited identically in all 8 copies rather
than deduplicated first. Comment lines across the 27 tracked `.py` files: **781 → 435**.

- [x] Deleted the filler: 24 `# To be implemented by subclasses`, ~30 section banners that only
      restated the `def`/`class` below them (`# --- Base Scenario Class ---`), and the
      restatement comments (`# Update progress`, `# Ensure datetime is serializable`,
      `# Create argument parser for optional parameters`). Also the leftover commented-out code
      `#doctor_utterances = ...`, `#datasets_to_test = ...` that §6's print-sweep missed.
- [x] Rewrote the 10 module docstrings. These were the worst offenders: rhetorical setups
      ("Why this is the cheaper (and no less rigorous) design:"), ALL-CAPS emphasis (`ONE`,
      `NOT`, `UNIFORMLY AT RANDOM`), and self-praising asides ("intentionally self-contained",
      "replacing guesswork with numbers", "the polished, claim-anchored MAIN candidates").
- [x] Removed the em-dash aside as a register: ` -- ` and `—` in prose comments are the single
      most recognizable tell. Kept in figure captions and param-doc alignment, where they are
      correct typography rather than voice.
- [x] Deleted the dated-decision narration ("(decision 2026-07-22)", "Verified against o3
      2026-07-22") and the "Note on naming:" / "established during exploration, do not silently
      change" framings, keeping the facts they carried.
- [x] **Kept every load-bearing note**, tightened to one or two lines: the DeepSeek
      `max_tokens`-caps-reasoning-plus-answer warning, the Vertex 429 / `-Max 3` quota finding,
      the o4-mini empty-reply-at-4x-cap finding, the `is_correct == Top-7` convention, the
      `_run_chosen` not-thread-safe warning, and the three PowerShell traps in `run_pool.ps1`
      (`Start-Process -PassThru` exit codes, `$args` is reserved, `Set-Location` vs
      `[Environment]::CurrentDirectory`).
- [x] Swept up the last legacy names §9 could not reach because they lived only in prose:
      `Dynamic-Alteration` → Reconfiguration, `Dynamic-Generation` → Generating, and the stale
      `selection.py` / `grid_selection` cross-references in the orchestration docstrings.

**Verified mechanically.** A token-level check tokenizes each file at the pre-§8 index and in
the working tree, drops comment and docstring tokens, and compares the rest:
**27/27 files code-identical.** All 10 runners import, `make_figures` / `make_exhibits` /
`build_paper_assets` / `extract_prompts` / `gen_results_report` rebuild, and the regenerated
figures are byte-identical apart from their embedded `CreationDate`.

One generated artifact legitimately changed: `APPENDIX_F_PROMPTS.md`, because
`extract_prompts.py` captures whole function sources including docstrings. The change removes
the legacy name `Dynamic-Alteration` from the paper's Appendix F.

## 9. Legacy to paper names — DONE

Ground truth came from `../Meta-Agent-NuerIPS/paper.tex` (§3.3, §3.4, Table 2, Appendix E/F).

**The original audit had this backwards.** The paper uses `\texttt{solo}`, `\texttt{handoff}`,
`\texttt{hierarchical}`, `\texttt{redundant}`, `\texttt{adversarial}` as its own identifiers —
"Minimalist" is *Liu et al.'s* name for the arm, which the paper explicitly renames away from
("The Solo Baseline is a renamed version of the Minimalist Configuration"). The baselines were
already correct and were left alone.

Renamed:

| was | now | paper name |
|---|---|---|
| `dynamics/` | `orchestration/` | "Orchestrating Architectures" (§3.4) |
| `dynamics/grid_selection.py` | `orchestration/dynamic_selection.py` | Dynamic Selection Architecture |
| `dynamics/adjust.py` | `orchestration/reconfiguration.py` | Reconfiguration Architecture |
| `dynamics/generator.py` | `orchestration/generate.py` | Generating Architecture |
| `run_grid_selection_*()` | `run_dynamic_selection_*()` | — |

- [x] All references updated across `.py`, `.md`, `.txt`, `.ps1`, `.sh`. Zero `dynamics`
      references remain. Verified: every module imports, `--help` works, `_figdata` loads all
      21 (model x arm) log sets, and `make_figures` / `make_exhibits` / `build_paper_assets` /
      `extract_prompts` / `gen_results_report` all still build.
- [x] **Log filenames and figure basenames deliberately unchanged.** `MedQA_Minimalist_log.json`,
      `*_adjust_log.json`, `*_grid_selection_log.json`, `AppE6_adjust.pdf` etc. stay as-is
      because (a) three completed model runs are keyed to them, (b) the manuscript's own
      appendix tables use `adjust`, and (c) the paper includes `AppE6_adjust.pdf` by name. The
      indirection already lives in `_figdata.py` (`BASE_ARMS`/`DYN_ARMS` map display name to
      file key); the mapping is now documented in the README.

---

## Findings for the paper, not the code

Turned up while reading `paper.tex` for the naming ground truth. Not acted on — the manuscript
is yours.

Confirmed by the author 2026-08-29. All three are manuscript edits, not code edits.

1. **The third model is named inconsistently.** §3.3 and §3.4 prose say "**Haiku 4.5**"; every
   results table header says **v4-pro**, and the logs are `logs_deepseek` from a
   `deepseek-v4-pro` run. **v4-pro is correct; the prose is wrong.** Fix the two prose mentions.
2. **The Reconfiguration arm has two labels.** Table 2 (`tab:B1`) says `reconfiguration`;
   the Appendix C full-results table says `adjust`. **`reconfiguration` is correct**, matching
   the code after §9. Fix the Appendix C table.
   Note this does *not* propagate to the logs: `*_adjust_log.json` and `AppE6_adjust.pdf` keep
   the `adjust` basename on purpose (see §9), and `_figdata.py` maps between the two.
3. **Appendix G "Code" is an empty section heading.** To be filled later; the author has this.
   The new README is the natural source.
