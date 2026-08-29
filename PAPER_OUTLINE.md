# Paper outline — Meta-Agent (routing / multi-agent diagnosis study)

Self-extension of the prior AgentClinic diagnostic paper (Kim, **Thoka**, et al.), stress-tested
across 3 models × 2 datasets × 8 arms. This file is the organizing reference: the main-text spine
+ the appendix structure. Figures/tables are built by `make_exhibits.py` (claim exhibits) and
`make_figures.py` (F01–F29 appendix pool); style/tables via `_figstyle.py`; data via `_figdata.py`.

## The one-line thesis

Multi-agent architectures *look* complementary, but that complementarity is **unroutable** — shared
failures, difficulty-driven outcomes, no stable best arm — and this holds across models and even
when an LLM designs the architecture.

## The 4 main-text claims (the spine)

1. **Architectures are complementary.** Best-of-all-arms ceiling ≫ any single arm; so routing
   *should* help. (Replicates + deepens the prior finding.)
2. **No router captures it.** Blind / random / answer-informed selection all land at the *mean* arm —
   below the best arm, far below the ceiling. Oracle ≈ random.
3. **The complementarity isn't routable.** Arms share blind spots (φ>0, co-failure p=0.002),
   case *difficulty* dominates architecture (1–3% of variance), and no arm is reliably best
   (prior Table 6 ranking inverts across models).
4. **Robust — can't engineer around it.** Replicates across 3 models; stronger models don't fix it;
   LLMs asked to design architectures mode-collapse and lose to the trivial baseline.

Arc: **1 hope → 2 letdown → 3 why → 4 seal.** ~5 main figures (claim 3 gets two).

## Appendix structure (user-defined)

- **A — Prior-paper architecture replication + full prior results.** The prior paper is
  Kim, **Thoka**, et al., *"Multi-Turn LLM Systems for Diagnostic Decision-Making"*
  (OpenReview `It7AgR3A9H`, Algoverse AI Research, AgentClinic-based). This appendix defines the
  architectures as inherited from that paper and reproduces its complete results tables
  (its Tables 1–8) in full. Establishes exactly what this study extends and how.
- **B — Metrics.** Definitions of every metric: Top-k, `is_correct = Top-7`, info density,
  embedding similarity, compute proxy (utterances/case), grading procedure.
- **C — Complete results + routing-failure analysis.** Full benchmark heatmap-table (7 arms × 3
  models × Top-1/3/5/7 + behavioral); per-dataset breakdowns; the routing table, oracle−random,
  captured fraction, win-count U-shapes, φ matrices, permutation test, variance partition.
  *[open: statistical validation — Wilson CIs, McNemar, Cochran's Q, TOST equivalence — lives here
  or gets its own sub-section.]*
- **D — Generator analysis.** Mode-collapse, deficit vs solo/best, design entropy, fallback/repair,
  pipeline-shape tables.
- **E — Agent flow diagrams.** Schematic per architecture (solo/handoff/hierarchical/redundant/
  adversarial/adjust/generate) + the selection mechanism.
- **F — Prompts.** All agent prompts (mirrors the prior paper's prompt tables).
- **G — Code specs (if time allows).** Implementation notes, repo pointers, reproducibility.

## Locked main-text figures (7)

Claim 1: A1 (coverage curve). Claim 2: B1 (routing table). Claim 3: D1 (variance partition), E2
(rank bump), I1 (φ matrix). Claim 4: F1 (capability-capture), H1 (generate deficit). D2 (permutation
null) and A2/E1/G1/F18 are strong supporting exhibits, kept in the appendices rather than main.

## Appendix contents — final, all built

- **A — prior-paper replication + full results** (`make_appendix_a.py`, 9 exhibits): architecture
  definitions, the prior-Table-6-vs-new inversion table (E1), and full reproductions of the prior
  paper's Tables 1,2,3,4,6,7,8 (Table 5 is prose-only — source table unextractable from the PDF).
- **B — Metrics** (text): `STATS_METHODS.md` §2 + the existing glossary in `results_all_models.md`.
- **C — Complete results + routing-failure analysis** (F01–F17, F23–F29 from `make_figures.py`,
  6 subsections: benchmark / routing detail / complementarity supplement / cost / behavioural
  mechanism / statistics).
- **D — Generator analysis** (H1 + F18/F19/F21/F22).
- **E — Agent flow diagrams** (`make_appendix_e.py`, 8 diagrams: solo, handoff, hierarchical,
  redundant, adversarial, adjust, generate, selection family — consistent agent-type color coding).
- **F — Prompts** (`extract_prompts.py` → `APPENDIX_F_PROMPTS.md`, 27 AST-extracted prompt blocks).
- **G — Code specs** (text, in `PAPER_ASSETS.md`'s Appendix G section; module map + reproducibility notes).

## Deliverable files (this build)

`_figstyle.py` (journal style + `heatmap_table()`) · `make_exhibits.py` (main claim figures) ·
`make_appendix_a.py` / `make_appendix_e.py` (Appendix A/E) · `extract_prompts.py` →
`APPENDIX_F_PROMPTS.md` · `STATS_METHODS.md` (methods-section write-up, real computed numbers) ·
`build_paper_assets.py` → `PAPER_ASSETS.md` (LaTeX skeleton + manifest, 53 figure blocks, all
verified to resolve to real files) · `build_gallery.py` → `figures/gallery.html` (main + all 7
appendices, published). 56 total figure files (PDF+PNG pairs), all style-unified via `_figstyle`.
