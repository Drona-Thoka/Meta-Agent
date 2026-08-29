# PAPER_ASSETS.md — LaTeX skeletons + figure/table manifest

Every exhibit is a rendered PDF/PNG (built by `make_exhibits.py`, `make_appendix_a.py`, `make_appendix_e.py`, `make_figures.py`), so every LaTeX entry is an `\includegraphics` skeleton, not a literal `tabular`. Drop a block where it goes in the manuscript; each has a stable `\label` already wired for `\ref{}`/`\cref{}`. Figures live in `figures/*.pdf` (vector) — use the `.pdf`, not the `.png`, in the actual submission.

**Colour/labelling is consistent across every exhibit** (`_figstyle.py`): Okabe-Ito arm palette, fixed arm order (solo, handoff, hierarchical, redundant, adversarial, adjust, generate), teal sequential scale for accuracy heatmaps, red-blue diverging scale for correlations/deltas.


## Main paper — 7 locked figures (claims 1-4)

### `A1_coverage_curve`  (claim1-A1)

- **Shows:** Claim 1 (the hope). Greedy set-cover coverage curve: 2 architectures already reach ~85-95% of the 5-arm envelope ceiling — complementarity is real but shallow.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/A1_coverage_curve.pdf}
  \caption{Claim 1 (the hope). Greedy set-cover coverage curve: 2 architectures already reach ~85-95% of the 5-arm envelope ceiling — complementarity is real but shallow.}
  \label{fig:A1}
\end{figure}
```

### `B1_routing_table`  (claim2-B1)

- **Shows:** Claim 2 (the letdown). Routing-vs-envelope heatmap-table (Top-7): mean arm / best arm / grid / oracle / random / ceiling, per model x dataset. Routers sit at the mean, far below ceiling.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/B1_routing_table.pdf}
  \caption{Claim 2 (the letdown). Routing-vs-envelope heatmap-table (Top-7): mean arm / best arm / grid / oracle / random / ceiling, per model x dataset. Routers sit at the mean, far below ceiling.}
  \label{tab:B1}
\end{figure}
```

### `D1_variance_partition`  (claim3-D1)

- **Shows:** Claim 3a (why, part 1). Model-free variance partition: case difficulty explains 44-62% of correctness variance on the reasoning models vs. architecture's 1-3%.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/D1_variance_partition.pdf}
  \caption{Claim 3a (why, part 1). Model-free variance partition: case difficulty explains 44-62% of correctness variance on the reasoning models vs. architecture's 1-3%.}
  \label{fig:D1}
\end{figure}
```

### `E2_rank_bump`  (claim3-E2)

- **Shows:** Claim 3b (why, part 2). Rank-bump chart: each arm's Top-1 rank across the 6 model x dataset cells; lines cross top-to-bottom -- no architecture is stably best.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/E2_rank_bump.pdf}
  \caption{Claim 3b (why, part 2). Rank-bump chart: each arm's Top-1 rank across the 6 model x dataset cells; lines cross top-to-bottom -- no architecture is stably best.}
  \label{fig:E2}
\end{figure}
```

### `I1_phi_matrix`  (claim3-I1)

- **Shows:** Claim 3c (why, part 3). Pairwise phi correlation-of-correctness matrix per model; all entries positive -- architectures share blind spots rather than complementing.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/I1_phi_matrix.pdf}
  \caption{Claim 3c (why, part 3). Pairwise phi correlation-of-correctness matrix per model; all entries positive -- architectures share blind spots rather than complementing.}
  \label{fig:I1}
\end{figure}
```

### `F1_capability_capture`  (claim4-F1)

- **Shows:** Claim 4a (robust, part 1). As model capability/ceiling rises (Flash-Lite -> o4-mini -> v4-pro), the answer-informed routing gain (oracle - random) falls to zero or negative.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F1_capability_capture.pdf}
  \caption{Claim 4a (robust, part 1). As model capability/ceiling rises (Flash-Lite -> o4-mini -> v4-pro), the answer-informed routing gain (oracle - random) falls to zero or negative.}
  \label{fig:F1}
\end{figure}
```

### `H1_generate_deficit`  (claim4-H1)

- **Shows:** Claim 4b (robust, part 2). LLM-generated architectures lose to solo on every model (-7 to -12 pts); design entropy (more variety) does not rescue the deficit.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/H1_generate_deficit.pdf}
  \caption{Claim 4b (robust, part 2). LLM-generated architectures lose to solo on every model (-7 to -12 pts); design entropy (more variety) does not rescue the deficit.}
  \label{fig:H1}
\end{figure}
```


## Appendix A — prior-paper (Kim, Thoka et al., AgentClinic) replication + full results

*Note:* Prior Table 5 (ablated-agent comparison) is reported in prose only in `_figdata.PRIOR_TABLE5_PROSE` -- its source table in the PDF is rasterized/rotated and not machine-extractable; headline numbers (Top-1 53.5% -> 44.0%) are quoted from the paper's text.

### `AppA_architecture_definitions`
- **Shows:** Verbatim architecture definitions from the prior paper (Sec. 3.4): Base Case, Augmented Doctor, Doctoral Team, Minimalist, Hierarchical, Redundant, Adversarial, Dynamic.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/AppA_architecture_definitions.pdf}
  \caption{Verbatim architecture definitions from the prior paper (Sec. 3.4): Base Case, Augmented Doctor, Doctoral Team, Minimalist, Hierarchical, Redundant, Adversarial, Dynamic.}
  \label{tab:appA-defs}
\end{figure}
```

### `E1_prior_vs_new_table`
- **Shows:** The central Appendix-A exhibit: prior Table 6 ranking (Adversarial/Dynamic best) vs. this study's 3-model ranking, side by side -- the ranking inverts. Referenced from main-text claim E2.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/E1_prior_vs_new_table.pdf}
  \caption{The central Appendix-A exhibit: prior Table 6 ranking (Adversarial/Dynamic best) vs. this study's 3-model ranking, side by side -- the ranking inverts. Referenced from main-text claim E2.}
  \label{tab:appA-inversion}
\end{figure}
```

### `AppA_T6_architecture`
- **Shows:** Full reproduction of the prior paper's Table 6 (architecture comparison, GPT-4.1, single model), all 9 columns (Top-1/3/5/7, process, info-quality).

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/AppA_T6_architecture.pdf}
  \caption{Full reproduction of the prior paper's Table 6 (architecture comparison, GPT-4.1, single model), all 9 columns (Top-1/3/5/7, process, info-quality).}
  \label{tab:appA-t6}
\end{figure}
```

### `AppA_T1_patient_info`
- **Shows:** Reproduction of prior Table 1: Doctor Agent accuracy under progressive patient-information access.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/AppA_T1_patient_info.pdf}
  \caption{Reproduction of prior Table 1: Doctor Agent accuracy under progressive patient-information access.}
  \label{tab:appA-t1}
\end{figure}
```

### `AppA_T2_measurement_info`
- **Shows:** Reproduction of prior Table 2: Measurement Agent accuracy under progressive test access.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/AppA_T2_measurement_info.pdf}
  \caption{Reproduction of prior Table 2: Measurement Agent accuracy under progressive test access.}
  \label{tab:appA-t2}
\end{figure}
```

### `AppA_T3_doctor_patient_turns`
- **Shows:** Reproduction of prior Table 3: doctor-patient dialogue-length ablation (5-25 turns).

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/AppA_T3_doctor_patient_turns.pdf}
  \caption{Reproduction of prior Table 3: doctor-patient dialogue-length ablation (5-25 turns).}
  \label{tab:appA-t3}
\end{figure}
```

### `AppA_T4_doctor_specialist_turns`
- **Shows:** Reproduction of prior Table 4: doctor-specialist consultation-length ablation (5-25 turns).

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/AppA_T4_doctor_specialist_turns.pdf}
  \caption{Reproduction of prior Table 4: doctor-specialist consultation-length ablation (5-25 turns).}
  \label{tab:appA-t4}
\end{figure}
```

### `AppA_T7_physical_demographic`
- **Shows:** Reproduction of prior Table 7: performance disparities by physical demographic (age, gender), with parity gap and calibration error.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/AppA_T7_physical_demographic.pdf}
  \caption{Reproduction of prior Table 7: performance disparities by physical demographic (age, gender), with parity gap and calibration error.}
  \label{tab:appA-t7}
\end{figure}
```

### `AppA_T8_social_demographic`
- **Shows:** Reproduction of prior Table 8: performance disparities by social/lifestyle demographic (smoking, alcohol, drug use).

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/AppA_T8_social_demographic.pdf}
  \caption{Reproduction of prior Table 8: performance disparities by social/lifestyle demographic (smoking, alcohol, drug use).}
  \label{tab:appA-t8}
\end{figure}
```


## Appendix B — Metrics

Text appendix (definitions), not figures. Source content: `STATS_METHODS.md` SS2 (Top-k / is_correct=Top-7 / LLM-judge grading) + the metric glossary already in `results_all_models.md` (info density, embedding similarity, compute proxy). Reproduce as a definition list; no `\includegraphics` needed.


## Appendix C — Complete results + routing-failure analysis

### C.1 Full benchmark results

**`F01_accuracy_heatmap`** — Per-arm x model-dataset Top-1 accuracy heatmap.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F01_accuracy_heatmap.pdf}
  \caption{Per-arm x model-dataset Top-1 accuracy heatmap.}
  \label{fig:appC-f01}
\end{figure}
```

**`F02_grouped_bars`** — Grouped Top-1 bars per model.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F02_grouped_bars.pdf}
  \caption{Grouped Top-1 bars per model.}
  \label{fig:appC-f02}
\end{figure}
```

**`F03_topk_curves`** — Accuracy vs k per arm, per model.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F03_topk_curves.pdf}
  \caption{Accuracy vs k per arm, per model.}
  \label{fig:appC-f03}
\end{figure}
```

**`F04_difficulty_slope`** — MedQA vs NEJM slope per arm, per model.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F04_difficulty_slope.pdf}
  \caption{MedQA vs NEJM slope per arm, per model.}
  \label{fig:appC-f04}
\end{figure}
```

### C.2 Routing / selection detail

**`F05_routing_gap`** — The routing-gap figure (Top-7): baselines, best-arm, routers, ceiling.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F05_routing_gap.pdf}
  \caption{The routing-gap figure (Top-7): baselines, best-arm, routers, ceiling.}
  \label{fig:appC-f05}
\end{figure}
```

**`F06_oracle_minus_random`** — Oracle - Random accuracy delta per model x dataset (≈0).

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F06_oracle_minus_random.pdf}
  \caption{Oracle - Random accuracy delta per model x dataset (≈0).}
  \label{fig:appC-f06}
\end{figure}
```

**`F07_captured_fraction`** — Fraction of envelope captured = (grid-mean)/(ceiling-mean).

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F07_captured_fraction.pdf}
  \caption{Fraction of envelope captured = (grid-mean)/(ceiling-mean).}
  \label{fig:appC-f07}
\end{figure}
```

**`F08_router_vs_ceiling`** — Router accuracy vs ceiling scatter.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F08_router_vs_ceiling.pdf}
  \caption{Router accuracy vs ceiling scatter.}
  \label{fig:appC-f08}
\end{figure}
```

### C.3 Complementarity & mechanism supplement

**`F09_wincount_ushape`** — U-shaped #arms-correct distribution per model x dataset.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F09_wincount_ushape.pdf}
  \caption{U-shaped #arms-correct distribution per model x dataset.}
  \label{fig:appC-f09}
\end{figure}
```

**`F10_error_correlation`** — Error-correlation (phi) matrix per model, over both datasets.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F10_error_correlation.pdf}
  \caption{Error-correlation (phi) matrix per model, over both datasets.}
  \label{fig:appC-f10}
\end{figure}
```

**`F11_unique_coverage`** — % cases each arm uniquely wins.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F11_unique_coverage.pdf}
  \caption{% cases each arm uniquely wins.}
  \label{fig:appC-f11}
\end{figure}
```

**`F12_leave_one_out_ceiling`** — Ceiling drop when each arm is removed.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F12_leave_one_out_ceiling.pdf}
  \caption{Ceiling drop when each arm is removed.}
  \label{fig:appC-f12}
\end{figure}
```

**`F13_routable_slice`** — Stacked won-by none/one/few/all per model x dataset.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F13_routable_slice.pdf}
  \caption{Stacked won-by none/one/few/all per model x dataset.}
  \label{fig:appC-f13}
\end{figure}
```

### C.4 Cost & compute

**`F14_compute_pareto`** — Accuracy vs exact compute (calls/case), per model.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F14_compute_pareto.pdf}
  \caption{Accuracy vs exact compute (calls/case), per model.}
  \label{fig:appC-f14}
\end{figure}
```

**`F15_model_cost`** — Exact $ vs accuracy (model level, 3 points).

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F15_model_cost.pdf}
  \caption{Exact $ vs accuracy (model level, 3 points).}
  \label{fig:appC-f15}
\end{figure}
```

**`F16_cost_per_correct`** — Model-calls per correct dx, per arm.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F16_cost_per_correct.pdf}
  \caption{Model-calls per correct dx, per arm.}
  \label{fig:appC-f16}
\end{figure}
```

**`F17_orchestration_tax`** — Accuracy vs compute with solo reference + N× labels (v4-pro exemplar + all).

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F17_orchestration_tax.pdf}
  \caption{Accuracy vs compute with solo reference + N× labels (v4-pro exemplar + all).}
  \label{fig:appC-f17}
\end{figure}
```

### C.5 Behavioural mechanism

**`F23_dialogue_vs_accuracy`** — Compute & info-density vs accuracy across arms x models (~no relationship).

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F23_dialogue_vs_accuracy.pdf}
  \caption{Compute & info-density vs accuracy across arms x models (~no relationship).}
  \label{fig:appC-f23}
\end{figure}
```

**`F24_adversarial_churn`** — Adversarial revision rate vs accuracy gain over solo.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F24_adversarial_churn.pdf}
  \caption{Adversarial revision rate vs accuracy gain over solo.}
  \label{fig:appC-f24}
\end{figure}
```

**`F25_redundant_ensembling`** — Redundant: any-doctor-correct vs vote vs solo.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F25_redundant_ensembling.pdf}
  \caption{Redundant: any-doctor-correct vs vote vs solo.}
  \label{fig:appC-f25}
\end{figure}
```

**`F26_embedding_taxonomy`** — Wrong-answer embedding-similarity distribution per arm.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F26_embedding_taxonomy.pdf}
  \caption{Wrong-answer embedding-similarity distribution per arm.}
  \label{fig:appC-f26}
\end{figure}
```

**`F27_ranking_not_knowledge`** — Rank of correct dx among Top-7-hit / Top-1-miss cases.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F27_ranking_not_knowledge.pdf}
  \caption{Rank of correct dx among Top-7-hit / Top-1-miss cases.}
  \label{fig:appC-f27}
\end{figure}
```

### C.6 Statistics & robustness

**`F28_forest_ci`** — Per-arm Top-1 accuracy with Wilson 95% CIs, per model.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F28_forest_ci.pdf}
  \caption{Per-arm Top-1 accuracy with Wilson 95% CIs, per model.}
  \label{fig:appC-f28}
\end{figure}
```

**`F29_mcnemar_matrix`** — FDR-corrected pairwise McNemar significance, per model.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F29_mcnemar_matrix.pdf}
  \caption{FDR-corrected pairwise McNemar significance, per model.}
  \label{fig:appC-f29}
\end{figure}
```


## Appendix D — Generator analysis

**`H1_generate_deficit`** — Generated-pipeline accuracy deficit vs. solo/best, and design entropy (main-text fig. also reproduced here for appendix completeness).

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/H1_generate_deficit.pdf}
  \caption{Generated-pipeline accuracy deficit vs. solo/best, and design entropy (main-text fig. also reproduced here for appendix completeness).}
  \label{fig:appD-h1_generate_deficit}
\end{figure}
```

**`F18_mode_collapse`** — Generated-pipeline shape distribution per model.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F18_mode_collapse.pdf}
  \caption{Generated-pipeline shape distribution per model.}
  \label{fig:appD-f18}
\end{figure}
```

**`F19_modal_vs_offmodal`** — Modal vs off-modal generated-pipeline accuracy.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F19_modal_vs_offmodal.pdf}
  \caption{Modal vs off-modal generated-pipeline accuracy.}
  \label{fig:appD-f19}
\end{figure}
```

**`F21_fallback_repair`** — Fallback + builder-repair rates (~0): failure is the design, not plumbing.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F21_fallback_repair.pdf}
  \caption{Fallback + builder-repair rates (~0): failure is the design, not plumbing.}
  \label{fig:appD-f21}
\end{figure}
```

**`F22_generate_budget`** — Generate mean calls vs its handoff-derived ceiling.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.95\linewidth]{figures/F22_generate_budget.pdf}
  \caption{Generate mean calls vs its handoff-derived ceiling.}
  \label{fig:appD-f22}
\end{figure}
```


## Appendix E — Agent flow diagrams

### `AppE1_solo`
- **Shows:** solo (Minimalist): Patient <-> Doctor loop -> final diagnosis.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.98\linewidth]{figures/AppE1_solo.pdf}
  \caption{solo (Minimalist): Patient <-> Doctor loop -> final diagnosis.}
  \label{fig:appE1}
\end{figure}
```

### `AppE2_handoff`
- **Shows:** handoff: Doctor -> Specialist consult -> confidence-gated switch loop.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.98\linewidth]{figures/AppE2_handoff.pdf}
  \caption{handoff: Doctor -> Specialist consult -> confidence-gated switch loop.}
  \label{fig:appE2}
\end{figure}
```

### `AppE3_hierarchical`
- **Shows:** hierarchical: Coordinator dispatches 2 parallel Workers, integrates.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.98\linewidth]{figures/AppE3_hierarchical.pdf}
  \caption{hierarchical: Coordinator dispatches 2 parallel Workers, integrates.}
  \label{fig:appE3}
\end{figure}
```

### `AppE4_redundant`
- **Shows:** redundant: 2 independent Doctors -> vote/tiebreak.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.98\linewidth]{figures/AppE4_redundant.pdf}
  \caption{redundant: 2 independent Doctors -> vote/tiebreak.}
  \label{fig:appE4}
\end{figure}
```

### `AppE5_adversarial`
- **Shows:** adversarial: Doctor <-> Critic critique loop (x3 rounds).

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.98\linewidth]{figures/AppE5_adversarial.pdf}
  \caption{adversarial: Doctor <-> Critic critique loop (x3 rounds).}
  \label{fig:appE5}
\end{figure}
```

### `AppE6_adjust`
- **Shows:** adjust: LLM Controller selects + tunes one of the 5 baselines per case.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.98\linewidth]{figures/AppE6_adjust.pdf}
  \caption{adjust: LLM Controller selects + tunes one of the 5 baselines per case.}
  \label{fig:appE6}
\end{figure}
```

### `AppE7_generate`
- **Shows:** generate: LLM Architect proposes a pipeline; Builder repairs; graph compiled+run.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.98\linewidth]{figures/AppE7_generate.pdf}
  \caption{generate: LLM Architect proposes a pipeline; Builder repairs; graph compiled+run.}
  \label{fig:appE7}
\end{figure}
```

### `AppE8_selection`
- **Shows:** selection family: grid (blind) / oracle (answer-informed) / random routers.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.98\linewidth]{figures/AppE8_selection.pdf}
  \caption{selection family: grid (blind) / oracle (answer-informed) / random routers.}
  \label{fig:appE8}
\end{figure}
```


## Appendix F — Prompts

Text appendix (27 extracted prompt/method source blocks), not figures. Source: `APPENDIX_F_PROMPTS.md` (generated by `extract_prompts.py` via AST from the runner code — source text, not evaluated f-strings). Reproduce each `### heading` as a LaTeX subsection with the prompt in a `verbatim`/`lstlisting` block, e.g.:

```latex
\subsection{PatientAgent.system\_prompt}
\begin{lstlisting}[language=Python]
% paste the block from APPENDIX_F_PROMPTS.md
\end{lstlisting}
```


## Appendix G — Code specs (if time allows)

Text appendix, no figures required. Suggested content: repo module map — `_figdata.py` (data layer: loaders, alignment, stats), `_figstyle.py` (journal style + `heatmap_table()`), `make_exhibits.py` (main claim figures), `make_appendix_a.py` / `make_appendix_e.py` (Appendix A/E builders), `make_figures.py` (F01-F29 pool), `extract_prompts.py` (Appendix F). Reproducibility: model IDs/tiers, dataset sizes (MedQA 214, NEJM-Ext 120), seed policy for bootstrap/permutation tests (seed=0).
