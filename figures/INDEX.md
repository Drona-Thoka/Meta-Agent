# Figure index

Untagged build — pick main vs appendix after review. `p=patient s=specialist c=critic j=judge`.

| Fig | Theme | Slug | Caption |
|---|---|---|---|
| F01 | landscape | `accuracy_heatmap` | MAIN: Per-architecture x model-dataset Top-1 accuracy heatmap. |
| F02 | landscape | `grouped_bars` | APPENDIX: Grouped Top-1 bars per model. |
| F03 | landscape | `topk_curves` | APPENDIX: Accuracy vs k per architecture, per model. |
| F04 | landscape | `difficulty_slope` | APPENDIX: MedQA vs NEJM slope per architecture, per model. |
| F05 | null | `routing_gap` | MAIN: The routing-gap figure (Top-7): static architectures, routers, routing limit. |
| F06 | null | `oracle_minus_random` | MAIN: Oracle - Random accuracy delta per model x dataset (≈0). |
| F07 | null | `captured_fraction` | APPENDIX: Fraction of envelope captured = (dynamic-mean)/(ceiling-mean). |
| F08 | null | `router_vs_ceiling` | APPENDIX: Router accuracy vs ceiling scatter. |
| F09 | why | `wincount_ushape` | MAIN: U-shaped #architectures-correct distribution per model x dataset. |
| F10 | why | `error_correlation` | MAIN: Error-correlation (phi) matrix per model, over both datasets. |
| F11 | why | `unique_coverage` | APPENDIX: % cases each architecture uniquely wins. |
| F12 | why | `leave_one_out_ceiling` | APPENDIX: Routing-limit drop when each architecture is removed. |
| F13 | why | `routable_slice` | MAIN candidate: Stacked won-by none/one/few/all per model x dataset. |
| F14 | cost | `compute_pareto` | MAIN: Accuracy vs exact compute (utterances/case), per model. |
| F15 | cost | `model_cost` | MAIN candidate: Exact $ vs accuracy (model level, 3 points). |
| F16 | cost | `cost_per_correct` | APPENDIX: Utterances per correct diagnosis, per architecture. |
| F17 | cost | `orchestration_tax` | APPENDIX: Accuracy vs compute with solo reference + N× labels (v4-pro exemplar + all). |
| F18 | generation | `mode_collapse` | MAIN candidate: Generated-pipeline shape distribution per model. |
| F19 | generation | `modal_vs_offmodal` | APPENDIX: Modal vs off-modal generated-pipeline accuracy. |
| F21 | generation | `fallback_repair` | APPENDIX: Fallback + builder-repair rates (~0): failure is the design, not plumbing. |
| F22 | generation | `generate_budget` | APPENDIX: Generating: mean utterances vs its handoff-derived budget. |
| F23 | mechanism | `dialogue_vs_accuracy` | APPENDIX: Compute & info-density vs accuracy across architectures x models. |
| F24 | mechanism | `adversarial_churn` | APPENDIX: Adversarial revision rate vs accuracy gain over solo. |
| F25 | mechanism | `redundant_ensembling` | APPENDIX: Redundant: any-doctor-correct vs vote vs solo. |
| F26 | mechanism | `embedding_taxonomy` | APPENDIX [compute]: Wrong-answer embedding-similarity distribution per architecture. |
| F27 | mechanism | `ranking_not_knowledge` | APPENDIX [compute]: Rank of correct dx among Top-7-hit / Top-1-miss cases. |
| F28 | stats | `forest_ci` | APPENDIX [compute]: Top-1 accuracy per architecture with Wilson 95% CIs, per model. |
| F29 | stats | `mcnemar_matrix` | APPENDIX [compute]: FDR-corrected pairwise McNemar significance, per model. |
