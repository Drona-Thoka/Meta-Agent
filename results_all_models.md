# Cross-Model Results — Clinical Multi-Agent Diagnosis

o4-mini (OpenAI, reasoning) · Flash-Lite (Google, non-reasoning) · v4-pro (DeepSeek, strong reasoning)

MedQA (214) + NEJM_Ext (120) = 334 scenarios/arm. Accuracy = % where the correct dx appears within Top-k.


## Top-1 (Final Diagnosis) accuracy — MedQA

| Arm | o4-mini | Flash-Lite | v4-pro |
|---|--:|--:|--:|
| solo | 43.0 | 54.7 | 52.8 |
| handoff | 57.5 | 28.0 | 56.1 |
| hierarchical | 61.7 | 6.1 | 50.9 |
| redundant | 66.4 | 49.5 | 61.7 |
| adversarial | 56.5 | 52.3 | 57.0 |

## Top-1 (Final Diagnosis) accuracy — NEJM_Ext

| Arm | o4-mini | Flash-Lite | v4-pro |
|---|--:|--:|--:|
| solo | 30.0 | 35.8 | 40.0 |
| handoff | 30.0 | 17.5 | 30.8 |
| hierarchical | 35.0 | 4.2 | 37.5 |
| redundant | 30.0 | 26.7 | 30.8 |
| adversarial | 29.2 | 28.3 | 27.5 |

## Top-1 (Final Diagnosis) accuracy — TOTAL

| Arm | o4-mini | Flash-Lite | v4-pro |
|---|--:|--:|--:|
| solo | 38.3 | 47.9 | 48.2 |
| handoff | 47.6 | 24.3 | 47.0 |
| hierarchical | 52.1 | 5.4 | 46.1 |
| redundant | 53.3 | 41.3 | 50.6 |
| adversarial | 46.7 | 43.7 | 46.4 |

## o4-mini — full baseline detail (Top-1/3/5/7 %)

| Arm | Dataset | N | Top-1 | Top-3 | Top-5 | Top-7 |
|---|---|--:|--:|--:|--:|--:|
| solo | MedQA | 214 | 43.0 | 58.4 | 62.6 | 65.4 |
| solo | NEJM_Ext | 120 | 30.0 | 40.0 | 45.8 | 47.5 |
| solo | **TOTAL** | 334 | **38.3** | 51.8 | 56.6 | 59.0 |
| handoff | MedQA | 214 | 57.5 | 70.1 | 72.9 | 74.8 |
| handoff | NEJM_Ext | 120 | 30.0 | 41.7 | 42.5 | 48.3 |
| handoff | **TOTAL** | 334 | **47.6** | 59.9 | 62.0 | 65.3 |
| hierarchical | MedQA | 214 | 61.7 | 75.2 | 81.3 | 83.6 |
| hierarchical | NEJM_Ext | 120 | 35.0 | 45.8 | 51.7 | 55.8 |
| hierarchical | **TOTAL** | 334 | **52.1** | 64.7 | 70.7 | 73.7 |
| redundant | MedQA | 214 | 66.4 | 76.6 | 77.6 | 79.0 |
| redundant | NEJM_Ext | 120 | 30.0 | 43.3 | 47.5 | 52.5 |
| redundant | **TOTAL** | 334 | **53.3** | 64.7 | 66.8 | 69.5 |
| adversarial | MedQA | 214 | 56.5 | 66.8 | 71.0 | 75.2 |
| adversarial | NEJM_Ext | 120 | 29.2 | 40.0 | 43.3 | 45.8 |
| adversarial | **TOTAL** | 334 | **46.7** | 57.2 | 61.1 | 64.7 |

## Flash-Lite — full baseline detail (Top-1/3/5/7 %)

| Arm | Dataset | N | Top-1 | Top-3 | Top-5 | Top-7 |
|---|---|--:|--:|--:|--:|--:|
| solo | MedQA | 214 | 54.7 | 69.2 | 75.7 | 78.0 |
| solo | NEJM_Ext | 120 | 35.8 | 43.3 | 48.3 | 51.7 |
| solo | **TOTAL** | 334 | **47.9** | 59.9 | 65.9 | 68.6 |
| handoff | MedQA | 214 | 28.0 | 34.1 | 35.0 | 35.5 |
| handoff | NEJM_Ext | 120 | 17.5 | 20.0 | 24.2 | 25.8 |
| handoff | **TOTAL** | 334 | **24.3** | 29.0 | 31.1 | 32.0 |
| hierarchical | MedQA | 214 | 6.1 | 11.7 | 15.4 | 19.2 |
| hierarchical | NEJM_Ext | 120 | 4.2 | 5.8 | 7.5 | 9.2 |
| hierarchical | **TOTAL** | 334 | **5.4** | 9.6 | 12.6 | 15.6 |
| redundant | MedQA | 214 | 49.5 | 54.7 | 56.1 | 58.9 |
| redundant | NEJM_Ext | 120 | 26.7 | 35.0 | 39.2 | 42.5 |
| redundant | **TOTAL** | 334 | **41.3** | 47.6 | 50.0 | 53.0 |
| adversarial | MedQA | 214 | 52.3 | 66.8 | 70.6 | 73.8 |
| adversarial | NEJM_Ext | 120 | 28.3 | 38.3 | 42.5 | 49.2 |
| adversarial | **TOTAL** | 334 | **43.7** | 56.6 | 60.5 | 65.0 |

## v4-pro — full baseline detail (Top-1/3/5/7 %)

| Arm | Dataset | N | Top-1 | Top-3 | Top-5 | Top-7 |
|---|---|--:|--:|--:|--:|--:|
| solo | MedQA | 214 | 52.8 | 67.8 | 74.3 | 78.0 |
| solo | NEJM_Ext | 120 | 40.0 | 50.0 | 55.8 | 58.3 |
| solo | **TOTAL** | 334 | **48.2** | 61.4 | 67.7 | 71.0 |
| handoff | MedQA | 214 | 56.1 | 65.9 | 71.0 | 72.4 |
| handoff | NEJM_Ext | 120 | 30.8 | 42.5 | 47.5 | 49.2 |
| handoff | **TOTAL** | 334 | **47.0** | 57.5 | 62.6 | 64.1 |
| hierarchical | MedQA | 214 | 50.9 | 67.8 | 79.4 | 85.5 |
| hierarchical | NEJM_Ext | 120 | 37.5 | 50.8 | 59.2 | 63.3 |
| hierarchical | **TOTAL** | 334 | **46.1** | 61.7 | 72.2 | 77.5 |
| redundant | MedQA | 214 | 61.7 | 70.1 | 72.9 | 73.8 |
| redundant | NEJM_Ext | 120 | 30.8 | 40.0 | 43.3 | 44.2 |
| redundant | **TOTAL** | 334 | **50.6** | 59.3 | 62.3 | 63.2 |
| adversarial | MedQA | 214 | 57.0 | 72.4 | 74.8 | 78.5 |
| adversarial | NEJM_Ext | 120 | 27.5 | 35.8 | 40.0 | 40.0 |
| adversarial | **TOTAL** | 334 | **46.4** | 59.3 | 62.3 | 64.7 |

## Selection / routing family (accuracy %, with envelope ceiling)

Grid = informed router (no answer). Oracle = answer-informed. Random = uniform. Ceiling = % where *some* arm is correct (max achievable by perfect routing).

| Model | Dataset | Grid | Oracle | Random | Ceiling |
|---|---|--:|--:|--:|--:|
| o4-mini | MedQA | 74.3 | 76.2 | 76.6 | 93.9 |
| o4-mini | NEJM_Ext | 49.2 | 50.0 | 50.0 | 71.7 |
| Flash-Lite | MedQA | 51.9 | 65.4 | 54.7 | 89.3 |
| Flash-Lite | NEJM_Ext | 32.5 | 30.0 | 34.2 | 68.3 |
| v4-pro | MedQA | 75.7 | 76.2 | 77.6 | 97.2 |
| v4-pro | NEJM_Ext | 56.7 | 53.3 | 54.2 | 76.7 |

## Measured cost (per full 8-arm suite)

| Model | Cost / tokens |
|---|---|
| o4-mini | **\$1,010** (flex tier, OpenAI billing-confirmed) — 273K calls, 3.09B in (71% cached), 95.7M out incl. reasoning |
| Flash-Lite | **\$110** — 276,230 calls, 0.57B in, 52M out |
| v4-pro | **\$299** — 233,467 calls, 1.38B in, 75% cached, 168M out |

*Pricing: Flash-Lite \$0.125/\$0.75 per M in/out; v4-pro \$0.435 miss / \$0.003625 hit in, \$0.87 out.*


## Interaction & behavioral metrics (TOTAL, both datasets, avg per scenario)


### o4-mini

| Arm | Patient turns | Doctor Qs | Tests req. | Info density (0–1) | Best emb. sim (0–1) | Emb. sim rank |
|---|--:|--:|--:|--:|--:|--:|
| solo | 20.0 | 20.0 | — | 0.583 | 0.668 | 2.7 |
| handoff | 63.0 | 63.0 | 7.5 | 0.455 | 0.664 | 2.5 |
| hierarchical | 40.0 | 40.0 | 10.0 | 0.472 | 0.695 | 2.6 |
| redundant | 20.0 | 20.0 | 5.7 | 0.454 | 0.684 | 2.3 |
| adversarial | 10.0 | 10.0 | 2.7 | 0.447 | 0.666 | 2.6 |

### Flash-Lite

| Arm | Patient turns | Doctor Qs | Tests req. | Info density (0–1) | Best emb. sim (0–1) | Emb. sim rank |
|---|--:|--:|--:|--:|--:|--:|
| solo | 20.0 | 20.0 | — | 0.648 | 0.709 | 2.5 |
| handoff | 59.0 | 59.0 | 0.0 | 0.722 | 0.431 | 1.5 |
| hierarchical | 40.0 | 40.0 | 0.0 | 0.682 | 0.384 | 4.4 |
| redundant | 20.0 | 20.0 | 0.1 | 0.672 | 0.593 | 2.2 |
| adversarial | 10.0 | 10.0 | 0.0 | 0.569 | 0.711 | 2.4 |

### v4-pro

| Arm | Patient turns | Doctor Qs | Tests req. | Info density (0–1) | Best emb. sim (0–1) | Emb. sim rank |
|---|--:|--:|--:|--:|--:|--:|
| solo | 20.0 | 20.0 | — | 0.632 | 0.717 | 2.6 |
| handoff | 33.1 | 33.1 | 3.3 | 0.470 | 0.659 | 2.6 |
| hierarchical | 40.0 | 40.0 | 5.0 | 0.524 | 0.712 | 2.7 |
| redundant | 20.0 | 20.0 | 3.5 | 0.491 | 0.645 | 2.4 |
| adversarial | 10.0 | 10.0 | 1.7 | 0.492 | 0.673 | 2.6 |

## Arm-specific behavioral metrics (TOTAL)


**Handoff — specialist switching**

| Model | Avg doctors switched |
|---|--:|
| o4-mini | 2.150 |
| Flash-Lite | 1.949 |
| v4-pro | 0.790 |

**Hierarchical — workers**

| Model | Avg workers |
|---|--:|
| o4-mini | 2.000 |
| Flash-Lite | 2.000 |
| v4-pro | 2.000 |

**Redundant — voting / oracle** (% of scenarios, + avg tiebreakers)

| Model | Any doctor correct (oracle) | Vote picked correct | Doctors agreed | Avg tiebreakers |
|---|--:|--:|--:|--:|
| o4-mini | 79.6 | 69.5 | 0.0 | 1.000 |
| Flash-Lite | 59.3 | 53.0 | 2.4 | 1.000 |
| v4-pro | 75.7 | 63.2 | 0.0 | 1.000 |

**Adversarial — self-critique**

| Model | Avg critic rounds | % diagnosis revised after critique |
|---|--:|--:|
| o4-mini | 3.000 | 85.0 |
| Flash-Lite | 3.000 | 77.6 |
| v4-pro | 3.000 | 69.2 |

## Metric definitions

- **Top-k accuracy** — % of scenarios where the correct diagnosis appears in the doctor's top-k ranked list. Top-1 = the single final diagnosis.
- **Patient turns / Doctor Qs** — dialogue length before diagnosis (capped per arm: solo/redundant 20, handoff 20/doctor, hierarchical 40 = 2 workers × 20, adversarial 10). Doctor Qs mirrors patient turns.
- **Tests requested** — avg diagnostic tests the doctor ordered. Solo (Minimalist) cannot order tests → blank.
- **Info density (0–1)** — semantic non-redundancy of the doctor's questions (1 = every question adds new info), from SentenceTransformer embeddings of the question set.
- **Best emb. sim (0–1)** — cosine similarity in embedding space between the best of the top-k diagnoses and the ground-truth diagnosis.
- **Emb. sim rank** — position (1 = first) of the top-k entry most similar to ground truth.
- **Doctors switched (handoff)** — avg number of times the case was handed to a different specialist.
- **Oracle / Vote picked correct / Doctors agreed (redundant)** — % where *any* of the 2 doctors was correct (upper bound) / the vote selected a correct list / both doctors produced identical lists.
- **Critic rounds / % revised (adversarial)** — avg self-critique iterations; % of cases where the critique changed the final diagnosis.
- **Grid / Oracle / Random / Ceiling (selection)** — informed router (no answer) / answer-informed selector / uniform-random arm / % where *some* arm is correct (max achievable by perfect per-scenario routing).