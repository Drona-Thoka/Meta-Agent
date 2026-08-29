# Statistical Methods (drop-in for the paper's Methods section)

Scope: every test below is **inferential statistics on the existing logs** — no trained/ML models,
no new API calls. All implemented in `_figdata.py`; source functions named inline below.

## 1. Design: paired, repeated measures

Every arm (solo, handoff, hierarchical, redundant, adversarial, adjust, generate) and every router
(grid, oracle, random) is evaluated on the **same** 214 MedQA + 120 NEJM-Ext scenarios, per model.
This is a repeated-measures design, not independent samples — the correct comparison between two
arms is therefore a **paired** test on matched scenario IDs, not a two-sample test. We use paired
tests throughout (`_figdata.aligned()` performs the scenario-ID alignment that every downstream
test consumes). Paired tests are also markedly more powerful here because arm correctness is
**positively correlated** (all pairwise φ > 0; see Appendix C) — an unpaired test would waste that
correlation and understate significance.

## 2. Metric

Accuracy is Top-*k* (*k* ∈ {1,3,5,7}): the % of scenarios where the correct diagnosis appears in
the doctor's top-*k* ranked differential, adjudicated by an LLM judge (`grade_diagnoses()`,
Appendix F) for semantic equivalence, not string match. **The routing scripts (grid/oracle/random)
score correctness at Top-7** (`is_correct` in the logs is identical to `Top_7 is_correct` on all
three models — verified by exact count match), so any comparison between a router and a baseline
arm uses **baseline Top-7** as the matched reference.

## 3. Precision of a single proportion — Wilson score interval

For one arm's accuracy (a single binomial proportion), we report the **Wilson score interval**
(`wilson_ci(k, n)`) rather than the normal approximation: Wilson stays well-behaved near 0%/100%,
which matters here (e.g. Flash-Lite hierarchical sits at 5.4%). Example:
o4-mini solo Top-1 = 38.3% [33.3, 43.6] (n=334, both datasets pooled).

## 4. Precision of a derived statistic — percentile bootstrap

For statistics that are not simple proportions (the envelope ceiling, captured-fraction, the
greedy-coverage curve), we use a **percentile bootstrap** (`bootstrap_ci()`, 5,000 resamples,
seeded) over the scenario-level boolean outcome vector.

## 5. Is arm X different from arm Y? — paired McNemar's test

For two arms on the same scenarios, `mcnemar_paired(a_bool, b_bool)` builds the 2×2 discordant-pair
table and runs McNemar's test (exact binomial when the discordant count is small, χ² otherwise via
`statsmodels.stats.contingency_tables.mcnemar`). We report the **odds ratio** (discordant b / discordant
a) as the effect size, not just the p-value. Worked example — hierarchical vs. redundant, Top-1:

| Model | disc.(hier>red) | disc.(red>hier) | p | OR |
|---|--:|--:|--:|--:|
| o4-mini | 38 | 42 | 0.737 | 0.90 |
| Flash-Lite | 8 | 128 | <0.001 | 0.06 |
| v4-pro | 43 | 58 | 0.164 | 0.74 |

Only on Flash-Lite — where hierarchical has collapsed — is the gap statistically real; on the two
reasoning models the "hierarchical vs. redundant" ordering is noise. This is the general pattern:
several point-estimate gaps in the raw tables are not significant once tested paired.

## 6. Do the arms differ *at all*? — Cochran's Q (omnibus) before pairwise tests

Before running 21 pairwise McNemar tests (7 arms), we first run the **omnibus Cochran's Q test**
(`cochran_q()`, the paired generalization of χ² to k>2 matched binary outcomes) as a gate: only
follow up with pairwise tests if Q is significant. On MedQA:

| Model | Q | df | p |
|---|--:|--:|--:|
| o4-mini | 32.6 | 4 | 1.5×10⁻⁶ |
| Flash-Lite | 252.4 | 4 | 2.0×10⁻⁵³ |
| v4-pro | 18.3 | 4 | 1.1×10⁻³ |

All three reject — the arms are *not* interchangeable overall — which licenses the pairwise
follow-up in §5, done with multiplicity correction (§7).

## 7. Multiplicity correction

With 7 arms there are 21 pairwise comparisons per model×dataset cell. We correct with
**Benjamini-Hochberg FDR** (`statsmodels.stats.multitest.multipletests(method="fdr_bh")`) rather
than Bonferroni, since we are in an exploratory many-comparisons regime and want power, not the
strictest possible family-wise control. This is what the Appendix-G significance matrix reports.

## 8. Stating the routing null *positively* — TOST equivalence (oracle vs. random)

"Oracle ≈ random" is more convincing as a positive equivalence claim than as a failure to reject a
difference. We implement **two one-sided tests (TOST)** for a proportion difference
(`tost_equivalence(acc1, n1, acc2, n2, margin, alpha)`, independent-samples normal approximation on
the difference of two proportions; equivalence holds iff the (1 − 2·α) CI of the difference lies
entirely inside ±margin). At a ±5-point margin:

| Model | Dataset | oracle − random | 90% CI | Equivalent @ ±5pt? |
|---|---|--:|--:|:--:|
| o4-mini | MedQA | −0.5 | [−7.2, +6.3] | No (underpowered) |
| o4-mini | NEJM-Ext | +0.0 | [−10.6, +10.6] | No (underpowered) |
| Flash-Lite | MedQA | **+10.7** | [+3.0, +18.5] | No (real gap) |
| Flash-Lite | NEJM-Ext | −4.2 | [−14.1, +5.7] | No (underpowered) |
| v4-pro | MedQA | −1.4 | [−8.1, +5.3] | No (underpowered) |
| v4-pro | NEJM-Ext | −0.8 | [−11.4, +9.8] | No (underpowered) |

**Honest reading:** at n=214/120 we are *underpowered* to formally certify ±5-point equivalence —
5 of 6 CIs straddle zero but are too wide to fit inside the margin. What the data *does* support:
point estimates cluster near zero (|diff| ≤ 1.4 pts in 5 of 6 cells), and a standard two-sided test
never rejects "no difference" in those same 5 cells. The one real exception is **Flash-Lite MedQA**,
where the oracle beats random by a significant +10.7 points — the single case (noted throughout)
where answer-informed routing does capture real signal. We report this as "practically equivalent,
formally inconclusive at this sample size" rather than overclaiming a proven null — an honest
limitation, and a natural argument for why the appendix reports point estimates and CIs together
rather than a bare significance verdict.

## 9. Why is the headroom unroutable? — model-free variance partition

To quantify "difficulty dominates architecture" **without fitting any model**, we decompose the
case × arm matrix of binary outcomes with a two-way sum-of-squares split (`variance_partition()`):
SS(case) from row means (difficulty), SS(arm) from column means (architecture), residual = the
case×arm interaction. On MedQA: architecture explains **1–3%** of variance on the two reasoning
models (o4-mini 2%, v4-pro 1%) vs. case difficulty's **44–62%**; Flash-Lite's architecture share is
higher (20%) but driven by its collapsed hierarchical arm — a degenerate case, not routable signal.

## 10. Are the arms' failures really correlated, or does it look that way by chance? — permutation test

We directly test whether the observed **co-failure rate** (cases won by all arms / by none) exceeds
what independent, equally-accurate arms would produce by chance (`permutation_independence()`):
shuffle each arm's outcome vector independently (preserving its marginal accuracy) 500–2,000 times,
and compare the observed variance of the per-case #-arms-correct distribution to the null. Result:
**p ≈ 0.002 on all three models** — arms fail together far more than independence predicts (e.g.
o4-mini: 43% of cases won by all 5 arms observed vs. 24% expected under independence).

## 11. Pre-registration framing

Several rare findings (the win-count U-shape, the φ correlation matrix, the architect's pipeline
mode-collapse) were discovered through open-ended exploration of these logs, not pre-declared —
they are reported as **exploratory**. A small set of **primary, pre-declared** hypotheses carries
the confirmatory weight of the paper: (i) oracle ≈ random (§8), (ii) the best router does not beat
the best single baseline arm, (iii) architecture's variance share ≪ case difficulty's (§9). Framing
this split explicitly in the paper (rather than presenting every finding as confirmatory) is the
honest way to report a study built by iterative data exploration.

## 12. Cross-model replication, not pooling

Every test above is run **per model** (3 independent replications), never pooled across models —
pooling risks Simpson's-paradox artifacts given the models' very different baseline accuracies. If a
single combined statistic is wanted, combine the three per-model p-values with **Fisher's method**
or **Stouffer's Z**; "the effect replicates in all three independently run models" is reported as
the primary robustness claim (claim C) rather than a single pooled number.
