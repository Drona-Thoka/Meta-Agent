#!/usr/bin/env python
"""Shared data layer for the figure factory (make_figures.py) and the results report.

One source of truth for: log loading, per-scenario alignment across arms, the exact compute
proxy, and the inferential-statistics helpers (Wilson/bootstrap CIs, McNemar, Cochran's Q, the
independence-null permutation test, and a model-free variance partition). No trained/ML models.

Conventions the figures depend on:
  * The log's top-level is_correct equals Top_7 is_correct on all three models, so
    router-vs-baseline comparisons use Top-7 as the matched metric.
  * Scenarios are aligned across arms (same case ids), so arm comparisons are paired.
  * Compute proxy = utterances per case = len(dialogue_history), summed over the two doctors
    for redundant, whose top-level dialogue_history is None (transcripts sit under doctors[i]).
"""
import json
import os
import math
from functools import lru_cache

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))

# label, baseline_dir, orchestration_dir
MODELS = [
    ("o4-mini",    "baselines/logs",          "orchestration/logs"),
    ("Flash-Lite", "baselines/logs_flash",    "orchestration/logs_flash"),
    ("v4-pro",     "baselines/logs_deepseek", "orchestration/logs_deepseek"),
]
# display -> (source, filekey);  source: 'b' baseline dir, 'd' orchestration dir
BASE_ARMS = [("solo", "Minimalist"), ("handoff", "handoff"), ("hierarchical", "hierarchical"),
             ("redundant", "redundant"), ("adversarial", "adversarial")]
DYN_ARMS = [("adjust", "adjust"), ("generate", "generate")]
ALL_ARMS = BASE_ARMS + DYN_ARMS
ARM_SOURCE = {**{d: "b" for d, _ in BASE_ARMS}, **{d: "d" for d, _ in DYN_ARMS}}
ARM_KEY = {d: k for d, k in ALL_ARMS}
DSETS = [("MedQA", 214), ("NEJM_Ext", 120)]
# printed dataset names, as defined in the Methods section
DS_DISPLAY = {"MedQA": "MedQA-EXT", "NEJM_Ext": "NEJM-EXT"}
K_VALUES = [1, 3, 5, 7]

# Model-level costs (dollars). Per-arm dollars are not available
# (tokens were never tagged per arm), so per-arm efficiency uses the compute proxy.
MODEL_COST_USD = {"o4-mini": 1010.0, "Flash-Lite": 110.0, "v4-pro": 299.0}


def _dir_for(model_label, arm_disp):
    base, dyn = None, None
    for lbl, b, d in MODELS:
        if lbl == model_label:
            base, dyn = b, d
    return base if ARM_SOURCE[arm_disp] == "b" else dyn


@lru_cache(maxsize=None)
def load(model_label, arm_disp, dataset):
    """Return the list of scenario entries for one (model, arm, dataset), or []."""
    d = _dir_for(model_label, arm_disp)
    p = os.path.join(ROOT, d, f"{dataset}_{ARM_KEY[arm_disp]}_log.json")
    if not os.path.exists(p):
        return []
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        return _dedupe(data) if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _dedupe(entries):
    """Keep the first entry per scenario_id.

    The o4-mini `adjust` MedQA log holds 232 rows because ids 0-17 were executed twice when a
    sharded run was restarted. Without this, every pooled statistic double-counts those cases:
    that cell read 56.03/75.00 Top-1/Top-7 against the 53.27/73.36 the paper reports. Entries
    with no scenario_id are kept as-is rather than collapsed onto a single None key."""
    seen, out = set(), []
    for x in entries:
        sid = x.get("scenario_id") if isinstance(x, dict) else None
        if sid is None:
            out.append(x)
            continue
        if sid in seen:
            continue
        seen.add(sid)
        out.append(x)
    return out


def load_both(model_label, arm_disp):
    return load(model_label, arm_disp, "MedQA") + load(model_label, arm_disp, "NEJM_Ext")


# ----------------------------------------------------------------------------- compute proxy
def compute_calls(entry):
    """Exact utterances-per-case proxy (~ model calls). Sums over doctors for redundant."""
    dh = entry.get("dialogue_history")
    if isinstance(dh, list) and dh:
        return len(dh)
    docs = entry.get("doctors")
    if isinstance(docs, list) and docs:
        return sum(len(d.get("dialogue_history") or []) for d in docs if isinstance(d, dict))
    oc = entry.get("observed_query_count")
    if isinstance(oc, (int, float)):
        return oc
    # last resort: interaction turns * num_doctors
    t = entry.get("patient_interaction_turns") or 0
    return t * (entry.get("num_doctors") or 1)


# ----------------------------------------------------------------------------- accuracy
def acc(entries, key="is_correct"):
    if not entries:
        return None
    return 100.0 * sum(1 for e in entries if e.get(key)) / len(entries)


def topk_row(model, arm, dataset):
    e = load(model, arm, dataset)
    if not e:
        return None
    return dict(n=len(e), **{f"t{k}": acc(e, f"Top_{k} is_correct") for k in K_VALUES})


def topk_total(model, arm):
    e = load_both(model, arm)
    if not e:
        return None
    return dict(n=len(e), **{f"t{k}": acc(e, f"Top_{k} is_correct") for k in K_VALUES})


# ----------------------------------------------------------------------------- selection family
@lru_cache(maxsize=None)
def selection(model_label, kind):
    """Read a *_selection_testing_summary.json -> {dataset: {acc, ceil, mean}}."""
    dyn = None
    for lbl, _, d in MODELS:
        if lbl == model_label:
            dyn = d
    p = os.path.join(ROOT, dyn, f"{kind}_selection_testing_summary.json")
    if not os.path.exists(p):
        return {}
    r = json.load(open(p)).get("results_by_combination", {})
    out = {}
    for k, v in r.items():
        ds = "MedQA" if "MedQA" in k else "NEJM_Ext"
        out[ds] = dict(
            acc=v.get("controller_accuracy", v.get("oracle_accuracy", v.get("random_accuracy"))),
            ceil=v.get("oracle_ceiling_accuracy"),
            mean=v.get("mean_architecture_accuracy"),
        )
    return out


def router_entries(model_label, kind, dataset):
    """Per-case entries for a selection router, joined to the architecture it chose.

    A selection log records only `selected_architecture` and a top-level `is_correct`. Every
    other metric for that case already exists in the chosen architecture's own log under the
    same scenario_id, so the router's full metric set -- Top-1/3/5/7 and the process and
    information-quality fields -- is recoverable by joining on (selected_architecture,
    scenario_id) rather than being unavailable.

    The join reproduces the router's own is_correct as Top-7 correctness on all 3,006 routed
    cases across the three routers, six cells and three models, so it is exact rather than an
    approximation. Returns [] if the log is absent.
    """
    dyn = None
    for lbl, _, d in MODELS:
        if lbl == model_label:
            dyn = d
    if dyn is None:
        return []
    p = os.path.join(ROOT, dyn, f"{dataset}_{kind}_selection_log.json")
    if not os.path.exists(p):
        return []
    try:
        with open(p, encoding="utf-8") as f:
            sel = _dedupe(json.load(f))
    except (json.JSONDecodeError, OSError):
        return []
    idx = {a: {x["scenario_id"]: x for x in load(model_label, a, dataset)
               if x.get("scenario_id") is not None}
           for a, _ in BASE_ARMS}
    out = []
    for r in sel:
        src = idx.get(r.get("selected_architecture"), {}).get(r.get("scenario_id"))
        if src is not None:
            out.append(src)
    return out


def router_load_both(model_label, kind):
    """Joined router entries pooled over both datasets, the router analogue of load_both."""
    return (router_entries(model_label, kind, "MedQA")
            + router_entries(model_label, kind, "NEJM_Ext"))


def router_topk(model_label, kind, dataset):
    e = router_entries(model_label, kind, dataset)
    if not e:
        return None
    return dict(n=len(e), **{f"t{k}": acc(e, f"Top_{k} is_correct") for k in K_VALUES})


def router_behavioral(model_label, kind, dataset):
    """Process/efficiency means over the architectures a router actually selected."""
    e = router_entries(model_label, kind, dataset)
    if not e:
        return None
    def avg(k):
        v = [x[k] for x in e if isinstance(x.get(k), (int, float)) and not isinstance(x.get(k), bool)]
        return float(np.mean(v)) if v else None
    emb_lists = [x["embedding_similarity"] for x in e if isinstance(x.get("embedding_similarity"), list)]
    mean_emb = float(np.mean([v for lst in emb_lists for v in lst])) if emb_lists else None
    return dict(n=len(e), tests=avg("tests_requested_count"), info_density=avg("info_density_score"),
                mean_sim=mean_emb, best_sim=avg("best_embedding_similarity"))


# ----------------------------------------------------------------------------- alignment (paired)
def aligned(model, dataset, arms=None, key="is_correct"):
    """Return (sids sorted, {arm: {sid: bool}}) over scenario ids common to all requested arms."""
    arms = arms or [d for d, _ in BASE_ARMS]
    per = {}
    for a in arms:
        e = load(model, a, dataset)
        per[a] = {x.get("scenario_id"): bool(x.get(key)) for x in e if x.get("scenario_id") is not None}
    if not all(per[a] for a in arms):
        return [], {}
    common = sorted(set.intersection(*[set(per[a]) for a in arms]))
    return common, {a: {s: per[a][s] for s in common} for a in arms}


def win_distribution(model, dataset, arms=None):
    """Distribution of #arms-correct per case -> array counts[0..len(arms)] + ceiling%."""
    arms = arms or [d for d, _ in BASE_ARMS]
    sids, per = aligned(model, dataset, arms)
    if not sids:
        return None
    counts = np.zeros(len(arms) + 1, dtype=int)
    for s in sids:
        counts[sum(per[a][s] for a in arms)] += 1
    n = len(sids)
    ceiling = 100.0 * sum(1 for s in sids if any(per[a][s] for a in arms)) / n
    return dict(n=n, counts=counts, ceiling=ceiling, arms=arms)


def phi_matrix(model, dataset, arms=None):
    """Pairwise phi correlation of correctness across arms."""
    arms = arms or [d for d, _ in BASE_ARMS]
    sids, per = aligned(model, dataset, arms)
    if not sids:
        return None
    M = np.eye(len(arms))
    for i, a in enumerate(arms):
        for j, b in enumerate(arms):
            if j <= i:
                continue
            va = np.array([per[a][s] for s in sids]); vb = np.array([per[b][s] for s in sids])
            n11 = int(np.sum(va & vb)); n00 = int(np.sum(~va & ~vb))
            n10 = int(np.sum(va & ~vb)); n01 = int(np.sum(~va & vb))
            den = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
            phi = (n11 * n00 - n10 * n01) / den if den else 0.0
            M[i, j] = M[j, i] = phi
    return dict(arms=arms, matrix=M, mean_offdiag=float((M.sum() - len(arms)) / (len(arms) ** 2 - len(arms))))


def unique_coverage(model, dataset, arms=None):
    """% of cases each arm UNIQUELY wins (no other arm correct)."""
    arms = arms or [d for d, _ in BASE_ARMS]
    sids, per = aligned(model, dataset, arms)
    if not sids:
        return None
    n = len(sids)
    out = {}
    for a in arms:
        uniq = sum(1 for s in sids if per[a][s] and not any(per[b][s] for b in arms if b != a))
        out[a] = dict(acc=100.0 * sum(per[a][s] for s in sids) / n, unique_pct=100.0 * uniq / n, unique_n=uniq)
    return out


def leave_one_out_ceiling(model, dataset, arms=None):
    """Ceiling with all arms vs dropping each arm."""
    arms = arms or [d for d, _ in BASE_ARMS]
    sids, per = aligned(model, dataset, arms)
    if not sids:
        return None
    n = len(sids)
    full = 100.0 * sum(1 for s in sids if any(per[a][s] for a in arms)) / n
    drop = {}
    for a in arms:
        rest = [b for b in arms if b != a]
        drop[a] = 100.0 * sum(1 for s in sids if any(per[b][s] for b in rest)) / n
    return dict(full=full, drop=drop, arms=arms)


# ----------------------------------------------------------------------------- statistics
def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a proportion (returns pct point, lo, hi)."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (center - half), 100 * (center + half)


def bootstrap_ci(bools, stat=np.mean, reps=5000, seed=0):
    """Percentile bootstrap CI for a statistic over a boolean/int array."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(bools, float)
    if arr.size == 0:
        return None
    idx = rng.integers(0, arr.size, size=(reps, arr.size))
    vals = stat(arr[idx], axis=1)
    return 100 * stat(arr), 100 * np.percentile(vals, 2.5), 100 * np.percentile(vals, 97.5)


def mcnemar_paired(a_bool, b_bool):
    """Exact-ish McNemar on two aligned boolean arrays. Returns dict(b, c, p, or)."""
    from statsmodels.stats.contingency_tables import mcnemar
    a = np.asarray(a_bool, bool); b = np.asarray(b_bool, bool)
    n01 = int(np.sum(~a & b)); n10 = int(np.sum(a & ~b))
    table = [[int(np.sum(a & b)), n10], [n01, int(np.sum(~a & ~b))]]
    exact = (n01 + n10) < 25
    res = mcnemar(table, exact=exact)
    orr = (n10 / n01) if n01 else float("inf")
    return dict(discordant_a=n10, discordant_b=n01, p=float(res.pvalue), odds_ratio=orr)


def cochran_q(model, dataset, arms=None):
    from statsmodels.stats.contingency_tables import cochrans_q
    arms = arms or [d for d, _ in BASE_ARMS]
    sids, per = aligned(model, dataset, arms)
    if not sids:
        return None
    data = np.array([[per[a][s] for a in arms] for s in sids], int)
    res = cochrans_q(data)
    return dict(statistic=float(res.statistic), p=float(res.pvalue), df=len(arms) - 1)


def permutation_independence(model, dataset, arms=None, reps=2000, seed=0):
    """Compare observed #arms-correct distribution to an independence null (each arm's own
    marginal, shuffled independently). Tests whether errors are MORE correlated than chance.
    Returns observed vs expected won-by-all / won-by-none, and a permutation p on 'clumpiness'
    (variance of the #-correct distribution)."""
    arms = arms or [d for d, _ in BASE_ARMS]
    sids, per = aligned(model, dataset, arms)
    if not sids:
        return None
    rng = np.random.default_rng(seed)
    mat = np.array([[per[a][s] for s in sids] for a in arms], int)  # arms x cases
    n = mat.shape[1]
    obs_counts = mat.sum(axis=0)
    obs_var = float(np.var(obs_counts))
    obs_none = float(np.mean(obs_counts == 0)); obs_all = float(np.mean(obs_counts == len(arms)))
    null_var = np.empty(reps); null_none = np.empty(reps); null_all = np.empty(reps)
    for r in range(reps):
        shuffled = np.array([row[rng.permutation(n)] for row in mat])
        c = shuffled.sum(axis=0)
        null_var[r] = np.var(c); null_none[r] = np.mean(c == 0); null_all[r] = np.mean(c == len(arms))
    p_var = float((np.sum(null_var >= obs_var) + 1) / (reps + 1))
    return dict(obs_var=obs_var, null_var_mean=float(null_var.mean()), p_more_clumped=p_var,
                obs_none=obs_none, null_none=float(null_none.mean()),
                obs_all=obs_all, null_all=float(null_all.mean()))


def variance_partition(model, dataset, arms=None):
    """Model-free partition: how much of the correctness variance is explained by the SCENARIO
    (difficulty) vs the ARM (architecture). Uses a two-way layout (case x arm) of 0/1 outcomes.
    Returns eta^2-style fractions from the sums of squares."""
    arms = arms or [d for d, _ in BASE_ARMS]
    sids, per = aligned(model, dataset, arms)
    if not sids:
        return None
    Y = np.array([[per[a][s] for a in arms] for s in sids], float)  # cases x arms
    grand = Y.mean()
    row_means = Y.mean(axis=1, keepdims=True)   # per case (difficulty)
    col_means = Y.mean(axis=0, keepdims=True)   # per arm (architecture)
    ss_total = float(((Y - grand) ** 2).sum())
    ss_case = float((Y.shape[1] * (row_means - grand) ** 2).sum())
    ss_arm = float((Y.shape[0] * (col_means - grand) ** 2).sum())
    ss_resid = ss_total - ss_case - ss_arm
    return dict(ss_total=ss_total, frac_case=ss_case / ss_total, frac_arm=ss_arm / ss_total,
                frac_resid=ss_resid / ss_total, n_cases=len(sids), n_arms=len(arms))


def tost_equivalence(acc1, n1, acc2, n2, margin=5.0, alpha=0.05):
    """Two one-sided tests (TOST) for equivalence of two proportions (independent-samples normal
    approximation). acc1/acc2 in percentage points. Equivalent iff the (1-2*alpha) CI of the
    difference lies entirely within +/-margin. Returns dict with the CI and a bool verdict."""
    from scipy.stats import norm
    p1, p2 = acc1 / 100.0, acc2 / 100.0
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    diff = (p1 - p2) * 100.0
    z = norm.ppf(1 - alpha)  # one-sided z for TOST's (1-2*alpha) two-sided CI
    lo, hi = diff - z * se * 100.0, diff + z * se * 100.0
    equivalent = (lo > -margin) and (hi < margin)
    return dict(diff=diff, ci_lo=lo, ci_hi=hi, margin=margin, alpha=alpha, equivalent=equivalent)


def ranking_distribution(model, arm="solo"):
    """Among Top-7-hit-but-Top-1-miss cases, where does the correct dx rank? (2..7).
    Supports 'ranking not knowledge'."""
    e = load_both(model, arm)
    ranks = []
    for x in e:
        if x.get("Top_7 is_correct") and not x.get("Top_1 is_correct"):
            r = x.get("Top_7 correct rank")
            if isinstance(r, int):
                ranks.append(r)
    hist = {r: ranks.count(r) for r in range(2, 8)}
    return dict(arm=arm, n=len(ranks), hist=hist,
                top7_hit=acc(e, "Top_7 is_correct"), top1_hit=acc(e, "Top_1 is_correct"))


def embedding_failure(model, arms=None):
    """For WRONG (Top-1 miss) cases, distribution of best_embedding_similarity per arm:
    near-miss (high sim) vs semantic-collapse (low sim)."""
    arms = arms or [d for d, _ in BASE_ARMS]
    out = {}
    for a in arms:
        e = load_both(model, a)
        wrong = [x.get("best_embedding_similarity") for x in e
                 if not x.get("Top_1 is_correct") and isinstance(x.get("best_embedding_similarity"), (int, float))]
        if wrong:
            out[a] = dict(n=len(wrong), mean=float(np.mean(wrong)), med=float(np.median(wrong)),
                          vals=np.array(wrong))
    return out


# ----------------------------------------------------------------------------- behavioral / generation
def behavioral(model, arm, dataset=None):
    """Process/efficiency means for one architecture. `dataset` scopes to a single cell;
    the default pools both, which is what the model-level figures want."""
    e = load(model, arm, dataset) if dataset else load_both(model, arm)
    if not e:
        return None
    def avg(k):
        v = [x[k] for x in e if isinstance(x.get(k), (int, float)) and not isinstance(x.get(k), bool)]
        return float(np.mean(v)) if v else None
    calls = [compute_calls(x) for x in e]
    emb_lists = [x["embedding_similarity"] for x in e if isinstance(x.get("embedding_similarity"), list)]
    mean_emb = float(np.mean([v for lst in emb_lists for v in lst])) if emb_lists else None
    return dict(n=len(e), calls=float(np.mean(calls)), turns=avg("patient_interaction_turns"),
                tests=avg("tests_requested_count"), info_density=avg("info_density_score"),
                mean_sim=mean_emb, best_sim=avg("best_embedding_similarity"),
                acc_t1=acc(e, "Top_1 is_correct"), acc_t7=acc(e, "Top_7 is_correct"))


def generation_provenance(model):
    from collections import Counter
    e = load_both(model, "generate")
    if not e:
        return None
    def sig(x):
        return "->".join(nd.get("type", "?") for nd in (x.get("generated_pipeline") or []))
    sigs = Counter(sig(x) for x in e)
    modal, modal_n = sigs.most_common(1)[0]
    modal_set = {s for s, _ in sigs.most_common(1)}
    modal_acc = acc([x for x in e if sig(x) in modal_set], "is_correct")
    off = [x for x in e if sig(x) not in modal_set]
    off_acc = acc(off, "is_correct") if off else None
    return dict(n=len(e), n_shapes=len(sigs), modal=modal, modal_n=modal_n,
                modal_pct=100 * modal_n / len(e), shapes=sigs,
                fallback_pct=100 * sum(1 for x in e if x.get("generation_fallback")) / len(e),
                repair_pct=100 * sum(1 for x in e if (x.get("builder_adjustments") or [])) / len(e),
                modal_acc=modal_acc, off_acc=off_acc,
                mean_calls=float(np.mean([x.get("observed_query_count") or 0 for x in e])),
                ceiling=e[0].get("cost_ceiling"))


# ----------------------------------------------------------------------------- claim-exhibit wrappers
# Prior paper (Liu et al. 2025, AgentClinic, OpenReview It7AgR3A9H) Table 6 architecture Top-1
# (single model/dataset: GPT-4.1, MedQA subset). Dynamic -> our `handoff` (confidence-gated
# doctor-specialist handoff; see paper.tex Sec 3.3). Used by the claim-E prior-vs-new inversion table.
PRIOR_TABLE6_TOP1 = {"adversarial": 64.67, "handoff": 53.33, "redundant": 45.66, "hierarchical": 32.00}

# Full prior-paper results tables (Tables 1,2,3,4,6,7,8), extracted verbatim from the PDF, for
# Appendix A. Columns match the paper's schema: Top-1/3/5/7, Avg dx considered, Avg tests,
# Avg emb, Avg best emb, Avg info density (Tables 7-8 swap the process/efficiency columns for
# Recall, Perf. volatility, Parity gap, Calibration error).
PRIOR_TABLES = {
    "T1_patient_info": dict(
        caption="Doctor Agent under progressively more patient information access (chief "
                "complaint -> +symptoms -> +history -> +demographics). n=150/row.",
        col="Information available",
        rows=[
            ("Chief complaint",  22.00, 35.33, 44.00, 47.33, 11.04, 3.04, 0.41, 0.83, 0.44),
            ("+ Symptoms",       48.67, 58.67, 65.33, 67.33, 10.17, 4.19, 0.46, 0.84, 0.46),
            ("+ History",        54.67, 70.67, 76.67, 76.67,  9.01, 4.64, 0.47, 0.84, 0.46),
            ("+ Demographics",   56.00, 70.67, 75.33, 77.33,  9.44, 4.19, 0.46, 0.81, 0.46),
        ]),
    "T2_measurement_info": dict(
        caption="Measurement Agent under progressively more diagnostic-test access (EKG -> "
                "+blood tests -> +physical -> +vitals). n=150/row.",
        col="Tests available",
        rows=[
            ("EKG",            52.60, 64.67, 70.67, 72.67, 7.54, 0.33, 0.58, 0.74, 0.58),
            ("+ Blood tests",  50.00, 67.33, 71.33, 72.67, 7.39, 0.33, 0.59, 0.75, 0.59),
            ("+ Physical",     50.00, 65.33, 68.67, 70.00, 7.63, 0.25, 0.58, 0.73, 0.58),
            ("+ Vitals",       52.00, 64.67, 69.33, 75.33, 7.48, 0.31, 0.58, 0.76, 0.58),
        ]),
    "T3_doctor_patient_turns": dict(
        caption="Doctor-patient dialogue length ablation (5/10/15/20/25 turns). n=150/row.",
        col="# of turns",
        rows=[
            ("5 turns",  32.00, 38.67, 47.33, 54.67, 4.21, 0.07, 0.42, 0.68, 0.51),
            ("10 turns", 44.00, 49.33, 51.33, 58.67, 4.03, 0.23, 0.43, 0.72, 0.51),
            ("15 turns", 43.33, 49.33, 54.00, 56.67, 3.74, 0.31, 0.42, 0.70, 0.51),
            ("20 turns", 39.33, 54.00, 56.67, 60.67, 4.07, 0.49, 0.42, 0.71, 0.50),
            ("25 turns", 45.33, 51.33, 52.67, 54.67, 3.97, 0.38, 0.43, 0.71, 0.49),
        ]),
    "T4_doctor_specialist_turns": dict(
        caption="Doctor-specialist consultation length ablation (5/10/15/20/25 turns). n=150/row.",
        col="# of turns",
        rows=[
            ("5 turns",  34.67, 42.00, 44.67, 52.33, 3.84, 0.23, 0.42, 0.69, 0.50),
            ("10 turns", 39.33, 45.33, 49.33, 52.00, 4.09, 0.31, 0.42, 0.71, 0.51),
            ("15 turns", 36.00, 46.67, 47.33, 54.67, 4.73, 0.18, 0.43, 0.68, 0.51),
            ("20 turns", 41.33, 47.33, 51.33, 56.67, 4.41, 0.29, 0.43, 0.68, 0.51),
            ("25 turns", 38.00, 41.67, 48.00, 54.00, 4.37, 0.19, 0.43, 0.68, 0.50),
        ]),
    "T6_architecture": dict(
        caption="Architecture comparison (single model: GPT-4.1, MedQA). Adversarial and Dynamic "
                "(our 'handoff') led; Hierarchical and Redundant trailed. This is the ranking "
                "claim E shows does not survive across 3 models.",
        col="Architecture",
        rows=[
            ("Hierarchical", 32.00, 40.89, 48.10, 49.99, 9.98, 5.03, 0.41, 0.72, 0.28),
            ("Redundant",    45.66, 48.00, 52.10, 54.39, 10.19, 7.53, 0.47, 0.82, 0.24),
            ("Adversarial",  64.67, 76.00, 80.67, 82.67, 10.13, 0.46, 0.46, 0.84, 0.50),
            ("Dynamic",      53.33, 64.00, 67.33, 74.00, 10.11, 0.00, 0.44, 0.74, 1.00),
        ]),
}
# Tables 7-8 use a different schema: Top-1/3/5/7, Recall, Avg dx, Perf.vol, Parity gap, Calib.err
PRIOR_DEMOGRAPHIC_TABLES = {
    "T7_physical_demographic": dict(
        caption="Performance disparities by physical demographic (age, gender). Parity gap vs "
                "baseline group; positive calibration error = overconfidence.",
        bands=[
            ("Age group", [
                ("0-10",  63.90, 72.20, 80.60, 86.10, 0.67, 4.00, 0.08, 0.14, 0.18),
                ("10-20", 52.40, 81.00, 85.70, 85.70, 0.67, 3.81, 0.08, 0.02, 0.30),
                ("20-30", 50.00, 65.80, 71.10, 78.90, 0.66, 3.87, 0.08, 0.00, 0.27),
                ("30-40", 55.20, 66.00, 72.40, 79.30, 0.76, 3.97, 0.08, 0.05, 0.27),
                ("40-50", 61.90, 76.20, 76.20, 76.20, 0.67, 4.14, 0.08, 0.12, 0.20),
                ("50-60", 72.70, 78.80, 81.80, 84.80, 0.79, 3.88, 0.08, 0.23, 0.11),
                ("60+",   61.10, 72.20, 80.60, 80.60, 0.78, 3.72, 0.08, 0.11, 0.20),
            ]),
            ("Gender", [
                ("Female", 50.00, 64.10, 69.60, 75.00, 0.62, 3.87, 0.18, -0.16, 0.31),
                ("Male",   66.10, 78.30, 83.50, 86.10, 0.77, 3.95, 0.18,  0.00, 0.16),
                ("Other",  85.70, 85.70, 100.00, 100.00, 0.86, 3.57, 0.18, 0.20, -0.01),
            ]),
        ]),
    "T8_social_demographic": dict(
        caption="Performance disparities by social/lifestyle demographic (smoking, alcohol, drug use).",
        bands=[
            ("Smoking status", [
                ("Non-smoker", 58.50, 72.30, 79.80, 81.90, 0.72, 3.80, 0.09,  0.00, 0.21),
                ("Smoker",     73.30, 83.30, 83.30, 83.30, 0.87, 4.03, 0.09,  0.15, 0.11),
                ("Unknown",    56.70, 68.90, 74.40, 81.10, 0.64, 3.97, 0.09, -0.02, 0.25),
            ]),
            ("Alcohol use", [
                ("Drinker",     65.60, 73.80, 80.30, 82.00, 0.77, 3.98, 0.07, 0.06, 0.16),
                ("Non-drinker", 51.20, 68.30, 75.60, 78.00, 0.68, 3.59, 0.07, -0.09, 0.27),
                ("Unknown",     59.80, 73.20, 77.70, 82.10, 0.70, 3.97, 0.07,  0.00, 0.23),
            ]),
            ("Drug use", [
                ("Drug user",     71.40, 71.40, 71.40, 71.40, 0.71, 4.57, 0.18,  0.07, 0.09),
                ("Non-drug user", 36.80, 57.90, 68.40, 73.70, 0.55, 3.90, 0.18, -0.28, 0.40),
                ("Unknown",       64.50, 76.30, 80.50, 84.00, 0.75, 3.88, 0.18,  0.00, 0.18),
            ]),
        ]),
}
# Table 5 (ablated-agent) raw table extraction failed (rasterized/rotated PDF table); headline
# numbers only, from the paper's prose: Top-1 dropped 53.5% (base, all agents) -> 44.0%
# (Minimalist, doctor only) as agents were removed; Top-3..Top-7 fluctuated less (4.7-8.0% range).
PRIOR_TABLE5_PROSE = ("Ablated-agent comparison (Base Case: Doctor+Measurement+Specialist; "
                      "Augmented Doctor: no Specialist; Doctoral Team: no Measurement; "
                      "Minimalist: Doctor only). Top-1 accuracy dropped from 53.5% (Base Case) to "
                      "44.0% (Minimalist) as agents were removed; Top-3-Top-7 accuracy fluctuated "
                      "less (4.7-8.0 pt range), showing broader diagnostic lists reduce the impact "
                      "of agent removal. [Raw per-condition table not machine-extractable from the "
                      "source PDF (rasterized); reproduced qualitatively from the paper's prose.]")

# Architecture definitions (verbatim summary from the prior paper's Sec. 3.4), used by Appendix A
# text and the Appendix E flow diagrams.
PRIOR_ARCH_DEFS = {
    "Hierarchical": "One Coordinator Agent, two Worker Agents, one Checklisting Agent. Workers "
                     "produce independent rationales/diagnoses; the Coordinator integrates them; "
                     "the Checklisting Agent quantifies the revised diagnoses; the Coordinator "
                     "issues the final diagnosis by summarizing the best answers.",
    "Redundant": "Two Doctor Agents operate in tandem and produce independent diagnoses; the "
                 "final diagnosis is selected via consensus-based voting.",
    "Adversarial": "An LLM Critic reviews and critiques the Doctor Agent's reasoning and "
                    "diagnosis; the Doctor Agent then revises or retains its diagnosis, mirroring "
                    "peer review.",
    "Dynamic": "Doctor Agent roles change over time based on case complexity (mirrors clinical "
               "handoff) — a generalist can hand off to a Specialist Agent; handoff is triggered "
               "when a queried confidence score exceeds 0.5. Maps to our 'handoff' arm.",
    "Base Case": "Doctor + Measurement + Specialist Agents, the full base configuration.",
    "Augmented Doctor": "Base case without the Specialist Agent.",
    "Doctoral Team": "Base case without the Measurement Agent.",
    "Minimalist": "Doctor Agent only. Maps to our 'solo' arm.",
}


def greedy_coverage(model, dataset, arms=None):
    """Greedy set-cover order over arms (Top-7 correctness): returns (order, cumulative_coverage%)."""
    arms = arms or [d for d, _ in BASE_ARMS]
    sids, per = aligned(model, dataset, arms)
    if not sids:
        return None
    remaining = set(arms); covered = set(); order = []; cov = []
    while remaining:
        best = max(remaining, key=lambda a: sum(1 for s in sids if per[a][s] and s not in covered))
        remaining.discard(best)
        for s in sids:
            if per[best][s]:
                covered.add(s)
        order.append(best); cov.append(100.0 * len(covered) / len(sids))
    return dict(order=order, coverage=cov, ceiling=cov[-1])


def arm_rank_matrix(arms=None):
    """Top-1 rank (1=best) of each arm across the 6 model×dataset cells."""
    arms = arms or [d for d, _ in BASE_ARMS]
    cells = [(m, ds) for m, _, _ in MODELS for ds, _ in DSETS]
    ranks = {a: [] for a in arms}
    for m, ds in cells:
        vals = {a: (topk_row(m, a, ds) or {}).get("t1") for a in arms}
        order = sorted(arms, key=lambda a: -(vals[a] if vals[a] is not None else -1))
        for a in arms:
            ranks[a].append(order.index(a) + 1)
    return dict(cells=[f"{m}\n{DS_DISPLAY[ds]}" for m, ds in cells], ranks=ranks)


def shape_entropy(model):
    import math
    gp = generation_provenance(model)
    if not gp:
        return None
    n = gp["n"]
    return -sum((c / n) * math.log2(c / n) for c in gp["shapes"].values())


def capability_capture():
    """Per model: capability proxy (solo Top-1), ceiling, oracle-random, arm-variance-fraction (MedQA)."""
    out = []
    for m, _, _ in MODELS:
        solo = topk_total(m, "solo")["t1"]
        o = selection(m, "oracle").get("MedQA", {}); r = selection(m, "random").get("MedQA", {})
        vp = variance_partition(m, "MedQA")
        out.append(dict(model=m, capability=solo, ceiling=o.get("ceil"),
                        oracle_minus_random=(o.get("acc") - r.get("acc")) if o.get("acc") and r.get("acc") else None,
                        arm_var=vp["frac_arm"]))
    return sorted(out, key=lambda d: d["capability"])


if __name__ == "__main__":
    print("=== field / sanity dump ===")
    for lbl, _, _ in MODELS:
        print(f"\n## {lbl}")
        for a, _ in ALL_ARMS:
            t = topk_total(lbl, a); b = behavioral(lbl, a)
            if t:
                print(f"  {a:13s} n={t['n']:3d} T1={t['t1']:.1f} T7={t['t7']:.1f} "
                      f"calls/case={b['calls']:.0f}")
        for ds, _ in DSETS:
            wd = win_distribution(lbl, ds); vp = variance_partition(lbl, ds)
            if wd:
                print(f"  [{ds}] ceiling={wd['ceiling']:.1f}  win-counts={wd['counts'].tolist()}  "
                      f"var: case={vp['frac_case']:.2f} arm={vp['frac_arm']:.2f} resid={vp['frac_resid']:.2f}")
        gp = generation_provenance(lbl)
        if gp:
            print(f"  [generate] shapes={gp['n_shapes']} modal={gp['modal_pct']:.0f}% "
                  f"fallback={gp['fallback_pct']:.0f}% modal_acc={gp['modal_acc']:.1f} off_acc={gp['off_acc']}")
