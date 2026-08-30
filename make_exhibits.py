#!/usr/bin/env python
"""Claim exhibits (A-I) + heatmap-tables for the paper. Built on _figdata + _figstyle.

Naming: figures/<CLAIM><n>_<slug>.{pdf,png}. Run: python make_exhibits.py  (or pass slugs).
These are the claim-anchored main-text candidates; F01-F29 (make_figures.py) build the
appendix figures.
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize

import _figdata as D
import _figstyle as S

S.apply_style()
OUT = os.path.join(D.ROOT, "figures")
BASE = [d for d, _ in D.BASE_ARMS]
ARMC = S.ARM_COLOR
MODELS = S.MODELS
REG = {}

def save(fig, name, claim, caption):
    REG[name] = (claim, caption)
    p = os.path.join(OUT, name)
    fig.savefig(p + ".pdf"); fig.savefig(p + ".png")
    plt.close(fig)
    print(f"  {name}  [{claim}]")

def vecs(model, arms, key="is_correct"):
    A = {a: [] for a in arms}
    for ds, _ in D.DSETS:
        sids, per = D.aligned(model, ds, arms, key)
        for a in arms:
            A[a] += [per[a][s] for s in sids]
    return {a: np.array(v, bool) for a, v in A.items()}

# ============================================================ TABLES (heatmap_table)
def table_benchmark():
    rows, bands = [], []
    cd = {k: [] for k in ["t1", "t3", "t5", "t7", "tests", "sim", "id"]}
    i = 0
    for m in MODELS:
        s = i
        for a in S.ARM_ORDER:
            tt = D.topk_total(m, a); b = D.behavioral(m, a)
            rows.append(S.disp(a))
            for k in ("t1", "t3", "t5", "t7"):
                cd[k].append(tt[k])
            cd["tests"].append(b["tests"]); cd["sim"].append(b["best_sim"]); cd["id"].append(b["info_density"])
            i += 1
        bands.append((m, s, i))
    cols = [
        dict(name="Top-1", values=cd["t1"], group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=0, vmax=70, best="max"),
        dict(name="Top-3", values=cd["t3"], group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=0, vmax=80, best="max"),
        dict(name="Top-5", values=cd["t5"], group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=0, vmax=85, best="max"),
        dict(name="Top-7", values=cd["t7"], group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=0, vmax=90, best="max"),
        dict(name="Avg tests", values=cd["tests"], group="Process", kind="plain", fmt="{:.1f}"),
        dict(name="Emb sim", values=cd["sim"], group="Info quality", kind="seq", fmt="{:.2f}", vmin=0.3, vmax=0.8),
        dict(name="Info dens", values=cd["id"], group="Info quality", kind="seq", fmt="{:.2f}", vmin=0.3, vmax=0.75),
    ]
    fig = S.heatmap_table(cols, rows, row_bands=bands,
                          title="Accuracy and behaviour by architecture, per model (both datasets)",
                          note="Best-in-column (per model) boxed. Colour = value within column. Correctness measured at Top-7.")
    save(fig, "T1_benchmark_table", "A/E", "Full benchmark heatmap-table (7 architectures × 3 models).")

def table_routing():
    cells = [(m, ds) for m in MODELS for ds, _ in D.DSETS]
    def row_vals(fn):
        return [fn(m, ds) for m, ds in cells]
    def bestarm(m, ds):
        return max((D.topk_row(m, a, ds) or {"t7": 0})["t7"] for a in BASE)
    def meanarm(m, ds):
        return float(np.mean([(D.topk_row(m, a, ds) or {"t7": 0})["t7"] for a in BASE]))
    def sel(kind):
        return lambda m, ds: (D.selection(m, kind).get(ds) or {}).get("acc")
    def ceil(m, ds):
        return (D.selection(m, "oracle").get(ds) or D.selection(m, "random").get(ds) or {}).get("ceil")
    rowdefs = [("mean architecture", meanarm), ("best architecture", bestarm),
               ("dynamic (blind)", sel("grid")),
               ("oracle (answer)", sel("oracle")), ("random", sel("random")),
               ("routing limit", ceil)]
    rows = [r[0] for r in rowdefs]
    # one column per model×dataset cell
    cols = []
    for ci, (m, ds) in enumerate(cells):
        vals = [rowdefs[ri][1](m, ds) for ri in range(len(rowdefs))]
        cols.append(dict(name=ds.replace("_Ext", "-EXT").replace("MedQA", "MedQA-EXT"), values=vals,
                         group=m, kind="seq", fmt="{:.0f}", vmin=20, vmax=100))
    fig = S.heatmap_table(cols, rows, title="Routers vs the theoretical routing limit (Top-7)",
                          note="Top-7 %. Routers: dynamic (blind LLM), oracle (answer-informed), random.",
                          cell_w=0.72, label_w=1.7)
    save(fig, "B1_routing_table", "B/D2", "Routing-gap heatmap-table: routers ≈ mean, ≪ ceiling.")

def table_prior_vs_new():
    arms = ["adversarial", "adjust", "redundant", "hierarchical", "solo", "handoff", "generate"]
    prior = [D.PRIOR_TABLE6_TOP1.get(a) for a in arms]
    # one shared colour scale across both super-columns. They previously used different
    # vmin/vmax, so identical accuracies rendered as different shades in the one figure whose
    # whole purpose is to compare the prior column against this study's columns.
    SCALE = dict(vmin=0, vmax=70)
    cols = [dict(name="Table 6", values=prior, group="Prior study (1 model)", kind="seq",
                 fmt="{:.1f}", best="max", **SCALE)]
    for m in MODELS:
        cols.append(dict(name=m, values=[D.topk_total(m, a)["t1"] for a in arms],
                         group="This study (3 models, Top-1)", kind="seq", fmt="{:.1f}",
                         best="max", **SCALE))
    rowlabels = [S.disp(a) + (" (prior: Dynamic)" if a == "handoff" else "") for a in arms]
    fig = S.heatmap_table(cols, rowlabels,
                          title="Prior single-model architecture ranking vs. this study's three models",
                          note="Top-1 %, one shared colour scale. Prior Table 6 (single model): Adversarial/Dynamic "
                               "best, Hierarchical/Redundant trailing. Best-in-column boxed.",
                          cell_w=0.9, label_w=2.4)
    save(fig, "E1_prior_vs_new_table", "E", "Prior Table 6 vs new 3-model ranking — the inversion.")

# ============================================================ FIGURES
def A_coverage():
    fig, ax = plt.subplots(figsize=(S.WIDE, 2.5))
    for m in MODELS:
        gc = D.greedy_coverage(m, "MedQA")
        x = range(1, len(gc["coverage"]) + 1)
        ax.plot(x, gc["coverage"], "-o", color=S.MCOLOR[m], ms=5, lw=1.8)
        ax.annotate(m, (list(x)[-1], gc["coverage"][-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=S.MCOLOR[m])
    ax.axhspan(0, 0, color="none")
    ax.set_xlabel("number of architectures combined (greedy)")
    ax.set_ylabel("cases covered (%)  [Top-7]")
    ax.set_xticks(range(1, 6))
    ax.set_ylim(60, 100); ax.set_xlim(0.8, 6.0)
    ax.set_title("Greedy coverage by number of\narchitectures combined (MedQA-EXT)", fontsize=11)
    save(fig, "A1_coverage_curve", "A", "Greedy coverage: complementarity saturates after 2 architectures.")

def M1_complementarity():
    """MAIN Figure 1: greedy coverage above, win-count decomposition below.

    One figure with two panels rather than two separate PDFs stacked in the float. Stacking two
    files of different natural widths at the same \\linewidth rendered them at different type
    sizes -- 1.08x and 0.91x, an 18% mismatch inside a single figure.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(S.WIDE, 3.25),
                                   gridspec_kw=dict(height_ratios=[1.0, 1.15], hspace=0.62))

    # --- top: greedy coverage ------------------------------------------------
    for m in MODELS:
        gc = D.greedy_coverage(m, "MedQA")
        x = range(1, len(gc["coverage"]) + 1)
        ax1.plot(x, gc["coverage"], "-o", color=S.MCOLOR[m], ms=4.5, lw=1.8)
        ax1.annotate(m, (list(x)[-1], gc["coverage"][-1]), xytext=(6, 0),
                     textcoords="offset points", va="center", fontsize=8.5, color=S.MCOLOR[m])
    ax1.set_xlabel("number of architectures combined (greedy)", fontsize=9)
    ax1.set_ylabel("cases covered (%)\n[Top-7]", fontsize=9)
    ax1.set_xticks(range(1, 6)); ax1.set_ylim(60, 100); ax1.set_xlim(0.85, 6.1)
    ax1.set_title("Greedy coverage as architectures are combined (MedQA-EXT)",
                  fontsize=9.5, pad=5)

    # --- bottom: win-count decomposition -------------------------------------
    labels, none, one, few, allc = [], [], [], [], []
    for m in MODELS:
        for ds, _ in D.DSETS:
            wd = D.win_distribution(m, ds); c = wd["counts"]; nn = wd["n"]
            labels.append(f"{m}\n{D.DS_DISPLAY[ds]}")
            none.append(100 * c[0] / nn); one.append(100 * c[1] / nn)
            few.append(100 * (c[2] + c[3] + c[4]) / nn); allc.append(100 * c[5] / nn)
    x = np.arange(len(labels))
    ax2.bar(x, none, color=S.CORAL, label="won by none (unsolvable)")
    ax2.bar(x, one, bottom=none, color=S.GRAY, label="won by exactly one (routable)")
    ax2.bar(x, few, bottom=np.array(none) + one, color="#8fd0c0", label="won by 2\u20134")
    ax2.bar(x, allc, bottom=np.array(none) + one + few, color=S.TEAL, label="won by all")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_ylabel("% of cases", fontsize=9); ax2.set_ylim(0, 100)
    ax2.set_title("Cases by how many architectures solve them", fontsize=9.5, pad=5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    ax2.legend(fontsize=7.2, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.60),
               columnspacing=1.1, handlelength=1.3, handletextpad=0.5)
    save(fig, "M1_complementarity", "A", "Figure 1: greedy coverage and the win-count split.")


def A_gap_bars():
    fig, ax = plt.subplots(figsize=(S.WIDE, 3.0))
    x = np.arange(len(MODELS)); w = 0.35
    best = [max((D.topk_row(m, a, "MedQA") or {"t7": 0})["t7"] for a in BASE) for m in MODELS]
    ceil = [(D.selection(m, "oracle").get("MedQA") or {}).get("ceil") for m in MODELS]
    ax.bar(x - w / 2, best, w, label="best single architecture", color=S.TEAL)
    ax.bar(x + w / 2, ceil, w, label="theoretical routing limit", color=S.OI["orange"])
    for xi, b, c in zip(x, best, ceil):
        ax.annotate(f"+{c-b:.0f}", (xi, c), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.set_ylabel("Top-7 %")
    ax.legend(); ax.set_title("Best single architecture vs. the routing limit (MedQA-EXT)", fontsize=11)
    save(fig, "A2_gap_bars", "A", "Best architecture vs routing-limit gap (MedQA-EXT).")

def D_variance():
    fig, ax = plt.subplots(figsize=(S.WIDE, 2.35))
    labels, case, arm, resid = [], [], [], []
    for m in MODELS:
        for ds, _ in D.DSETS:
            vp = D.variance_partition(m, ds)
            labels.append(f"{m}\n{ds.replace('_Ext','-EXT').replace('MedQA','MedQA-EXT')}")
            case.append(100 * vp["frac_case"]); arm.append(100 * vp["frac_arm"]); resid.append(100 * vp["frac_resid"])
    x = np.arange(len(labels))
    ax.bar(x, case, color=S.TEAL, label="case difficulty")
    ax.bar(x, arm, bottom=case, color=S.CORAL, label="architecture")
    ax.bar(x, resid, bottom=np.array(case) + arm, color=S.GRAY, label="residual")
    for xi, a in zip(x, arm):
        ax.annotate(f"{a:.1f}%", (xi, case[list(x).index(xi)] + a / 2), ha="center", va="center",
                    fontsize=7.5, color=S.INK)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5); ax.set_ylabel("% of correctness variance")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax.set_ylim(0, 100)
    ax.set_title("Share of correctness variance explained by case vs. architecture", pad=22)
    save(fig, "D1_variance_partition", "D1", "Variance partition: architecture explains 1–3% on reasoning models.")

def D_permutation():
    fig, ax = plt.subplots(figsize=(S.WIDE, 3.0))
    x = np.arange(len(MODELS)); w = 0.35
    obs, nul = [], []
    for m in MODELS:
        pi = D.permutation_independence(m, "MedQA", reps=800)
        obs.append(100 * pi["obs_all"]); nul.append(100 * pi["null_all"])
    ax.bar(x - w / 2, obs, w, label="observed (won by all five)", color=S.TEAL)
    ax.bar(x + w / 2, nul, w, label="if architectures failed independently", color=S.GRAY)
    for xi in x:
        ax.annotate("p=0.002", (xi, max(obs[xi], nul[xi]) + 1.5), ha="center", fontsize=7.5, color=S.MUTED)
    ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.set_ylabel("% of cases won by all architectures")
    ax.legend(); ax.set_title("Observed vs. independence-null won-by-all rate (MedQA-EXT)")
    save(fig, "D2_permutation_null", "D1/I", "Observed vs independence-null won-by-all (p=0.002).")

def E_bump():
    rm = D.arm_rank_matrix()
    cells = rm["cells"]; n = len(cells)
    fig, ax = plt.subplots(figsize=(S.WIDE, 2.45))
    for a in BASE:
        r = rm["ranks"][a]
        ax.plot(range(n), r, "-o", color=ARMC[a], ms=6, lw=2)
        ax.annotate(S.disp(a), (0, r[0]), xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=8, color=ARMC[a])
        ax.annotate(S.disp(a), (n - 1, r[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8, color=ARMC[a])
    ax.set_yticks(range(1, len(BASE) + 1)); ax.invert_yaxis()
    ax.set_ylabel("rank (1 = best)")
    ax.set_xticks(range(n)); ax.set_xticklabels(cells, fontsize=7)
    ax.set_xlim(-1.4, n + 0.4)
    ax.set_title("Top-1 rank per architecture, across model × dataset cells", fontsize=11)
    save(fig, "E2_rank_bump", "E", "Rank bump chart: architecture ranks cross across cells.")

def F_capability():
    # Order models by envelope ceiling (the amount of theoretical headroom) = capability tier here.
    cc = sorted(D.capability_capture(), key=lambda d: d["ceiling"])
    names = [d["model"] for d in cc]
    x = np.arange(len(cc))
    fig, axes = plt.subplots(1, 2, figsize=(S.WIDE, 3.1))
    ceilings = [d["ceiling"] for d in cc]
    # bars are read by length, so the baseline stays at zero; the old 80-100 window turned an
    # 8-point spread into a full-height ramp
    axes[0].bar(x, ceilings, color=S.TEAL)
    axes[0].set_ylim(0, 100); axes[0].set_ylabel("theoretical routing limit %")
    for xi, v in zip(x, ceilings):
        axes[0].annotate(f"{v:.1f}", (xi, v), xytext=(0, 3), textcoords="offset points",
                         ha="center", fontsize=8)
    axes[0].set_title("Theoretical routing limit (MedQA-EXT)", fontsize=10)
    omr = [d["oracle_minus_random"] for d in cc]
    axes[1].bar(x, omr, color=[S.TEAL if v <= 5 else S.GRAY for v in omr])
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_ylabel("oracle − random (pts)")
    axes[1].set_title("Answer-informed routing gain (MedQA-EXT)", fontsize=10)
    # the single positive bar is the one the claim excludes, so say plainly what the grey means
    axes[1].annotate("grey: Flash-Lite MedQA, where two\narms collapse and any routing away\n"
                     "from them scores as a gain",
                     (0, omr[0]), xytext=(6, -6), textcoords="offset points",
                     ha="left", va="top", fontsize=6.2, color=S.MUTED)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8)
    fig.tight_layout()
    save(fig, "F1_capability_capture", "F", "Higher ceiling, but oracle−random falls to/below zero on the capable models.")

def G_difficulty():
    fig, ax = plt.subplots(figsize=(S.WIDE, 3.2))
    labels, none, one, few, allc = [], [], [], [], []
    for m in MODELS:
        for ds, _ in D.DSETS:
            wd = D.win_distribution(m, ds); c = wd["counts"]; nn = wd["n"]
            labels.append(f"{m}\n{ds.replace('_Ext','-EXT').replace('MedQA','MedQA-EXT')}")
            none.append(100 * c[0] / nn); one.append(100 * c[1] / nn)
            few.append(100 * (c[2] + c[3] + c[4]) / nn); allc.append(100 * c[5] / nn)
    x = np.arange(len(labels))
    ax.bar(x, none, color="#c0392b", label="unsolvable (won by none)")
    ax.bar(x, one, bottom=none, color="#f1c40f", label="routable (won by exactly one)")
    ax.bar(x, few, bottom=np.array(none) + one, color="#95a5a6", label="won by 2–4")
    ax.bar(x, allc, bottom=np.array(none) + one + few, color="#27ae60", label="won by all")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5); ax.set_ylabel("% of cases"); ax.set_ylim(0, 100)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=7.5)
    ax.set_title("Win-count distribution, MedQA-EXT vs. NEJM-EXT", pad=24)
    save(fig, "G1_difficulty_decomposition", "G", "NEJM's low ceiling is shared incapacity (won-by-none triples).")

def H_generate():
    # Labels here are kept short on purpose: at the text width the long forms collided -- the two
    # panel titles ran into each other and the right y-label crossed the left title.
    fig, axes = plt.subplots(1, 2, figsize=(S.WIDE, 2.05),
                             gridspec_kw=dict(wspace=0.30))
    x = np.arange(len(MODELS)); w = 0.35
    d_solo = [D.topk_total(m, "generate")["t1"] - D.topk_total(m, "solo")["t1"] for m in MODELS]
    d_best = [D.topk_total(m, "generate")["t1"] - max(D.topk_total(m, a)["t1"] for a, _ in D.BASE_ARMS) for m in MODELS]
    axes[0].bar(x - w / 2, d_solo, w, label="vs solo", color=S.TEAL)
    axes[0].bar(x + w / 2, d_best, w, label="vs best", color=S.CORAL)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(MODELS, fontsize=8)
    axes[0].set_ylabel("Top-1 deficit (pts)", fontsize=9)
    # the bars run downward from zero, so the legend goes at the foot of the panel where the
    # shortest pair leaves room, not over the o4-mini bar
    axes[0].legend(fontsize=7.5, loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, -0.02), columnspacing=1.0, handlelength=1.2)
    axes[0].set_ylim(min(d_best) * 1.32, 1.0)
    axes[0].set_title("vs. solo and best architecture", fontsize=9.5)

    ent = [D.shape_entropy(m) for m in MODELS]
    axes[1].scatter(ent, d_solo, s=60, color=[S.MCOLOR[m] for m in MODELS], edgecolor="k", lw=0.4)
    for m, e, dv in zip(MODELS, ent, d_solo):
        axes[1].annotate(m, (e, dv), xytext=(0, 7), textcoords="offset points",
                         ha="center", fontsize=7.5)
    axes[1].set_xlabel("design entropy (bits)", fontsize=9)
    axes[1].set_ylabel("deficit vs solo (pts)", fontsize=9)
    axes[1].set_xlim(-0.25, 2.15); axes[1].margins(y=0.28)
    axes[1].set_title("vs. pipeline design entropy", fontsize=9.5)
    fig.tight_layout()
    save(fig, "H1_generate_deficit", "H", "Generating loses to solo on every model; design entropy does not rescue it.")

def I_phi():
    fig, axes = plt.subplots(1, 3, figsize=(S.WIDE, 1.9))
    im = None
    for ax, m in zip(axes, MODELS):
        v = vecs(m, BASE); n = len(BASE); M = np.eye(n)
        for i, a in enumerate(BASE):
            for j, b in enumerate(BASE):
                if j <= i:
                    continue
                va, vb = v[a], v[b]
                n11 = np.sum(va & vb); n00 = np.sum(~va & ~vb); n10 = np.sum(va & ~vb); n01 = np.sum(~va & vb)
                den = np.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
                phi = (n11 * n00 - n10 * n01) / den if den else 0
                M[i, j] = M[j, i] = phi
        # the diagonal is a trivial self-correlation of 1.0; left in, it rendered as the darkest
        # cells in the whole figure while carrying no information
        Mv = M.astype(float).copy(); np.fill_diagonal(Mv, np.nan)
        cmap = S.DIV.copy(); cmap.set_bad("#f2f5f7")
        im = ax.imshow(Mv, cmap=cmap, vmin=-0.6, vmax=0.6)
        # columns are in the same order as rows; the rotated copies below each panel were
        # repeating the row labels three times and taking a third of the figure's height
        ax.set_xticks(range(n)); ax.set_xticklabels([])
        ax.set_yticks(range(n)); ax.set_yticklabels(S.disps(BASE) if ax is axes[0] else [], fontsize=7)
        for i in range(n):
            for j in range(n):
                if i != j:
                    ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if abs(M[i, j]) > 0.35 else S.INK)
        ax.set_title(m, fontsize=10)
    cb = fig.colorbar(im, ax=axes, fraction=0.018, pad=0.015, shrink=0.85, label="φ")
    cb.ax.tick_params(labelsize=7)
    save(fig, "I1_phi_matrix", "I", "φ correlation matrix; all positive.")

def table_baseline_avg():
    """Sec 4.1: 5 static baselines, Liu-et-al.-style columns, averaged across 3 models x 2 datasets."""
    rows = S.disps(S.ARM_ORDER[:5])  # solo, handoff, hierarchical, redundant, adversarial
    cd = {k: [] for k in ["t1", "t3", "t5", "t7", "tests", "mean_sim", "best_sim", "id"]}
    for a in rows:
        tvals = [D.topk_total(m, a) for m in MODELS]
        tvals = [t for t in tvals if t]
        bvals = [D.behavioral(m, a) for m in MODELS]
        bvals = [b for b in bvals if b]
        for k in ("t1", "t3", "t5", "t7"):
            cd[k].append(float(np.mean([t[k] for t in tvals if t.get(k) is not None])))
        for k, bk in (("tests", "tests"), ("mean_sim", "mean_sim"), ("best_sim", "best_sim"), ("id", "info_density")):
            vals = [b[bk] for b in bvals if b.get(bk) is not None]
            cd[k].append(float(np.mean(vals)) if vals else None)
    cols = [
        dict(name="Top-1", values=cd["t1"], group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=30, vmax=60, best="max"),
        dict(name="Top-3", values=cd["t3"], group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=40, vmax=70, best="max"),
        dict(name="Top-5", values=cd["t5"], group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=45, vmax=75, best="max"),
        dict(name="Top-7", values=cd["t7"], group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=50, vmax=80, best="max"),
        dict(name="Avg tests", values=cd["tests"], group="Process", kind="plain", fmt="{:.1f}"),
        dict(name="Avg emb", values=cd["mean_sim"], group="Efficiency / Info quality", kind="seq", fmt="{:.2f}", vmin=0.3, vmax=0.6),
        dict(name="Avg best emb", values=cd["best_sim"], group="Efficiency / Info quality", kind="seq", fmt="{:.2f}", vmin=0.5, vmax=0.85),
        dict(name="Avg info den", values=cd["id"], group="Efficiency / Info quality", kind="seq", fmt="{:.2f}", vmin=0.3, vmax=0.75),
    ]
    fig = S.heatmap_table(cols, rows,
                          title="Static baselines — accuracy & behaviour, averaged across 3 models × 2 datasets",
                          note="Liu et al.-style columns (cf. their Table 6); 'Avg diagnoses considered' is omitted -- our "
                               "Doctor Agent always outputs exactly Top-K=7 diagnoses, so that count is not a free "
                               "variable in this study's design. Best-in-column boxed.", cell_w=0.72, label_w=1.7)
    save(fig, "J1_baseline_avg_table", "S4.1", "Static-baseline results averaged across all 3 models (Liu et al. Table-6 analog).")

def fig_reconfiguration():
    """Sec 4.2: does Reconfiguration (adjust: router + hyperparameter tuning) beat plain routing or the baselines?"""
    arms = list(S.ARM_ORDER[:5]) + ["grid", "adjust"]
    disp = {"grid": "dynamic\n(routing)", "adjust": "reconfiguration\n(routing+tuning)"}
    # Everything here is Top-7. The selection summaries only ever report the top-level
    # is_correct, which equals Top_7 is_correct, so there is no Top-1 rate for the router.
    # This chart previously read that Top-7 router number onto a "Top-1 accuracy %" axis
    # beside Top-1 numbers for every other arm, which made the blind router look like the best
    # architecture in the figure (56.7 vs solo's 44.8) purely from the metric mismatch.
    def val(a):
        if a == "grid":
            accs = [v for v in ((D.selection(m, "grid").get(ds) or {}).get("acc")
                                for m in MODELS for ds, _ in D.DSETS) if v is not None]
            return float(np.mean(accs)) if accs else None
        t = [x for x in (D.topk_total(m, a) for m in MODELS) if x]
        return float(np.mean([x["t7"] for x in t])) if t else None
    vals = [val(a) for a in arms]
    # teal value-scale (dark = high accuracy), matching J1's row-shading logic. This sits right
    # next to the J1 table in Sec 4.1/4.2 and should read as the same visual system, not a switch
    # to per-arm categorical identity (the x-tick labels already say which architecture each bar is).
    lo, hi = min(v for v in vals if v is not None), max(v for v in vals if v is not None)
    norm = Normalize(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    colors = [S.SEQ(norm(v)) if v is not None else S.GRAY for v in vals]
    fig, ax = plt.subplots(figsize=(S.WIDE, 3.8))
    x = np.arange(len(arms))
    bars = ax.bar(x, vals, color=colors, edgecolor=S.INK, linewidth=0.5, width=0.65)
    for xi, v in zip(x, vals):
        if v is not None:
            ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([disp.get(a, S.disp(a)) for a in arms], fontsize=8.2, linespacing=1.3)
    ax.set_ylim(0, max(v for v in vals if v is not None) * 1.18)
    ax.set_ylabel("Top-7 accuracy %\n(mean across 3 models × 2 datasets)", fontsize=9)
    ax.set_title("Top-7 accuracy by architecture", fontsize=10.5, pad=10)
    fig.tight_layout()
    save(fig, "J2_reconfiguration", "S4.2", "Reconfiguration Architecture accuracy vs. Dynamic Selection and the 5 static baselines.")

ALL = {"M1": M1_complementarity, "T1": table_benchmark, "B1": table_routing, "E1": table_prior_vs_new,
       "A1": A_coverage, "A2": A_gap_bars, "D1": D_variance, "D2": D_permutation,
       "E2": E_bump, "F1": F_capability, "G1": G_difficulty, "H1": H_generate, "I1": I_phi,
       "J1": table_baseline_avg, "J2": fig_reconfiguration}

def main():
    want = sys.argv[1:] or list(ALL)
    print(f"Building {len(want)} claim exhibits -> {OUT}")
    for k in want:
        try:
            ALL[k]()
        except Exception as e:
            import traceback
            print(f"  {k} FAILED: {e}"); traceback.print_exc()
    print("done.")

if __name__ == "__main__":
    main()
