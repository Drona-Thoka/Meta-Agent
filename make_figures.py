#!/usr/bin/env python
"""Figure factory for the clinical multi-agent diagnosis study.

Builds F01-F29 into figures/ as vector PDF plus high-DPI PNG. Figures are emitted untagged;
main-vs-appendix curation happens afterwards. Single-column or wide format (~6.5in),
colorblind-safe (Okabe-Ito), with fixed arm colors and order across every figure.

Run:  python make_figures.py            (all)
      python make_figures.py 5 9 14     (subset by number)
Data comes exclusively from _figdata.py (existing logs; no model calls).
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import _figdata as D
import _figstyle as S

OUT = os.path.join(D.ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ style (single source: _figstyle)
S.apply_style()
WIDE = S.WIDE
OI = S.OI
ARM_ORDER = S.ARM_ORDER
BASE_ORDER = [d for d, _ in D.BASE_ARMS]
ARM_COLOR = S.ARM_COLOR
MODELS = S.MODELS
MCOLOR = S.MCOLOR
DSET_LABEL = {"MedQA": "MedQA-EXT", "NEJM_Ext": "NEJM-EXT"}
# the selection routers are not architectures, so they have no ARM_COLOR entry
ROUTER_COLOR = {"grid": OI["blue"], "oracle": OI["green"], "random": OI["orange"]}
REGISTRY = {}  # num -> (slug, theme)


def save(fig, num, slug, theme):
    REGISTRY[num] = (slug, theme)
    base = os.path.join(OUT, f"F{num:02d}_{slug}")
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".png")
    plt.close(fig)
    print(f"  F{num:02d} {slug}  [{theme}]")


def sup(fig, text, bottom=0.0, top=1.0, tight=True, y=None):
    """Lay the axes out, then place the figure title clear above them.

    The panel titles are semibold and sometimes two lines, so a suptitle placed before
    tight_layout() collides with them. tight_layout() first normalises the axes (titles
    included) into the [bottom, top] band; y just above that band is then always clear, and
    savefig's bbox="tight" crops back to the drawn content.
    `bottom` reserves room for a figure-level legend or note. Pass tight=False for figures
    whose colorbar is attached to a list of axes -- tight_layout does not account for those
    and drags the colorbar on top of the last panel.
    """
    if tight:
        fig.tight_layout(rect=(0, bottom, 1, top))
    # a title longer than the axes widens the saved bbox, and LaTeX then scales the whole
    # figure down to fit the text block, shrinking every label with it
    if len(text) > 62 and "\n" not in text:
        words, lines, cur = text.split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > 62:
                lines.append(cur); cur = w
            else:
                cur = f"{cur} {w}".strip()
        lines.append(cur)
        text = "\n".join(lines)
    extra = text.count("\n")
    fig.suptitle(text, y=y if y is not None else top + 0.03 + 0.045 * extra)


def vecs(model, arms, key="is_correct"):
    """Concatenated aligned boolean vectors over both datasets, per architecture."""
    A = {a: [] for a in arms}
    for ds, _ in D.DSETS:
        sids, per = D.aligned(model, ds, arms, key)
        for a in arms:
            A[a] += [per[a][s] for s in sids]
    return {a: np.array(v, bool) for a, v in A.items()}


# ================================================================== Theme 1: landscape
def fig01_heatmap():
    """MAIN. Per-architecture x model-dataset Top-1 accuracy heatmap."""
    cols = [(m, ds) for m in MODELS for ds, _ in D.DSETS]
    grid = np.full((len(ARM_ORDER), len(cols)), np.nan)
    for i, arm in enumerate(ARM_ORDER):
        for j, (m, ds) in enumerate(cols):
            r = D.topk_row(m, arm, ds)
            if r:
                grid[i, j] = r["t1"]
    fig, ax = plt.subplots(figsize=(WIDE, 4.3))
    im = ax.imshow(grid, cmap=S.SEQ, aspect="auto", vmin=0, vmax=70)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([DSET_LABEL[ds] for _, ds in cols], rotation=0, fontsize=8.5)
    ax.set_yticks(range(len(ARM_ORDER))); ax.set_yticklabels(S.disps(ARM_ORDER))
    for j in range(len(cols)):
        for i in range(len(ARM_ORDER)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i,j]:.0f}", ha="center", va="center",
                        color="white" if grid[i, j] > 45 else S.INK, fontsize=8.5)
    for x in (1.5, 3.5):
        ax.axvline(x, color=S.MUTED, lw=2)
    for k, m in enumerate(MODELS):
        ax.text(2 * k + 0.5, len(ARM_ORDER) + 0.05, m, ha="center", va="top",
                fontsize=10, fontweight="bold", clip_on=False)
    ax.set_ylim(len(ARM_ORDER) + 0.6, -0.5)
    ax.set_title("Top-1 diagnosis accuracy (%) by architecture, model and dataset", pad=10)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Top-1 %")
    save(fig, 1, "accuracy_heatmap", "landscape")


def fig02_grouped_bars():
    """APPENDIX. Grouped Top-1 bars per model."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.0), sharey=True)
    for ax, m in zip(axes, MODELS):
        vals = [D.topk_total(m, a)["t1"] if D.topk_total(m, a) else 0 for a in ARM_ORDER]
        ax.bar(range(len(ARM_ORDER)), vals, color=[ARM_COLOR[a] for a in ARM_ORDER])
        ax.set_title(m); ax.set_xticks(range(len(ARM_ORDER)))
        ax.set_xticklabels(S.disps(ARM_ORDER), rotation=60, ha="right", fontsize=7.5)
    axes[0].set_ylabel("Top-1 %")
    sup(fig, "Top-1 accuracy by architecture (both datasets)")
    save(fig, 2, "grouped_bars", "landscape")


def fig03_topk_curves():
    """APPENDIX. Accuracy vs k per architecture, per model."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.0), sharey=True)
    for ax, m in zip(axes, MODELS):
        for a in ARM_ORDER:
            t = D.topk_total(m, a)
            if t:
                ax.plot(D.K_VALUES, [t[f"t{k}"] for k in D.K_VALUES], "-o", ms=3,
                        color=ARM_COLOR[a], label=S.disp(a))
        ax.set_title(m); ax.set_xticks(D.K_VALUES); ax.set_xlabel("k")
    axes[0].set_ylabel("Top-k %")
    axes[-1].legend(fontsize=7, ncol=1, loc="lower right")
    sup(fig, "Top-k accuracy curves (correctness measured at Top-7)")
    save(fig, 3, "topk_curves", "landscape")


def fig04_slope():
    """APPENDIX. MedQA vs NEJM slope per architecture, per model."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.8), sharey=True)
    for ax, m in zip(axes, MODELS):
        for a in ARM_ORDER:
            r1 = D.topk_row(m, a, "MedQA"); r2 = D.topk_row(m, a, "NEJM_Ext")
            if r1 and r2:
                ax.plot([0, 1], [r1["t1"], r2["t1"]], "-o", ms=3, color=ARM_COLOR[a], label=S.disp(a))
        ax.set_xticks([0, 1]); ax.set_xticklabels(["MedQA-EXT", "NEJM-EXT"]); ax.set_title(m)
    axes[0].set_ylabel("Top-1 %")
    axes[-1].legend(fontsize=7, loc="upper right")
    sup(fig, "Difficulty compression: MedQA-EXT to NEJM-EXT")
    save(fig, 4, "difficulty_slope", "landscape")


# ================================================================== Theme 2: routing null
def fig05_routing_gap():
    """MAIN. The routing-gap figure (Top-7): static architectures, routers, routing limit."""
    fig, axes = plt.subplots(2, 3, figsize=(WIDE, 3.9), sharey=True)
    for r, (ds, _) in enumerate(D.DSETS):
        for c, m in enumerate(MODELS):
            ax = axes[r, c]
            base = [D.topk_row(m, a, ds)["t7"] for a in BASE_ORDER if D.topk_row(m, a, ds)]
            xs = np.arange(len(BASE_ORDER))
            # carry the suite's per-arm colour identity here too; the baselines used to be a
            # single undifferentiated grey, which broke the key every other figure sets up
            ax.scatter(xs, base, color=[ARM_COLOR[a] for a in BASE_ORDER], s=34,
                       edgecolor="white", lw=0.4, zorder=3, label="static architecture")
            best = max(base)
            g = D.selection(m, "grid").get(ds, {}); o = D.selection(m, "oracle").get(ds, {})
            rr = D.selection(m, "random").get(ds, {})
            ceil = o.get("ceil") or rr.get("ceil")
            ax.axhline(ceil, ls="--", color=OI["vermillion"], lw=1.3, label=S.LIMIT_LABEL)
            ax.axhline(best, ls=":", color="#444444", lw=1.1, label="best single architecture")
            xr = len(BASE_ORDER) + 0.5
            # adjust routes *and* tunes, so it belongs in the routing group; it was missing here
            # while appearing as a router row in the paper's routing table
            adj = D.topk_row(m, "adjust", ds)
            routers = [("grid", g.get("acc")), ("adjust", adj["t7"] if adj else None),
                       ("oracle", o.get("acc")), ("random", rr.get("acc"))]
            for xoff, (lab, val) in enumerate(routers):
                if val is not None:
                    ax.scatter(xr + xoff, val, color=ARM_COLOR.get(lab) or ROUTER_COLOR[lab],
                               s=55, marker="D", zorder=4, label=S.disp(lab))
            if r == 0:
                ax.set_title(m)
            if c == 0:
                ax.set_ylabel(f"{DSET_LABEL[ds]}\nTop-7 %")
            ax.set_xticks(list(xs) + [xr + k for k in range(len(routers))])
            ax.set_xticklabels(S.disps(BASE_ORDER) + [S.disp(l) for l, _ in routers],
                               rotation=60, ha="right", fontsize=6.5)
            ax.set_ylim(0, 100)
    h, l = axes[0, 0].get_legend_handles_labels()
    seen = dict(zip(l, h))
    # the auto-collected handle for the baseline scatter picks up the first arm's colour, which
    # reads as "baseline arm == solo"; swap in a neutral proxy and say what the colours mean
    seen.pop("static architecture", None)
    seen = {"static architecture (coloured individually)":
            plt.Line2D([], [], marker="o", ls="", color="#8b98a3", ms=6), **seen}
    fig.legend(seen.values(), seen.keys(), ncol=3, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    sup(fig, "Top-7 accuracy: architectures, routers and the routing limit", bottom=0.13)
    save(fig, 5, "routing_gap", "null")


def fig06_oracle_random_delta():
    """MAIN. Oracle - Random accuracy delta per model x dataset (≈0)."""
    fig, ax = plt.subplots(figsize=(WIDE, 3.0))
    labels, deltas, cols = [], [], []
    for m in MODELS:
        for ds, _ in D.DSETS:
            o = D.selection(m, "oracle").get(ds, {}).get("acc")
            rr = D.selection(m, "random").get(ds, {}).get("acc")
            if o is not None and rr is not None:
                labels.append(f"{m}\n{DSET_LABEL[ds]}"); deltas.append(o - rr); cols.append(MCOLOR[m])
    x = np.arange(len(labels))
    ax.bar(x, deltas, color=cols)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Oracle − Random (pts)")
    ax.set_title("Oracle − random accuracy delta, per model × dataset", fontsize=11)
    # offset in points, not data units: the old data-unit nudge was sized for a different
    # y-range and dropped the -4.2 label on top of its own bar end
    for xi, d in zip(x, deltas):
        ax.annotate(f"{d:+.1f}", (xi, d), xytext=(0, 4 if d >= 0 else -12),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.margins(y=0.15)
    save(fig, 6, "oracle_minus_random", "null")


def fig07_captured_fraction():
    """APPENDIX. Fraction of envelope captured = (dynamic-mean)/(ceiling-mean)."""
    fig, ax = plt.subplots(figsize=(WIDE, 3.0))
    labels, fr, cols = [], [], []
    for m in MODELS:
        for ds, _ in D.DSETS:
            g = D.selection(m, "grid").get(ds, {})
            mean = g.get("mean"); ceil = g.get("ceil"); acc = g.get("acc")
            if None not in (mean, ceil, acc) and ceil > mean:
                labels.append(f"{m}\n{DSET_LABEL[ds]}"); fr.append(100 * (acc - mean) / (ceil - mean)); cols.append(MCOLOR[m])
    x = np.arange(len(labels))
    ax.bar(x, fr, color=cols); ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("% of envelope captured")
    ax.set_title("Share of the best-vs-mean headroom captured by the dynamic router")
    save(fig, 7, "captured_fraction", "null")


def fig08_router_vs_ceiling():
    """APPENDIX. Router accuracy vs ceiling scatter."""
    fig, ax = plt.subplots(figsize=(WIDE, 3.6))
    for kind, mk in [("grid", "o"), ("oracle", "D"), ("random", "s")]:
        for m in MODELS:
            for ds, _ in D.DSETS:
                s = D.selection(m, kind).get(ds, {})
                if s.get("acc") is not None and s.get("ceil") is not None:
                    ax.scatter(s["ceil"], s["acc"], color=MCOLOR[m], marker=mk, s=45,
                               edgecolor="k", lw=0.3)
    lim = [20, 100]
    ax.plot(lim, lim, "--", color="#999999", label="perfect routing (y=x)")
    ax.set_xlabel("Theoretical routing limit %"); ax.set_ylabel("Router accuracy %")
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    hleg = [Patch(color=MCOLOR[m], label=m) for m in MODELS]
    mleg = [plt.Line2D([], [], marker=mk, ls="", color="k", label=S.disp(k))
            for k, mk in [("grid", "o"), ("oracle", "D"), ("random", "s")]]
    ax.legend(handles=hleg + mleg, fontsize=7.5, loc="upper left")
    ax.set_title("Router accuracy vs. the theoretical routing limit")
    save(fig, 8, "router_vs_ceiling", "null")


# ================================================================== Theme 3: why (rare)
def fig09_wincount():
    """MAIN. U-shaped #architectures-correct distribution per model x dataset."""
    fig, axes = plt.subplots(2, 3, figsize=(WIDE, 3.4), sharex=True, sharey=True)
    for r, (ds, _) in enumerate(D.DSETS):
        for c, m in enumerate(MODELS):
            ax = axes[r, c]
            wd = D.win_distribution(m, ds)
            pct = 100 * wd["counts"] / wd["n"]
            colors = [S.CORAL] + [S.GRAY] * 4 + [S.TEAL]
            ax.bar(range(6), pct, color=colors)
            if r == 0:
                ax.set_title(m)
            if c == 0:
                ax.set_ylabel(f"{DSET_LABEL[ds]}\n% of cases")
            ax.set_xticks(range(6))
            # one label under the middle column: three copies collide at this width
            if r == 1 and c == 1:
                ax.set_xlabel("# architectures correct", fontsize=9)
    sup(fig, "Number of architectures solving each case")
    save(fig, 9, "wincount_ushape", "why")


def fig10_phi():
    """MAIN. Error-correlation (phi) matrix per model, over both datasets."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.2))
    for ax, m in zip(axes, MODELS):
        v = vecs(m, BASE_ORDER)
        n = len(BASE_ORDER); M = np.eye(n)
        for i, a in enumerate(BASE_ORDER):
            for j, b in enumerate(BASE_ORDER):
                if j <= i:
                    continue
                va, vb = v[a], v[b]
                n11 = np.sum(va & vb); n00 = np.sum(~va & ~vb)
                n10 = np.sum(va & ~vb); n01 = np.sum(~va & vb)
                den = np.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
                phi = (n11 * n00 - n10 * n01) / den if den else 0
                M[i, j] = M[j, i] = phi
        # the diagonal is a trivial self-correlation of 1.0; left in, it renders as the darkest
        # cells in the figure while carrying no information
        Mv = M.astype(float).copy(); np.fill_diagonal(Mv, np.nan)
        cmap = S.DIV.copy(); cmap.set_bad("#f2f5f7")
        im = ax.imshow(Mv, cmap=cmap, vmin=-0.6, vmax=0.6)
        # columns follow the row order; see I1 -- the rotated copies were redundant
        ax.set_xticks(range(n)); ax.set_xticklabels([])
        ax.set_yticks(range(n)); ax.set_yticklabels(S.disps(BASE_ORDER) if ax is axes[0] else [], fontsize=7)
        for i in range(n):
            for j in range(n):
                if i != j:
                    ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=6)
        ax.set_title(m, fontsize=10)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="φ")
    sup(fig, "Pairwise φ correlation of per-case correctness", tight=False, y=1.03)
    save(fig, 10, "error_correlation", "why")


def fig11_unique_coverage():
    """APPENDIX. % cases each architecture uniquely wins."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.0), sharey=True)
    for ax, m in zip(axes, MODELS):
        uc = D.unique_coverage(m, "MedQA")
        vals = [uc[a]["unique_pct"] for a in BASE_ORDER]
        ax.bar(range(len(BASE_ORDER)), vals, color=[ARM_COLOR[a] for a in BASE_ORDER])
        ax.set_title(m); ax.set_xticks(range(len(BASE_ORDER)))
        ax.set_xticklabels(S.disps(BASE_ORDER), rotation=60, ha="right", fontsize=7)
    axes[0].set_ylabel("% cases uniquely won (MedQA-EXT)")
    sup(fig, "Cases won by exactly one architecture (MedQA-EXT)")
    save(fig, 11, "unique_coverage", "why")


def fig12_leave_one_out():
    """APPENDIX. Routing-limit drop when each architecture is removed."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.0), sharey=True)
    for ax, m in zip(axes, MODELS):
        lo = D.leave_one_out_ceiling(m, "MedQA")
        drops = [lo["full"] - lo["drop"][a] for a in BASE_ORDER]
        ax.bar(range(len(BASE_ORDER)), drops, color=[ARM_COLOR[a] for a in BASE_ORDER])
        ax.set_title(f"{m}\nfull limit {lo['full']:.1f}%", fontsize=9)
        ax.set_xticks(range(len(BASE_ORDER)))
        ax.set_xticklabels(S.disps(BASE_ORDER), rotation=60, ha="right", fontsize=7)
    axes[0].set_ylabel("Routing limit lost if architecture removed (pts)")
    sup(fig, "Routing limit lost when each architecture is removed (MedQA-EXT)")
    save(fig, 12, "leave_one_out_ceiling", "why")


def fig13_routable_slice():
    """MAIN candidate. Stacked won-by none/one/few/all per model x dataset."""
    fig, ax = plt.subplots(figsize=(WIDE, 2.7))
    labels, none, one, few, allc = [], [], [], [], []
    for m in MODELS:
        for ds, _ in D.DSETS:
            wd = D.win_distribution(m, ds); c = wd["counts"]; n = wd["n"]
            labels.append(f"{m}\n{DSET_LABEL[ds]}")
            none.append(100 * c[0] / n); one.append(100 * c[1] / n)
            few.append(100 * (c[2] + c[3] + c[4]) / n); allc.append(100 * c[5] / n)
    x = np.arange(len(labels))
    ax.bar(x, none, color=S.CORAL, label="won by none (unsolvable)")
    ax.bar(x, one, bottom=none, color=S.GRAY, label="won by exactly one (routable)")
    ax.bar(x, few, bottom=np.array(none) + one, color="#8fd0c0", label="won by 2–4")
    ax.bar(x, allc, bottom=np.array(none) + one + few, color=S.TEAL, label="won by all")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5); ax.set_ylabel("% of cases")
    ax.legend(fontsize=7.5, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    ax.set_ylim(0, 100)
    sup(fig, "Cases won by none / exactly one / 2–4 / all architectures")
    save(fig, 13, "routable_slice", "why")


# ================================================================== Theme 4: cost & compute
def fig14_compute_pareto():
    """MAIN. Accuracy vs exact compute (utterances/case), per model."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.4), sharey=True)
    for ax, m in zip(axes, MODELS):
        solo = D.behavioral(m, "solo")
        ax.axvline(solo["calls"], color="#bbbbbb", lw=0.8, ls=":", zorder=1)
        for a in ARM_ORDER:
            b = D.behavioral(m, a)
            if b:
                ax.scatter(b["calls"], b["acc_t1"], color=ARM_COLOR[a], s=70,
                           edgecolor="k", lw=0.4, zorder=3)
        ax.set_xscale("log"); ax.set_title(m); ax.margins(x=0.18)
        ax.set_xlabel("utterances / case (log)", fontsize=9)
    axes[0].set_ylabel("Top-1 %")
    fig.legend(handles=[Patch(color=ARM_COLOR[a], label=S.disp(a)) for a in ARM_ORDER],
               ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    sup(fig, "Top-1 accuracy vs compute (utterances per case)", bottom=0.16)
    save(fig, 14, "compute_pareto", "cost")


def fig15_model_cost():
    """MAIN candidate. Exact $ vs accuracy (model level, 3 points)."""
    fig, ax = plt.subplots(figsize=(WIDE, 3.4))
    for m in MODELS:
        cost = D.MODEL_COST_USD[m]
        solo = D.topk_total(m, "solo")["t1"]
        best = max(D.topk_total(m, a)["t1"] for a, _ in D.BASE_ARMS)
        ax.scatter(cost, best, color=MCOLOR[m], s=90, marker="^", edgecolor="k", lw=0.4)
        ax.scatter(cost, solo, color=MCOLOR[m], s=90, marker="o", edgecolor="k", lw=0.4)
        ax.annotate(f"{m}\n${cost:,.0f}", (cost, best), fontsize=8, xytext=(5, 6), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("exact suite cost (USD, log)"); ax.set_ylabel("Top-1 %")
    ax.legend(handles=[plt.Line2D([], [], marker="^", ls="", color="k", label="best architecture"),
                       plt.Line2D([], [], marker="o", ls="", color="k", label="solo")], fontsize=8)
    ax.set_title("Exact model-level cost vs accuracy")
    save(fig, 15, "model_cost", "cost")


def fig16_cost_per_correct():
    """APPENDIX. Utterances per correct diagnosis, per architecture."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.0), sharey=True)
    for ax, m in zip(axes, MODELS):
        vals = []
        for a in ARM_ORDER:
            b = D.behavioral(m, a)
            vals.append(b["calls"] / (b["acc_t1"] / 100) if b and b["acc_t1"] else np.nan)
        ax.bar(range(len(ARM_ORDER)), vals, color=[ARM_COLOR[a] for a in ARM_ORDER])
        ax.set_title(m); ax.set_yscale("log")
        ax.set_xticks(range(len(ARM_ORDER)))
        ax.set_xticklabels(S.disps(ARM_ORDER), rotation=60, ha="right", fontsize=7)
    axes[0].set_ylabel("utterances per correct diagnosis (log)")
    sup(fig, "Utterances per correct diagnosis")
    save(fig, 16, "cost_per_correct", "cost")


def fig17_orchestration_tax():
    """APPENDIX. Accuracy vs compute with solo reference + N× labels (v4-pro exemplar + all)."""
    fig, ax = plt.subplots(figsize=(WIDE, 3.4))
    for m in MODELS:
        solo = D.behavioral(m, "solo")
        for a in ARM_ORDER:
            b = D.behavioral(m, a)
            if b:
                ax.scatter(b["calls"] / solo["calls"], b["acc_t1"] - solo["acc_t1"],
                           color=ARM_COLOR[a], marker={"o4-mini": "o", "Flash-Lite": "s", "v4-pro": "^"}[m],
                           s=45, edgecolor="k", lw=0.3)
    ax.axhline(0, color="k", lw=0.8); ax.axvline(1, color="k", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("compute multiple vs solo (×, log)")
    ax.set_ylabel("Top-1 gain over solo (pts)")
    hleg = [Patch(color=ARM_COLOR[a], label=S.disp(a)) for a in ARM_ORDER]
    mleg = [plt.Line2D([], [], marker=mk, ls="", color="k", label=m)
            for m, mk in [("o4-mini", "o"), ("Flash-Lite", "s"), ("v4-pro", "^")]]
    ax.legend(handles=hleg + mleg, fontsize=6.5, ncol=2, loc="lower left")
    ax.set_title("Top-1 gain over solo vs compute multiple of solo")
    save(fig, 17, "orchestration_tax", "cost")


# ================================================================== Theme 5: generation
def fig18_mode_collapse():
    """MAIN candidate. Generated-pipeline shape distribution per model."""
    def abbr(sig):  # patient->specialist->critic->judge  =>  p·s·c·j
        return "·".join(w[0] for w in sig.split("->")) if sig else "∅"
    TOP_N = 5
    # shared x-scale: with per-panel limits o4-mini's 81% bar and v4-pro's 63% bar drew to almost
    # the same length, defeating the cross-model comparison this figure exists for
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 3.2), sharex=True)
    for ax, m in zip(axes, MODELS):
        gp = D.generation_provenance(m)
        top = gp["shapes"].most_common(TOP_N)
        names = [abbr(s) for s, _ in top]
        pct = [100 * c / gp["n"] for _, c in top]
        # count down from the top slot so panels with fewer than TOP_N shapes stay top-aligned
        # with the others rather than sinking to the bottom of the shared axis
        y = [TOP_N - 1 - i for i in range(len(top))]
        # fixed bar height against a fixed TOP_N-slot axis: a model with only two distinct shapes
        # otherwise drew two enormously thick bars that read as a different chart type
        ax.barh(y, pct, height=0.62, color=S.TEAL)
        for yi, pv in zip(y, pct):
            # a long bar's outside label used to overflow into the neighbouring panel's tick
            # labels, so flip it inside the bar once it runs past ~70%
            inside = pv > 70
            ax.text(pv - 2 if inside else pv + 1.5, yi, f"{pv:.0f}%", va="center", fontsize=7,
                    ha="right" if inside else "left", color="white" if inside else S.INK)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8, fontfamily="monospace")
        ax.set_ylim(-0.6, TOP_N - 0.4)
        ax.set_title(f"{m}\n{gp['n_shapes']} shapes · modal {gp['modal_pct']:.0f}%", fontsize=9)
        ax.set_xlabel("% of cases"); ax.set_xlim(0, 112)
    sup(fig, "Generated-pipeline shape distribution (top 5 per model)")
    fig.text(0.5, 1.03, "p = patient   s = specialist   c = critic   j = judge",
             ha="center", va="top", fontsize=7.5, color=S.MUTED)
    save(fig, 18, "mode_collapse", "generation")


def fig19_modal_offmodal():
    """APPENDIX. Modal vs off-modal generated-pipeline accuracy."""
    fig, ax = plt.subplots(figsize=(WIDE, 3.0))
    x = np.arange(len(MODELS)); w = 0.35
    modal = [D.generation_provenance(m)["modal_acc"] for m in MODELS]
    off = [D.generation_provenance(m)["off_acc"] or 0 for m in MODELS]
    ax.bar(x - w / 2, modal, w, label="modal pipeline", color=S.TEAL)
    ax.bar(x + w / 2, off, w, label="non-modal (bespoke)", color=OI["orange"])
    ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.set_ylabel("Top-7 %")
    ax.legend(fontsize=8); ax.set_title("Top-7 accuracy: modal vs non-modal generated pipelines")
    save(fig, 19, "modal_vs_offmodal", "generation")


def fig21_fallback():
    """APPENDIX. Fallback + builder-repair rates (~0): failure is the design, not plumbing."""
    fig, ax = plt.subplots(figsize=(WIDE, 1.95))
    x = np.arange(len(MODELS)); w = 0.35
    fb = [D.generation_provenance(m)["fallback_pct"] for m in MODELS]
    rp = [D.generation_provenance(m)["repair_pct"] for m in MODELS]
    ax.bar(x - w / 2, fb, w, label="malformed proposal", color=S.TEAL)
    ax.bar(x + w / 2, rp, w, label="builder repair required", color=OI["orange"])
    ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.set_ylabel("% of cases")
    ax.set_ylim(0, 5); ax.legend(fontsize=8)
    ax.set_title("Malformed-proposal fallback and builder-repair rates")
    save(fig, 21, "fallback_repair", "generation")


def fig22_generate_budget():
    """APPENDIX. Generating: mean utterances vs its handoff-derived budget."""
    fig, ax = plt.subplots(figsize=(WIDE, 2.8))
    x = np.arange(len(MODELS))
    calls = [D.generation_provenance(m)["mean_calls"] for m in MODELS]
    ceil = [D.generation_provenance(m)["ceiling"] for m in MODELS]
    ax.bar(x, calls, color=S.TEAL, label="mean utterances used")
    ax.plot(x, ceil, "s--", color=OI["orange"], label="allowed budget")
    ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.set_ylabel("utterances per case")
    ax.legend(fontsize=8); ax.set_title("generating: mean utterances used vs allowed budget")
    save(fig, 22, "generate_budget", "generation")


# ================================================================== Theme 6: mechanism
def fig23_dialogue_vs_acc():
    """APPENDIX. Compute & info-density vs accuracy across architectures x models."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.8))
    for m in MODELS:
        for a in ARM_ORDER:
            b = D.behavioral(m, a)
            if b:
                axes[0].scatter(b["calls"], b["acc_t1"], color=ARM_COLOR[a], s=34, edgecolor="k", lw=0.3, zorder=3)
                if b["info_density"] is not None:
                    axes[1].scatter(b["info_density"], b["acc_t1"], color=ARM_COLOR[a], s=34, edgecolor="k", lw=0.3, zorder=3)
    axes[0].set_xscale("log"); axes[0].set_xlabel("utterances / case (log)"); axes[0].set_ylabel("Top-1 %")
    axes[1].set_xlabel("info density"); axes[1].set_ylabel("Top-1 %")
    fig.legend(handles=[Patch(color=ARM_COLOR[a], label=S.disp(a)) for a in ARM_ORDER],
               ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    sup(fig, "Top-1 accuracy vs compute and vs information density", bottom=0.16)
    save(fig, 23, "dialogue_vs_accuracy", "mechanism")


def fig24_adversarial_churn():
    """APPENDIX. Adversarial revision rate vs accuracy gain over solo."""
    fig, ax = plt.subplots(figsize=(WIDE, 3.0))
    x = np.arange(len(MODELS)); w = 0.35
    rev = []
    for m in MODELS:
        e = D.load_both(m, "adversarial")
        rev.append(100 * sum(1 for z in e if z.get("diagnosis_revised")) / len(e) if e else 0)
    gain = [D.behavioral(m, "adversarial")["acc_t1"] - D.behavioral(m, "solo")["acc_t1"] for m in MODELS]
    ax.bar(x - w / 2, rev, w, label="% diagnoses revised after critique", color=S.TEAL)
    ax.bar(x + w / 2, gain, w, label="Top-1 gain over solo (pts)", color=OI["orange"])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.legend(fontsize=8)
    ax.set_title("adversarial: diagnosis-revision rate and Top-1 gain over solo", fontsize=11)
    save(fig, 24, "adversarial_churn", "mechanism")


def fig25_redundant_ensembling():
    """APPENDIX. Redundant: any-doctor-correct vs vote vs solo."""
    fig, ax = plt.subplots(figsize=(WIDE, 2.65))
    x = np.arange(len(MODELS)); w = 0.27
    def pct(m, k):
        e = D.load_both(m, "redundant")
        v = [z.get(k) for z in e if isinstance(z.get(k), bool)]
        return 100 * sum(v) / len(v) if v else 0
    anyc = [pct(m, "oracle_is_correct") for m in MODELS]
    vote = [pct(m, "vote_selected_correct") for m in MODELS]
    solo = [D.behavioral(m, "solo")["acc_t7"] for m in MODELS]
    ax.bar(x - w, anyc, w, label="any of 2 doctors (oracle)", color=OI["green"])
    ax.bar(x, vote, w, label="vote-selected", color=OI["blue"])
    ax.bar(x + w, solo, w, label="single doctor (solo, Top-7)", color=OI["orange"])
    ax.set_xticks(x); ax.set_xticklabels(MODELS); ax.set_ylabel("%"); ax.legend(fontsize=7.5)
    ax.set_title("redundant: any-of-two vs vote-selected vs solo (Top-7)")
    save(fig, 25, "redundant_ensembling", "mechanism")


def fig26_embedding_taxonomy():
    """APPENDIX [compute]. Wrong-answer embedding-similarity distribution per architecture."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.8), sharey=True)
    for ax, m in zip(axes, MODELS):
        ef = D.embedding_failure(m)
        labs = [a for a in BASE_ORDER if a in ef]
        data = [np.clip(ef[a]["vals"], 0, 1) for a in labs]
        # bounded [0,1] data: violinplot's gaussian KDE overshoots the support, so clip the
        # rendered polygon back into range post-hoc rather than mislead with values <0 or >1.
        parts = ax.violinplot(data, showmeans=False, showextrema=False, widths=0.8)
        for pc, a in zip(parts["bodies"], labs):
            pc.set_facecolor(ARM_COLOR[a]); pc.set_alpha(0.75); pc.set_edgecolor("white"); pc.set_linewidth(0.6)
        for i, (a, vals) in enumerate(zip(labs, data), start=1):
            med = float(np.median(vals))
            ax.plot([i - 0.18, i + 0.18], [med, med], color="white", lw=2, zorder=4)
            ax.plot([i - 0.18, i + 0.18], [med, med], color=ARM_COLOR[a], lw=1, zorder=5)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(S.disps(labs), rotation=60, ha="right", fontsize=7)
        ax.set_title(m); ax.axhline(0.55, ls=":", color=S.MUTED, lw=0.8)
    axes[0].set_ylabel("best embedding similarity\n(incorrect cases)")
    sup(fig, "Best embedding similarity on wrong cases, per architecture")
    # the dotted rule carried the whole near-miss / semantic-collapse reading of this figure
    # while being unlabelled here and unmentioned in the caption. It goes under the panels
    # rather than on them: at 0.55 every in-axes position lands on top of a violin.
    fig.text(0.5, -0.13, "Dotted rule at 0.55: near-miss failures above, semantic collapse below.",
             ha="center", fontsize=7, color=S.MUTED)
    save(fig, 26, "embedding_taxonomy", "mechanism")


def fig27_ranking():
    """APPENDIX [compute]. Rank of correct dx among Top-7-hit / Top-1-miss cases."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.9), sharey=True)
    for ax, m in zip(axes, MODELS):
        rd = D.ranking_distribution(m, "solo")
        ax.bar(list(rd["hist"].keys()), list(rd["hist"].values()), color=S.TEAL)
        # two lines: the single-line form ran into the neighbouring panels' titles
        ax.set_title(f"{m}\n(Top-1 {rd['top1_hit']:.0f}% → Top-7 {rd['top7_hit']:.0f}%)", fontsize=8.5)
    axes[0].set_ylabel("# cases (solo)")
    fig.supxlabel("rank of the correct diagnosis", fontsize=10, y=0.02)
    sup(fig, "Rank of the correct diagnosis among Top-1-miss / Top-7-hit cases (solo)")
    save(fig, 27, "ranking_not_knowledge", "mechanism")


# ================================================================== Theme 7: statistics
def fig28_forest():
    """APPENDIX [compute]. Top-1 accuracy per architecture with Wilson 95% CIs, per model."""
    # The three selection routers sit below a separator. Their Top-1 rate comes from joining each
    # routed case to the architecture the router chose (D.router_load_both); they carry no Top-1
    # of their own. Diamonds mark them, matching the routing figures.
    ROUTERS = ["grid", "oracle", "random"]
    rows = list(ARM_ORDER) + ROUTERS
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.45), sharex=True)
    for ax, m in zip(axes, MODELS):
        ys = []
        for i, a in enumerate(rows):
            is_router = a in ROUTERS
            e = D.router_load_both(m, a) if is_router else D.load_both(m, a)
            k = sum(1 for z in e if z.get("Top_1 is_correct")); n = len(e)
            if not n:
                ys.append(S.disp(a))
                continue
            pt, lo, hi = D.wilson_ci(k, n)
            ax.errorbar(pt, i, xerr=[[pt - lo], [hi - pt]],
                        fmt="D" if is_router else "o",
                        color=ROUTER_COLOR[a] if is_router else ARM_COLOR[a],
                        capsize=2, ms=5.5 if is_router else 5,
                        markeredgecolor="white" if is_router else "none",
                        markeredgewidth=0.6)
            ys.append(S.disp(a))
        ax.axhline(len(ARM_ORDER) - 0.5, color=S.LINE, lw=1.0)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels(ys if ax is axes[0] else [], fontsize=8)
        ax.set_title(m); ax.invert_yaxis()
        ax.set_xticks([0, 20, 40, 60])
    # one shared x-label, on the middle panel so it sits directly under the axes rather than
    # at the bottom of the figure with a gap tight_layout cannot close
    axes[1].set_xlabel("Top-1 % (Wilson 95% CI)", fontsize=9)
    sup(fig, "Top-1 accuracy per architecture and router")
    fig.text(0.5, -0.075, "Below the rule: the three selection routers. Their Top-1 rate is the "
             "Top-1 rate of the architecture each routed case was sent to.",
             ha="center", fontsize=6.8, color=S.MUTED)
    save(fig, 28, "forest_ci", "stats")


def fig29_mcnemar():
    """APPENDIX [compute]. FDR-corrected pairwise McNemar significance, per model."""
    from statsmodels.stats.multitest import multipletests
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.65))
    for ax, m in zip(axes, MODELS):
        v = vecs(m, ARM_ORDER, key="Top_1 is_correct")
        n = len(ARM_ORDER); P = np.ones((n, n)); pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                res = D.mcnemar_paired(v[ARM_ORDER[i]], v[ARM_ORDER[j]])
                pairs.append((i, j, res["p"]))
        ps = [p for _, _, p in pairs]
        rej, padj, _, _ = multipletests(ps, alpha=0.05, method="fdr_bh")
        for (i, j, _), pa in zip(pairs, padj):
            P[i, j] = P[j, i] = pa
        logp = -np.log10(np.clip(P, 1e-6, 1))
        np.fill_diagonal(logp, np.nan)
        im = ax.imshow(logp, cmap=S.SEQ, vmin=0, vmax=4)
        for i in range(n):
            for j in range(n):
                if i != j and P[i, j] < 0.05:
                    ax.text(j, i, "*", ha="center", va="center", color="white", fontsize=9)
        ax.set_xticks(range(n)); ax.set_xticklabels(S.disps(ARM_ORDER), rotation=60, ha="right", fontsize=6)
        ax.set_yticks(range(n)); ax.set_yticklabels(S.disps(ARM_ORDER) if ax is axes[0] else [], fontsize=6)
        ax.set_title(m, fontsize=10)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="−log10 FDR p")
    sup(fig, "Paired McNemar (FDR-corrected): * = significant difference between "
         "architectures", tight=False, y=1.04)
    save(fig, 29, "mcnemar_matrix", "stats")


ALL = {1: fig01_heatmap, 2: fig02_grouped_bars, 3: fig03_topk_curves, 4: fig04_slope,
       5: fig05_routing_gap, 6: fig06_oracle_random_delta, 7: fig07_captured_fraction,
       8: fig08_router_vs_ceiling, 9: fig09_wincount, 10: fig10_phi, 11: fig11_unique_coverage,
       12: fig12_leave_one_out, 13: fig13_routable_slice, 14: fig14_compute_pareto,
       15: fig15_model_cost, 16: fig16_cost_per_correct, 17: fig17_orchestration_tax,
       18: fig18_mode_collapse, 19: fig19_modal_offmodal, 21: fig21_fallback,
       22: fig22_generate_budget, 23: fig23_dialogue_vs_acc, 24: fig24_adversarial_churn,
       25: fig25_redundant_ensembling, 26: fig26_embedding_taxonomy, 27: fig27_ranking,
       28: fig28_forest, 29: fig29_mcnemar}


def write_index():
    lines = ["# Figure index\n",
             "Untagged build — pick main vs appendix after review. "
             "`p=patient s=specialist c=critic j=judge`.\n",
             "| Fig | Theme | Slug | Caption |", "|---|---|---|---|"]
    for num in sorted(REGISTRY):
        slug, theme = REGISTRY[num]
        doc = (ALL[num].__doc__ or "").strip().split(".", 1)
        cap = doc[1].strip() if len(doc) > 1 else ""
        tag = doc[0].strip()
        lines.append(f"| F{num:02d} | {theme} | `{slug}` | {tag}: {cap} |")
    with open(os.path.join(OUT, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    want = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else sorted(ALL)
    print(f"Building {len(want)} figures -> {OUT}")
    for num in want:
        try:
            ALL[num]()
        except Exception as e:
            import traceback
            print(f"  F{num:02d} FAILED: {e}")
            traceback.print_exc()
    if set(want) == set(ALL):
        write_index()
        print("wrote figures/INDEX.md")
    print("done.")


if __name__ == "__main__":
    main()
