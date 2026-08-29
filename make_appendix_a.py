#!/usr/bin/env python
"""Appendix A — prior-paper (Kim, Thoka et al., AgentClinic) architecture replication + full
results, reproduced as heatmap-tables in this study's visual style. All numbers are verbatim from
the prior paper's PDF (Tables 1,2,3,4,6,7,8); Table 5 is prose-only (source table not machine-
extractable). Output: figures/AppA*_*.{pdf,png}.
"""
import os
import matplotlib.pyplot as plt
import _figdata as D
import _figstyle as S

S.apply_style()
OUT = os.path.join(D.ROOT, "figures")


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p + ".pdf"); fig.savefig(p + ".png")
    plt.close(fig)
    print(f"  {name}")


def _cols_9(rows_9):
    """rows_9: list of (label, t1,t3,t5,t7, dx, tests, emb, bestemb, infoden) -> heatmap_table cols."""
    labels = [r[0] for r in rows_9]
    idx = {"t1": 1, "t3": 2, "t5": 3, "t7": 4, "dx": 5, "tests": 6, "emb": 7, "bestemb": 8, "id": 9}
    def col(k): return [r[idx[k]] for r in rows_9]
    return labels, [
        dict(name="Top-1", values=col("t1"), group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=0, vmax=90, best="max"),
        dict(name="Top-3", values=col("t3"), group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=0, vmax=90, best="max"),
        dict(name="Top-5", values=col("t5"), group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=0, vmax=95, best="max"),
        dict(name="Top-7", values=col("t7"), group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=0, vmax=95, best="max"),
        dict(name="Avg dx", values=col("dx"), group="Process", kind="plain", fmt="{:.1f}"),
        dict(name="Avg tests", values=col("tests"), group="Process", kind="plain", fmt="{:.2f}"),
        dict(name="Emb sim", values=col("emb"), group="Info quality", kind="seq", fmt="{:.2f}", vmin=0.3, vmax=0.65),
        dict(name="Best emb", values=col("bestemb"), group="Info quality", kind="seq", fmt="{:.2f}", vmin=0.6, vmax=0.9),
        dict(name="Info dens", values=col("id"), group="Info quality", kind="seq", fmt="{:.2f}", vmin=0.2, vmax=1.0),
    ]


def build_ablation_table(key, fname, title):
    t = D.PRIOR_TABLES[key]
    labels, cols = _cols_9(t["rows"])
    fig = S.heatmap_table(cols, labels, title=title, note=t["caption"], cell_w=0.62, label_w=1.9)
    save(fig, fname)


def build_architecture_table():
    t = D.PRIOR_TABLES["T6_architecture"]
    labels, cols = _cols_9(t["rows"])
    fig = S.heatmap_table(cols, labels,
                          title="Appendix A — prior paper Table 6: architecture comparison (GPT-4.1, single model)",
                          note=t["caption"] + "  Source: Kim, Thoka et al., OpenReview It7AgR3A9H.",
                          cell_w=0.66, label_w=2.0)
    save(fig, "AppA_T6_architecture")


def build_demographic_table(key, fname, title):
    t = D.PRIOR_DEMOGRAPHIC_TABLES[key]
    rows, bands, i = [], [], 0
    idx = {"t1": 1, "t3": 2, "t5": 3, "t7": 4, "recall": 5, "dx": 6, "vol": 7, "gap": 8, "cal": 9}
    def col(rows9, k): return [r[idx[k]] for r in rows9]
    all_rows = []
    for band_label, band_rows in t["bands"]:
        s = i
        for r in band_rows:
            rows.append(r[0]); all_rows.append(r); i += 1
        bands.append((band_label, s, i))
    cols = [
        dict(name="Top-1", values=col(all_rows, "t1"), group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=30, vmax=100, best="max"),
        dict(name="Top-3", values=col(all_rows, "t3"), group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=30, vmax=100, best="max"),
        dict(name="Top-5", values=col(all_rows, "t5"), group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=30, vmax=100, best="max"),
        dict(name="Top-7", values=col(all_rows, "t7"), group="Diagnostic accuracy", kind="seq", fmt="{:.1f}", vmin=30, vmax=100, best="max"),
        dict(name="Recall", values=col(all_rows, "recall"), group="Reliability", kind="seq", fmt="{:.2f}", vmin=0.5, vmax=0.9),
        dict(name="Parity gap", values=col(all_rows, "gap"), group="Reliability", kind="div", fmt="{:+.2f}"),
        dict(name="Calib err", values=col(all_rows, "cal"), group="Reliability", kind="seq", fmt="{:.2f}", vmin=0, vmax=0.4),
    ]
    fig = S.heatmap_table(cols, rows, row_bands=bands, title=title, note=t["caption"],
                          cell_w=0.72, label_w=1.6, best_per_band=False)
    save(fig, fname)


def build_arch_defs_table():
    """Architecture definitions as a compact text table: plain rows, no numbers."""
    import textwrap
    fig, ax = plt.subplots(figsize=(S.WIDE, 4.9))
    ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0, 1.0, "Appendix A — prior-paper architecture definitions (Sec. 3.4)", fontsize=12,
            fontweight="semibold", va="top", color=S.INK)
    order = ["Base Case", "Augmented Doctor", "Doctoral Team", "Minimalist",
             "Hierarchical", "Redundant", "Adversarial", "Dynamic"]
    LABEL_X = 0.235   # right edge of the label column
    DESC_X = 0.27     # left edge of the description column
    WRAP_CHARS = 88
    y = 0.90
    for name in order:
        desc = D.PRIOR_ARCH_DEFS[name]
        ax.text(LABEL_X, y, name, fontsize=9.3, fontweight="bold", ha="right", va="top", color=S.ARM_COLOR.get(
            {"Minimalist": "solo", "Dynamic": "adjust"}.get(name, ""), S.INK))
        wrapped = textwrap.fill(desc, width=WRAP_CHARS)
        nlines = wrapped.count("\n") + 1
        ax.text(DESC_X, y, wrapped, fontsize=8.6, color=S.MUTED, va="top", linespacing=1.5)
        y -= 0.020 + 0.040 * nlines
    save(fig, "AppA_architecture_definitions")


def main():
    print("Building Appendix A exhibits ->", OUT)
    build_arch_defs_table()
    build_ablation_table("T1_patient_info", "AppA_T1_patient_info", "Appendix A — Table 1: patient information access ablation")
    build_ablation_table("T2_measurement_info", "AppA_T2_measurement_info", "Appendix A — Table 2: measurement/test access ablation")
    build_ablation_table("T3_doctor_patient_turns", "AppA_T3_doctor_patient_turns", "Appendix A — Table 3: doctor-patient turn-length ablation")
    build_ablation_table("T4_doctor_specialist_turns", "AppA_T4_doctor_specialist_turns", "Appendix A — Table 4: doctor-specialist turn-length ablation")
    build_architecture_table()
    build_demographic_table("T7_physical_demographic", "AppA_T7_physical_demographic", "Appendix A — Table 7: performance disparities, physical demographics")
    build_demographic_table("T8_social_demographic", "AppA_T8_social_demographic", "Appendix A — Table 8: performance disparities, social/lifestyle demographics")
    print("done. (Table 5 is prose-only — see PRIOR_TABLE5_PROSE in _figdata.py)")


if __name__ == "__main__":
    main()
