#!/usr/bin/env python
"""Native LaTeX result tables for Appendix B (static architectures) and Appendix C (routing).

Emits booktabs tables in the same visual system as the main paper's Section 4.1 table: the same
column groups, the same teal row shading keyed to Top-1 rank, and tabular* so the table fills the
text width by widening column gaps rather than magnifying the glyphs.

One table per model x dataset cell, six per appendix. Writes tables/appB_static.tex and
tables/appC_routing.tex for \\input, plus a combined dump to stdout.

Run:  python make_tables.py
"""
import os
import numpy as np

import _figdata as D

ROOT = D.ROOT
OUT = os.path.join(ROOT, "tables")
os.makedirs(OUT, exist_ok=True)

STATIC = [d for d, _ in D.BASE_ARMS]
DS_LABEL = {"MedQA": "MedQA", "NEJM_Ext": "NEJM-AI Extended"}
# shading by Top-1 rank within the cell, strongest first -- matches the Section 4.1 table's
# "row shading = Top-1 accuracy tier" convention
SHADE = [50, 35, 22, 12, 5, 5, 5, 5]


def fmt(v, nd=2):
    return "--" if v is None else f"{v:.{nd}f}"


def _shade_by_rank(values):
    """Map each row to a shading level by its rank on the first column (higher = darker)."""
    order = sorted(range(len(values)), key=lambda i: (values[i] is None, -(values[i] or 0)))
    out = [0] * len(values)
    for rank, i in enumerate(order):
        out[i] = SHADE[min(rank, len(SHADE) - 1)]
    return out


HEADER = r"""    \toprule
    & \multicolumn{4}{c}{Diagnostic accuracy} & Process & \multicolumn{3}{c}{Efficiency / information quality} \\
    \cmidrule(lr){2-5} \cmidrule(lr){6-6} \cmidrule(lr){7-9}
    Architecture & Top-1(\%) & Top-3(\%) & Top-5(\%) & Top-7(\%) & Avg tests & Avg emb & Avg best emb & Avg info den \\
    \midrule"""


def _table(caption, label, rows, note=None):
    """rows: list of (name, shade, cells), or the literal "MIDRULE" for a rule.

    shade=None leaves the row unshaded, which is how the reference rows are distinguished from
    the architectures they are being compared against."""
    lines = []
    for r in rows:
        if r == "MIDRULE":
            lines.append(r"    \midrule")
            continue
        name, sh, cells = r
        tint = f"\\rowcolor{{tealrow!{sh}}} " if sh else ""
        lines.append(f"    {tint}{name} & " + " & ".join(cells) + r" \\")
    body = "\n".join(lines)
    note_tex = f"\n  \\vspace{{2pt}}\n  {{\\footnotesize {note}}}" if note else ""
    return f"""\\begin{{table}}[H]
  \\centering
  \\caption{{{caption}}}
  \\label{{{label}}}
  \\small
  \\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}lcccccccc@{{}}}}
{HEADER}
{body}
    \\bottomrule
  \\end{{tabular*}}{note_tex}
\\end{{table}}
"""


# ------------------------------------------------------------------ Appendix B: static
def static_tables():
    out = []
    for m, _, _ in D.MODELS:
        for ds, n in D.DSETS:
            t1s = [(D.topk_row(m, a, ds) or {}).get("t1") for a in STATIC]
            shades = _shade_by_rank(t1s)
            rows = []
            for a, sh in zip(STATIC, shades):
                tk = D.topk_row(m, a, ds) or {}
                b = D.behavioral(m, a, ds) or {}
                rows.append((f"\\texttt{{{a}}}", sh, [
                    fmt(tk.get("t1")), fmt(tk.get("t3")), fmt(tk.get("t5")), fmt(tk.get("t7")),
                    fmt(b.get("tests"), 2), fmt(b.get("mean_sim"), 4),
                    fmt(b.get("best_sim"), 4), fmt(b.get("info_density"), 4)]))
            out.append(_table(
                caption=f"Static architectures on {m}, {DS_LABEL[ds]} ($n={n}$). "
                        f"Row shading = Top-1 accuracy tier within this cell. "
                        f"Avg tests is unavailable for \\texttt{{solo}}, which has no Measurement Agent.",
                label=f"tab:appB-{m.lower().replace('-', '')}-{ds.lower().replace('_', '')}",
                rows=rows))
    return out


# ------------------------------------------------------------------ Appendix C: routing
ROUTING = [("grid", "dynamic"), ("adjust", "reconfiguration"), ("generate", "generating")]


def routing_tables():
    out = []
    for m, _, _ in D.MODELS:
        for ds, n in D.DSETS:
            sel = {k: (D.selection(m, k).get(ds) or {}) for k in ("grid", "oracle", "random")}

            # gather the five routing rows first so they can be shaded by Top-7 rank, the same
            # convention Appendix B uses on Top-1
            def cells(tk, b):
                return [fmt(tk.get("t1")), fmt(tk.get("t3")), fmt(tk.get("t5")), fmt(tk.get("t7")),
                        fmt(b.get("tests"), 2), fmt(b.get("mean_sim"), 4),
                        fmt(b.get("best_sim"), 4), fmt(b.get("info_density"), 4)]

            spec = []
            # the selection routers carry only a top-level correctness flag in their own logs,
            # but every other metric is recoverable by joining each routed case to the
            # architecture the router picked -- see D.router_entries
            for key, disp in (("grid", "dynamic"),):
                tk = D.router_topk(m, key, ds) or {}
                b = D.router_behavioral(m, key, ds) or {}
                spec.append((disp, tk.get("t7"), cells(tk, b)))
            for key, disp in (("adjust", "reconfiguration"), ("generate", "generating")):
                tk = D.topk_row(m, key, ds) or {}
                b = D.behavioral(m, key, ds) or {}
                spec.append((disp, tk.get("t7"), cells(tk, b)))
            for key in ("oracle", "random"):
                tk = D.router_topk(m, key, ds) or {}
                b = D.router_behavioral(m, key, ds) or {}
                spec.append((key, tk.get("t7"), cells(tk, b)))
            shades = _shade_by_rank([v for _, v, _ in spec])
            rows = [(f"\\texttt{{{d}}}", sh, cells) for (d, _, cells), sh in zip(spec, shades)]

            # reference rows from the five static architectures in the same cell
            statk = {k: [(D.topk_row(m, a, ds) or {}).get(k) for a in STATIC]
                     for k in ("t1", "t3", "t5", "t7")}
            statb = {k: [(D.behavioral(m, a, ds) or {}).get(k) for a in STATIC]
                     for k in ("tests", "mean_sim", "best_sim", "info_density")}
            mean_cells = [fmt(float(np.mean([v for v in statk[k] if v is not None])))
                          for k in ("t1", "t3", "t5", "t7")]
            mean_cells += [fmt(float(np.mean([v for v in statb[k] if v is not None])),
                               2 if k == "tests" else 4)
                           for k in ("tests", "mean_sim", "best_sim", "info_density")]
            best_cells = [fmt(max(v for v in statk[k] if v is not None))
                          for k in ("t1", "t3", "t5", "t7")] + ["--"] * 4
            limit = sel["oracle"].get("ceil") or sel["random"].get("ceil")
            rows.append("MIDRULE")
            rows.append(("mean static", None, mean_cells))
            rows.append(("best static", None, best_cells))
            rows.append(("routing limit", None,
                         ["--", "--", "--", fmt(limit), "--", "--", "--", "--"]))

            out.append(_table(
                caption=f"Routing architectures on {m}, {DS_LABEL[ds]} ($n={n}$). "
                        f"\\texttt{{mean static}} and \\texttt{{best static}} are the mean and "
                        f"per-column maximum over the five static architectures of "
                        f"Appendix~\\ref{{appendix:B}} in the same cell; \\texttt{{routing limit}} "
                        f"is the case-wise theoretical limit.",
                label=f"tab:appC-{m.lower().replace('-', '')}-{ds.lower().replace('_', '')}",
                note=r"The selection routers' own logs record only which architecture was "
                     r"chosen and whether the result was correct. Their remaining columns are "
                     r"recovered by joining each routed case to the architecture the router "
                     r"selected; the join reproduces each router's recorded correctness exactly. "
                     r"\texttt{best static} is a per-column maximum, so its columns need not come "
                     r"from one architecture.",
                rows=rows))
    return out


# ------------------------------------------------------------------ prior-paper replication
def prior_table6():
    t = D.PRIOR_TABLES["T6_architecture"]
    rows = []
    t1s = [r[1] for r in t["rows"]]
    shades = _shade_by_rank(t1s)
    for r, sh in zip(t["rows"], shades):
        name = r[0]
        # (name, t1, t3, t5, t7, avg_dx, avg_tests, avg_emb, avg_best_emb, avg_info_den)
        rows.append((f"\\texttt{{{name}}}", sh,
                     [fmt(r[1]), fmt(r[2]), fmt(r[3]), fmt(r[4]),
                      fmt(r[6], 2), fmt(r[7], 4), fmt(r[8], 4), fmt(r[9], 4)]))
    return _table(
        caption=r"Reproduction of the prior study's Table 6 \citep{liu2025multiarc}: architecture "
                r"comparison on a single model (GPT-4.1, MedQA, $n=150$), in the column format used "
                r"throughout this appendix. \texttt{Dynamic} is this study's \texttt{handoff} and "
                r"\texttt{Minimalist} (our \texttt{solo}) is not among the architectures the prior "
                r"study compared here.",
        label="tab:appB-prior-t6",
        rows=rows,
        note=r"The prior study's `Avg dx considered' column is omitted: our Doctor Agent always "
             r"returns exactly Top-$K$=7 diagnoses, so it is not a free variable here.")


def main():
    b = [prior_table6()] + static_tables()
    c = routing_tables()
    for name, blocks in (("appB_static.tex", b), ("appC_routing.tex", c)):
        p = os.path.join(OUT, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(blocks))
        print(f"  wrote {p}  ({len(blocks)} tables)")


if __name__ == "__main__":
    main()
