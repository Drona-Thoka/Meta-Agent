#!/usr/bin/env python
"""Generates PAPER_ASSETS.md: a LaTeX includegraphics skeleton + a one-line bullet manifest for
every main-text and appendix exhibit. Pulls filenames/captions from the actual built figures
(figures/INDEX.md for the F01-F29 pool; hardcoded lists for the claim exhibits, Appendix A tables,
and Appendix E diagrams, matched against what make_exhibits.py / make_appendix_a.py /
make_appendix_e.py actually produce) so every reference is accurate, not hand-transcribed.
"""
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "figures")

# ---- main-text figures (locked: A1, B1, D1, E2, I1, F1, H1 — 7 total) ----
MAIN = [
    ("A1_coverage_curve", "fig:A1", "claim1-A1",
     "Claim 1 (the hope). Greedy set-cover coverage curve: 2 architectures already reach "
     "~85-95% of the 5-arm envelope ceiling — complementarity is real but shallow."),
    ("B1_routing_table", "tab:B1", "claim2-B1",
     "Claim 2 (the letdown). Routing-vs-envelope heatmap-table (Top-7): mean arm / best arm / "
     "grid / oracle / random / ceiling, per model x dataset. Routers sit at the mean, far below ceiling."),
    ("D1_variance_partition", "fig:D1", "claim3-D1",
     "Claim 3a (why, part 1). Model-free variance partition: case difficulty explains 44-62% of "
     "correctness variance on the reasoning models vs. architecture's 1-3%."),
    ("E2_rank_bump", "fig:E2", "claim3-E2",
     "Claim 3b (why, part 2). Rank-bump chart: each arm's Top-1 rank across the 6 model x dataset "
     "cells; lines cross top-to-bottom -- no architecture is stably best."),
    ("I1_phi_matrix", "fig:I1", "claim3-I1",
     "Claim 3c (why, part 3). Pairwise phi correlation-of-correctness matrix per model; all "
     "entries positive -- architectures share blind spots rather than complementing."),
    ("F1_capability_capture", "fig:F1", "claim4-F1",
     "Claim 4a (robust, part 1). As model capability/ceiling rises (Flash-Lite -> o4-mini -> "
     "v4-pro), the answer-informed routing gain (oracle - random) falls to zero or negative."),
    ("H1_generate_deficit", "fig:H1", "claim4-H1",
     "Claim 4b (robust, part 2). LLM-generated architectures lose to solo on every model "
     "(-7 to -12 pts); design entropy (more variety) does not rescue the deficit."),
]

# ---- Appendix A: prior-paper replication + full results (incl. the E1 inversion table) ----
APP_A = [
    ("AppA_architecture_definitions", "tab:appA-defs",
     "Verbatim architecture definitions from the prior paper (Sec. 3.4): Base Case, Augmented "
     "Doctor, Doctoral Team, Minimalist, Hierarchical, Redundant, Adversarial, Dynamic."),
    ("E1_prior_vs_new_table", "tab:appA-inversion",
     "The central Appendix-A exhibit: prior Table 6 ranking (Adversarial/Dynamic best) vs. this "
     "study's 3-model ranking, side by side -- the ranking inverts. Referenced from main-text claim E2."),
    ("AppA_T6_architecture", "tab:appA-t6",
     "Full reproduction of the prior paper's Table 6 (architecture comparison, GPT-4.1, single model), "
     "all 9 columns (Top-1/3/5/7, process, info-quality)."),
    ("AppA_T1_patient_info", "tab:appA-t1",
     "Reproduction of prior Table 1: Doctor Agent accuracy under progressive patient-information access."),
    ("AppA_T2_measurement_info", "tab:appA-t2",
     "Reproduction of prior Table 2: Measurement Agent accuracy under progressive test access."),
    ("AppA_T3_doctor_patient_turns", "tab:appA-t3",
     "Reproduction of prior Table 3: doctor-patient dialogue-length ablation (5-25 turns)."),
    ("AppA_T4_doctor_specialist_turns", "tab:appA-t4",
     "Reproduction of prior Table 4: doctor-specialist consultation-length ablation (5-25 turns)."),
    ("AppA_T7_physical_demographic", "tab:appA-t7",
     "Reproduction of prior Table 7: performance disparities by physical demographic (age, gender), "
     "with parity gap and calibration error."),
    ("AppA_T8_social_demographic", "tab:appA-t8",
     "Reproduction of prior Table 8: performance disparities by social/lifestyle demographic "
     "(smoking, alcohol, drug use)."),
]
APP_A_NOTE = ("Prior Table 5 (ablated-agent comparison) is reported in prose only in "
             "`_figdata.PRIOR_TABLE5_PROSE` -- its source table in the PDF is rasterized/rotated "
             "and not machine-extractable; headline numbers (Top-1 53.5% -> 44.0%) are quoted from "
             "the paper's text.")

# ---- Appendix E: agent flow diagrams ----
APP_E = [
    ("AppE1_solo", "fig:appE1", "solo (Minimalist): Patient <-> Doctor loop -> final diagnosis."),
    ("AppE2_handoff", "fig:appE2", "handoff: Doctor -> Specialist consult -> confidence-gated switch loop."),
    ("AppE3_hierarchical", "fig:appE3", "hierarchical: Coordinator dispatches 2 parallel Workers, integrates."),
    ("AppE4_redundant", "fig:appE4", "redundant: 2 independent Doctors -> vote/tiebreak."),
    ("AppE5_adversarial", "fig:appE5", "adversarial: Doctor <-> Critic critique loop (x3 rounds)."),
    ("AppE6_adjust", "fig:appE6", "adjust: LLM Controller selects + tunes one of the 5 baselines per case."),
    ("AppE7_generate", "fig:appE7", "generate: LLM Architect proposes a pipeline; Builder repairs; graph compiled+run."),
    ("AppE8_selection", "fig:appE8", "selection family: grid (blind) / oracle (answer-informed) / random routers."),
]

# ---- Appendix C subsections, sourced from figures/INDEX.md (F01-F29) ----
APP_C_SECTIONS = [
    ("C.1 Full benchmark results", "landscape", ["F01", "F02", "F03", "F04"]),
    ("C.2 Routing / selection detail", "null", ["F05", "F06", "F07", "F08"]),
    ("C.3 Complementarity & mechanism supplement", "why", ["F09", "F10", "F11", "F12", "F13"]),
    ("C.4 Cost & compute", "cost", ["F14", "F15", "F16", "F17"]),
    ("C.5 Behavioural mechanism", "mechanism", ["F23", "F24", "F25", "F26", "F27"]),
    ("C.6 Statistics & robustness", "stats", ["F28", "F29"]),
]

# ---- Appendix D: generator analysis ----
APP_D = ["H1_generate_deficit", "F18", "F19", "F21", "F22"]  # H1 dual-listed (main + appendix ref)


def parse_index():
    rows = {}
    idx = os.path.join(FIG, "INDEX.md")
    for line in open(idx, encoding="utf-8"):
        m = re.match(r"\|\s*F(\d+)\s*\|\s*(\w+)\s*\|\s*`([^`]+)`\s*\|\s*(.+?)\s*\|", line)
        if m:
            num, theme, slug, cap = m.groups()
            tag, _, txt = cap.partition(":")
            rows[f"F{int(num):02d}"] = dict(base=f"F{int(num):02d}_{slug}", theme=theme, text=txt.strip())
    return rows


def tex_fig(base, label, caption, width="0.95"):
    return (f"\\begin{{figure}}[t]\n  \\centering\n"
            f"  \\includegraphics[width={width}\\linewidth]{{figures/{base}.pdf}}\n"
            f"  \\caption{{{caption}}}\n  \\label{{{label}}}\n\\end{{figure}}\n")


def main():
    idx = parse_index()
    out = ["# PAPER_ASSETS.md — LaTeX skeletons + figure/table manifest\n",
           "Every exhibit is a rendered PDF/PNG (built by `make_exhibits.py`, `make_appendix_a.py`, "
           "`make_appendix_e.py`, `make_figures.py`), so every LaTeX entry is an "
           "`\\includegraphics` skeleton, not a literal `tabular`. Drop a block where it goes in "
           "the manuscript; each has a stable `\\label` already wired for `\\ref{}`/`\\cref{}`. "
           "Figures live in `figures/*.pdf` (vector) — use the `.pdf`, not the `.png`, in the "
           "actual submission.\n",
           "**Colour/labelling is consistent across every exhibit** (`_figstyle.py`): Okabe-Ito "
           "arm palette, fixed arm order (solo, handoff, hierarchical, redundant, adversarial, "
           "adjust, generate), teal sequential scale for accuracy heatmaps, red-blue diverging "
           "scale for correlations/deltas.\n"]

    # ---------------- MAIN
    out.append("\n## Main paper — 7 locked figures (claims 1-4)\n")
    for base, label, tag, cap in MAIN:
        out.append(f"### `{base}`  ({tag})\n")
        out.append(f"- **Shows:** {cap}\n")
        out.append("```latex\n" + tex_fig(base, label, cap) + "```\n")

    # ---------------- APPENDIX A
    out.append("\n## Appendix A — prior-paper (Kim, Thoka et al., AgentClinic) replication + full results\n")
    out.append(f"*Note:* {APP_A_NOTE}\n")
    for base, label, cap in APP_A:
        out.append(f"### `{base}`\n- **Shows:** {cap}\n")
        out.append("```latex\n" + tex_fig(base, label, cap) + "```\n")

    # ---------------- APPENDIX B
    out.append("\n## Appendix B — Metrics\n")
    out.append("Text appendix (definitions), not figures. Source content: `STATS_METHODS.md` "
               "SS2 (Top-k / is_correct=Top-7 / LLM-judge grading) + the metric glossary already in "
               "`results_all_models.md` (info density, embedding similarity, compute proxy). "
               "Reproduce as a definition list; no `\\includegraphics` needed.\n")

    # ---------------- APPENDIX C
    out.append("\n## Appendix C — Complete results + routing-failure analysis\n")
    for sec_title, theme, nums in APP_C_SECTIONS:
        out.append(f"### {sec_title}\n")
        for num in nums:
            row = idx.get(num)
            if not row:
                continue
            base, text = row["base"], row["text"]
            label = f"fig:appC-{num.lower()}"
            out.append(f"**`{base}`** — {text}\n")
            out.append("```latex\n" + tex_fig(base, label, text) + "```\n")

    # ---------------- APPENDIX D
    out.append("\n## Appendix D — Generator analysis\n")
    for num in APP_D:
        if num.startswith("F"):
            row = idx.get(num)
            if not row:
                continue
            base, text = row["base"], row["text"]
        else:
            base, text = num, "Generated-pipeline accuracy deficit vs. solo/best, and design entropy (main-text fig. also reproduced here for appendix completeness)."
        label = f"fig:appD-{num.lower()}"
        out.append(f"**`{base}`** — {text}\n")
        out.append("```latex\n" + tex_fig(base, label, text) + "```\n")

    # ---------------- APPENDIX E
    out.append("\n## Appendix E — Agent flow diagrams\n")
    for base, label, cap in APP_E:
        out.append(f"### `{base}`\n- **Shows:** {cap}\n")
        out.append("```latex\n" + tex_fig(base, label, cap, width="0.98") + "```\n")

    # ---------------- APPENDIX F
    out.append("\n## Appendix F — Prompts\n")
    out.append("Text appendix (27 extracted prompt/method source blocks), not figures. Source: "
               "`APPENDIX_F_PROMPTS.md` (generated by `extract_prompts.py` via AST from the runner "
               "code — source text, not evaluated f-strings). Reproduce each `### heading` as a "
               "LaTeX subsection with the prompt in a `verbatim`/`lstlisting` block, e.g.:\n")
    out.append("```latex\n\\subsection{PatientAgent.system\\_prompt}\n"
               "\\begin{lstlisting}[language=Python]\n% paste the block from APPENDIX_F_PROMPTS.md\n"
               "\\end{lstlisting}\n```\n")

    # ---------------- APPENDIX G
    out.append("\n## Appendix G — Code specs (if time allows)\n")
    out.append("Text appendix, no figures required. Suggested content: repo module map — "
               "`_figdata.py` (data layer: loaders, alignment, stats), `_figstyle.py` (journal style "
               "+ `heatmap_table()`), `make_exhibits.py` (main claim figures), `make_appendix_a.py` "
               "/ `make_appendix_e.py` (Appendix A/E builders), `make_figures.py` (F01-F29 pool), "
               "`extract_prompts.py` (Appendix F). Reproducibility: model IDs/tiers, dataset sizes "
               "(MedQA 214, NEJM-Ext 120), seed policy for bootstrap/permutation tests (seed=0).\n")

    text = "\n".join(out)
    with open(os.path.join(ROOT, "PAPER_ASSETS.md"), "w", encoding="utf-8") as f:
        f.write(text)
    n_fig = text.count("\\begin{figure}")
    print(f"wrote PAPER_ASSETS.md ({len(text)} chars, {n_fig} LaTeX figure blocks)")


if __name__ == "__main__":
    main()
