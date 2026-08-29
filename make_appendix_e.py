#!/usr/bin/env python
"""Appendix E — agent flow diagrams, one per architecture + the selection mechanism.

A small box/arrow DSL keeps all 8 diagrams visually consistent: node color encodes agent TYPE
(not architecture), so a reader learns "blue = Doctor, grey = Patient, orange = Specialist,
purple = Critic, vermillion = Coordinator/Judge, black = Controller/Architect" once and it holds
across every diagram. Output: figures/AppE*_*.{pdf,png}.
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import _figdata as D
import _figstyle as S

S.apply_style()
OUT = os.path.join(D.ROOT, "figures")

# agent-type palette (consistent meaning across every diagram in this appendix)
TYPE_COLOR = {
    "patient": "#8090a0", "doctor": S.OI["blue"], "specialist": S.OI["orange"],
    "critic": S.OI["purple"], "coordinator": S.OI["vermillion"], "worker": S.OI["blue"],
    "judge": S.OI["vermillion"], "controller": "#111111", "architect": "#111111",
    "measurement": "#5aa9a3", "router": "#111111",
}


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p + ".pdf"); fig.savefig(p + ".png")
    plt.close(fig)
    print(f"  {name}")


YTOP = 4.3           # fixed canvas height in data units for every diagram (keeps title fixed)
TITLE_Y = 4.12
SUBTITLE_Y = 3.76
CONTENT_TOP = 3.15   # max top edge for any box that has NO self-loop above it
LOOP_TOP = 2.75       # max top edge for any box that DOES have a self-loop above it


def new_canvas(w=S.WIDE, h=2.9, xlim=10):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xlim); ax.set_ylim(0, YTOP); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, label, kind, fontsize=8.2, sub=None):
    color = TYPE_COLOR.get(kind, "#999999")
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor="white", linewidth=1.2, alpha=0.92, zorder=3))
    ax.text(x + w / 2, y + h / 2 + (0.11 if sub else 0), label, ha="center", va="center",
            fontsize=fontsize, color="white", fontweight="bold", zorder=4)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.17, sub, ha="center", va="center",
                fontsize=fontsize - 2.0, color="white", zorder=4, alpha=0.92, style="italic")
    return (x, y, w, h)


def arrow(ax, b1, b2, label=None, side="top", color=S.MUTED, lw=1.3, rad=0.0):
    x1, y1, w1, h1 = b1; x2, y2, w2, h2 = b2
    p1 = (x1 + w1, y1 + h1 / 2) if x2 >= x1 else (x1, y1 + h1 / 2)
    p2 = (x2, y2 + h2 / 2) if x2 >= x1 else (x2 + w2, y2 + h2 / 2)
    fa = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                         connectionstyle=f"arc3,rad={rad}", zorder=2)
    ax.add_patch(fa)
    if label:
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + (0.14 if rad == 0 else 0.28 * (1 if rad > 0 else -1))
        ax.text(mx, my, label, ha="center", va="bottom" if rad >= 0 else "top",
                fontsize=6.8, color=S.MUTED, style="italic")


def self_loop(ax, b, label, above=True):
    x, y, w, h = b
    cx = x + w / 2
    ytop = y + h + 0.06 if above else y - 0.06
    yarc = ytop + (0.42 if above else -0.42)
    fa = FancyArrowPatch((cx - w * 0.30, ytop), (cx + w * 0.30, ytop), connectionstyle=f"arc3,rad={-0.9 if above else 0.9}",
                         arrowstyle="-|>", mutation_scale=8, color=S.MUTED, lw=1.1, zorder=2)
    ax.add_patch(fa)
    ax.text(cx, yarc + (0.06 if above else -0.06), label, ha="center",
            va="bottom" if above else "top", fontsize=6.8, color=S.MUTED, style="italic")


def title(ax, text, subtitle=None):
    ax.text(0, TITLE_Y, text, fontsize=11.5, fontweight="semibold", color=S.INK, va="top")
    if subtitle:
        ax.text(0, SUBTITLE_Y, subtitle, fontsize=8.2, color=S.MUTED, va="top")


LEGEND_ORDER = [("patient", "Patient"), ("doctor", "Doctor"), ("specialist", "Specialist"),
                ("critic", "Critic"), ("coordinator", "Coordinator/Judge"),
                ("controller", "Controller/Architect"), ("measurement", "Measurement")]


def legend_strip(fig):
    from matplotlib.patches import Patch as MPatch
    handles = [MPatch(color=TYPE_COLOR[k], label=lab) for k, lab in LEGEND_ORDER]
    fig.legend(handles=handles, ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.02),
              frameon=False)


# ---------------------------------------------------------------- diagrams
def d_solo():
    fig, ax = new_canvas(h=2.6)
    title(ax, "solo (Minimalist) — a single doctor, no consultation", "Doctor Agent only; interview -> final diagnosis. Caps: 20 patient turns.")
    p = box(ax, 0.3, 1.0, 1.7, 1.0, "Patient", "patient")
    d = box(ax, 3.2, 1.0, 1.9, 1.0, "Doctor", "doctor")
    j = box(ax, 7.2, 1.0, 2.3, 1.0, "Final\nDiagnosis (Top-7)", "coordinator")
    arrow(ax, p, d, "interview reply")
    arrow(ax, d, p, "question", rad=-0.35)
    self_loop(ax, d, "x20 patient turns")
    arrow(ax, d, j, "ranked differential")
    save(fig, "AppE1_solo")


def d_handoff():
    fig, ax = new_canvas(h=3.1)
    title(ax, "handoff — specialist consultation with confidence-gated switching",
          "Doctor interviews, consults a Specialist, may switch to a new Doctor if confidence < threshold.\nCaps: SWITCH_CAP re-assignments x 20 turns/doctor.")
    y = 1.65; h = 0.85
    p = box(ax, 0.15, y, 1.5, h, "Patient", "patient")
    d = box(ax, 2.05, y, 1.7, h, "Doctor", "doctor")
    sp = box(ax, 4.15, y, 1.9, h, "Specialist", "specialist")
    conf = box(ax, 6.45, y, 1.7, h, "Confidence\ncheck", "coordinator")
    j = box(ax, 8.55, y, 1.35, h, "Final\ndiagnosis", "coordinator")
    arrow(ax, p, d, "interview")
    self_loop(ax, d, "x20 turns")
    arrow(ax, d, sp, "consult")
    self_loop(ax, sp, "x consult turns")
    arrow(ax, sp, conf, "")
    arrow(ax, conf, j, "confident")
    fa = FancyArrowPatch((conf[0] + conf[2] / 2, conf[1]), (d[0] + d[2] / 2, d[1]),
                         connectionstyle="arc3,rad=0.3", arrowstyle="-|>", mutation_scale=9,
                         color=S.OI["vermillion"], lw=1.3, zorder=2)
    ax.add_patch(fa)
    ax.text((conf[0] + d[0]) / 2 + 0.9, y - 0.55, "not confident -> new Doctor (x SWITCH_CAP)",
            ha="center", fontsize=6.8, color=S.OI["vermillion"], style="italic")
    save(fig, "AppE2_handoff")


def d_hierarchical():
    fig, ax = new_canvas(h=3.1)
    title(ax, "hierarchical — coordinator + 2 parallel workers",
          "Coordinator dispatches to two independent Worker doctors, each with a full patient interview,\nthen integrates their rationales into one diagnosis. Loop count shown inside each worker box.")
    coord = box(ax, 4.1, 2.15, 2.1, 0.75, "Coordinator", "coordinator")
    p1 = box(ax, 0.2, 1.25, 1.4, 0.8, "Patient", "patient")
    w1 = box(ax, 2.0, 1.25, 1.7, 0.8, "Worker 1", "worker", sub="x20 patient turns")
    p2 = box(ax, 0.2, 0.25, 1.4, 0.8, "Patient", "patient")
    w2 = box(ax, 2.0, 0.25, 1.7, 0.8, "Worker 2", "worker", sub="x20 patient turns")
    j = box(ax, 7.7, 1.25, 2.1, 0.8, "Final diagnosis\n(integrated)", "coordinator")
    arrow(ax, w1, p1, rad=0.18); arrow(ax, p1, w1, rad=0.18)
    arrow(ax, w2, p2, rad=-0.18); arrow(ax, p2, w2, rad=-0.18)
    fa1 = FancyArrowPatch((coord[0] + 0.25, coord[1]), (w1[0] + w1[2] - 0.25, w1[1] + w1[3]),
                          connectionstyle="arc3,rad=-0.25", arrowstyle="-|>", mutation_scale=8, color=S.MUTED, lw=1.1)
    fa2 = FancyArrowPatch((coord[0] + 0.25, coord[1]), (w2[0] + w2[2] - 0.25, w2[1] + w2[3]),
                          connectionstyle="arc3,rad=-0.4", arrowstyle="-|>", mutation_scale=8, color=S.MUTED, lw=1.1)
    ax.add_patch(fa1); ax.add_patch(fa2)
    fa3 = FancyArrowPatch((w1[0] + w1[2], w1[1] + w1[3] / 2), (j[0], j[1] + j[3] / 2 + 0.3),
                          connectionstyle="arc3,rad=-0.15", arrowstyle="-|>", mutation_scale=9, color=S.MUTED, lw=1.3)
    fa4 = FancyArrowPatch((w2[0] + w2[2], w2[1] + w2[3] / 2), (j[0], j[1] + j[3] / 2 - 0.3),
                          connectionstyle="arc3,rad=0.15", arrowstyle="-|>", mutation_scale=9, color=S.MUTED, lw=1.3)
    ax.add_patch(fa3); ax.add_patch(fa4)
    save(fig, "AppE3_hierarchical")


def d_redundant():
    fig, ax = new_canvas(h=3.0)
    title(ax, "redundant — 2 independent doctors, vote",
          "Two doctors run the full interview+diagnosis independently; final diagnosis via consensus voting (tiebreak if needed).")
    p1 = box(ax, 0.2, 2.1, 1.4, 0.8, "Patient", "patient")
    d1 = box(ax, 2.0, 2.1, 1.7, 0.8, "Doctor A", "doctor", sub="x20 turns")
    p2 = box(ax, 0.2, 0.7, 1.4, 0.8, "Patient", "patient")
    d2 = box(ax, 2.0, 0.7, 1.7, 0.8, "Doctor B", "doctor", sub="x20 turns")
    vote = box(ax, 5.5, 1.4, 1.8, 0.8, "Vote /\nTiebreak", "coordinator")
    j = box(ax, 8.0, 1.4, 1.7, 0.8, "Final diagnosis", "coordinator")
    arrow(ax, p1, d1, "", rad=0.3); arrow(ax, d1, p1, "", rad=0.3)
    arrow(ax, p2, d2, "", rad=-0.3); arrow(ax, d2, p2, "", rad=-0.3)
    arrow(ax, d1, vote, "", rad=-0.2)
    arrow(ax, d2, vote, "", rad=0.2)
    arrow(ax, vote, j, "")
    save(fig, "AppE4_redundant")


def d_adversarial():
    fig, ax = new_canvas(h=3.0)
    title(ax, "adversarial — self-critique loop",
          "Doctor interviews, proposes a diagnosis, a Critic attacks the reasoning, Doctor revises.\nCaps: 10 patient turns, 3 critic rounds.")
    p = box(ax, 0.2, 1.8, 1.4, 0.8, "Patient", "patient")
    d = box(ax, 2.0, 1.8, 1.7, 0.8, "Doctor", "doctor")
    c = box(ax, 4.3, 0.35, 1.9, 0.8, "Critic", "critic")
    j = box(ax, 7.1, 1.8, 1.9, 0.8, "Final diagnosis", "coordinator")
    arrow(ax, p, d, "", rad=0.3); arrow(ax, d, p, "interview", rad=0.3)
    self_loop(ax, d, "x10 turns")
    fa1 = FancyArrowPatch((d[0] + d[2] / 2, d[1]), (c[0] + c[2] / 2, c[1] + c[3]),
                          connectionstyle="arc3,rad=-0.2", arrowstyle="-|>", mutation_scale=9, color=S.MUTED, lw=1.2)
    fa2 = FancyArrowPatch((c[0] + c[2] / 2, c[1] + c[3]), (d[0] + d[2] / 2 + 0.4, d[1]),
                          connectionstyle="arc3,rad=-0.5", arrowstyle="-|>", mutation_scale=9, color=S.OI["purple"], lw=1.2)
    ax.add_patch(fa1); ax.add_patch(fa2)
    ax.text(3.15, 1.15, "critique (x3 rounds)", ha="center", fontsize=6.8, color=S.OI["purple"], style="italic")
    arrow(ax, d, j, "revised diagnosis")
    save(fig, "AppE5_adversarial")


def d_adjust():
    fig, ax = new_canvas(h=2.6)
    title(ax, "reconfiguration — LLM controller: select + tune a baseline per case",
          "Reads the case, picks ONE of the 5 hand-written architectures, tunes its hyperparameters\n(turn caps, switch caps, confidence thresholds) within fixed ranges, then dispatches. Distinct\nfrom the prior paper's role-swap 'Dynamic' architecture.")
    y = 0.75
    case = box(ax, 0.2, y, 1.5, 1.0, "Case", "patient")
    ctrl = box(ax, 2.3, y, 2.4, 1.0, "LLM Controller\n(select + tune)", "controller", fontsize=7.6)
    arch = box(ax, 5.6, y, 2.5, 1.0, "Chosen baseline\n(w/ tuned params)", "coordinator", fontsize=7.6)
    j = box(ax, 8.6, y, 1.2, 1.0, "Final\ndiagnosis", "coordinator")
    arrow(ax, case, ctrl, "")
    arrow(ax, ctrl, arch, "arch + params")
    arrow(ax, arch, j, "")
    save(fig, "AppE6_adjust")


def d_generate():
    fig, ax = new_canvas(h=2.9)
    title(ax, "generating — LLM architect designs a pipeline per case",
          "An LLM Architect emits a node graph (patient/specialist/critic/judge); a deterministic Builder\nrepairs it against invariants and a cost ceiling; the graph is compiled and run.")
    y = 1.55
    case = box(ax, 0.1, y, 1.2, 0.8, "Case", "patient")
    arch = box(ax, 1.5, y, 1.65, 0.8, "LLM\nArchitect", "architect", fontsize=8.0)
    build = box(ax, 3.35, y, 1.85, 0.8, "Builder\n(validate+repair)", "controller", fontsize=7.2)
    graph = box(ax, 5.4, y, 1.85, 0.8, "Compiled\ngraph", "coordinator", fontsize=8.2)
    j = box(ax, 7.45, y, 1.6, 0.8, "Final diagnosis", "coordinator")
    arrow(ax, case, arch)
    arrow(ax, arch, build, "proposed\npipeline")
    arrow(ax, build, graph, "repaired\npipeline")
    arrow(ax, graph, j)
    ax.text(0.1, y - 0.35, "node types: patient · specialist · critic · judge     |     "
            "utterance budget <= handoff's worst case", fontsize=7.0, color=S.MUTED, style="italic", va="top")
    save(fig, "AppE7_generate")


def d_selection():
    fig, ax = new_canvas(h=3.1)
    title(ax, "selection routers — dynamic / oracle / random",
          "solo, handoff, hierarchical, redundant and adversarial are pre-run for a case;\na router picks whose diagnosis to report.\nDynamic = case features only (no answer). Oracle = sees ground truth. Random = uniform.")
    arms = box(ax, 0.15, 1.2, 2.5, 0.8, "5 pre-run static" + chr(10) + "architectures", "coordinator", fontsize=8.0)
    grid = box(ax, 3.1, 2.15, 2.0, 0.65, "Dynamic router\n(blind)", "router", fontsize=7.0)
    orac = box(ax, 3.1, 1.3, 2.0, 0.65, "Oracle router\n(sees answer)", "router", fontsize=7.0)
    rand = box(ax, 3.1, 0.45, 2.0, 0.65, "Random router", "router", fontsize=7.0)
    j = box(ax, 5.7, 1.3, 2.0, 0.8, "Reported\ndiagnosis", "coordinator", fontsize=8)
    for r in (grid, orac, rand):
        arrow(ax, arms, r, "")
        arrow(ax, r, j, "")
    save(fig, "AppE8_selection")


def main():
    print("Building Appendix E flow diagrams ->", OUT)
    for fn in (d_solo, d_handoff, d_hierarchical, d_redundant, d_adversarial, d_adjust, d_generate, d_selection):
        fn()
    print("done.")


if __name__ == "__main__":
    main()
