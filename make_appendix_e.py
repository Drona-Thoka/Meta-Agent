#!/usr/bin/env python
"""Appendix E — agent flow diagrams, one per architecture + the selection mechanism.

A small box/arrow DSL keeps all 8 diagrams visually consistent: node color encodes agent TYPE
(not architecture), so a reader learns "blue = Doctor, grey = Patient, orange = Specialist,
purple = Critic, vermillion = Coordinator/Judge, black = Controller/Architect" once and it holds
across every diagram. Output: figures/AppE*_*.{pdf,png}.

Three rules make the set consistent, and every diagram goes through them rather than
hand-placing coordinates:

  1. Square units. The canvas is always 10 x-units wide; the figure height is derived from the
     y-span so one x-unit and one y-unit are the same physical size in every diagram. A box
     declared h=0.8 is therefore the same height everywhere, and an offset given in data units
     means the same thing everywhere.
  2. Boxes size to their text. box() grows the requested width to whatever the label needs at
     its font size, so a label can never spill outside its box.
  3. Edge labels sit below the row and loop labels above it, offset in *points*, never in data
     units. Nothing is placed at an arrow's midpoint, which is at box mid-height and therefore
     lands inside the boxes when two nodes are close together.
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patheffects as pe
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

XSPAN = 10.0                      # every canvas is 10 x-units wide
U_PER_PT = XSPAN / (S.WIDE * 72)  # data units per typographic point, with square units
HALO = [pe.withStroke(linewidth=2.4, foreground="white")]

TITLE_FS, SUB_FS, LABEL_FS = 11.5, 8.0, 6.8


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p + ".pdf"); fig.savefig(p + ".png")
    plt.close(fig)
    print(f"  {name}")


def _text_w(label, fontsize, bold=True):
    """Width of the widest line, in data units. DejaVu Sans advance widths average ~0.68 em
    bold and ~0.58 em regular; this is the check that stops a label overflowing its box."""
    per_char = (0.68 if bold else 0.58) * fontsize * U_PER_PT
    return max(len(line) for line in label.split("\n")) * per_char


def canvas(content_h, sub_lines=1):
    """Canvas with a title band sized to the subtitle, and square data units."""
    band = 0.18 + 1.35 * TITLE_FS * U_PER_PT + 0.10 + sub_lines * 1.35 * SUB_FS * U_PER_PT + 0.34
    yspan = band + content_h
    fig, ax = plt.subplots(figsize=(S.WIDE, S.WIDE * yspan / XSPAN))
    ax.set_xlim(0, XSPAN); ax.set_ylim(0, yspan)
    ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.__dict__["_yspan"] = yspan
    return fig, ax


def title(ax, text, subtitle=None):
    y = ax._yspan - 0.18
    ax.text(0, y, text, fontsize=TITLE_FS, fontweight="semibold", color=S.INK, va="top")
    if subtitle:
        ax.text(0, y - 1.35 * TITLE_FS * U_PER_PT - 0.10, subtitle,
                fontsize=SUB_FS, color=S.MUTED, va="top", linespacing=1.45)


def box(ax, x, y, w, h, label, kind, fontsize=8.2, sub=None):
    """Rounded node. `w` is a minimum: it grows if the label needs more room."""
    need = _text_w(label, fontsize) + 0.30
    if sub:
        need = max(need, _text_w(sub, fontsize - 2.0, bold=False) + 0.30)
    w = max(w, need)
    color = TYPE_COLOR.get(kind, "#999999")
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor="white", linewidth=1.2,
                                alpha=0.92, zorder=3))
    ax.text(x + w / 2, y + h / 2 + (0.11 if sub else 0), label, ha="center", va="center",
            fontsize=fontsize, color="white", fontweight="bold", zorder=4)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.17, sub, ha="center", va="center",
                fontsize=fontsize - 2.0, color="white", zorder=4, alpha=0.92, style="italic")
    return (x, y, w, h)


def row(ax, specs, y, h, x0=0.15, x1=9.85):
    """Lay boxes left to right, auto-width, gaps shared evenly. Replaces hand-set x
    coordinates, which is where the old crowding and overlap came from."""
    widths = []
    for sp in specs:
        fs = sp.get("fontsize", 8.2)
        need = _text_w(sp["label"], fs) + 0.30
        if sp.get("sub"):
            need = max(need, _text_w(sp["sub"], fs - 2.0, bold=False) + 0.30)
        widths.append(max(sp.get("w", 0), need))
    gap = (x1 - x0 - sum(widths)) / max(len(specs) - 1, 1)
    assert gap > 0.12, f"row does not fit: gap={gap:.2f} for {[s['label'] for s in specs]}"
    out, x = [], x0
    for sp, w in zip(specs, widths):
        out.append(box(ax, x, y, w, h, sp["label"], sp["kind"],
                       fontsize=sp.get("fontsize", 8.2), sub=sp.get("sub")))
        x += w + gap
    return out


def _edge_label(ax, x, y, text, color=S.MUTED, dy=-9):
    ax.annotate(text, (x, y), xytext=(0, dy), textcoords="offset points",
                ha="center", va="top" if dy < 0 else "bottom", fontsize=LABEL_FS,
                color=color, style="italic", zorder=6).set_path_effects(HALO)


def link(ax, b1, b2, label=None, color=S.MUTED, lw=1.3, both=False):
    """Horizontal edge between two boxes on the same row. The label goes *below* the row, so
    it can never land on top of a node however narrow the gap is."""
    x1, y1, w1, h1 = b1; x2, y2, w2, h2 = b2
    right = x2 >= x1
    p1 = (x1 + w1, y1 + h1 / 2) if right else (x1, y1 + h1 / 2)
    p2 = (x2, y2 + h2 / 2) if right else (x2 + w2, y2 + h2 / 2)
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="<|-|>" if both else "-|>",
                                 mutation_scale=9, color=color, lw=lw, zorder=2))
    if label:
        _edge_label(ax, (p1[0] + p2[0]) / 2, min(y1, y2), label, color)


def vlink(ax, b1, b2, label=None, color=S.MUTED, lw=1.2, rad=0.0, side=None):
    """Edge between rows. Connects bottom-to-top (or top-to-bottom) rather than side ports."""
    x1, y1, w1, h1 = b1; x2, y2, w2, h2 = b2
    down = y2 < y1
    p1 = (x1 + w1 / 2, y1 if down else y1 + h1)
    p2 = (x2 + w2 / 2, y2 + h2 if down else y2)
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=9, color=color,
                                 lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=2))
    if label:
        mx = (p1[0] + p2[0]) / 2 + (0.0 if side is None else side)
        ax.text(mx, (p1[1] + p2[1]) / 2, label, ha="center", va="center", fontsize=LABEL_FS,
                color=color, style="italic", zorder=6).set_path_effects(HALO)


def detour(ax, b1, b2, label, color=None, drop=0.62):
    """Feedback edge routed *below* the row instead of straight through whatever boxes sit
    between the two nodes, which is what the old hand-placed arcs did."""
    color = color or S.OI["vermillion"]
    x1, y1, w1, h1 = b1; x2, y2, w2, h2 = b2
    ybot = min(y1, y2) - drop
    sx, ex = x1 + w1 / 2, x2 + w2 / 2
    ax.add_patch(FancyArrowPatch((sx, y1), (sx, ybot), arrowstyle="-", color=color, lw=1.3, zorder=2))
    ax.add_patch(FancyArrowPatch((sx, ybot), (ex, ybot), arrowstyle="-", color=color, lw=1.3, zorder=2))
    ax.add_patch(FancyArrowPatch((ex, ybot), (ex, y2), arrowstyle="-|>", mutation_scale=9,
                                 color=color, lw=1.3, zorder=2))
    ax.annotate(label, ((sx + ex) / 2, ybot), xytext=(0, -8), textcoords="offset points",
                ha="center", va="top", fontsize=LABEL_FS, color=color, style="italic",
                zorder=6).set_path_effects(HALO)


def self_loop(ax, b, label):
    """Loop arc above a node, with its label above the arc. Offsets are in data units, which
    are square and identical across diagrams."""
    x, y, w, h = b
    cx, ytop = x + w / 2, y + h + 0.05
    ax.add_patch(FancyArrowPatch((cx - w * 0.30, ytop), (cx + w * 0.30, ytop),
                                 connectionstyle="arc3,rad=-0.9", arrowstyle="-|>",
                                 mutation_scale=8, color=S.MUTED, lw=1.1, zorder=2))
    # the arc's apex scales with the node width (rad=-0.9 over a 0.6*w chord), so the label has
    # to clear that height rather than a fixed 0.34, or wide nodes draw the arc over the text
    apex = ytop + 0.9 * 0.30 * w
    ax.annotate(label, (cx, apex), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=LABEL_FS, color=S.MUTED, style="italic",
                zorder=6).set_path_effects(HALO)


DX = "Final\ndiagnosis\n(Top-7)"   # one wording for the terminal node in every diagram


# ---------------------------------------------------------------- diagrams
def d_solo():
    fig, ax = canvas(2.05, sub_lines=1)
    title(ax, "solo (Minimalist) — a single doctor, no consultation",
          "Doctor Agent only; interview → final diagnosis. Caps: 20 patient turns.")
    p, d, j = row(ax, [dict(label="Patient", kind="patient"),
                       dict(label="Doctor", kind="doctor"),
                       dict(label=DX, kind="coordinator")], y=0.62, h=1.05, x0=0.6, x1=9.4)
    link(ax, p, d, "interview / reply", both=True)
    self_loop(ax, d, "×20 patient turns")
    link(ax, d, j, "ranked differential")
    save(fig, "AppE1_solo")


def d_handoff():
    fig, ax = canvas(3.05, sub_lines=3)
    title(ax, "handoff — specialist consultation with confidence-gated switching",
          "After consulting, the Doctor scores its confidence (0–1) that the Specialist could take\n"
          "over the case. At 0.5 or above the case is re-assigned to a new Doctor of that specialty.\n"
          "Caps: 20 turns per doctor, 20 consultation turns, 3 re-assignments.")
    p, d, sp, conf, j = row(ax, [dict(label="Patient", kind="patient"),
                                 dict(label="Doctor", kind="doctor"),
                                 dict(label="Specialist", kind="specialist"),
                                 dict(label="Confidence\ncheck", kind="coordinator"),
                                 dict(label=DX, kind="coordinator")],
                            y=1.25, h=1.0, x0=0.1, x1=9.9)
    link(ax, p, d, "interview", both=True)
    link(ax, d, sp, "consult")
    link(ax, sp, conf)
    link(ax, conf, j, "below 0.5 — Doctor keeps the case")
    self_loop(ax, d, "×20 turns")
    self_loop(ax, sp, "×20 consult turns")
    detour(ax, conf, d, "0.5 or above → re-assign to the specialist's specialty (up to 3×)")
    save(fig, "AppE2_handoff")


def d_hierarchical():
    fig, ax = canvas(3.35, sub_lines=2)
    title(ax, "hierarchical — coordinator + 2 parallel workers",
          "Two independent Worker doctors each run a full patient interview. The Coordinator reviews\n"
          "their reasoning at the midpoint, then integrates both rationales into one diagnosis.")
    # Left-to-right dataflow. The Coordinator sits between the workers and the diagnosis because
    # that is what it does -- it reviews midway and then produces the final list. Drawing it above
    # the workers forced a dispatch edge straight through the Worker 1 box.
    p1 = box(ax, 0.15, 2.15, 1.3, 0.80, "Patient", "patient")
    w1 = box(ax, 2.00, 2.15, 1.8, 0.80, "Worker 1", "worker", sub="×20 patient turns")
    p2 = box(ax, 0.15, 0.45, 1.3, 0.80, "Patient", "patient")
    w2 = box(ax, 2.00, 0.45, 1.8, 0.80, "Worker 2", "worker", sub="×20 patient turns")
    coord = box(ax, 5.05, 1.20, 2.15, 1.00, "Coordinator", "coordinator",
                sub="reviews at midpoint")
    j = box(ax, 7.75, 1.25, 2.10, 0.90, DX, "coordinator")
    link(ax, p1, w1, both=True)
    link(ax, p2, w2, both=True)
    for w, rad in ((w1, -0.18), (w2, 0.18)):
        x, y, ww, hh = w
        ax.add_patch(FancyArrowPatch((x + ww, y + hh / 2), (coord[0], coord[1] + coord[3] / 2),
                                     connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                     mutation_scale=9, color=S.MUTED, lw=1.3, zorder=2))
    link(ax, coord, j, "integrated")
    ax.annotate("rationales", (4.42, 1.70), ha="center", va="center", fontsize=LABEL_FS,
                color=S.MUTED, style="italic", zorder=6).set_path_effects(HALO)
    save(fig, "AppE3_hierarchical")


def d_redundant():
    fig, ax = canvas(2.95, sub_lines=2)
    title(ax, "redundant — 2 independent doctors, vote",
          "Two doctors run the full interview and diagnosis independently; the final diagnosis is\n"
          "chosen by consensus vote, with a tiebreaker agent when they disagree.")
    p1 = box(ax, 0.15, 1.75, 1.3, 0.80, "Patient", "patient")
    d1 = box(ax, 2.05, 1.75, 1.8, 0.80, "Doctor A", "doctor", sub="×20 turns")
    p2 = box(ax, 0.15, 0.35, 1.3, 0.80, "Patient", "patient")
    d2 = box(ax, 2.05, 0.35, 1.8, 0.80, "Doctor B", "doctor", sub="×20 turns")
    vote = box(ax, 5.20, 1.05, 1.9, 0.80, "Vote /\ntiebreak", "coordinator")
    j = box(ax, 7.55, 1.00, 2.30, 0.90, DX, "coordinator")
    link(ax, p1, d1, both=True)
    link(ax, p2, d2, both=True)
    for d, rad in ((d1, -0.18), (d2, 0.18)):
        x, y, w, h = d
        ax.add_patch(FancyArrowPatch((x + w, y + h / 2), (vote[0], vote[1] + vote[3] / 2),
                                     connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                     mutation_scale=9, color=S.MUTED, lw=1.3, zorder=2))
    link(ax, vote, j)
    save(fig, "AppE4_redundant")


def d_adversarial():
    fig, ax = canvas(3.15, sub_lines=2)
    title(ax, "adversarial — self-critique loop",
          "The Doctor interviews and proposes a diagnosis, a Critic attacks the reasoning, and the\n"
          "Doctor revises. Caps: 10 patient turns, 3 critic rounds.")
    p = box(ax, 0.15, 1.85, 1.3, 0.85, "Patient", "patient")
    d = box(ax, 2.05, 1.85, 1.9, 0.85, "Doctor", "doctor")
    c = box(ax, 2.05, 0.20, 1.9, 0.80, "Critic", "critic")
    j = box(ax, 7.10, 1.80, 2.35, 0.95, DX, "coordinator")
    link(ax, p, d, both=True)
    self_loop(ax, d, "×10 turns")
    link(ax, d, j, "revised diagnosis")
    # the two legs of the critique loop get their own x, so neither is drawn over the other
    # or hidden behind the Doctor box the way the old single arc was
    xd, xu = d[0] + d[2] * 0.32, d[0] + d[2] * 0.68
    ax.add_patch(FancyArrowPatch((xd, d[1]), (xd, c[1] + c[3]), arrowstyle="-|>",
                                 mutation_scale=9, color=S.MUTED, lw=1.2, zorder=2))
    ax.add_patch(FancyArrowPatch((xu, c[1] + c[3]), (xu, d[1]), arrowstyle="-|>",
                                 mutation_scale=9, color=S.OI["purple"], lw=1.2, zorder=2))
    ax.annotate("proposed\ndiagnosis", (xd - 0.16, (d[1] + c[1] + c[3]) / 2), ha="right",
                va="center", fontsize=LABEL_FS, color=S.MUTED, style="italic",
                zorder=6).set_path_effects(HALO)
    ax.annotate("critique\n×3 rounds", (xu + 0.16, (d[1] + c[1] + c[3]) / 2), ha="left",
                va="center", fontsize=LABEL_FS, color=S.OI["purple"], style="italic",
                zorder=6).set_path_effects(HALO)
    save(fig, "AppE5_adversarial")


def d_adjust():
    fig, ax = canvas(1.78, sub_lines=3)
    title(ax, "reconfiguration — LLM controller selects and tunes an architecture",
          "Reads the case, picks one of the five static architectures, tunes its hyperparameters\n"
          "(turn caps, switch caps, confidence thresholds) within fixed ranges, then dispatches.\n"
          "Distinct from the prior paper's role-swap 'Dynamic' architecture.")
    case, ctrl, arch, j = row(ax, [dict(label="Case", kind="patient"),
                                   dict(label="LLM Controller\n(select + tune)", kind="controller",
                                        fontsize=7.6),
                                   dict(label="Chosen architecture\n(tuned parameters)",
                                        kind="coordinator", fontsize=7.6),
                                   dict(label=DX, kind="coordinator")],
                              y=0.48, h=1.05, x0=0.1, x1=9.9)
    link(ax, case, ctrl)
    link(ax, ctrl, arch, "architecture + parameters")
    link(ax, arch, j)
    save(fig, "AppE6_adjust")


def d_generate():
    fig, ax = canvas(1.92, sub_lines=2)
    title(ax, "generating — LLM architect designs a pipeline per case",
          "An LLM Architect emits a node graph (patient / specialist / critic / judge); a\n"
          "deterministic Builder repairs it against the invariants and the utterance budget.")
    case, arch, build, graph, j = row(
        ax, [dict(label="Case", kind="patient"),
             dict(label="LLM\nArchitect", kind="architect", fontsize=7.8),
             dict(label="Builder\n(validate + repair)", kind="controller", fontsize=7.2),
             dict(label="Compiled\ngraph", kind="coordinator", fontsize=7.8),
             dict(label=DX, kind="coordinator", fontsize=7.6)],
        y=0.60, h=1.05, x0=0.1, x1=9.9)
    link(ax, case, arch)
    link(ax, arch, build, "proposed")
    link(ax, build, graph, "repaired")
    link(ax, graph, j)
    ax.text(0.1, 0.04, "node types: patient · specialist · critic · judge     |     "
            "utterance budget ≤ handoff's worst case",
            fontsize=LABEL_FS, color=S.MUTED, style="italic", va="bottom")
    save(fig, "AppE7_generate")


def d_selection():
    fig, ax = canvas(3.05, sub_lines=2)
    title(ax, "selection routers — dynamic / oracle / random",
          "solo, handoff, hierarchical, redundant and adversarial are all pre-run for a case; a\n"
          "router picks whose diagnosis to report. Dynamic sees case features only.")
    arms = box(ax, 0.15, 1.10, 2.6, 0.95, "5 pre-run static\narchitectures", "coordinator",
               fontsize=8.0)
    dyn = box(ax, 3.60, 2.10, 2.4, 0.72, "Dynamic router\n(blind)", "router", fontsize=7.4)
    orc = box(ax, 3.60, 1.20, 2.4, 0.72, "Oracle router\n(sees answer)", "router", fontsize=7.4)
    rnd = box(ax, 3.60, 0.30, 2.4, 0.72, "Random router", "router", fontsize=7.4)
    j = box(ax, 7.20, 1.10, 2.65, 0.95, "Reported\ndiagnosis", "coordinator")
    for r, rad in ((dyn, -0.14), (orc, 0.0), (rnd, 0.14)):
        x, y, w, h = arms
        ax.add_patch(FancyArrowPatch((x + w, y + h / 2), (r[0], r[1] + r[3] / 2),
                                     connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                     mutation_scale=9, color=S.MUTED, lw=1.2, zorder=2))
        ax.add_patch(FancyArrowPatch((r[0] + r[2], r[1] + r[3] / 2), (j[0], j[1] + j[3] / 2),
                                     connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                     mutation_scale=9, color=S.MUTED, lw=1.2, zorder=2))
    save(fig, "AppE8_selection")


ALL = [d_solo, d_handoff, d_hierarchical, d_redundant, d_adversarial,
       d_adjust, d_generate, d_selection]


def main():
    print(f"Building {len(ALL)} Appendix-E diagrams -> {OUT}")
    for f in ALL:
        f()
    print("done.")


if __name__ == "__main__":
    main()
