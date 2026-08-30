#!/usr/bin/env python
"""Journal style + a heatmap-table renderer that reproduces the prior paper's grouped-band tables.

apply_style() sets the rcParams; heatmap_table() draws a colored numeric table with grouped
super-columns (diagnostic accuracy / process / efficiency), best-in-column boxing and
model-band row grouping, following the prior paper's Tables 1-7 layout. The shared arm palette
and arm order live here so the figures and tables stay consistent.
"""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
from matplotlib.patches import Rectangle

def _mute(hex_color, factor=0.18):
    """Blend a hex color toward white by factor. Lightens without changing hue, so the
    categorical ordering and colorblind-safety of the source palette are preserved.
    Matches the pastel tint level used in the paper's LaTeX table shading (tealrow!12-65)."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    r, g, b = (int(c + (255 - c) * factor) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


# ---- palette (muted Okabe-Ito arms + picked slate neutrals) -----------------
# Okabe-Ito is chosen for its colorblind-safety (relied on across ~30 figures for arm identity);
# muted here (blended 18% toward white) so it reads as part of the same restrained system as the
# teal table shading, instead of full-saturation "textbook" primaries.
_OI_RAW = {"black": "#111111", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
           "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
OI = {k: _mute(v) for k, v in _OI_RAW.items()}
ARM_ORDER = ["solo", "handoff", "hierarchical", "redundant", "adversarial", "adjust", "generate"]
ARM_COLOR = {"solo": OI["blue"], "handoff": OI["orange"], "hierarchical": OI["vermillion"],
             "redundant": OI["green"], "adversarial": OI["purple"], "adjust": OI["sky"],
             "generate": OI["black"]}
# ---- display names -----------------------------------------------------------
# Log/data keys are internal; these are the strings the paper prints. The router summaries are
# keyed "grid" on disk but the paper's routing table calls that arm "dynamic", and the tick
# labels used to abbreviate oracle/random to "orac"/"rand" while the same figure's legend spelled
# them out. Everything user-facing goes through disp()/disps() so the suite stays consistent.
DISPLAY = {"grid": "dynamic", "adjust": "reconfiguration", "generate": "generating",
           "oracle": "oracle", "random": "random"}
# The theoretical routing limit. The figures used to call this the "envelope ceiling", a term
# that appears nowhere in the paper.
LIMIT_LABEL = "routing limit"


def disp(name):
    return DISPLAY.get(name, name)


def disps(names):
    return [disp(n) for n in names]


MODELS = ["o4-mini", "Flash-Lite", "v4-pro"]
MCOLOR = {"o4-mini": OI["blue"], "Flash-Lite": OI["orange"], "v4-pro": OI["green"]}
INK = "#14202a"
MUTED = "#5a6b79"
LINE = "#c9d3db"
# Author figures at the NeurIPS text width (5.5in), not wider. A 6.5in figure placed at
# 0.95\linewidth is scaled to 0.80 on the page, so its 6.5pt tick labels print at 5.2pt;
# drawing at the final size means point sizes mean what they say.
WIDE = 5.5

# accuracy ramp: pale slate -> teal -> deep teal (matches the gallery accent)
SEQ = LinearSegmentedColormap.from_list("clinseq", ["#f3f6f8", "#bfe0e2", "#5bb0b8", "#0e7b86", "#0a4c54"])
# muted diverging: same red<->blue sign convention as RdBu_r, blended toward white so it matches
# the rest of the muted system instead of full-saturation textbook red/blue.
_div_stops = [_mute(f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}", 0.12)
              for r, g, b, _ in (plt.get_cmap("RdBu_r")(i / 255) for i in range(256))]
DIV = LinearSegmentedColormap.from_list("muted_rdbu", _div_stops)

# Generic categorical accents for case/composition/delta charts, kept in the
# same teal family as SEQ instead of bright Okabe-Ito primaries, so these charts read as part
# of one system rather than clashing with the table shading.
TEAL = "#0e7b86"
CORAL = "#c97a63"
GRAY = "#c9d3db"


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
        # the default 0.1in pad is applied on all four sides of every saved figure
        "savefig.pad_inches": 0.015,
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.labelsize": 10.5,
        "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": "#5a6b79",
        "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.fontsize": 9, "legend.frameon": False,
        "axes.titlepad": 10, "axes.grid": False,
        # figure-level titles must outrank the per-panel titles above which they sit;
        # matplotlib's defaults leave suptitle at normal weight under a semibold set_title.
        "figure.titlesize": 13, "figure.titleweight": "semibold",
    })


def _text_color(rgba):
    r, g, b = rgba[0], rgba[1], rgba[2]
    return "#ffffff" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.55 else INK


def label_line_ends(ax, series, x, colors, fontsize=8, dx=6):
    """Direct-label the right end of each line/series: series = {name: y}."""
    for name, y in series.items():
        ax.annotate(name, (x, y), xytext=(dx, 0), textcoords="offset points",
                    va="center", fontsize=fontsize, color=colors.get(name, INK))


def heatmap_table(col_specs, row_labels, row_bands=None, title=None, note=None,
                  figsize=None, cell_w=0.66, cell_h=0.34, label_w=1.9,
                  group_gap=0.22, best_per_band=True):
    """Render a grouped, colored numeric table.

    col_specs: list of dicts, each:
        {name, values (aligned to row_labels; None -> blank), group (super-col label or ""),
         kind ('seq'|'div'|'plain'), fmt (e.g. '{:.1f}'), vmin, vmax, best ('max'|'min'|None)}
    row_bands: optional list of (band_label, start_idx, end_idx_exclusive) grouping rows (e.g. models).
    best_per_band: box the best cell within each row band instead of globally.
    Returns the Figure (caller saves).
    """
    # Wrap before any geometry: a title or note longer than the table widens the saved bbox,
    # and LaTeX then scales the whole figure down to fit, shrinking the numbers with it.
    title = "\n".join(textwrap.wrap(title, 78)) if title else title
    note = "\n".join(textwrap.wrap(note, 108)) if note else note
    nrows = len(row_labels)
    ncols = len(col_specs)
    band_h = 0.36
    nbands = len(row_bands) if row_bands else 0

    # x position of each column left edge, inserting a gap at every super-group boundary
    colx = []
    x = label_w
    for c, cs in enumerate(col_specs):
        if c > 0 and cs.get("group", "") != col_specs[c - 1].get("group", ""):
            x += group_gap
        colx.append(x); x += cell_w
    W = x + 0.1
    note_lines = (note.count("\n") + 1) if note else 0
    H = ((nrows + nbands) * cell_h + 1.2
         + 0.24 * (title.count("\n") if title else 0)
         + 0.20 * max(note_lines - 1, 0))
    # never author wider than the text block: a wider canvas is only scaled back down by
    # LaTeX, shrinking the type. Squeeze the columns instead.
    if W > WIDE:
        squeeze = (WIDE - 0.1 - label_w) / max(W - 0.1 - label_w, 1e-6)
        cell_w *= squeeze; group_gap *= squeeze
        colx, x = [], label_w
        for c, cs in enumerate(col_specs):
            if c > 0 and cs.get("group", "") != col_specs[c - 1].get("group", ""):
                x += group_gap
            colx.append(x); x += cell_w
        W = x + 0.1
    fig = plt.figure(figsize=figsize or (max(WIDE, W), H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    # a title or note longer than the table widens the saved bbox, which LaTeX then scales the
    # whole figure down to fit -- shrinking the numbers along with it
    def _wrap(t, width):
        return "\n".join(__import__("textwrap").wrap(t, width)) if t else t
    title = _wrap(title, 78)
    note = _wrap(note, 108)
    if title:
        ax.text(0, H - 0.06, title, fontsize=12, fontweight="semibold", va="top", ha="left",
                color=INK, linespacing=1.35)
    top = H - ((0.46 + 0.24 * title.count("\n")) if title else 0.12)

    # per-column colormap/norm; best index (global or per-band)
    norms, cmaps = [], []
    best_cells = set()  # (col, row)
    band_ranges = row_bands if (row_bands and best_per_band) else [("", 0, nrows)]
    for c, cs in enumerate(col_specs):
        vals = [v for v in cs["values"] if isinstance(v, (int, float))]
        kind = cs.get("kind", "plain")
        if kind == "seq":
            vmin = cs.get("vmin", min(vals) if vals else 0); vmax = cs.get("vmax", max(vals) if vals else 1)
            norms.append(Normalize(vmin, vmax)); cmaps.append(SEQ)
        elif kind == "div":
            mx = max(abs(min(vals)), abs(max(vals))) if vals else 1
            norms.append(TwoSlopeNorm(0, -mx, mx)); cmaps.append(DIV)
        else:
            norms.append(None); cmaps.append(None)
        if cs.get("best"):
            for _, s, e in band_ranges:
                seg = [(r, cs["values"][r]) for r in range(s, e) if isinstance(cs["values"][r], (int, float))]
                if seg:
                    rb = (max if cs["best"] == "max" else min)(seg, key=lambda t: t[1])[0]
                    best_cells.add((c, rb))

    # super-column band headers
    y_band = top - 0.02
    c = 0
    while c < ncols:
        grp = col_specs[c].get("group", "")
        k = c
        while k + 1 < ncols and col_specs[k + 1].get("group", "") == grp:
            k += 1
        if grp:
            xa = colx[c]; xb = colx[k] + cell_w
            gfs = 8.3
            gest = len(grp) * 0.58 * gfs / 46.8
            if gest > (xb - xa) - 0.06:
                gfs = max(6.0, gfs * ((xb - xa) - 0.06) / gest)
            ax.text((xa + xb) / 2, y_band, grp, ha="center", va="bottom", fontsize=gfs,
                    fontweight="semibold", color=MUTED)
            ax.plot([xa + 0.02, xb - 0.02], [y_band - 0.03, y_band - 0.03], color=LINE, lw=1)
        c = k + 1

    y_head = y_band - 0.30
    for c, cs in enumerate(col_specs):
        # shrink a header that is wider than its column rather than letting it run into the
        # neighbouring one (~0.58 em per char at this weight, cell_w is in the same units)
        fs = 8.1
        est = len(cs["name"]) * 0.58 * fs / 46.8
        if est > cell_w - 0.04:
            fs = max(6.2, fs * (cell_w - 0.04) / est)
        ax.text(colx[c] + cell_w / 2, y_head, cs["name"], ha="center", va="top", fontsize=fs, color=INK)
    y_grid = y_head - 0.18

    def draw_row(r, y):
        ax.text(label_w - 0.14, y + cell_h / 2, row_labels[r], ha="right", va="center",
                fontsize=8.6, color=INK)
        for c, cs in enumerate(col_specs):
            v = cs["values"][r]; xc = colx[c]
            if isinstance(v, (int, float)):
                if cmaps[c] is not None:
                    rgba = cmaps[c](norms[c](v)); face = rgba; tc = _text_color(rgba)
                else:
                    face = "#f5f7f8"; tc = INK
                ax.add_patch(Rectangle((xc, y), cell_w, cell_h, facecolor=face, edgecolor="white", lw=0.6))
                is_best = (c, r) in best_cells
                ax.text(xc + cell_w / 2, y + cell_h / 2, cs["fmt"].format(v), ha="center", va="center",
                        fontsize=8.2, color=tc, fontweight="bold" if is_best else "normal")
                if is_best:
                    ax.add_patch(Rectangle((xc + 0.02, y + 0.02), cell_w - 0.04, cell_h - 0.04,
                                           fill=False, edgecolor=INK, lw=1.3))
            else:
                ax.text(xc + cell_w / 2, y + cell_h / 2, "—", ha="center", va="center", fontsize=8, color=MUTED)

    ri = 0
    if row_bands:
        for band_label, s, e in row_bands:
            yb = y_grid - ri * cell_h - band_h
            ax.text(0.02, yb + band_h / 2 + 0.02, band_label, ha="left", va="center",
                    fontsize=8.8, fontweight="semibold", color=INK)
            ax.plot([0.02, W - 0.05], [yb + 0.02, yb + 0.02], color=LINE, lw=0.8)
            ri += 1
            for r in range(s, e):
                draw_row(r, y_grid - ri * cell_h - band_h + (band_h - cell_h))
                ri += 1
    else:
        for r in range(nrows):
            draw_row(r, y_grid - (r + 1) * cell_h)

    if note:
        ax.text(0, 0.04, note, fontsize=7.5, color=MUTED, va="bottom", ha="left",
                linespacing=1.35)
    return fig
