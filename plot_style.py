"""Shared figure style for all paper figures.

Importing this module (or calling :func:`apply_style`) sets the
matplotlib rcParams used throughout the manuscript. It also exposes a
canonical palette ``MAPEQ_COLORS`` and the categorical colours we use
for the four trajectory / scatter clusters, so every figure can be
recoloured by a single edit here.

Usage::

    from plot_style import apply_style, MAPEQ_COLORS, CLUSTER_COLORS
    apply_style()
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# Manuscript palette (the "map equation" colour set).
MAPEQ_COLORS = [
    "#afb581", "#efab6a", "#e78c6e", "#838eab", "#c4c0d5", "#55c2ba",
    "#55a26d", "#ae8635", "#8acaf3", "#82d79e", "#a68679", "#a6aaef",
    "#419eb2", "#8aa29e", "#aacac2", "#ceaa9e", "#8a9a45", "#35a292",
    "#8a9275", "#75a6d7", "#d7be61", "#9eb6c6", "#86ba71", "#c29669",
    "#79b696", "#b2ce75", "#8e8ace", "#a6a2c2", "#c67551", "#69b6ca",
    "#d7be92", "#b2a24d", "#79d2df", "#aec2ef", "#aecaa6", "#79d7be",
    "#f3aa92", "#7596a2", "#9aae96", "#719a82", "#69aaaa", "#a28a5d",
    "#82a26d", "#aea282", "#d2a251", "#8ebaba", "#a6b65d", "#8aa2ba",
    "#7592ca", "#9a9a61",
]
_MQ_CMAP = mpl.colors.ListedColormap(MAPEQ_COLORS)


# Four canonical cluster colours, sorted by descending centroid mean
# score (cluster 0 = highest-performance, cluster 3 = lowest).  We pick
# four well-separated entries from MAPEQ_COLORS so the paper's
# trajectory and scatter plots all share the same identity.
CLUSTER_COLORS = [
    MAPEQ_COLORS[12],  # #419eb2 — teal blue   → cluster 0 (high perf)
    MAPEQ_COLORS[1],   # #efab6a — warm orange → cluster 1
    MAPEQ_COLORS[6],   # #55a26d — green       → cluster 2
    MAPEQ_COLORS[3],   # #838eab — slate       → cluster 3
]


# Manuscript text width (\the\textwidth = 500.5pt for the wlscirep
# Scientific Reports class). Sizing a figure to ``frac`` of this width
# and including it with ``width=frac\linewidth`` means the figure is not
# rescaled on the page, so the rcParams font sizes below render at face
# value. This is how the paper keeps a single, uniform figure font size
# across every figure.
TEXT_WIDTH_IN = 500.484 / 72.27


def figsize(frac: float = 1.0, aspect: float = 1.4):
    """Return ``(width, height)`` in inches for a figure shown at
    ``frac`` of the text width. ``aspect`` is width/height."""
    w = frac * TEXT_WIDTH_IN
    return (w, w / aspect)


def apply_style() -> None:
    """Apply the manuscript-wide matplotlib settings."""
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica"],
        # Uniform figure font size across the paper. Figures are built at
        # their on-page width (see ``figsize``), so these render at face
        # value with no rescaling.
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "font.size": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.latex.preamble": r"""
            \usepackage[helvet]{sfmath}
            \usepackage{helvet}
            \renewcommand{\familydefault}{\sfdefault}
        """,
    })


def panel_labels(fig, axes, letters="abcdefgh", pad=0.01):
    """Label panels with bold lowercase letters (Nature style: a, b, c).

    Call after ``tight_layout`` (or any final layout step). Each letter
    is placed at the left edge of its panel's full extent (including the
    y-axis label) and just above the top of the axes, so labels line up
    across figures.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for ax, letter in zip(axes, letters):
        x0 = inv.transform((ax.get_tightbbox(renderer).x0, 0))[0]
        y1 = ax.get_position().y1
        fig.text(max(x0, 0.0), y1 + pad, rf"\textbf{{{letter}}}",
                 ha="left", va="bottom", fontsize=9)


def add_ci_ellipse(ax, x, y, xerr, yerr, color, alpha=0.15,
                   edgecolor=None, zorder=2):
    """Add a filled translucent confidence ellipse to ``ax``.

    Following the manuscript convention, the ellipse half-axes are the
    1-sigma values ``xerr`` and ``yerr`` (call with 1.96-scaled errors
    to draw a 95% region).
    """
    ax.add_patch(Ellipse(
        (x, y),
        width=2 * xerr,
        height=2 * yerr,
        facecolor=color,
        edgecolor=edgecolor,
        alpha=alpha,
        zorder=zorder,
    ))


# Default highlight set for Fig.~1 etc.  Countries with substantive
# interpretation in the manuscript narrative.
HIGHLIGHT_COUNTRIES_DEFAULT = (
    "SGP", "FIN", "USA", "BRA", "HKG", "MAC", "JPN", "TAP",
    "KOR", "ISR", "SAU", "NOR", "TUR", "VNM", "SWE",
    # added because they anchor the paper's regime descriptions
    "DEU", "FRA", "BEL", "CZE", "SVK", "HUN",   # high-perf low-equity
    "CAN", "EST", "GBR", "AUS",                 # high-perf high-equity
    "KHM", "UZB", "KAZ", "ALB",                 # low-perf high-equity
    "MEX", "URY",                               # low-perf intermediate
)


def repel_labels(ax, xs, ys, labels, *, fontsize=7.5, color="black",
                 all_x=None, all_y=None, zorder=6, avoid=None):
    """Greedy country-code placement avoiding label-label and
    label-point overlap.

    Works in display space, so call this AFTER the axis limits are
    final. ``all_x``/``all_y`` give the full point cloud to avoid
    (defaults to the labelled points only). Each label tries a set of
    candidate offsets around its point and takes the first
    collision-free one (or the least-colliding).
    """
    import numpy as _np
    fig = ax.figure
    fig.canvas.draw()
    dpi = fig.dpi
    to_px = ax.transData.transform
    if all_x is None:
        all_x, all_y = xs, ys
    pts = to_px(_np.column_stack([_np.asarray(all_x, float),
                                  _np.asarray(all_y, float)]))
    r = 3.0 * dpi / 72          # keep-out radius around data points
    boxes = [(px - r, py - r, px + r, py + r) for px, py in pts]
    # keep-out boxes for extra artists (e.g. a legend)
    if avoid:
        renderer = fig.canvas.get_renderer()
        for art in avoid:
            bb = art.get_window_extent(renderer)
            boxes.append((bb.x0, bb.y0, bb.x1, bb.y1))

    def _overlap(b1, b2):
        w = min(b1[2], b2[2]) - max(b1[0], b2[0])
        h = min(b1[3], b2[3]) - max(b1[1], b2[1])
        return max(w, 0.0) * max(h, 0.0)

    cands = [(4, 3), (4, -9), (-4, 3), (-4, -9), (9, -3), (-9, -3),
             (4, 9), (-4, 9), (0, 11), (0, -17), (12, -3), (-12, -3)]
    for x, y, lab in zip(_np.asarray(xs, float), _np.asarray(ys, float),
                         labels):
        px, py = to_px((x, y))
        w = 0.68 * fontsize * len(lab) * dpi / 72
        h = 1.05 * fontsize * dpi / 72
        best, best_ov = None, None
        for dx, dy in cands:
            ox, oy = dx * dpi / 72, dy * dpi / 72
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            x0 = px + ox - (w if ha == "right"
                            else w / 2 if ha == "center" else 0.0)
            y0 = py + oy
            box = (x0, y0, x0 + w, y0 + h)
            ov = sum(_overlap(box, b) for b in boxes)
            if best_ov is None or ov < best_ov:
                best, best_ov = (dx, dy, ha, box), ov
            if ov == 0.0:
                break
        dx, dy, ha, box = best
        boxes.append(box)
        ax.annotate(lab, (x, y), textcoords="offset points",
                    xytext=(dx, dy), fontsize=fontsize, ha=ha,
                    va="bottom", color=color, zorder=zorder)
    return ax
