# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 F. Zacchei, A. Dall'Olio, M. Bucelli, P. C. Africa, P. Gervasio
"""Plot style of the paper's figures: MATLAB-like axes (full box, ticks
pointing inwards, solid major and dotted minor grid), Computer Modern text,
unfilled markers, and the slope triangles of the convergence plots.

Only matplotlib and numpy are needed (no LaTeX installation): text is set in
matplotlib's bundled Computer Modern (cmr10) and mathtext.
"""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter  # noqa: E402

# MATLAB's default line colours, as used in the paper's figures.
BLUE = "#0072BD"
ORANGE = "#D95319"
YELLOW = "#EDB120"
PURPLE = "#7E2F8E"
GREEN = "#77AC30"
GRAY = "#8c8c8c"

#: Size of the accuracy figures (inches): the EPS bounding boxes of the paper
#: are 334 x ~250 pt.
ACCURACY_FIGSIZE = (334 / 72.0, 250 / 72.0)
#: Size of the scalability figures: the PNGs of the paper are 709 x 531 px at
#: 150 dpi (4.7 x 3.5 in), so that text has the same size once included.
SCALABILITY_FIGSIZE = (709 / 150.0, 531 / 150.0)


def setup():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["cmr10", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "axes.linewidth": 1.0,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
            "lines.markeredgewidth": 1.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            "legend.frameon": False,
            "legend.handlelength": 2.6,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def new_axes(figsize=ACCURACY_FIGSIZE):
    setup()
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    return fig, ax


def style_series(**kwargs):
    """Line style of a data series: unfilled marker of the line's colour."""
    color = kwargs.pop("color")
    return dict(color=color, markerfacecolor="white", markeredgecolor=color, **kwargs)


def grid(ax, log_x=False, log_y=False):
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="#c8c8c8", linestyle="-", linewidth=1.2)
    ax.grid(True, which="minor", color="#c8c8c8", linestyle=":", linewidth=0.9)
    for axis, is_log in ((ax.xaxis, log_x), (ax.yaxis, log_y)):
        if is_log:
            axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=20))
            axis.set_minor_formatter(NullFormatter())
            axis.set_tick_params(which="minor", length=0)
        else:
            axis.set_minor_locator(mpl.ticker.AutoMinorLocator(2))
            axis.set_tick_params(which="minor", length=0)


def decade_limits(values, pad=0.25):
    """Axis limits: the data range extended by `pad` decades on both sides,
    then rounded outward to the next 1-2-5 step so the frame looks tidy."""
    lo, hi = np.nanmin(values), np.nanmax(values)
    return 10 ** (np.log10(lo) - pad), 10 ** (np.log10(hi) + pad)


def slope_triangle(ax, x0, y0, slope, factor=2.0, label=None, label_side="left"):
    """Right triangle indicating a convergence rate, drawn as in the paper: the
    hypotenuse goes from (x0, y0) up to the right with the given slope on
    the log-log plot, the right angle sits at the top left.

    (x0, y0): lower-left corner in data coordinates; `factor`: horizontal
    extent as a multiplicative factor.
    """
    x1 = x0 * factor
    y1 = y0 * factor**slope
    ax.plot([x0, x0, x1, x0], [y0, y1, y1, y0], color="black", linewidth=1.4, solid_joinstyle="miter")
    label = str(slope) if label is None else label
    ax.text(
        x0 / 1.12 if label_side == "left" else x1 * 1.05,
        np.sqrt(y0 * y1),
        label,
        ha="right" if label_side == "left" else "left",
        va="center",
        fontsize=10,
    )


def _segment_hits_box(p, q, box):
    """Whether the segment p-q (display coordinates) meets the box
    (x0, y0, x1, y1): Liang-Barsky clipping."""
    x0, y0, x1, y1 = box
    t0, t1 = 0.0, 1.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    for d, lo, hi, s in ((dx, x0, x1, p[0]), (dy, y0, y1, p[1])):
        if d == 0:
            if s < lo or s > hi:
                return False
            continue
        a, b = (lo - s) / d, (hi - s) / d
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return False
    return True


def legend_overlaps(ax, pad=4.0):
    """Whether the legend of ax covers any of its lines, markers, error bars
    or bars. Works in display coordinates on the drawn figure; the legend box
    is grown by `pad` points plus half a marker so that markers just outside
    it count too."""
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    fig = ax.figure
    fig.canvas.draw()
    legend = ax.get_legend()
    if legend is None:
        return False
    px = fig.dpi / 72.0
    bb = legend.get_window_extent()
    box_lines = (bb.x0 - pad * px, bb.y0 - pad * px, bb.x1 + pad * px, bb.y1 + pad * px)
    for line in ax.get_lines():
        xy = ax.transData.transform(np.column_stack([np.asarray(v, dtype=float) for v in line.get_data()]))
        xy = xy[np.isfinite(xy).all(axis=1)]
        if line.get_linestyle() not in ("None", "none", "", " "):
            if any(_segment_hits_box(xy[i], xy[i + 1], box_lines) for i in range(len(xy) - 1)):
                return True
        if line.get_marker() not in (None, "None", "none", "", " "):
            m = 0.5 * line.get_markersize() * px
            box_m = (box_lines[0] - m, box_lines[1] - m, box_lines[2] + m, box_lines[3] + m)
            if any(box_m[0] <= x <= box_m[2] and box_m[1] <= y <= box_m[3] for x, y in xy):
                return True
    for coll in ax.collections:
        if isinstance(coll, LineCollection):
            for seg in coll.get_segments():
                xy = ax.transData.transform(seg)
                if any(_segment_hits_box(xy[i], xy[i + 1], box_lines) for i in range(len(xy) - 1)):
                    return True
    for patch in ax.patches:
        if isinstance(patch, Rectangle) and patch.get_height() > 0:
            pb = patch.get_window_extent()
            if pb.x0 < box_lines[2] and pb.x1 > box_lines[0] and pb.y0 < box_lines[3] and pb.y1 > box_lines[1]:
                return True
    return False


def clear_legend(ax, factor=1.15, max_steps=60):
    """Raise the top of the (log) y axis by `factor` at a time until the
    legend, placed at the top of the axes, covers nothing."""
    for _ in range(max_steps):
        if not legend_overlaps(ax):
            return
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * factor)
    raise RuntimeError("legend still covers the data")


def set_log_ticks(ax, axis, powers):
    """Major ticks at the given powers of ten, labelled 10^p."""
    ticks = [10.0**p for p in powers]
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(FixedLocator(ticks))
    target.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$"))


def save(fig, name, outdir, formats=("pdf",)):
    from pathlib import Path

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(outdir / f"{name}.{fmt}")
    plt.close(fig)
    print(f"  wrote {outdir / name}.{{{','.join(formats)}}}")
