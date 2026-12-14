"""Plotting for Figures 1-6.

Every panel follows the same design:

* All twelve panels have the same canvas size and the same text and marker
  sizes, so they match when included at the same width in the paper.
* Spacing (tick padding, axis-title padding, label gaps) is derived from the
  font sizes, so changing a font size keeps the layout consistent.
* 3-D panels are shrunk inside the fixed canvas until all tick labels and axis
  titles fit. The 2-D panel (Figure 6) sizes its axes from the data, and its
  legend sits above the plot so it can never cover a point.
* Product labels are placed automatically. Each label avoids other labels,
  plotted points, tick labels, axis titles, the legend and the canvas edge,
  and is kept closer to its own point than to any other. Labels that end up
  away from their point get a thin leader line.
* LABEL_NUDGES shifts individual labels on top of the automatic placement.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MarkerPath
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import proj3d

from .common import FIGURE_LABELS, LIQUID, OTHER, UNIT_DOSE

# -----------------------------------------------------------------------------
# Appearance (sizes in points unless noted)
# -----------------------------------------------------------------------------

FIGURE_SIZE = (7.5, 6.5)     # inches; identical for every panel
LABEL_SIZE = 18              # product labels
TITLE_SIZE = 22              # axis titles
TICK_SIZE = 16               # tick labels
LEGEND_SIZE = 18
TICKS_PER_AXIS = 4           # at most this many tick labels on each axis
VIEW = {"elev": 24, "azim": -58}

MARKER_DIAMETER = 0.6 * LABEL_SIZE
OTHER_MARKER_SCALE = 1.3     # the half-and-half "Other" marker is drawn larger
# Colors from the "high-contrast" qualitative scheme of Paul Tol, "Colour Schemes,"
# SRON Technical Note SRON/EPS/TN/09-002, https://personal.sron.nl/~pault/.
# The pair is distinct under all common forms of color blindness and in
# grayscale (about 22% vs 67% lightness).
COLOR_A = "#004488"          # dark blue: liquids; persistent RE
COLOR_B = "#DDAA33"          # muted gold: unit doses; period error
MARKER_EDGE: dict = dict(edgecolors="0.15", linewidths=0.6)   # keeps light markers crisp in print
LABEL_BACKGROUND = dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none",
                        alpha=0.75)
LEADER_STYLE = dict(arrowstyle="-", color="0.45", lw=0.8)
CANVAS_MARGIN = 6.0          # minimum space between any text and the canvas edge

plt.rcParams.update({
    "font.size": TITLE_SIZE,
    "axes.labelsize": TITLE_SIZE,
    "xtick.labelsize": TICK_SIZE,
    "ytick.labelsize": TICK_SIZE,
    "legend.fontsize": LEGEND_SIZE,
    "pdf.fonttype": 42,      # embed TrueType fonts in the PDFs
})

# -----------------------------------------------------------------------------
# Manual label adjustments
# -----------------------------------------------------------------------------
# Applied on top of the automatic placement. Keys are the figure file name
# (without .pdf) and the product label exactly as it appears in the figure.
# Values are (right, up) shifts in points (72 points = 1 inch); use negative
# numbers to move a label left or down. For example:
#
#     LABEL_NUDGES = {
#         "Figure3a": {"Other": (0, 8)},             # Other up 8 points
#         "Figure6b": {"Other": (-12, 0), ...},      # Other left 12 points
#     }
LABEL_NUDGES: dict[str, dict[str, tuple[float, float]]] = {
}

# Automatic placement settings (points). Distances scale with the label size.
LABEL_GAP = 0.15 * LABEL_SIZE          # gap between a point and its label
LEADER_THRESHOLD = 0.5 * LABEL_SIZE    # leader line when a label is farther than this
_DIRECTIONS = np.deg2rad(np.arange(0, 360, 22.5))              # 0 = right
_EXTRA_DISTANCES = LABEL_SIZE * np.array([0.0, 0.4, 0.9, 1.5, 2.2])
# Figure 6: keep at least this much clear space between labels (points), and
# allow labels to move farther from their points; leader lines show which is which.
FIGURE6_LABEL_SPACING = 0.5 * LABEL_SIZE
_FIGURE6_EXTRA_DISTANCES = LABEL_SIZE * np.array([0.0, 0.4, 0.9, 1.5, 2.2, 3.0, 4.0, 5.0])

LEFT_HALF = MarkerPath([(-1, -1), (0, -1), (0, 1), (-1, 1), (-1, -1)])
RIGHT_HALF = MarkerPath([(0, -1), (1, -1), (1, 1), (0, 1), (0, -1)])


# -----------------------------------------------------------------------------
# Label placement
# -----------------------------------------------------------------------------


def _overlap(a, b) -> float:
    """Overlap area of two boxes (x0, y0, x1, y1)."""
    return (max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0.0, min(a[3], b[3]) - max(a[1], b[1])))


def _box_to_point(box, point) -> float:
    dx = max(box[0] - point[0], 0.0, point[0] - box[2])
    dy = max(box[1] - point[1], 0.0, point[1] - box[3])
    return float(np.hypot(dx, dy))


def _projected(ax, P: np.ndarray) -> np.ndarray:
    """2D data coordinates of points; 3D points are projected with the current view."""
    if P.shape[1] == 2:
        return P
    x, y, _ = proj3d.proj_transform(P[:, 0], P[:, 1], P[:, 2], ax.get_proj())
    return np.column_stack([x, y])


def _drawn_text(fig) -> list[Text]:
    """Tick labels inside the axis ranges, axis titles, and figure-level text.

    Matplotlib keeps unused tick labels at stale positions, so only ticks within
    each axis's view interval are included.
    """
    texts = list(fig.texts)
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis, getattr(ax, "zaxis", None)):
            if axis is None:
                continue
            lo, hi = sorted(axis.get_view_interval())
            tol = 1e-9 * max(hi - lo, 1.0)
            locs = axis.get_majorticklocs()
            for tick, loc in zip(axis.get_major_ticks(len(locs)), locs):
                if lo - tol <= loc <= hi + tol:
                    texts.append(tick.label1)
            texts.append(axis.label)
    return [t for t in texts if t.get_visible() and t.get_text().strip()]


def _text_obstacles(fig, renderer) -> list[tuple]:
    """Boxes of all text already on the figure (ticks, axis titles, legend)."""
    boxes = [tuple(t.get_window_extent(renderer).extents) for t in _drawn_text(fig)]
    for ax in fig.axes:
        if ax.get_legend() is not None:
            boxes.append(tuple(ax.get_legend().get_window_extent(renderer).extents))
    return boxes


def _grow(box, amount):
    return (box[0] - amount, box[1] - amount, box[2] + amount, box[3] + amount)


def _center(box) -> np.ndarray:
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def _length_inside(p0, p1, box) -> float:
    """Length of the segment p0-p1 that lies inside box (Liang-Barsky clipping)."""
    d = np.asarray(p1, float) - np.asarray(p0, float)
    t0, t1 = 0.0, 1.0
    for p, q in ((-d[0], p0[0] - box[0]), (d[0], box[2] - p0[0]),
                 (-d[1], p0[1] - box[1]), (d[1], box[3] - p0[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return 0.0
        elif p < 0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
    return float(max(0.0, t1 - t0) * np.hypot(d[0], d[1]))


def _segments_cross(a0, a1, b0, b1) -> bool:
    def side(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return side(a0, a1, b0) * side(a0, a1, b1) < 0 and side(b0, b1, a0) * side(b0, b1, a1) < 0


def _choose_boxes(anchors, sizes, clearance, points, owners, marker_boxes, text_boxes, bounds,
                  extra_distances, spacing=0.0, leader_gap=np.inf, segments=(),
                  segment_owners=()):
    """Pick one candidate box per label, minimizing a weighted overlap cost.

    Labels in crowded areas choose first; then every label is re-chosen given
    the others until no label moves. Labels must stay `spacing` apart from each
    other (pixels); this does not push a label away from its own point. A label
    farther than `leader_gap` from its anchor gets a leader line, and labels are
    kept off other labels' leader lines and off other products' `segments`.
    """
    n = len(anchors)
    candidates = []
    for i in range(n):
        boxes = []
        w, h = sizes[i]
        for extra in extra_distances:
            for angle in _DIRECTIONS:
                dx, dy = np.cos(angle), np.sin(angle)
                to_edge = min(w / 2 / abs(dx) if abs(dx) > 1e-9 else np.inf,
                              h / 2 / abs(dy) if abs(dy) > 1e-9 else np.inf)
                distance = clearance + extra + to_edge
                cx, cy = anchors[i][0] + distance * dx, anchors[i][1] + distance * dy
                preference = 2.0 * extra * h + 0.2 * (1.0 - dx) * h * h  # close, then rightward
                boxes.append(((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), preference))
        candidates.append(boxes)

    def cost(i, box, preference, chosen):
        h = box[3] - box[1]
        area = (box[2] - box[0]) * h
        total = preference
        spaced = _grow(box, spacing)
        total += 10.0 * sum(_overlap(spaced, chosen[j]) for j in chosen if j != i)
        total += 10.0 * sum(_overlap(box, t) for t in text_boxes)
        total += 6.0 * sum(_overlap(box, m) for m in marker_boxes)
        total += 10.0 * (area - _overlap(box, bounds))
        # A label must sit closer to its own point than to any other product's point.
        own = _box_to_point(box, anchors[i])
        nearest_other = min((_box_to_point(box, p) for p, o in zip(points, owners) if o != i),
                            default=np.inf)
        total += 4.0 * h * max(0.0, own + clearance - nearest_other)

        # Leader lines: keep labels off other labels' leaders, keep this label's
        # leader from running through other labels, and avoid crossing leaders.
        has_leader = own > leader_gap
        for j, other in chosen.items():
            if j == i:
                continue
            other_has_leader = _box_to_point(other, anchors[j]) > leader_gap
            if other_has_leader:
                total += 10.0 * h * _length_inside(anchors[j], _center(other), box)
            if has_leader:
                total += 10.0 * (other[3] - other[1]) * _length_inside(
                    anchors[i], _center(box), other)
            if has_leader and other_has_leader and _segments_cross(
                    anchors[i], _center(box), anchors[j], _center(other)):
                total += 1.0 * h * h

        # Other products' connecting lines (Figure 6).
        for (s0, s1), o in zip(segments, segment_owners):
            if o != i:
                total += 4.0 * h * _length_inside(s0, s1, box)
        return total

    distances = np.linalg.norm(anchors[:, None, :] - anchors[None, :, :], axis=2)
    crowding = (distances < 2 * max(max(s) for s in sizes)).sum(axis=1)
    order = np.argsort(-crowding, kind="stable")

    chosen: dict[int, tuple] = {}
    for _ in range(10):
        changed = False
        for i in order:
            box = min(candidates[i], key=lambda c: cost(i, c[0], c[1], chosen))[0]
            if chosen.get(i) != box:
                chosen[i], changed = box, True
        if not changed:
            break
    return [chosen[i] for i in range(n)]


def place_labels(ax, P: np.ndarray, figure_name: str, marker_radius: float,
                 obstacle_points: np.ndarray | None = None,
                 obstacle_owners: np.ndarray | None = None, keep_inside_axes: bool = False,
                 spacing: float = 0.0, extra_distances: np.ndarray = _EXTRA_DISTANCES,
                 segments: np.ndarray | None = None):
    """Label each product at P (11 x 2 or 11 x 3 data coordinates).

    Call after everything else is drawn and the limits, view and layout are
    final. obstacle_points (owned by product obstacle_owners) are plotted points
    other than the anchors; by default the anchors themselves are the points.
    marker_radius is the clearance around each anchor, spacing the clear space
    kept around each label, and extra_distances how much farther than the
    closest position a label may move (all in points). segments (11 x 2 x 2,
    data coordinates) are lines drawn for each product, which other products'
    labels should not cover.
    """
    nudges = LABEL_NUDGES.get(figure_name, {})
    unknown = set(nudges) - set(FIGURE_LABELS)
    if unknown:
        raise ValueError(f"LABEL_NUDGES[{figure_name!r}] has unknown labels: {sorted(unknown)}")

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72.0   # pixels per point

    xy = _projected(ax, P)
    anchors = ax.transData.transform(xy)
    if obstacle_points is None:
        points, owners = anchors, np.arange(len(anchors))
    else:
        points = ax.transData.transform(_projected(ax, obstacle_points))
        owners = np.asarray(obstacle_owners)

    text_boxes = _text_obstacles(fig, renderer)
    sizes = []
    for label in FIGURE_LABELS:
        probe = ax.annotate(label, xy=(0, 0), fontsize=LABEL_SIZE)
        extent = probe.get_window_extent(renderer)
        probe.remove()
        pad = 2 * 0.15 * LABEL_SIZE * px   # background box padding plus a little air
        sizes.append((extent.width + pad, extent.height + pad))

    r = 0.5 * MARKER_DIAMETER * OTHER_MARKER_SCALE * px
    marker_boxes = [(x - r, y - r, x + r, y + r) for x, y in points]
    m = CANVAS_MARGIN * px
    frame = ax.get_window_extent(renderer) if keep_inside_axes else fig.bbox
    bounds = (frame.x0 + m, frame.y0 + m, frame.x1 - m, frame.y1 - m)

    clearance = (marker_radius + LABEL_GAP) * px
    segment_px = [] if segments is None else [
        ax.transData.transform(np.asarray(s, float)) for s in segments]
    boxes = _choose_boxes(anchors, sizes, clearance, points, owners, marker_boxes, text_boxes,
                          bounds, extra_distances=np.asarray(extra_distances) * px,
                          spacing=spacing * px,
                          leader_gap=(marker_radius + LEADER_THRESHOLD) * px,
                          segments=segment_px, segment_owners=range(len(segment_px)))

    for i, label in enumerate(FIGURE_LABELS):
        box = boxes[i]
        center = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        offset = (center - anchors[i]) / px + np.asarray(nudges.get(label, (0.0, 0.0)))
        w, h = (s / px for s in sizes[i])
        gap = np.hypot(max(abs(offset[0]) - w / 2, 0.0), max(abs(offset[1]) - h / 2, 0.0))
        leader = None
        if gap > marker_radius + LEADER_THRESHOLD:
            leader = dict(LEADER_STYLE, shrinkA=0, shrinkB=marker_radius + 1)
        ax.annotate(label, xy=tuple(xy[i]), xytext=tuple(offset), textcoords="offset points",
                    ha="center", va="center", fontsize=LABEL_SIZE, bbox=LABEL_BACKGROUND,
                    arrowprops=leader, annotation_clip=False, zorder=5)


# -----------------------------------------------------------------------------
# Shared 3-D layout (Figures 1-5)
# -----------------------------------------------------------------------------


def _marker_area(scale: float = 1.0) -> float:
    return (MARKER_DIAMETER * scale) ** 2


def _scatter_products(ax, P: np.ndarray) -> None:
    """Liquids as circles, unit doses as squares, Other as a half-and-half square."""
    ax.scatter(P[LIQUID, 0], P[LIQUID, 1], P[LIQUID, 2], marker="o", s=_marker_area(),
               facecolors=COLOR_A, depthshade=False, **MARKER_EDGE)
    ax.scatter(P[UNIT_DOSE, 0], P[UNIT_DOSE, 1], P[UNIT_DOSE, 2], marker="s", s=_marker_area(),
               facecolors=COLOR_B, depthshade=False, **MARKER_EDGE)
    x, y, z = P[OTHER]
    for marker, color in ((LEFT_HALF, COLOR_B), (RIGHT_HALF, COLOR_A)):
        ax.scatter([x], [y], [z], marker=marker, s=_marker_area(OTHER_MARKER_SCALE),
                   facecolors=color, depthshade=False, **MARKER_EDGE)


def axis_limits(arrays, pad: float):
    stacked = np.vstack(arrays)
    lo, hi = stacked.min(axis=0), stacked.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    return [(lo[j] - pad * span[j], hi[j] + pad * span[j]) for j in range(3)]


def _content_box(fig, ax) -> tuple[float, float, float, float]:
    """Pixel extent of what is actually drawn: the 3-D box corners and all axis text."""
    renderer = fig.canvas.get_renderer()
    limits = (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())
    corners = np.array([(x, y, z) for x in limits[0] for y in limits[1] for z in limits[2]])
    points = ax.transData.transform(_projected(ax, corners))
    boxes = [t.get_window_extent(renderer) for t in _drawn_text(fig)]
    return (min([points[:, 0].min()] + [b.x0 for b in boxes]),
            min([points[:, 1].min()] + [b.y0 for b in boxes]),
            max([points[:, 0].max()] + [b.x1 for b in boxes]),
            max([points[:, 1].max()] + [b.y1 for b in boxes]))


def _fit_inside_canvas(fig, ax) -> None:
    """Scale and center the 3-D box so the box and its axis text fill the canvas.

    Text keeps its size while the box scales, so this iterates: each pass sets
    the zoom from how much room is left over and recenters the content.
    """
    margin = CANVAS_MARGIN * fig.dpi / 72.0
    room_w = fig.bbox.width - 2 * margin
    room_h = fig.bbox.height - 2 * margin
    zoom = 1.0
    for _ in range(20):
        ax.set_box_aspect(None, zoom=zoom)
        fig.canvas.draw()
        x0, y0, x1, y1 = _content_box(fig, ax)
        # Moving the axes moves the box and its text together, so recentering is exact.
        position = ax.get_position()
        ax.set_position((position.x0 + (fig.bbox.width / 2 - (x0 + x1) / 2) / fig.bbox.width,
                         position.y0 + (fig.bbox.height / 2 - (y0 + y1) / 2) / fig.bbox.height,
                         position.width, position.height))
        scale = min(room_w / (x1 - x0), room_h / (y1 - y0))
        if 0.98 <= scale <= 1.0:
            break
        zoom *= scale if scale < 1.0 else min(scale, 1.5)
    fig.canvas.draw()


def map_3d(P: np.ndarray, path: Path, titles: tuple[str, str, str], limits=None) -> None:
    """Draw one 3-D product map with the shared layout and save it."""
    fig = plt.figure(figsize=FIGURE_SIZE)
    ax = fig.add_axes((0, 0, 1, 1), projection="3d")
    ax.set_proj_type("ortho")
    ax.view_init(**VIEW)
    _scatter_products(ax, P)
    if limits is not None:
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])
        ax.set_zlim(*limits[2])
    for axis, title in zip((ax.xaxis, ax.yaxis, ax.zaxis), titles):
        axis.set_major_locator(MaxNLocator(nbins=TICKS_PER_AXIS - 1))
        axis.set_tick_params(labelsize=TICK_SIZE, pad=0.25 * TICK_SIZE)
        axis.set_label_text(title, fontsize=TITLE_SIZE)
        axis.labelpad = 0.9 * TICK_SIZE
    _fit_inside_canvas(fig, ax)
    place_labels(ax, P, path.stem, marker_radius=0.5 * MARKER_DIAMETER)
    fig.savefig(path)
    plt.close(fig)


def persistent_factor_map(P: np.ndarray, path: Path) -> None:
    """Figure 1."""
    map_3d(P, path, ("Form", "Positioning", "Fragrance"))


def persistent_mds_map(P: np.ndarray, factor_coordinates: np.ndarray, path: Path) -> None:
    """Figure 2 (axis limits cover both the MDS and the Figure 1 coordinates)."""
    map_3d(P, path, ("Form", "Positioning", "Fragrance"),
           limits=axis_limits([factor_coordinates, P], pad=0.09))


def period_map(P: np.ndarray, path: Path, limits) -> None:
    """Figures 3-5 (shared axis limits across all six panels)."""
    map_3d(P, path, ("Form", "Positioning", "Quality"), limits=limits)


# -----------------------------------------------------------------------------
# Figure 6
# -----------------------------------------------------------------------------


def overlay_map(Xr: np.ndarray, Xp: np.ndarray, path: Path) -> None:
    """Figure 6: persistent and period-error MDS, one segment per product.

    Each label is anchored at the midpoint of its product's segment. Axis
    limits come from the data (equal scale on both axes) and the legend sits
    above the plot.
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    for i in range(11):
        ax.plot([Xr[i, 0], Xp[i, 0]], [Xr[i, 1], Xp[i, 1]], color="0.75", lw=1.0, zorder=1)
    ax.scatter(Xr[:, 0], Xr[:, 1], marker="o", s=_marker_area(), facecolors=COLOR_A,
               label="Persistent RE", zorder=3, **MARKER_EDGE)
    ax.scatter(Xp[:, 0], Xp[:, 1], marker="s", s=_marker_area(), facecolors=COLOR_B,
               label="Period error", zorder=3, **MARKER_EDGE)

    points = np.vstack([Xr, Xp])
    lo, hi = points.min(axis=0), points.max(axis=0)
    pad = 0.15 * (hi - lo).max()   # room for labels at the edges
    lo, hi = lo - pad, hi + pad
    ax.set_xlim(lo[0], hi[0])      # provisional; replaced below once the layout is known
    ax.set_ylim(lo[1], hi[1])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=TICKS_PER_AXIS))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=TICKS_PER_AXIS))
    ax.tick_params(labelsize=TICK_SIZE)
    ax.set_xlabel("Aligned MDS 1", fontsize=TITLE_SIZE)
    ax.set_ylabel("Aligned MDS 2", fontsize=TITLE_SIZE)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              fontsize=LEGEND_SIZE, handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(pad=0.4)

    # Equal scale on both axes: widen whichever range is relatively shorter so the
    # data fill the plot area exactly.
    fig.canvas.draw()
    frame = ax.get_window_extent()
    per_pixel = max((hi[0] - lo[0]) / frame.width, (hi[1] - lo[1]) / frame.height)
    center = (lo + hi) / 2
    ax.set_xlim(center[0] - per_pixel * frame.width / 2, center[0] + per_pixel * frame.width / 2)
    ax.set_ylim(center[1] - per_pixel * frame.height / 2, center[1] + per_pixel * frame.height / 2)

    owners = np.concatenate([np.arange(11), np.arange(11)])
    place_labels(ax, 0.5 * (Xr + Xp), path.stem, marker_radius=0.0,
                 obstacle_points=points, obstacle_owners=owners, keep_inside_axes=True,
                 spacing=FIGURE6_LABEL_SPACING, extra_distances=_FIGURE6_EXTRA_DISTANCES,
                 segments=np.stack([Xr, Xp], axis=1))
    fig.savefig(path)
    plt.close(fig)
