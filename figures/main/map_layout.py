#!/usr/bin/env python3
"""map_layout.py -- explicit layout for the map figures (Fig03, Fig04, Fig07; reusable by the
Supplement map figures in supp_figs_v1). Layout only: it creates and places axes, it never
draws data.

The figure is sized from the maps, not the other way round:
  * width = the page width given (figstyle COL2); every map cell is exactly 2:1
    (longitude 0..2 pi by latitude -pi/2..pi/2), gap between columns WS x map width, between
    map rows HS x map height;
  * margins and the bands for headers, longitude labels, colour bars and curves are measured
    from the drawn text (renderer bounding boxes), plus PAD = savefig.pad_inches on the outer
    edges, so figstyle's save (bbox_inches='tight') keeps the page width;
  * the figure height is the sum of these bands (no extra fixed height).
constrained_layout is off; every axes is placed with fig.add_axes / set_position.

Colour bars: the horizontal field bar spans exactly from the left edge of the first to the
right edge of the last field column; each vertical error bar has exactly the bottom and top
of the error maps of its row. The bar box includes the extension triangles (matplotlib draws
them inside the colour bar axes box).

check() prints and returns: colour bar edges against their maps, map aspect, the fraction of
the saved figure area covered by map and curve axes, and text overlaps (renderer bounding
boxes: text with text, text with another axes, colour bars with tick labels, text drawn on a
map inside its panel)."""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.text import Text

WS, HS = 0.05, 0.10        # column gap / map width, row gap / map height
GAP = 0.05                 # in: label to next element
CB_PAD, CB_W = 0.05, 0.08  # in: vertical error bar, gap to its maps and width
CB_FRAC = 0.035            # horizontal field bar thickness / figure height
CURVE_H = 0.8              # curve row height / map height
TOL = 0.002                # figure fraction


def pad_in():
    return float(plt.rcParams["savefig.pad_inches"])


class MapLayout:
    """nrows x ncols map cells; optional vertical error bar per row (right of err_cols),
    one horizontal field bar under field_cols (first, last), optional curve row under the
    field bar with one curve panel per column (same left and right edges as the maps)."""

    def __init__(self, width, nrows, ncols, field_cols, err_cols=(), curves=False,
                 empty=(), ws=WS, hs=HS, aspect=2.0, thin=True):
        # aspect: map width / height (2.0 = undistorted; a smaller value makes rows taller);
        # thin: allow thin_bar_labels() to hide every second error bar label
        self.aspect, self.thin = aspect, thin
        self.W, self.nr, self.nc = width, nrows, ncols
        self.field_cols, self.err_cols, self.ws, self.hs = field_cols, tuple(err_cols), ws, hs
        # measured at the save dpi, so text extents are those of the saved PNG
        self.fig = plt.figure(figsize=(width, 4.0), constrained_layout=False,
                              dpi=plt.rcParams["savefig.dpi"])
        box = [0.4, 0.4, 0.2, 0.1]
        self.empty = set(empty)
        self.maps = [[None if (i, j) in self.empty else self.fig.add_axes(box)
                      for j in range(ncols)] for i in range(nrows)]
        self.ecb = [self.fig.add_axes(box) for _ in range(nrows)] if err_cols else []
        self.fcb = self.fig.add_axes(box)
        self.curves = []
        if curves:
            self.curves = [self.fig.add_axes(box)]
            self.curves += [self.fig.add_axes(box, sharey=self.curves[0])
                            for _ in range(ncols - 1)]
        self.notes, self.row_labels, self.legend = [], [], None
        # measured bands (in), refined by fit()
        self.m = dict(left=0.7, right=0.7, top=0.3, below_maps=0.35, below_fcb=0.35,
                      curve_top=0.1, curve_bottom=0.35, legend=0.15)
        self.H = 4.0
        self._place()

    # ---------------------------------------------------------------- additions --------
    def note(self, i, j, text, **kw):
        """Small note in an empty cell (the cell keeps the size of a map)."""
        kw.setdefault("fontsize", 8); kw.setdefault("color", "0.3")
        t = self.fig.text(0, 0, text, ha="center", va="center", **kw)
        self.notes.append((i, j, t))
        return t

    def row_label(self, i, text, **kw):
        """Row label for a row whose left cell is empty: same x as the left-column labels."""
        kw.setdefault("fontsize", plt.rcParams["axes.labelsize"])
        t = self.fig.text(0, 0, text, rotation=90, ha="center", va="center", **kw)
        self.row_labels.append((i, t))
        return t

    def curve_legend(self, handles, labels, **kw):
        """One line of legend under the curve panels, centred on them."""
        kw.setdefault("frameon", False)
        self.legend = self.fig.legend(handles, labels, loc="upper center", ncol=len(labels),
                                      borderaxespad=0, handlelength=2.2, columnspacing=1.6,
                                      **kw)
        return self.legend

    # ---------------------------------------------------------------- geometry ---------
    def geometry(self):
        m, W = self.m, self.W
        right = m["right"]
        n = self.nc
        w = (W - m["left"] - right) / (n + (n - 1) * self.ws)
        h = w / self.aspect
        xs = [m["left"] + j * w * (1 + self.ws) for j in range(n)]
        ys = [m["top"] + i * h * (1 + self.hs) for i in range(self.nr)]   # from the top
        y = ys[-1] + h + m["below_maps"] + GAP
        tb = CB_FRAC * self.H
        fcb_y = y
        y += tb + m["below_fcb"]
        cy = None
        if self.curves:
            y += GAP + m["curve_top"]
            cy = y
            y += CURVE_H * h + m["curve_bottom"]
            if self.legend is not None:
                y += GAP + m["legend"]
        H = y + pad_in()
        return dict(w=w, h=h, xs=xs, ys=ys, fcb_y=fcb_y, tb=tb, cy=cy, H=H,
                    leg_y=None if cy is None else cy + CURVE_H * h + m["curve_bottom"] + GAP)

    def _rect(self, x, ytop, w, h):
        return [x / self.W, 1 - (ytop + h) / self.H, w / self.W, h / self.H]

    def _place(self):
        g = self.geometry()
        self.H = g["H"]
        self.fig.set_size_inches(self.W, self.H)
        g = self.geometry()                     # tb depends on H
        w, h = g["w"], g["h"]
        for i in range(self.nr):
            for j in range(self.nc):
                if self.maps[i][j] is not None:
                    self.maps[i][j].set_position(self._rect(g["xs"][j], g["ys"][i], w, h))
        for i, ax in enumerate(self.ecb):
            x = g["xs"][max(self.err_cols)] + w + CB_PAD
            ax.set_position(self._rect(x, g["ys"][i], CB_W, h))
        a, b = self.field_cols
        self.fcb.set_position(self._rect(g["xs"][a], g["fcb_y"], g["xs"][b] + w - g["xs"][a],
                                         g["tb"]))
        for j, ax in enumerate(self.curves):
            ax.set_position(self._rect(g["xs"][j], g["cy"], w, CURVE_H * h))
        for i, j, t in self.notes:
            r = self._rect(g["xs"][j], g["ys"][i], w, h)
            t.set_position((r[0] + r[2] / 2, r[1] + 0.40 * r[3]))
        if self.legend is not None:
            x0 = g["xs"][0] / self.W
            x1 = (g["xs"][-1] + w) / self.W
            self.legend.set_bbox_to_anchor(((x0 + x1) / 2, 1 - g["leg_y"] / self.H),
                                           transform=self.fig.transFigure)
        self.g = g

    # ---------------------------------------------------------------- measuring --------
    def _ovh(self, ax, outer=False):
        """(left, right, top, bottom) in inches that ax's decorations stick out of its box."""
        r = self.fig.canvas.get_renderer()
        tb = ax.get_tightbbox(r)
        p = ax.get_position(original=outer).transformed(self.fig.transFigure)
        d = self.fig.dpi
        return np.maximum([(p.x0 - tb.x0) / d, (tb.x1 - p.x1) / d,
                           (tb.y1 - p.y1) / d, (p.y0 - tb.y0) / d], 0)

    def _measure(self):
        P = pad_in()
        present = [(i, j, ax) for i, row in enumerate(self.maps) for j, ax in enumerate(row)
                   if ax is not None]
        top = max(self._ovh(ax)[2] for i, j, ax in present if i == 0)
        left = [self._ovh(ax)[0] for i, j, ax in present if j == 0]
        right = [self._ovh(ax)[1] for i, j, ax in present if j == self.nc - 1]
        if self.ecb:
            right += [CB_PAD + CB_W + self._ovh(ax, outer=True)[1] for ax in self.ecb]
        if self.curves:
            left.append(self._ovh(self.curves[0])[0])
            right.append(self._ovh(self.curves[-1])[1])
            self.m["curve_top"] = max(self._ovh(a)[2] for a in self.curves)
            self.m["curve_bottom"] = max(self._ovh(a)[3] for a in self.curves)
        if self.legend is not None:
            bb = self.legend.get_window_extent(self.fig.canvas.get_renderer())
            self.m["legend"] = bb.height / self.fig.dpi
        last = [ax for i, j, ax in present if i == self.nr - 1]
        self.m.update(left=P + max(left), right=P + max(right), top=P + top,
                      below_maps=max(self._ovh(ax)[3] for ax in last),
                      below_fcb=self._ovh(self.fcb, outer=True)[3])

    def _place_row_labels(self):
        """x of the left-column row labels (y labels of the first map in a row)."""
        r = self.fig.canvas.get_renderer()
        ref = [row[0].yaxis.label for row in self.maps if row[0] is not None]
        if not ref or not self.row_labels:
            return
        bb = ref[0].get_window_extent(r).transformed(self.fig.transFigure.inverted())
        for i, t in self.row_labels:
            yt = self.g["ys"][i] + self.g["h"] / 2
            t.set_position(((bb.x0 + bb.x1) / 2, 1 - yt / self.H))

    def edge_ticks(self):
        """Keep the end tick labels of every map inside its own span, so labels of
        neighbouring panels cannot meet across the small gaps: longitude 0 left-aligned and
        2 pi right-aligned, latitude -pi/2 bottom-aligned and pi/2 top-aligned."""
        for row in self.maps:
            for ax in row:
                if ax is None:
                    continue
                xl = [t for t in ax.get_xticklabels() if t.get_text()]
                yl = [t for t in ax.get_yticklabels() if t.get_text()]
                if xl:
                    xl[0].set_ha("left"); xl[-1].set_ha("right")
                if yl:
                    yl[0].set_va("bottom"); yl[-1].set_va("top")

    def thin_bar_labels(self):
        """Vertical error bars: if neighbouring tick labels are closer than 0.3 of a label
        height, keep every second label (ticks and colour levels unchanged)."""
        r = self.fig.canvas.get_renderer()
        for ax in self.ecb:
            lab = [t for t in ax.get_yticklabels() if t.get_text() and t.get_visible()]
            if len(lab) < 3:
                continue
            bb = sorted((t.get_window_extent(r) for t in lab), key=lambda b: b.y0)
            gap = min(b2.y0 - b1.y1 for b1, b2 in zip(bb, bb[1:]))
            if gap < 0.3 * bb[0].height:
                for k, t in enumerate(ax.get_yticklabels()):
                    if k % 2:
                        t.set_visible(False)
                self.thinned = True

    def fit(self, n=3):
        import style_ext                       # Fonts v3: final sizes before measuring
        style_ext.bold_all(self.fig)
        self.edge_ticks()
        self.fig.canvas.draw()
        if self.thin:
            self.thin_bar_labels()
        for _ in range(n):
            self.fig.canvas.draw()
            self._measure()
            self._place()
        self.fig.canvas.draw()
        self._place_row_labels()
        self.fig.canvas.draw()
        return self

    # ---------------------------------------------------------------- checks -----------
    def check(self, name, out_dir=None):
        fig = self.fig
        fig.canvas.draw()
        rows = []
        tr = fig.transFigure
        a, b = self.field_cols
        ref = [row for row in self.maps if row[a] is not None and row[b] is not None][0]
        L, R = ref[a].get_position().x0, ref[b].get_position().x1
        cb = self.fcb.get_position(original=True)
        inner = self.fcb.get_position()
        rows += [dict(item="field colour bar left edge", bar=cb.x0, maps=L),
                 dict(item="field colour bar right edge", bar=cb.x1, maps=R),
                 dict(item="field colour bar inner (without triangles) left / right",
                      bar=f"{inner.x0:.4f} / {inner.x1:.4f}", maps="", status="info")]
        for i, ax in enumerate(self.ecb):
            p = ax.get_position(original=True)
            for j in self.err_cols:
                q = self.maps[i][j].get_position()
                rows += [dict(item=f"error bar row {i + 1} bottom vs map col {j + 1}",
                              bar=p.y0, maps=q.y0),
                         dict(item=f"error bar row {i + 1} top vs map col {j + 1}",
                              bar=p.y1, maps=q.y1)]
        for r_ in rows:
            if "status" not in r_:
                r_["diff"] = abs(r_["bar"] - r_["maps"])
                r_["status"] = "PASS" if r_["diff"] <= TOL else "FAIL"
        for i, row in enumerate(self.maps):
            for j, ax in enumerate(row):
                if ax is None:
                    continue
                p = ax.get_position().transformed(tr)
                ratio = p.width / p.height
                rows.append(dict(item=f"map r{i + 1} c{j + 1} width / height", bar=ratio,
                                 maps=self.aspect, diff=abs(ratio - self.aspect),
                                 status="PASS" if abs(ratio - self.aspect) < 0.01
                                 else "FAIL"))
        af = area_fraction(fig)
        rows.append(dict(item="area fraction maps + curves (saved figure)", bar=af["fraction"],
                         maps="", status="info",
                         note=f"saved {af['w_in']:.3f} x {af['h_in']:.3f} in"))
        ov = overlaps(fig, cbar_outer=True)
        rows.append(dict(item="text overlaps", bar=len(ov), maps=0,
                         status="PASS" if not ov else "FAIL", note="; ".join(ov[:20])))
        df = pd.DataFrame(rows)
        print(f"layout {name}: figure {self.W:.3f} x {self.H:.3f} in")
        print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        if out_dir:
            df.to_csv(os.path.join(out_dir, f"_layout_{name}.csv"), index=False)
        assert (df.status != "FAIL").all(), f"layout check failed for {name}"
        return df


# -------------------------------------------------------------------- generic checks ---
def _figs(fig):
    """The figure and all its subfigures (recursively)."""
    out = [fig]
    for sf in getattr(fig, "subfigs", []):
        out += _figs(sf)
    return out


def _axes(fig):
    return list(dict.fromkeys(ax for f in _figs(fig) for ax in f.axes))


def _legends(fig):
    return list(dict.fromkeys(lg for f in _figs(fig) for lg in f.legends))


def _ftexts(fig):
    return list(dict.fromkeys(t for f in _figs(fig) for t in f.texts))

def plot_axes(fig):
    """Map and curve axes: visible axes that are not colour bars."""
    return [ax for ax in _axes(fig) if ax.axison and not hasattr(ax, "_colorbar")
            and ax.get_visible()]


def area_fraction(fig):
    """Area of map and curve axes (drawn box) / area of the saved figure (bbox tight +
    savefig.pad_inches, as figstyle's save)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    d = fig.dpi
    tb = fig.get_tightbbox(r)                     # inches
    P = pad_in()
    W, H = tb.width + 2 * P, tb.height + 2 * P
    A = sum(ax.get_position().width * fig.get_figwidth() *
            ax.get_position().height * fig.get_figheight() for ax in plot_axes(fig))
    return dict(fraction=A / (W * H), w_in=W, h_in=H, axes_area_in2=A, n_axes=len(plot_axes(fig)),
                dpi=d)


def _texts(fig, r):
    out = []
    for ax in _axes(fig):
        if not ax.get_visible():
            continue
        cands = [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label]
        for axis in (ax.xaxis, ax.yaxis):           # only tick labels inside the view (drawn)
            lo, hi = sorted(axis.get_view_interval())
            eps = 1e-9 * max(1.0, abs(hi - lo))
            cands += [t.label1 for t in axis.get_major_ticks()
                      if lo - eps <= t.get_loc() <= hi + eps]
        cands += list(ax.texts)
        for t in cands:
            if t.get_visible() and t.get_text().strip():
                out.append((t, ax, Text.get_window_extent(t, r)))   # annotation: text box only
    for t in _ftexts(fig):
        if t.get_visible() and t.get_text().strip():
            out.append((t, None, t.get_window_extent(r)))
    for lg in _legends(fig):
        out.append((lg, None, lg.get_window_extent(r)))
    for ax in _axes(fig):
        lg = ax.get_legend()
        if lg is not None:
            out.append((lg, ax, lg.get_window_extent(r)))
    return out


def _hit(a, b, eps=0.5):
    return (min(a.x1, b.x1) - max(a.x0, b.x0) > eps) and (min(a.y1, b.y1) - max(a.y0, b.y0) > eps)


def _name(t):
    s = t.get_text() if isinstance(t, Text) else "legend"
    return repr(s.replace("\n", " ")[:28])


def _anchored_in(t, ax):
    """True if the text's anchor point lies inside its axes (an in-panel annotation); labels
    deliberately placed outside the axes (e.g. group labels under the ticks) are not."""
    xy = t.get_transform().transform(t.get_position())
    u, v = ax.transAxes.inverted().transform(xy)
    return -1e-6 <= u <= 1 + 1e-6 and -1e-6 <= v <= 1 + 1e-6


def overlaps(fig, cbar_outer=True):
    """Text with text, text with another axes (colour bar box incl. triangles), and text
    placed on a map (panel letters, l2, notes inside axes) leaving its own panel."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    T = _texts(fig, r)
    boxes = []
    for ax in _axes(fig):
        if not ax.get_visible() or not ax.axison:
            continue
        p = ax.get_position(original=cbar_outer and hasattr(ax, "_colorbar"))
        boxes.append((ax, p.transformed(ax.figure.transSubfigure)))
    out = []
    for k, (t, ax, bb) in enumerate(T):
        for t2, ax2, bb2 in T[k + 1:]:
            if _hit(bb, bb2):
                out.append(f"text {_name(t)} / text {_name(t2)}")
        inside = isinstance(t, Text) and ax is not None and t in ax.texts and _anchored_in(t, ax)
        for axb, pb in boxes:
            if axb is ax:
                if inside and not (pb.x0 - 0.5 <= bb.x0 and bb.x1 <= pb.x1 + 0.5 and
                                   pb.y0 - 0.5 <= bb.y0 and bb.y1 <= pb.y1 + 0.5):
                    out.append(f"text {_name(t)} leaves its panel")
                continue
            if _hit(bb, pb):
                kind = "colour bar" if hasattr(axb, "_colorbar") else "axes"
                out.append(f"text {_name(t)} / {kind} {axb.get_label() or id(axb)}")
    return out


# -------------------------------------------------------------------- Fonts v3 checks ---
def _is_map(ax):
    from matplotlib.collections import QuadMesh
    return any(isinstance(cl, QuadMesh) for cl in ax.collections)


def _hits_data(ax, bb, r):
    """Does display bbox bb touch data drawn in ax (lines and markers in data coordinates,
    scatter, error bars, bands, bars)? Reference lines (axhline / axvline, grid) and maps are
    not data here."""
    from matplotlib.path import Path
    from matplotlib.collections import PathCollection, LineCollection, PolyCollection
    from matplotlib.transforms import Bbox
    b = Bbox.from_extents(bb.x0 + 1, bb.y0 + 1, bb.x1 - 1, bb.y1 - 1)
    for ln in ax.lines:
        if not ln.get_visible() or ln.get_transform() is not ax.transData:
            continue
        xy = ln.get_transform().transform(np.asarray(ln.get_xydata(), float))
        xy = xy[np.isfinite(xy).all(1)]
        if len(xy) == 0:
            continue
        if ln.get_linestyle() not in ("None", "none", "", " ") and len(xy) > 1:
            if Path(xy).intersects_bbox(b, filled=False):
                return "line"
        if ln.get_marker() not in (None, "None", "none", "", " "):
            rad = ln.get_markersize() * ax.figure.dpi / 72 / 2
            e = Bbox.from_extents(b.x0 - rad, b.y0 - rad, b.x1 + rad, b.y1 + rad)
            if e.count_contains(xy) > 0:
                return "marker"
    for cl in ax.collections:
        if not cl.get_visible():
            continue
        if isinstance(cl, PathCollection):
            off = cl.get_offset_transform().transform(np.asarray(cl.get_offsets(), float))
            if len(off) and b.count_contains(off) > 0:
                return "scatter"
        elif isinstance(cl, LineCollection):
            tr = cl.get_transform()
            for sg in cl.get_segments():
                if len(sg) > 1 and Path(tr.transform(sg)).intersects_bbox(b, filled=False):
                    return "error bar / segments"
        elif isinstance(cl, PolyCollection):
            tr = cl.get_transform()
            for pth in cl.get_paths():
                if tr.transform_path(pth).intersects_bbox(b, filled=True):
                    return "band"
    for pt in ax.patches:
        if pt.get_data_transform() is not ax.transData:   # axhspan / axvspan: reference band
            continue
        if pt.get_visible() and _hit(pt.get_window_extent(r), b, eps=0):
            return "bar"
    return None


def data_overlaps(fig):
    """Legends and texts inside a (non-map) axes that touch its data; texts outside the
    figure."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    out = []
    fb = fig.bbox
    for t, ax, bb in _texts(fig, r):
        if bb.x0 < fb.x0 - 0.5 or bb.y0 < fb.y0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y1 > fb.y1 + 0.5:
            out.append(f"text {_name(t)} outside the figure")
    for ax in _axes(fig):
        if not ax.get_visible() or not ax.axison or _is_map(ax) or hasattr(ax, "_colorbar"):
            continue
        items = [t for t in ax.texts if _anchored_in(t, ax)]
        if ax.get_legend() is not None:
            items.append(ax.get_legend())
        for t in items:
            if isinstance(t, Text) and not (t.get_visible() and t.get_text().strip()):
                continue
            # an annotation's arrow points at data by design: test its text box only
            bb = Text.get_window_extent(t, r) if isinstance(t, Text) else t.get_window_extent(r)
            hit = _hits_data(ax, bb, r)
            if hit:
                out.append(f"{_name(t)} on data ({hit})")
    for lg in _legends(fig):                     # figure legend inside some axes area
        bb = lg.get_window_extent(r)
        for ax in _axes(fig):
            if ax.axison and not _is_map(ax) and not hasattr(ax, "_colorbar") and \
                    _hit(bb, ax.get_window_extent(r)):
                hit = _hits_data(ax, bb, r)
                if hit:
                    out.append(f"figure legend on data ({hit})")
    return out


def layout_report(fig, name, out_dir=None):
    """Fonts v3 layout check of a finished figure (called by common.save before writing):
    overlaps() + data_overlaps(). Writes _fonts_v3_layout_<name>.csv; never raises."""
    ov = overlaps(fig, cbar_outer=True) + data_overlaps(fig)
    fs = sorted({round(t.get_fontsize(), 2) for t, _, _ in _texts(fig, fig.canvas.get_renderer())
                 if isinstance(t, Text)})
    row = dict(figure=name, width_in=round(fig.get_figwidth(), 4),
               height_in=round(fig.get_figheight(), 4), n_issues=len(ov),
               issues="; ".join(ov), font_sizes_in_figure=" ".join(map(str, fs)))
    if out_dir:
        pd.DataFrame([row]).to_csv(os.path.join(out_dir, f"_fonts_v3_layout_{name}.csv"),
                                   index=False)
    print(f"layout v3 {name}: {fig.get_figwidth():.3f} x {fig.get_figheight():.3f} in, "
          f"{len(ov)} issues" + (": " + "; ".join(ov[:12]) if ov else ""))
    return ov
