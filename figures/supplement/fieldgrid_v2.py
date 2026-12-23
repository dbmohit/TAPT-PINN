#!/usr/bin/env python3
"""fieldgrid_v2.py -- FigS03 to FigS08 (spatial figures) with the tight layout of
results_figs_v1/scripts/map_layout.py (as Fig03, Fig04, Fig07). Layout only.

Everything except the axes placement is exactly fieldgrid.make (which is not edited):
  * same rows (imported from the unchanged figS0x scripts), median-l2 seed, panels, colour
    maps, levels, one error limit per row (style_ext.nice_limit), labels, l2 in column (b);
  * the same data CSV content, written under the new name <name>_v2.
Changed: constrained_layout + GridSpec replaced by map_layout.MapLayout. Every map is exactly
2:1; the field colour bar spans columns (a) and (b) exactly; each row's vertical error bar has
exactly the height of that row's error map. The edge tick labels are anchored inward, and
there is a layout check (data/_layout_<name>_v2.csv: bar edges, map aspect, area fraction,
text overlaps). Outputs: figs/<name>_v2.pdf/.png; the v1 files are not touched."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import supp_common as s
import map_layout as ml                  # results_figs_v1/scripts (on the path via style_supp)

c, sx = s.c, s.sx
HEADS = [r"$t = T/2$", r"$t = T$", r"Error $h - h_0$ at $t = T$"]   # = fieldgrid.HEADS


def display(lab):
    """Row label as drawn: the same words, but "First-window-only" (1.07 in at 8.5 pt, longer
    than one map row pitch of 1.03 in) is broken at its own hyphen. The CSV keeps the label as
    in v1 (lines joined by spaces)."""
    # Fonts v3 (9 pt bold): every line wrapped at spaces and after hyphens so that no line is
    # longer than 0.85 in (a map row is about 1 in high); same words, same order
    import re
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    fp = FontProperties(family=plt.rcParams["font.family"], weight="bold", size=sx.FONT)
    wid = lambda t: TextPath((0, 0), t, prop=fp).get_extents().width / 72
    out = []
    for line in lab.split("\n"):
        toks = re.findall(r"[^ -]+-|[^ -]+", line)
        cur = ""
        for t in toks:
            cand = t if not cur else (cur + t if cur.endswith("-") else cur + " " + t)
            if cur and wid(cand) > 0.85:
                out.append(cur); cur = t
            else:
                cur = cand
        out.append(cur)
    return "\n".join(out)


def make(name, rows, hs=ml.HS):
    """rows: [(conf, row, label)] as in fieldgrid.make; writes <name>_v2."""
    assert len(rows) <= 6
    out = name + "_v2"
    used, csv, info = [], [], []
    n = len(rows)
    lay = ml.MapLayout(sx.WIDTH, nrows=n, ncols=3, field_cols=(0, 1), err_cols=(2,), hs=hs)
    fig = lay.fig
    k = 0
    for i, (conf, row, lab) in enumerate(rows):
        tc = s.ROW_TC[row]
        h0 = c.h0(tc)
        I = s.ids(conf, row)
        L = [(rid, f, c.l2_T(rid, f, tc)) for rid, f in I]
        rid, f, l2 = c.median_seed(L)
        p = c.pred(rid, f)
        hh, hT = p[c.IDX[2.5]], p[12]
        err = hT - h0
        emax = float(np.abs(err).max())
        lim = sx.nice_limit(emax)
        flat = lab.replace("\n", " ")
        used.append(dict(figure=out, row=flat, conf=s.LABEL[conf], run_id=rid,
                         seed=c.seed_of(rid), file=f"{f}/{rid}/pred_fixed.npy (index 6 and 12)",
                         note="median-l2 seed; l2 of the 3 seeds: " +
                              ", ".join(f"{r[0]}={r[2]:.4f}" for r in L)))
        info.append(dict(figure=name, row=flat, configuration=s.LABEL[conf],
                         median_seed=c.seed_of(rid), l2_T=l2,
                         l2_T_all_seeds="; ".join(f"seed {c.seed_of(r[0])}: {r[2]:.4f}" for r in L),
                         max_abs_error=emax, error_limit=lim,
                         h_min_T=float(hT.min()), h_max_T=float(hT.max())))
        for j, (kind, h) in enumerate((("h", hh), ("h", hT), ("e", err))):
            ax = lay.maps[i][j]
            im = c.draw_field(ax, h, kind, lim)
            if kind == "h":
                im_h = im
            else:
                im_e = im
            c.field_axes(ax, xlabel=(i == n - 1), ylabel=(j == 0))
            if j == 0:
                ax.set_ylabel(display(lab), labelpad=2)
            if i == 0:
                ax.set_title(HEADS[j], fontsize=9, pad=3)
            if j == 1:
                c.corner(ax, rf"$\ell_2$ = {l2:.3f}")
            s.ss.panel_letter(ax, k, on_map=(kind == "h")); k += 1
            csv.append(c.field_rows(f"{flat} | {HEADS[j]}", h).assign(
                configuration=s.LABEL[conf], seed=c.seed_of(rid), l2_T=l2,
                error_colour_limit_of_row=lim, max_abs_error_of_row=emax))
        cb = c.err_colorbar(fig, im_e, lim, cax=lay.ecb[i],
                            orientation="vertical", label=rf"limit $\pm${lim:g}")
        cb.ax.tick_params(labelsize=8)
    c.field_colorbar(fig, im_h, cax=lay.fcb)
    lay.fit().check(out, c.DATA)
    c.save(fig, out)
    df = pd.concat([pd.DataFrame(info).assign(panel="row summary"),
                    pd.concat(csv, ignore_index=True)], ignore_index=True)
    c.write_csv(out, df)
    c.finish(out, used)
    return info
