#!/usr/bin/env python3
"""fieldgrid.py -- layout shared by FigS03 to FigS08 (spatial figures).

Rows = configurations (at most six); columns (a) h at t = T/2 = 2.5, (b) h at t = T,
(c) error h - h0 at T. Seed = the one with the median l2 at T of its configuration
(common.median_seed). Field colours, under / over, colour bar, longitude 0..2 pi and graticule
are Fig04's (common.draw_field, field_axes, field_colorbar). Error: discrete RdBu_r, 11 bins
(style_ext.err_norm), ONE limit per row = style_ext.nice_limit(max |h - h0| of that row),
each row with its own vertical error colour bar labelled with its limit. l2 at T is printed
in column (b)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import supp_common as s

c, sx = s.c, s.sx
HEADS = [r"$t = T/2$", r"$t = T$", r"Error $h - h_0$ at $t = T$"]


def make(name, rows):
    """rows: [(conf, row, label)] with label in words, '\\n' allowed."""
    assert len(rows) <= 6
    used, csv, info = [], [], []
    n = len(rows)
    fig = plt.figure(figsize=(sx.WIDTH, 1.32 * n + 0.75), constrained_layout=True)
    gs = fig.add_gridspec(n + 1, 4, height_ratios=[1] * n + [0.085],
                          width_ratios=[1, 1, 1, 0.045])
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
        used.append(dict(figure=name, row=flat, conf=s.LABEL[conf], run_id=rid,
                         seed=c.seed_of(rid), file=f"{f}/{rid}/pred_fixed.npy (index 6 and 12)",
                         note="median-l2 seed; l2 of the 3 seeds: " +
                              ", ".join(f"{r[0]}={r[2]:.4f}" for r in L)))
        info.append(dict(figure=name, row=flat, configuration=s.LABEL[conf],
                         median_seed=c.seed_of(rid), l2_T=l2,
                         l2_T_all_seeds="; ".join(f"seed {c.seed_of(r[0])}: {r[2]:.4f}" for r in L),
                         max_abs_error=emax, error_limit=lim,
                         h_min_T=float(hT.min()), h_max_T=float(hT.max())))
        for j, (kind, h) in enumerate((("h", hh), ("h", hT), ("e", err))):
            ax = fig.add_subplot(gs[i, j])
            im = c.draw_field(ax, h, kind, lim)
            if kind == "h":
                im_h = im
            else:
                im_e = im
            c.field_axes(ax, xlabel=(i == n - 1), ylabel=(j == 0))
            if j == 0:
                ax.set_ylabel(lab, fontsize=8.5)
            if i == 0:
                ax.set_title(HEADS[j], fontsize=9, pad=3)
            if j == 1:
                c.corner(ax, rf"$\ell_2$ = {l2:.3f}")
            s.ss.panel_letter(ax, k, on_map=(kind == "h")); k += 1
            csv.append(c.field_rows(f"{flat} | {HEADS[j]}", h).assign(
                configuration=s.LABEL[conf], seed=c.seed_of(rid), l2_T=l2,
                error_colour_limit_of_row=lim, max_abs_error_of_row=emax))
        cb = c.err_colorbar(fig, im_e, lim, cax=fig.add_subplot(gs[i, 3]),
                            orientation="vertical", label=rf"limit $\pm${lim:g}")
        cb.ax.tick_params(labelsize=8)
    c.field_colorbar(fig, im_h, cax=fig.add_subplot(gs[n, 0:2]))
    c.save(fig, name)
    df = pd.concat([pd.DataFrame(info).assign(panel="row summary"),
                    pd.concat(csv, ignore_index=True)], ignore_index=True)
    c.write_csv(name, df)
    c.finish(name, used)
    return info
