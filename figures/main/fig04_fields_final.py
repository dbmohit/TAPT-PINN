#!/usr/bin/env python3
"""Fig04_fields_final: rows C from G (route G->C), S from C (route C->S). Columns: exact h0,
From scratch at T, TAPT-PINN at T, error From scratch, error TAPT-PINN. Maps only (the
equatorial profile is the separate FigS_profile_final, same runs). Seed = median l2 at T of
the three; l2 in the corner of every prediction and error panel; one error limit per row
(C row, S row), each row with its own error colour bar, as in Fig03."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c
import map_layout as ml

NAME = "Fig04_fields_final"
ROWS = [("GC", "Cosine bells\nfrom G"), ("CS", "Slotted cylinders\nfrom C")]
# row labels on the figure: same words, broken over three lines so each fits the height of a
# map row (ROWS itself is unchanged: the CSV and FigS_profile_final use it)
ROW_LABEL_MAP = {"GC": "Cosine\nbells\nfrom G", "CS": "Slotted\ncylinders\nfrom C"}
CONFS = ["scratch", "tapt"]


def median_runs(used=None, figure=NAME):
    """{(route, conf): (rid, folder, l2, field at T)} for the median-l2 seed (shared with
    FigS_profile_final so both figures show the same runs)."""
    out = {}
    for route, _ in ROWS:
        tc = c.TARGET[route]
        for conf in CONFS:
            rows = [(rid, f, c.l2_T(rid, f, tc)) for rid, f in c.run_ids(conf, route)]
            rid, f, l2 = c.median_seed(rows)
            out[(route, conf)] = (rid, f, l2, c.pred(rid, f)[12])
            if used is not None:
                used.append(dict(figure=figure, route=route, conf=conf, run_id=rid,
                                 seed=c.seed_of(rid), file=f"{f}/{rid}/pred_fixed.npy",
                                 note="median-l2 seed; l2 of the 3 seeds: " +
                                      ", ".join(f"{r[0]}={r[2]:.4f}" for r in rows)))
    return out


def main():
    used, csv = [], []
    runs = median_runs(used)
    lims = {}
    for r, _ in ROWS:
        emax = max(np.abs(runs[(r, k)][3] - c.h0(c.TARGET[r])).max() for k in CONFS)
        lims[r] = (c.sx.nice_limit(emax), float(emax))

    # layout v2 (map_layout): maps exactly 2:1, sized from the page width; field bar under
    # columns 1 to 3, one vertical error bar per row with the height of its error maps; row
    # gap 0.12 of a map (the top of the range) so the end labels of the two error bars clear
    lay = ml.MapLayout(c.sx.WIDTH, nrows=2, ncols=5, field_cols=(0, 2), err_cols=(3, 4),
                       hs=0.15, ws=0.035, aspect=1.7, thin=False)
    # Fonts v3: 9 pt bold labels need hs 0.15; v4: column gap 0.035 (was 0.05);
    # v5 (user: taller, keep all colour-bar values): map cells 1.7:1 instead of 2:1 (about 18 %
    # taller, longitude axis drawn at the same width), every colour-bar label kept
    fig = lay.fig
    heads = ["Exact $h_0$", "From scratch\n$t = T$", "TAPT-PINN\n$t = T$",
             "Error\nFrom scratch", "Error\nTAPT-PINN"]
    k = 0
    for i, (route, lab) in enumerate(ROWS):
        h0 = c.h0(c.TARGET[route])
        lim = lims[route][0]
        sc, ta = runs[(route, "scratch")], runs[(route, "tapt")]
        maps = [("h", h0, None), ("h", sc[3], sc[2]), ("h", ta[3], ta[2]),
                ("e", sc[3] - h0, sc[2]), ("e", ta[3] - h0, ta[2])]
        for j, (kind, h, l2) in enumerate(maps):
            ax = lay.maps[i][j]
            im = c.draw_field(ax, h, kind, lim)
            if kind == "h":
                im_h = im
            else:
                im_e = im
            c.field_axes(ax, xlabel=(i == 1), ylabel=(j == 0), compact=True)
            ax.set_aspect("auto")              # v5: fill the 1.7:1 cell
            if j == 0:
                ax.set_ylabel(ROW_LABEL_MAP[route], labelpad=2)
            if i == 0:
                ax.set_title(heads[j], fontsize=8.5, pad=3)
            if l2 is not None:
                c.corner(ax, rf"$\ell_2$ = {l2:.3f}")
            c.sx.panel_letter(ax, k, on_map=(kind == "h")); k += 1
            csv.append(c.field_rows(f"{lab.replace(chr(10), ' ')} | "
                                    f"{heads[j].replace(chr(10), ' ')}", h).assign(
                l2_T=np.nan if l2 is None else l2, error_colour_limit_of_row=lim,
                max_abs_error_of_row=lims[route][1]))
        c.err_colorbar(fig, im_e, lim, cax=lay.ecb[i], orientation="vertical")
    c.field_colorbar(fig, im_h, cax=lay.fcb)
    lay.fit().check(NAME, c.DATA)
    c.save(fig, NAME)
    df = pd.concat(csv, ignore_index=True)
    c.write_csv(NAME, df)
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
