#!/usr/bin/env python3
"""Fig10_bounded_fields: (a to c) h at T for No bound, Soft, Hard (C->S), median-l2 seed, in the
discrete map style (over-range h > 1 black, under-range h < 0 grey); (d) equatorial profile
h(lambda, theta = 0) at T: exact (black dashed), No bound, Soft, Hard, band [0.1, 1.0],
zoomed to lambda = pi/2..3 pi/2 on the maps' radian axis."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

NAME = "Fig10_bounded_fields"
CONFS = ["none", "soft", "hard"]
EXPECTED = {"none": "0.3437", "soft": "0.3610", "hard": "0.2480"}


def main():
    used, csv, shown = [], [], {}
    h0 = c.h0(3)
    for cf in CONFS:
        rows = [(rid, f, c.l2_T(rid, f, 3)) for rid, f in c.run_ids(cf, "CS")]
        for rid, f, v in rows:
            assert abs(v - c.table_l2(rid, f)) < 1e-10
        rid, f, l2 = c.median_seed(rows)
        shown[cf] = (c.pred(rid, f)[12], l2, rid)
        c.check(NAME, f"l2 at T {c.sx.LABEL[cf]} (seed mean)",
                c.mean_sd([r[2] for r in rows])[0], EXPECTED[cf], "l2")
        used.append(dict(figure=NAME, route="CS", conf=cf, run_id=rid, seed=c.seed_of(rid),
                         file=f"{f}/{rid}/pred_fixed.npy",
                         note="median-l2 seed (maps and profile); l2 of the 3 seeds: "
                              + ", ".join(f"{r[0]}={r[2]:.4f}" for r in rows)))

    fig = plt.figure(figsize=(c.sx.WIDTH, 4.1), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 0.07, 1.05])
    for i, cf in enumerate(CONFS):
        ax = fig.add_subplot(gs[0, i])
        h, l2, rid = shown[cf]
        im = c.draw_field(ax, h)
        c.field_axes(ax, xlabel=True, ylabel=(i == 0))
        ax.set_title(f"{c.sx.LABEL[cf]}, $t = T$", fontsize=9)
        c.corner(ax, rf"$\ell_2$ = {l2:.3f}")
        c.sx.panel_letter(ax, i, on_map=True)
        csv.append(c.field_rows(f"({'abc'[i]}) {c.sx.LABEL[cf]} at T", h))
    c.field_colorbar(fig, im, cax=fig.add_subplot(gs[1, :]))
    ax = fig.add_subplot(gs[2, :])
    ax.axhspan(0.1, 1.0, color="0.92", lw=0, zorder=0, label=r"Range of $h_0$, [0.1, 1.0]")
    ax.plot(c.LONR, c.eq(h0), label="Exact", zorder=4, **c.sx.EXACT_KW)
    sec = pd.DataFrame({"lon_rad": c.LONR, "Exact": c.eq(h0)})
    for cf in CONFS:
        y = c.eq(shown[cf][0])
        c.line(ax, c.LONR, y, cf, ms=2.8, markevery=2, zorder=3)
        sec[c.sx.LABEL[cf]] = y
    c.eq_profile_axes(ax)
    ax.set_ylabel("$h$ at $t = T$")
    ax.set_ylim(-0.05, 1.68)
    c.sx.panel_letter(ax, 3)
    c.dedup_legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.40), ncol=3)   # below (d), off data
    c.save(fig, NAME)
    df = pd.concat(csv, ignore_index=True)
    sec_long = sec.melt(id_vars="lon_rad", var_name="panel", value_name="value")
    sec_long["panel"] = "(d) equator " + sec_long["panel"]
    sec_long["lat_rad"] = 0.0
    c.write_csv(NAME, pd.concat([df, sec_long[df.columns]], ignore_index=True))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
