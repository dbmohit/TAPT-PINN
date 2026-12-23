#!/usr/bin/env python3
"""FigS_profile_final: equatorial profile h(lambda, theta = 0) at t = T for C (from G) and
S (from C): exact (black dashed), From scratch, TAPT-PINN. Same runs as Fig04_fields_final
(median-l2 seed, via fig04_fields_final.median_runs). Longitude 0 to 2 pi, band [0.1, 1.0]."""
import pandas as pd
import matplotlib.pyplot as plt
import os, sys  # noqa: E401  (import path only: this script moved from figures/main)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main"))
import common as c
from fig04_fields_final import median_runs, ROWS, CONFS

NAME = "FigS_profile_final"


def main():
    used, out = [], []
    runs = median_runs(used, figure=NAME)
    fig, axes = plt.subplots(2, 1, figsize=(c.sx.WIDTH, 3.9), sharex=True,
                             constrained_layout=True)
    for i, (ax, (route, lab)) in enumerate(zip(axes, ROWS)):
        h0 = c.h0(c.TARGET[route])
        ax.axhspan(0.1, 1.0, color="0.92", lw=0, zorder=0, label=r"Range of $h_0$, [0.1, 1.0]")
        ax.plot(c.LONR, c.eq(h0), label="Exact", zorder=4, **c.sx.EXACT_KW)
        prof = {"lon_rad": c.LONR, "Exact": c.eq(h0)}
        for cf in CONFS:
            rid, f, l2, hT = runs[(route, cf)]
            y = c.eq(hT)
            c.line(ax, c.LONR, y, cf, ms=2.6, markevery=2, zorder=3,
                   label=rf"{c.sx.LABEL[cf]} ($\ell_2$ = {l2:.3f})")
            prof[c.sx.LABEL[cf]] = y
        c.eq_profile_axes(ax, xlabel=(i == 1), zoom=False)
        ax.set_ylim(-0.08, 2.15)       # Fonts v3: headroom for the 9 pt legend
        ax.set_ylabel(f"$h$ at $t = T$\n{lab.replace(chr(10), ' ')}")
        c.sx.panel_letter(ax, i)
        c.dedup_legend(ax, loc="upper right", ncol=2)
        df = pd.DataFrame(prof).melt(id_vars="lon_rad", var_name="series", value_name="h")
        df.insert(0, "row", lab.replace(chr(10), " "))
        out.append(df)
    c.save(fig, NAME)
    c.write_csv(NAME, pd.concat(out, ignore_index=True))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
