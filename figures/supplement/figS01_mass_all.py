#!/usr/bin/env python3
"""FigS01_mass_all: E(t) = M(t)/M0 - 1 at the 13 output times, M0 from the ANALYTIC h0 on
the same grid (mass_conservation_v1/mass_per_run.csv, columns E_t*), exactly as Fig12.
Every value is recomputed here from pred_fixed.npy with cos(theta) weights and must equal
the CSV to 1e-12 (as Fig12). Grid of linegrid.py; seed mean and min-to-max band; zero line;
window boundaries 1.25, 2.5, 3.75 dotted (also drawn for the single network, which has no
windows, so all panels read alike). Columns 1 and 2 share one y range; column 3 has its
own, because slotted cylinders from scratch with the hard bound collapse (E about -0.5).
End-of-window markers of Fig12 are not drawn here (up to five curves per panel)."""
import sys
sys.dont_write_bytecode = True
import os
import numpy as np
import pandas as pd
import supp_common as s
import linegrid as lg

c = s.c
NAME = "FigS01_mass_all"
tl = lambda t: f"t{t:g}".replace(".", "p")
ECOL = [f"E_{tl(t)}" for t in c.TIMES]
PER = os.path.join(c.MC, "mass_per_run.csv")


def main():
    per = pd.read_csv(PER).set_index("run_id")
    used, maxE, ET = [], {}, {}

    def series(conf, row):
        tc = s.ROW_TC[row]
        M0 = s.mass(c.h0(tc))
        Y = []
        I = s.ids(conf, row)
        for rid, f in I:
            assert rid in per.index, f"{rid} missing from mass_per_run.csv"
            y = per.loc[rid, ECOL].to_numpy(float)
            assert np.allclose(y, [s.mass(x) / M0 - 1 for x in c.pred(rid, f)],
                               atol=1e-12, rtol=0), rid
            Y.append(y)
            used.append(dict(figure=NAME, row=s.ROW_LABEL[row], conf=s.LABEL[conf],
                             run_id=rid, seed=c.seed_of(rid),
                             file=f"{PER}; check: {f}/{rid}/pred_fixed.npy"))
        Y = np.array(Y)
        maxE[(conf, row)] = np.abs(Y).max(1)
        ET[(conf, row)] = Y[:, -1]
        return c.TIMES, Y, dict(seeds=[c.seed_of(r) for r, _ in I])

    def decorate(ax, row, j):
        ax.axhline(0.0, color=c.sx.EXACT_KW["color"], lw=0.8, zorder=1)
        c.sx.boundary_lines(ax)
        ax.set_xlim(-0.1, 5.1)

    fig, axes, rows = lg.draw_grid(series, "Time $t$", r"$E(t)$", decorate=decorate)
    # columns 1, 2: one y range from all bands drawn there; column 3: own range
    d = pd.DataFrame(rows)
    lo12 = d[d.column != "Bounds"].seed_min.min(); hi12 = d[d.column != "Bounds"].seed_max.max()
    lo3 = d[d.column == "Bounds"].seed_min.min(); hi3 = d[d.column == "Bounds"].seed_max.max()
    pad = lambda lo, hi: (lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    axes[("G", 0)].set_ylim(*pad(lo12, hi12))
    axes[("CS", 2)].set_ylim(*pad(lo3, hi3))
    c.save(fig, NAME)

    mm = {k: v.mean() for k, v in maxE.items()}
    for item, key, exp in [("From scratch C", ("scratch", "GC"), "0.047"),
                           ("From scratch S", ("scratch", "CS"), "0.033"),
                           ("TAPT-PINN G to C", ("tapt", "GC"), "0.040"),
                           ("TAPT-PINN G to S", ("tapt", "GS"), "0.031"),
                           ("TAPT-PINN C to S", ("tapt", "CS"), "0.058"),
                           ("No bound", ("none", "CS"), "0.027"),
                           ("Soft", ("soft", "CS"), "0.056"),
                           ("Hard", ("hard", "CS"), "0.018"),
                           ("Misaligned G to C", ("mis", "GC"), "0.043"),
                           ("Misaligned C to S", ("mis", "CS"), "0.039"),
                           ("First-window-only G to C", ("fwo", "GC"), "0.038"),
                           ("First-window-only C to S", ("fwo", "CS"), "0.031")]:
        c.check(NAME, f"max|E| {item} (seed mean)", mm[key], exp)
    summ = []
    for (cf, row), v in maxE.items():
        summ.append(dict(row=s.ROW_LABEL[row], column="summary", configuration=s.LABEL[cf],
                         x="max|E| over 13 times (per seed)", mean=v.mean(),
                         seed_min=v.min(), seed_max=v.max(), n_seeds=len(v),
                         **{f"seed{sd}": x for sd, x in zip(c.SEEDS, v)}))
    out = pd.concat([d, pd.DataFrame(summ)], ignore_index=True)
    out.insert(3, "quantity", "E(t) = M(t)/M0 - 1, M0 from analytic h0")
    c.write_csv(NAME, out)
    yl = dict(col12=[float(lo12), float(hi12)], col3=[float(lo3), float(hi3)])
    print("y data ranges", yl)
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
