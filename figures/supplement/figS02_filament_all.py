#!/usr/bin/env python3
"""FigS02_filament_all: l_f(tau) at t = T/2 = 2.5 for the grid of linegrid.py.
l_f = dm.filament(pred_fixed, h0, t_half_idx=6) (index 6 is t = 2.5), with the module's 19
thresholds tau = linspace(0.10, min(max h0, 1), 19), as in Fig07. Where a stored curve exists
(folder 1 filament_lf_per_tau.csv, folder 2 filament_curves.json) it must equal the
recomputed one (Fig07's stored_curve, imported). Seed mean and min-to-max band; line at
100 %; the same y range in every panel (YLIM); a seed-mean point above it is marked by an arrow
at the top edge with its value, and every point outside is listed in the CSV and FIG_REPORT. For C the last threshold (tau = 1.0) covers only two grid points of h0:
that point is drawn with an open marker."""
import sys
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import supp_common as s
import linegrid as lg
import fig07_filament_all as f7          # stored_curve (results_figs_v1, imported unchanged)

c = s.c
NAME = "FigS02_filament_all"
YLIM = (0, 300)


def last_tau_points(tc):
    h0 = c.h0(tc)
    tau = float(np.linspace(0.10, min(float(h0.max()), 1.00), 19)[-1])
    return tau, int((h0 >= tau).sum())


def main():
    used, m95, meanall = [], {}, {}
    tauC, nC = last_tau_points(2)
    assert nC == 2, nC

    def series(conf, row):
        tc = s.ROW_TC[row]
        L, T, I = [], None, s.ids(conf, row)
        for rid, f in I:
            r = c.dm.filament(c.pred(rid, f), c.h0(tc), t_half_idx=c.IDX[2.5])
            tau, lf = np.array(r["tau_vals"]), np.array(r["lf_vals"])
            st = f7.stored_curve(rid, f)
            if st is not None:
                assert np.allclose(st[0], tau, atol=1e-12) and \
                    np.allclose(st[1], lf, atol=1e-9), rid
            L.append(lf); T = tau
            used.append(dict(figure=NAME, row=s.ROW_LABEL[row], conf=s.LABEL[conf],
                             run_id=rid, seed=c.seed_of(rid),
                             file=f"{f}/{rid}/pred_fixed.npy (index 6, t = 2.5)" +
                             ("" if st is None else "; stored curve matched")))
        L = np.array(L)
        sel = T <= 0.95 + 1e-12
        m95[(conf, row)] = (L[:, sel].mean(1), int(sel.sum()))
        meanall[(conf, row)] = L.mean(1)
        return T, L, dict(seeds=[c.seed_of(r) for r, _ in I])

    def decorate(ax, row, j):
        ax.axhline(100, color=c.sx.EXACT_KW["color"], lw=0.8, ls=":", zorder=1)
        ax.set_xlim(0.07, 1.03)

    def post(ax, row, j, conf, x, Y, extra):
        m = Y.mean(0)
        for k in np.where(m > YLIM[1])[0]:     # off-scale mean: arrow at the top + value
            col = c.sx.COLOR[s.STYLE[conf]]
            ax.annotate(f"{m[k]:.0f} %", xy=(x[k], YLIM[1]), xytext=(0.45, YLIM[1] * 0.78),   # Fonts v3: clear of letter
                        fontsize=8, color=col, ha="left", va="center",
                        arrowprops=dict(arrowstyle="->", color=col, lw=0.8), zorder=6)
        if s.ROW_TC[row] == 2:                 # C: last threshold = two grid points only
            k = s.STYLE[conf]
            ax.plot([x[-1]], [Y[:, -1].mean()], ls="", marker=c.sx.MARKER[k], ms=4.2,
                    mfc="white", mec=c.sx.COLOR[k], mew=0.9, zorder=5)

    fig, axes, rows = lg.draw_grid(series, r"Threshold $\tau$, $t = T/2$",
                                   r"$\ell_f(\tau)$ (%)", decorate=decorate, post=post)
    for (row, j), ax in axes.items():
        if ax.axison:
            ax.set_ylim(*YLIM)
            # Fonts v3: panel letter top right (empty above 250 % in every panel), not on the
            # off-scale single-network spike near tau = 0.1
            for t in ax.texts:
                if t.get_text().startswith("(") and len(t.get_text()) == 3:
                    t.set_position((0.80, 0.965))
    c.save(fig, NAME)

    d = pd.DataFrame(rows)
    d["outside_ylim_mean"] = (d["mean"] < YLIM[0]) | (d["mean"] > YLIM[1])
    d["outside_ylim_band"] = (d.seed_min < YLIM[0]) | (d.seed_max > YLIM[1])
    d["note"] = np.where((d.row == "C from G") & np.isclose(d.x, tauC),
                         f"last threshold covers {nC} grid points of h0 (open marker)", "")
    mm = {k: v[0].mean() for k, v in m95.items()}
    for item, key, exp in [("C From scratch", ("scratch", "GC"), "72.4"),
                           ("C Misaligned", ("mis", "GC"), "81.5"),
                           ("C TAPT-PINN", ("tapt", "GC"), "93.9"),
                           ("S From scratch", ("scratch", "CS"), "97.3"),
                           ("S TAPT-PINN (from C)", ("tapt", "CS"), "97.4"),
                           ("S Misaligned (from C)", ("mis", "CS"), "95.3"),
                           ("S Hard (from C)", ("hard", "CS"), "100.1")]:
        c.check(NAME, f"mean l_f over tau <= 0.95, {item}", mm[key], exp, "lf")
    summ = []
    for (cf, row), (v, n) in m95.items():
        summ.append(dict(row=s.ROW_LABEL[row], column="summary", configuration=s.LABEL[cf],
                         x=f"mean l_f over tau <= 0.95 ({n} thresholds)", mean=v.mean(),
                         seed_min=v.min(), seed_max=v.max(), n_seeds=len(v),
                         **{f"seed{sd}": x for sd, x in zip(c.SEEDS, v)}))
        w = meanall[(cf, row)]
        summ.append(dict(row=s.ROW_LABEL[row], column="summary", configuration=s.LABEL[cf],
                         x="mean l_f over all 19 thresholds", mean=w.mean(),
                         seed_min=w.min(), seed_max=w.max(), n_seeds=len(w),
                         **{f"seed{sd}": x for sd, x in zip(c.SEEDS, w)}))
    out = pd.concat([d, pd.DataFrame(summ)], ignore_index=True)
    c.write_csv(NAME, out)
    off = d[d.outside_ylim_mean | d.outside_ylim_band]
    print("points outside y range:\n", off[["row", "column", "configuration", "x", "mean",
                                            "seed_min", "seed_max"]].to_string())
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
