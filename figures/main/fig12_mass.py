#!/usr/bin/env python3
"""Fig13_mass: E(t) = M(t)/M0 - 1 at the 13 output times, M0 from the analytic h0
(mass_conservation_v1/mass_per_run.csv, columns E_t*, E_end_t*). Drawing convention of
mass_conservation_v1/scripts/mass_figures.py (draw_mean): seed mean line with markers,
mean +- SD (ddof 1) band, end-of-window mean as an open marker joined to the start value
at each hand-off. Colours, markers and labels are the fixed ones of style_ext.CONF.
Every E value is recomputed here from pred_fixed / pred_boundary_end with cos(theta)
weights and must equal the CSV to 1e-12.
Colour, marker and line style are those of the configuration (colour rule 2026-10-15), so
the route is given by the panel, not by line style. The task's three panels become six:
  task (a) -> (a) G->C, (b) G->S, (c) C->S: From scratch and TAPT-PINN
  task (b) -> (d) G->C, (e) C->S: TAPT-PINN, Misaligned, First-window-only
  task (c) -> (f) C->S: No bound, Soft, Hard"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

NAME = "Fig12_mass"
tl = lambda t: f"t{t:g}".replace(".", "p")
ECOL = [f"E_{tl(t)}" for t in c.TIMES]
ENDCOL = [f"E_end_{tl(b)}" for b in c.BOUNDS]


def mass(h):
    return float(np.sum(h * c.dm.cos_lat) * c.dm.dA)


def main():
    per = pd.read_csv(os.path.join(c.MC, "mass_per_run.csv")).set_index("run_id")
    used, out, maxE = [], [], {}

    def series(conf, route):
        ids = c.run_ids(conf, route)
        tc = c.TARGET[route]
        M0 = mass(c.h0(tc))
        Y, Ye = [], []
        for rid, f in ids:
            row = per.loc[rid]
            y, ye = row[ECOL].to_numpy(float), row[ENDCOL].to_numpy(float)
            p, e = c.pred(rid, f), c.pred_end(rid, f)
            assert np.allclose(y, [mass(x) / M0 - 1 for x in p], atol=1e-12, rtol=0), rid
            assert np.allclose(ye, [mass(x) / M0 - 1 for x in e], atol=1e-12, rtol=0), rid
            Y.append(y); Ye.append(ye)
            used.append(dict(figure=NAME, route=route, conf=conf, run_id=rid,
                             seed=c.seed_of(rid),
                             file=f"{c.MC}/mass_per_run.csv; check: {f}/{rid}/pred_fixed.npy"))
        return np.array(Y), np.array(Ye)

    def draw(ax, conf, route):
        Y, Ye = series(conf, route)
        col, mk = c.sx.COLOR[conf], c.sx.MARKER[conf]
        m, sd = Y.mean(0), Y.std(0, ddof=1)
        c.line(ax, c.TIMES, m, conf, lw=1.3, ms=3.1, zorder=3)
        ax.fill_between(c.TIMES, m - sd, m + sd, color=col, alpha=0.09, lw=0, zorder=2)
        me = Ye.mean(0)
        for b, e in zip(c.BOUNDS, me):
            st = m[c.IDX[b]]
            ax.plot([b, b], [e, st], color=col, lw=0.8, zorder=3)
            ax.plot([b], [e], ls="", marker=mk, ms=3.3, mfc="white", mec=col, mew=0.8,
                    zorder=4)
        mx = np.abs(Y).max(1)          # max|E| over the 13 output times, per seed
        maxE[(conf, route)] = mx
        for i, t in enumerate(c.TIMES):
            out.append(dict(panel=ax._letter, configuration=c.sx.LABEL[conf],
                            route=c.sx.ROUTE_LABEL[route].replace(r"$\rightarrow$", " to "),
                            t=t, kind="start of window / own window", E_mean=m[i],
                            E_sd_ddof1=sd[i], **{f"E_seed{s}": Y[j, i]
                                                 for j, s in enumerate(c.SEEDS)}))
        for k, b in enumerate(c.BOUNDS):
            out.append(dict(panel=ax._letter, configuration=c.sx.LABEL[conf],
                            route=c.sx.ROUTE_LABEL[route].replace(r"$\rightarrow$", " to "),
                            t=b, kind="end of previous window", E_mean=me[k],
                            E_sd_ddof1=Ye[:, k].std(ddof=1),
                            **{f"E_seed{s}": Ye[j, k] for j, s in enumerate(c.SEEDS)}))

    fig, axes = plt.subplots(2, 3, figsize=(c.sx.WIDTH, 4.5), sharey=True, sharex=True,
                             constrained_layout=True)
    R = c.sx.ROUTE_LABEL
    plan = [("GC", ("scratch", "tapt")), ("GS", ("scratch", "tapt")),
            ("CS", ("scratch", "tapt")), ("GC", ("tapt", "mis", "fwo")),
            ("CS", ("tapt", "mis", "fwo")), ("CS", ("none", "soft", "hard"))]
    for i, (ax, (route, confs)) in enumerate(zip(axes.ravel(), plan)):
        ax._letter = "abcdef"[i]
        for cf in confs:
            draw(ax, cf, route)
        ax.axhline(0.0, color=c.sx.EXACT_KW["color"], lw=0.8, zorder=1)
        c.sx.boundary_lines(ax)
        ax.set_xlim(-0.1, 5.1)
        ax.set_title(R[route], fontsize=8.5)
        if i >= 3:
            ax.set_xlabel("Time $t$")
        if i % 3 == 0:
            ax.set_ylabel(r"$E(t) = M(t)/M_0 - 1$")
        c.sx.panel_letter(ax, i)
        ax.legend(loc="lower right", framealpha=0.92, fontsize=8, handlelength=2.4)
    axes[0, 0].set_ylim(-0.17, 0.13)      # Fonts v3: empty lower band for the legends
    c.save(fig, NAME)

    mm = {k: v.mean() for k, v in maxE.items()}
    c.check(NAME, "max|E| Hard (seed mean)", mm[("hard", "CS")], "0.018")
    c.check(NAME, "max|E| No bound (seed mean)", mm[("none", "CS")], "0.027")
    c.check(NAME, "max|E| Soft (seed mean)", mm[("soft", "CS")], "0.056")
    lo, hi = min(mm.values()), max(mm.values())
    c.check(NAME, "largest seed-mean max|E| of all plotted configurations",
            hi, "0.07", kind="le", note=f"range over plotted configurations {lo:.4f} to {hi:.4f}; "
            "expected 'about 2 to 7 percent'")
    for (cf, r), v in maxE.items():
        out.append(dict(panel="summary", configuration=c.sx.LABEL[cf],
                        route=c.sx.ROUTE_LABEL[r].replace(r"$\rightarrow$", " to "),
                        t="max over 13 times", kind="max|E| per seed", E_mean=v.mean(),
                        E_sd_ddof1=v.std(ddof=1),
                        **{f"E_seed{s}": v[j] for j, s in enumerate(c.SEEDS)}))
    c.write_csv(NAME, pd.DataFrame(out))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
