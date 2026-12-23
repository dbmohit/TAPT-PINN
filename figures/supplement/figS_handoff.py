#!/usr/bin/env python3
"""Fig09_handoff: hand-off jump at t = 1.25, 2.5, 3.75 = max over the grid of
|h_end(window k) - h_start(window k+1)|, divided by the range of h0 (max h0 - min h0).
h_end from pred_boundary_end.npy, h_start = pred_fixed.npy at the boundary time. The
absolute value is recomputed here for every run and must equal the jump columns of
folder 1 (jump_t1.25, ...; absolute) and folder 2 (jump_t1p25, ...; absolute)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, sys  # noqa: E401  (import path only: this script moved from figures/main)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main"))
import common as c

NAME = "FigS_handoff"
PANELS = [("GC", r"G$\rightarrow$C"), ("CS", r"C$\rightarrow$S")]
CONFS = ["scratch", "mis", "fwo", "tapt"]


def table_jumps(rid, folder):
    if folder == c.F1:
        d = c.f1_metrics(); cols = ["jump_t1.25", "jump_t2.5", "jump_t3.75"]
    else:
        d = c.f2_metrics(); cols = ["jump_t1p25", "jump_t2p5", "jump_t3p75"]
    return d.loc[d.run_id == rid, cols].to_numpy(float)[0]


def collect(route, cf, baseline=None):
    tc = c.TARGET[route]
    rng = c.h0_range(tc)
    J, used = [], []
    for rid, f in c.run_ids(cf, route, baseline):
        j = c.jumps(rid, f, tc)
        assert np.allclose(j, table_jumps(rid, f), atol=1e-12), (rid, j)
        J.append(j)
        used.append(dict(figure=NAME, route=route, conf=cf, run_id=rid,
                         seed=c.seed_of(rid),
                         file=f"{f}/{rid}/pred_fixed.npy + pred_boundary_end.npy"))
    return np.array(J), rng, used


def main():
    used, out = [], []
    fig, axes = plt.subplots(1, 2, figsize=(c.sx.WIDTH, 2.6), sharey=False,
                             constrained_layout=True)
    res = {}
    for pi, (route, title) in enumerate(PANELS):
        ax = axes[pi]
        for ci, cf in enumerate(CONFS):
            J, rng, u = collect(route, cf)
            used += u
            R = J / rng
            res[(route, cf)] = (J, R)
            m, sd = R.mean(0), R.std(0, ddof=1)
            x = np.array(c.BOUNDS) + (ci - 1.5) * 0.05
            ax.errorbar(x, m, yerr=sd, fmt=c.sx.MARKER[cf], ls=c.sx.LS[cf],
                        color=c.sx.COLOR[cf], ms=4, lw=1.1, capsize=2,
                        label=c.sx.LABEL[cf], zorder=3)
            for k, b in enumerate(c.BOUNDS):
                out.append(dict(route=route, configuration=c.sx.LABEL[cf], t=b,
                                h0_range=rng,
                                jump_abs_mean=J[:, k].mean(), jump_abs_sd=J[:, k].std(ddof=1),
                                jump_rel_mean=m[k], jump_rel_sd=sd[k],
                                **{f"jump_abs_seed{s}": J[i, k] for i, s in enumerate(c.SEEDS)},
                                **{f"jump_rel_seed{s}": R[i, k] for i, s in enumerate(c.SEEDS)}))
        c.sx.boundary_lines(ax)
        ax.set_xlim(0.9, 4.1)
        ax.set_xticks(c.BOUNDS)
        ax.set_xticklabels(["1.25", "2.5", "3.75"])
        ax.set_xlabel("Boundary time $t$")
        ax.set_title(title, fontsize=8.5)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        ax.grid(axis="y", color="0.9", lw=0.5)
        c.sx.panel_letter(ax, pi)
    axes[0].set_ylabel("Hand-off jump / range of $h_0$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, framealpha=0.92, fontsize=8)
    c.save(fig, NAME)

    # checks: "largest jump" = seed mean of each run's largest of the three jumps
    lg = lambda a: a.max(1).mean()
    c.check(NAME, "largest jump TAPT-PINN G->C (abs)", lg(res[("GC", "tapt")][0]), "0.046")
    c.check(NAME, "largest jump Misaligned G->C (abs)", lg(res[("GC", "mis")][0]), "0.119")
    fwo = max(res[(r, "fwo")][1].mean(0).max() for r, _ in PANELS)
    c.check(NAME, "largest First-window-only jump as fraction of range (C->S at t=1.25)",
            fwo, "0.45", note="0.45 (0.445) is the folder 1 table row 'C chained "
            "TC1->TC2->TC3 S3' (C_TC2to3_chainB_strat3); the specified first-window-only "
            "run C_TC2to3_fromPT_strat3 gives 0.376 (seed mean; largest seed 0.433)")
    for r, _ in PANELS:
        for cf in CONFS:
            J, R = res[(r, cf)]
            out.append(dict(route=r, configuration=c.sx.LABEL[cf], t="largest of three",
                            h0_range=c.h0_range(c.TARGET[r]),
                            jump_abs_mean=J.max(1).mean(), jump_abs_sd=J.max(1).std(ddof=1),
                            jump_rel_mean=R.max(1).mean(), jump_rel_sd=R.max(1).std(ddof=1)))
    c.write_csv(NAME, pd.DataFrame(out))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
