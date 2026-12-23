#!/usr/bin/env python3
"""FigS_pcgrad (SI; was panel (a) of the two-panel Fig13_design_checks):
l2 at T, three routes: TAPT-PINN (RB full, PCGrad) vs TAPT-PINN without PCGrad (RB noPC).
Bar = seed mean, error bar = SD (ddof 1), dots = seeds; the variant is drawn in the parent
colour with hatching."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, sys  # noqa: E401  (import path only: this script moved from figures/main)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main"))
import common as c
from fig13_design_checks import l2s, ROUTES

NAME = "FigS_pcgrad"


def main():
    used, out, vals = [], [], {}
    for r in ROUTES:
        for cf in ("tapt", "nopc"):
            v, ids = l2s(cf, r)
            vals[(r, cf)] = v
            for (rid, f), x in zip(ids, v):
                used.append(dict(figure=NAME, route=r, conf=cf, run_id=rid,
                                 seed=c.seed_of(rid), file=f"{f}/{rid}/pred_fixed.npy", l2_T=x))
    fig, ax = plt.subplots(figsize=(c.sx.WIDTH1, 2.8), constrained_layout=True)   # single column
    rows = c.bars(ax, ROUTES, ["tapt", "nopc"], vals, ylabel=r"$\ell_2$ error at $T$")
    ax.set_xticklabels([c.sx.ROUTE_LABEL[r] for r in ROUTES])
    ax.set_ylim(0, 0.6)
    c.bar_legend(fig, ["tapt", "nopc"], loc="outside upper center", ncol=1)   # above, off data
    c.save(fig, NAME)

    exp_pc = {"GC": "13.1", "GS": "0.4", "CS": "-0.9"}
    for r in ROUTES:
        a, b = np.mean(vals[(r, "tapt")]), np.mean(vals[(r, "nopc")])
        d = 100 * (b - a) / a
        c.check(NAME, f"PCGrad difference {r} (percent; (no PCGrad - PCGrad)/PCGrad)", d,
                exp_pc[r])
        out.append(dict(group=r, quantity="relative difference no PCGrad vs "
                        "PCGrad (percent)", mean=d))
    for g, cf, m, sd, n, *s in rows:
        out.append(dict(group=g, configuration=c.sx.LABEL[cf], quantity="l2_T",
                        mean=m, sd_ddof1=sd, **{f"seed{k}": x for k, x in zip(c.SEEDS, s)}))
    c.write_csv(NAME, pd.DataFrame(out))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
