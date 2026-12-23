#!/usr/bin/env python3
"""Fig04_l2_routes: l2 at T for G->C, G->S, C->S; From scratch vs TAPT-PINN, seed dots."""
import pandas as pd
import matplotlib.pyplot as plt
import common as c

NAME = "Fig05_l2_routes"
ROUTES = ["GC", "GS", "CS"]
CONFS = ["scratch", "tapt"]
EXPECTED = {("GC", "scratch"): "0.2340", ("GS", "scratch"): "0.4632",
            ("CS", "scratch"): "0.4632", ("GC", "tapt"): "0.0931",
            ("GS", "tapt"): "0.4014", ("CS", "tapt"): "0.3444"}


def values(baseline):
    vals, used = {}, []
    for r in ROUTES:
        for cf in CONFS:
            ids = c.run_ids(cf, r, baseline)
            vals[(r, cf)] = [c.l2_T(rid, f, c.TARGET[r]) for rid, f in ids]
            for (rid, f), v in zip(ids, vals[(r, cf)]):
                assert abs(v - c.table_l2(rid, f)) < 1e-10 or c.table_l2(rid, f) != c.table_l2(rid, f)
                used.append(dict(figure=NAME, baseline_S=baseline, route=r, conf=cf,
                                 run_id=rid, seed=c.seed_of(rid),
                                 file=f"{f}/{rid}/pred_fixed.npy", l2_T=v))
    return vals, used


def main():
    vals, used = values(c.BASELINE_S)
    other = "rm" if c.BASELINE_S == "stageA" else "stageA"
    vals_o, used_o = values(other)
    fig, ax = plt.subplots(figsize=(c.sx.WIDTH1, 2.6), constrained_layout=True)   # single column
    rows = c.bars(ax, ROUTES, CONFS, vals, ylabel=r"$\ell_2$ error at $T$")
    ax.set_xticklabels([c.sx.ROUTE_LABEL[r] for r in ROUTES])
    ax.set_ylim(0, 0.55)
    c.bar_legend(fig, CONFS, loc="outside upper center", ncol=2)   # above the bars, off data
    c.save(fig, NAME)
    out = []
    for bl, vv in ((c.BASELINE_S, vals), (other, vals_o)):
        for (r, cf), v in vv.items():
            m, sd = c.mean_sd(v)
            out.append(dict(baseline_S=bl, plotted=(bl == c.BASELINE_S), route=r,
                            configuration=c.sx.LABEL[cf], mean=m, sd_ddof1=sd,
                            seed42=v[0], seed43=v[1], seed44=v[2]))
            if bl == c.BASELINE_S:
                c.check(NAME, f"l2 {c.sx.LABEL[cf]} {r}", m, EXPECTED[(r, cf)], "l2")
    c.write_csv(NAME, pd.DataFrame(out))
    c.finish(NAME, used + used_o)


if __name__ == "__main__":
    main()
