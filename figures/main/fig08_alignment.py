#!/usr/bin/env python3
"""Fig07_alignment: l2 at T, From scratch / Misaligned / First-window-only / TAPT-PINN."""
import pandas as pd
import matplotlib.pyplot as plt
import common as c

NAME = "Fig08_alignment"
ROUTES = ["GC", "GS", "CS"]
CONFS = ["scratch", "mis", "fwo", "tapt"]
EXP_MEAN = {("GC", "mis"): "0.2049", ("CS", "mis"): "0.4446",
            ("GC", "fwo"): "0.1942", ("GS", "fwo"): "0.4761", ("CS", "fwo"): "0.4694",
            ("GC", "scratch"): "0.2340", ("GS", "scratch"): "0.4632",
            ("CS", "scratch"): "0.4632", ("GC", "tapt"): "0.0931",
            ("GS", "tapt"): "0.4014", ("CS", "tapt"): "0.3444"}
EXP_SD = {("GC", "fwo"): "0.0168", ("GS", "fwo"): "0.0128", ("CS", "fwo"): "0.0119"}


def values(baseline):
    vals, used = {}, []
    for r in ROUTES:
        for cf in CONFS:
            ids = c.run_ids(cf, r, baseline)
            if not ids:
                continue
            vals[(r, cf)] = [c.l2_T(rid, f, c.TARGET[r]) for rid, f in ids]
            for (rid, f), v in zip(ids, vals[(r, cf)]):
                used.append(dict(figure=NAME, baseline_S=baseline, route=r, conf=cf,
                                 run_id=rid, seed=c.seed_of(rid),
                                 file=f"{f}/{rid}/pred_fixed.npy", l2_T=v))
    return vals, used


def main():
    vals, used = values(c.BASELINE_S)
    other = "rm" if c.BASELINE_S == "stageA" else "stageA"
    vals_o, used_o = values(other)
    fig, ax = plt.subplots(figsize=(c.sx.WIDTH1, 3.0), constrained_layout=True)   # single column
    c.bars(ax, ROUTES, CONFS, vals, ylabel=r"$\ell_2$ error at $T$")
    ax.set_xticklabels([c.sx.ROUTE_LABEL[r] for r in ROUTES])
    ax.set_ylim(0, 0.62)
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
                c.check(NAME, f"l2 {c.sx.LABEL[cf]} {r}", m, EXP_MEAN[(r, cf)], "l2")
                if (r, cf) in EXP_SD:
                    c.check(NAME, f"SD l2 {c.sx.LABEL[cf]} {r}", sd, EXP_SD[(r, cf)], "l2")
    c.write_csv(NAME, pd.DataFrame(out))
    c.finish(NAME, used + used_o)


if __name__ == "__main__":
    main()
