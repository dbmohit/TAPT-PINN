#!/usr/bin/env python3
"""Fig10_range_time: max h (a) and min h (b) over the grid at the 13 output times, S (C->S):
From scratch, and TAPT-PINN with No bound, Soft, Hard. Seed mean, band = mean +- SD."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

NAME = "Fig09_range_time"
CONFS = ["scratch", "none", "soft", "hard"]


def table_minmax(rid, folder):
    tl = lambda t: f"{t:g}"
    if folder == c.F1:
        d = c.f1_metrics().set_index("run_id").loc[rid]
        return (np.array([d[f"min_t{tl(t)}"] for t in c.TIMES]),
                np.array([d[f"max_t{tl(t)}"] for t in c.TIMES]))
    d = c.f2_metrics().set_index("run_id").loc[rid]
    tp = lambda t: f"{t:g}".replace(".", "p")
    return (np.array([d[f"hmin_t{tp(t)}"] for t in c.TIMES]),
            np.array([d[f"hmax_t{tp(t)}"] for t in c.TIMES]))


def main():
    used, out, res = [], [], {}
    for cf in CONFS:
        MX, MN = [], []
        for rid, f in c.run_ids(cf, "CS"):
            p = c.pred(rid, f)
            mn, mx = p.min(axis=(1, 2)), p.max(axis=(1, 2))
            tmn, tmx = table_minmax(rid, f)
            assert np.allclose(mn, tmn, atol=1e-12) and np.allclose(mx, tmx, atol=1e-12), rid
            MX.append(mx); MN.append(mn)
            used.append(dict(figure=NAME, route="CS", conf=cf, run_id=rid,
                             seed=c.seed_of(rid), file=f"{f}/{rid}/pred_fixed.npy"))
        res[cf] = (np.array(MX), np.array(MN))

    fig, axes = plt.subplots(1, 2, figsize=(c.sx.WIDTH, 2.6), constrained_layout=True)
    for pi, (ax, which) in enumerate(zip(axes, ("max", "min"))):
        ax.axhspan(0.1, 1.0, color="0.92", zorder=0, lw=0,
                   label=r"Range of $h_0$, [0.1, 1.0]")
        for cf in CONFS:
            Y = res[cf][0 if which == "max" else 1]
            m, sd = Y.mean(0), Y.std(0, ddof=1)
            ax.fill_between(c.TIMES, m - sd, m + sd, color=c.sx.COLOR[cf], alpha=0.16, lw=0)
            c.line(ax, c.TIMES, m, cf, zorder=3)
            for i, t in enumerate(c.TIMES):
                out.append(dict(quantity=f"{which} h", configuration=c.sx.LABEL[cf], t=t,
                                mean=m[i], sd_ddof1=sd[i],
                                **{f"seed{s}": Y[j, i] for j, s in enumerate(c.SEEDS)}))
        c.sx.boundary_lines(ax)
        ax.set_xlim(-0.1, 5.1)
        ax.set_xlabel("Time $t$")
        ax.set_ylabel("Maximum of $h$" if which == "max" else "Minimum of $h$")
        c.sx.panel_letter(ax, pi)
    axes[0].set_ylim(0.85, 1.38)
    axes[1].set_ylim(-0.08, 0.2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, framealpha=0.92, fontsize=8)
    c.save(fig, NAME)

    over = lambda cf: (res[cf][0].max(1) - 1.0).mean()      # max h0 = 1.0
    under = lambda cf: (0.1 - res[cf][1].min(1)).mean()     # min h0 = 0.1
    assert np.isclose(c.h0(3).max(), 1.0) and np.isclose(c.h0(3).min(), 0.1)
    c.check(NAME, "overshoot No bound", over("none"), "0.237")
    c.check(NAME, "undershoot No bound", under("none"), "0.122")
    t_under = [float(c.TIMES[i]) for i in res["none"][1].argmin(1)]
    c.check(NAME, "undershoot No bound at t=0 (seeds with argmin at t=0 of 3)",
            sum(t == 0 for t in t_under), "3", note=f"time of min h per seed (42 43 44): {t_under}; folder 2 table T3 gives 0;0.5;0")
    c.check(NAME, "overshoot Soft", over("soft"), "0.125")
    c.check(NAME, "undershoot Soft", under("soft"), "0.089")
    inside = ((res["hard"][0] <= 1.0 + 1e-6) & (res["hard"][1] >= 0.1 - 1e-6)).all()
    c.check(NAME, "Hard inside [0.1 1.0] at all 13 times (1 = yes; tolerance 1e-6)",
            float(inside), "1", note=f"max h {res['hard'][0].max():.7f}, "
            f"min h {res['hard'][1].min():.9f}")
    for cf in CONFS:
        out.append(dict(quantity="overshoot (max over t of max h - 1.0)",
                        configuration=c.sx.LABEL[cf], t="all", mean=over(cf),
                        sd_ddof1=(res[cf][0].max(1) - 1.0).std(ddof=1)))
        out.append(dict(quantity="undershoot (0.1 - min over t of min h)",
                        configuration=c.sx.LABEL[cf], t="all", mean=under(cf),
                        sd_ddof1=(0.1 - res[cf][1].min(1)).std(ddof=1)))
    c.write_csv(NAME, pd.DataFrame(out))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
