#!/usr/bin/env python3
"""Fig12_bound_cost: No bound, Soft, Hard (C->S), seed dots:
(a) l2 at T; (b) largest overshoot (max_t max h - max h0) and undershoot (min h0 - min_t min h)
over the 13 output times, as a fraction of the h0 range; (c) wall clock (min) from
S2_verify/V5_wallclock_per_run.csv; (d) largest of the three hand-off jumps, as a fraction
of the h0 range (the absolute value is in the CSV and is what the expected values give)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

NAME = "Fig11_bound_cost"
CONFS = ["none", "soft", "hard"]


def main():
    used, out = [], []
    v5 = pd.read_csv(c.V5)
    rng = c.h0_range(3)
    h0 = c.h0(3)
    A, OV, UN, W, JA = {}, {}, {}, {}, {}
    for cf in CONFS:
        A[cf], OV[cf], UN[cf], W[cf], JA[cf] = [], [], [], [], []
        for rid, f in c.run_ids(cf, "CS"):
            p = c.pred(rid, f)
            A[cf].append(c.l2_T(rid, f, 3))
            OV[cf].append((p.max() - h0.max()) / rng)
            UN[cf].append((h0.min() - p.min()) / rng)
            JA[cf].append(c.jumps(rid, f, 3).max())
            w = v5.loc[v5.run_id == rid]
            assert len(w) == 1
            W[cf].append(float(w.wall_min.iloc[0]))
            used.append(dict(figure=NAME, route="CS", conf=cf, run_id=rid,
                             seed=c.seed_of(rid),
                             file=f"{f}/{rid}/pred_fixed.npy + pred_boundary_end.npy; "
                                  f"{c.V5} (pbs_jobid {int(w.pbs_jobid.iloc[0])}, "
                                  f"node {w.node_s.iloc[0]})"))
    J = {cf: list(np.array(JA[cf]) / rng) for cf in CONFS}

    fig, axes = plt.subplots(1, 4, figsize=(c.sx.WIDTH, 2.3), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1, 1.9, 1, 1]))   # Fonts v3: room for the 9 pt group labels
    specs = [(axes[0], [""], {("", k): A[k] for k in CONFS}, r"$\ell_2$ error at $T$"),
             (axes[1], ["Overshoot", "Undershoot"],
              {**{("Overshoot", k): OV[k] for k in CONFS},
               **{("Undershoot", k): UN[k] for k in CONFS}}, "Fraction of range of $h_0$"),
             (axes[2], [""], {("", k): W[k] for k in CONFS}, "Wall clock (min)"),
             (axes[3], [""], {("", k): J[k] for k in CONFS},
              "Largest hand-off jump /\nrange of $h_0$")]
    for i, (ax, groups, vals, yl) in enumerate(specs):
        rows = c.bars(ax, groups, CONFS, vals, ylabel=yl)
        ax.set_xticklabels(groups)
        if groups == [""]:
            ax.set_xticks([])
        top = max(max(v) for v in vals.values())
        ax.set_ylim(0, top * 1.28)
        c.sx.panel_letter(ax, i)
        for g, cf, m, sd, n, *seeds in rows:
            out.append(dict(panel="abcd"[i], quantity=yl.replace("\n", " "), group=g,
                            configuration=c.sx.LABEL[cf], mean=m, sd_ddof1=sd,
                            **{f"seed{s}": v for s, v in zip(c.SEEDS, seeds)}))
    axes[2].set_ylim(0, 21)
    c.bar_legend(fig, CONFS, loc="outside lower center", ncol=3)
    c.save(fig, NAME)
    for cf in CONFS:
        out.append(dict(panel="d", quantity="largest hand-off jump, absolute (h units)",
                        group="", configuration=c.sx.LABEL[cf], mean=np.mean(JA[cf]),
                        sd_ddof1=np.std(JA[cf], ddof=1),
                        **{f"seed{s}": v for s, v in zip(c.SEEDS, JA[cf])}))
    exp_w = {"none": "16.62", "soft": "16.68", "hard": "17.28"}
    exp_j = {"none": "0.094", "soft": "0.117", "hard": "0.224"}
    for cf in CONFS:
        c.check(NAME, f"wall clock {c.sx.LABEL[cf]} (min)", np.mean(W[cf]), exp_w[cf])
        c.check(NAME, f"largest hand-off jump {c.sx.LABEL[cf]} (absolute)",
                np.mean(JA[cf]), exp_j[cf],
                note=f"plotted as fraction of range: {np.mean(J[cf]):.4f}")
    jobs = {int(v5.loc[v5.run_id == u["run_id"], "pbs_jobid"].iloc[0]) for u in used}
    c.check(NAME, "number of PBS jobs for the 9 runs", len(jobs), "1",
            note=f"pbs_jobid {sorted(jobs)}")
    c.write_csv(NAME, pd.DataFrame(out))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
