#!/usr/bin/env python3
"""Fig03_overview_best: rows G, C, S; columns t = 0 (exact h0), t = T/2 = 2.5, t = T, error at T.
Best seed (lowest l2 at T) of the proposed configuration per profile:
  G  the from-scratch source run A_PT-TC1_seed42 (folder 1). It is the only source run: every
     transfer from G loads A_PT-TC1_seed42 (S2_verify V1 d), so it is shown although seeds 43 and
     44 (mass_conservation_v1/repredict_mc) have lower l2.
  C  TAPT-PINN G->C (RB_TC1to2_full, best of 3 seeds)
  S  TAPT-PINN C->S with hard bound (RM_TC3_fromPT_hard, best of 3 seeds)
Error colour limit per row (errors differ by more than 10 times between rows).
Also writes (not plotted) the lowest-l2 valid run per target profile over every window-correct
re-prediction (folder 1, folder 2, mass_conservation_v1/repredict_mc)."""
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c
import map_layout as ml

NAME = "Fig03_overview_best"


def target_tc(rid):
    m = re.search(r"PT-TC(\d)", rid) or re.search(r"to(\d)", rid) or re.search(r"RM_TC(\d)", rid)
    return int(m.group(1))


def lowest_overall():
    f2 = c.f2_metrics().set_index("run_id")
    rows = []
    for folder, tag in ((c.F1, "folder 1"), (c.F2, "folder 2"), (c.MCR, "repredict_mc")):
        for rid in sorted(os.listdir(folder)):
            if not os.path.isfile(os.path.join(folder, rid, "pred_fixed.npy")):
                continue
            if c.ex.is_excluded(rid) or "chainB_hard" in rid:
                continue
            tc = target_tc(rid)
            rows.append(dict(target=c.sx.PROFILE[tc], run_id=rid, source=tag,
                             l2_T=c.l2_T(rid, folder, tc),
                             flagged_degenerate=bool(f2.loc[rid, "old_degenerate"])
                             if rid in f2.index else False))
    df = pd.DataFrame(rows)
    best = df[~df.flagged_degenerate].sort_values("l2_T").groupby("target").head(3)
    return df, best.sort_values(["target", "l2_T"])


def main():
    used = []
    pick = {}
    # row labels: same words, broken over three lines so each fits the height of a map row
    rows_def = [(1, "GC", "scratch_G", "Gaussian\nhills from\nscratch"),
                (2, "GC", "tapt", "Cosine\nbells\nTAPT-PINN"),
                (3, "CS", "hard", "Slotted\ncylinders\nHard")]
    for tc, route, conf, lab in rows_def:
        ids = c.run_ids(conf, route)
        rows = [(rid, f, c.l2_T(rid, f, tc)) for rid, f in ids]
        if conf == "scratch_G":
            rid, f, l2 = [r for r in rows if r[0] == "A_PT-TC1_seed42"][0]
            note = ("the only source run (all transfers from G load it); l2 of A_PT-TC1 seeds: "
                    + ", ".join(f"{r[0]}={r[2]:.4f}" for r in rows))
        else:
            rid, f, l2 = min(rows, key=lambda r: r[2])
            note = "lowest l2 at T of: " + ", ".join(f"{r[0]}={r[2]:.4f}" for r in rows)
        pick[tc] = (rid, f, l2, lab)
        used.append(dict(figure=NAME, row=c.sx.PROFILE[tc], conf=conf, run_id=rid,
                         seed=c.seed_of(rid), file=f"{f}/{rid}/pred_fixed.npy", l2_T=l2,
                         note=note))

    # layout v2 (map_layout): maps exactly 2:1, sized from the page width; field bar under
    # columns 1 to 3, one vertical error bar per row with the height of its error map
    # Fonts v3: row gap 0.20 of a map so the 9 pt bold three-line row labels of adjacent rows
    # clear each other; longitude labels thinned to 0, pi, 2 pi (compact)
    lay = ml.MapLayout(c.sx.WIDTH, nrows=3, ncols=4, field_cols=(0, 2), err_cols=(3,), hs=0.20)
    fig = lay.fig
    axes = np.array(lay.maps)
    heads = ["$t = 0$", "$t = T/2$", "$t = T$", "error at $t = T$"]
    csv, lims = [], {}
    k = 0
    for i, tc in enumerate((1, 2, 3)):
        rid, f, l2, lab = pick[tc]
        p, h0 = c.pred(rid, f), c.h0(tc)
        err = p[12] - h0
        lim = c.sx.nice_limit(np.abs(err).max())
        lims[c.sx.PROFILE[tc]] = (lim, float(np.abs(err).max()))
        panels = [("h", h0, "t=0 exact h0"), ("h", p[c.IDX[2.5]], "t=2.5"),
                  ("h", p[12], "t=T"), ("e", err, "error at T")]
        for j, (kind, h, tag) in enumerate(panels):
            ax = axes[i, j]
            im = c.draw_field(ax, h, kind, lim)
            if kind == "h":
                im_h = im
            c.field_axes(ax, xlabel=(i == 2), ylabel=(j == 0), compact=True)
            if j == 0:
                ax.set_ylabel(lab, labelpad=2)
            if i == 0:
                ax.set_title(heads[j], fontsize=9.0, pad=3)
            if j == 2:
                c.corner(ax, rf"$\ell_2$ = {l2:.3f}")
            c.sx.panel_letter(ax, k, on_map=(kind == "h")); k += 1
            csv.append(c.field_rows(f"{c.sx.PROFILE[tc]} | {tag}", h).assign(
                run_id=rid if tag != "t=0 exact h0" else "analytic h0"))
        c.err_colorbar(fig, im, lim, cax=lay.ecb[i], orientation="vertical")
    c.field_colorbar(fig, im_h, cax=lay.fcb)
    lay.fit().check(NAME, c.DATA)
    c.save(fig, NAME)

    allruns, best = lowest_overall()
    allruns.to_csv(os.path.join(c.DATA, f"{NAME}_l2_all_valid_runs.csv"), index=False)
    df = pd.concat(csv, ignore_index=True)
    df["error_limit_of_row"] = df["panel"].str[0].map({k: v[0] for k, v in lims.items()})
    c.write_csv(NAME, df)
    with open(os.path.join(c.DATA, f"_{NAME}_report.txt"), "w") as fh:
        fh.write("error limits per row (limit, max|err|):\n")
        for k_, v in lims.items():
            fh.write(f"  {k_}: {v[0]:g} ({v[1]:.4f})\n")
        fh.write("lowest l2 at T, valid runs (not excluded, not flagged degenerate), 3 per "
                 "target:\n" + best.to_string(index=False) + "\n")
    print(open(os.path.join(c.DATA, f"_{NAME}_report.txt")).read())
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
