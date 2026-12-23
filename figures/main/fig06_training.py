#!/usr/bin/env python3
"""Fig06_training:
(a, b) total loss (PDE + IC, batch mean per epoch) against optimiser step, C from G (a) and
       S from C (b): From scratch (Stage A, results/runs/A_PT-TC{2,3}_seed*/
       loss_test<tc>_epochs6000.npy) vs TAPT-PINN (RB_TC{1to2,2to3}_full, histories_tl.npy
       ["total"]); seed mean with a min-to-max band; window boundaries of both runs marked
       (scratch every 4500 steps, transfer every 3750 steps).
(c, d) window-start loss of FigS_window_start (all four configurations), G->C and C->S,
       drawn by the same function (figS_window_start.draw_window_start).

The two totals are the same quantity (read from the training code):
  scratch  py_script/adv_used.py:362-366   eqn = dhdt + u0/cos(theta) dhdx + v0 dhdy,
                                           PDEloss = mean(eqn^2), ICloss = mean((h_i - h_pred)^2)
           adv_used.py:460, 463             epoch_loss[i] += PDEloss + ICloss per batch;
                                           epoch_loss[i] /= nr_batches
  transfer rerun_exp/py_script/adv_tl_ablate.py:484-488  same eqn, PDEloss, ICloss
           adv_tl_ablate.py:741-750         epoch_pde += PDEloss, epoch_ic += ICloss per batch;
                                           pde = epoch_pde/nb, ic = epoch_ic/nb, total = pde + ic
  mean(PDE) + mean(IC) = mean(PDE + IC); the winds u0/v0 (adv_used.py:144-152) and
  u_wind/v_wind (adv_tl_ablate.py:221-228) are the same formula with the same constants
  (R_flow = 1, T_period = 5, U = 1). The bound term is excluded from "total" (RB full has none).
Optimiser steps: 3 per epoch for both (each window: N_pde/4 = 50,000 points in batches of
N_pde//10 = 20,000, zipped with 10 IC batches). Scratch 6000 epochs = 18,000 steps, windows
of 1500 epochs = 4500 steps; transfer 5000 epochs = 15,000 steps, windows of 1250 = 3750.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import common as c
from figS_window_start import draw_window_start

NAME = "Fig06_training"
STEPS = 3
ROWS = [("GC", 2, "C (from G)"), ("CS", 3, "S (from C)")]
BND = {"scratch": (4500, 9000, 13500), "tapt": (3750, 7500, 11250)}
# boundary lines differ by dash pattern as well as colour (never colour alone)
BND_LS = {"scratch": (0, (1, 1.6)), "tapt": (0, (3, 1.2, 1, 1.2))}


def totals(conf, route, tc, used):
    L = []
    for rid, _ in c.run_ids(conf, route, "stageA"):
        d = os.path.join(c.RUNS, rid)
        if conf == "scratch":
            p = os.path.join(d, f"loss_test{tc}_epochs6000.npy")
            v = np.load(p)
            assert v.shape == (6000,)
        else:
            p = os.path.join(d, "histories_tl.npy")
            h = np.load(p, allow_pickle=True).item()
            v = h["total"]
            assert v.shape == (5000,) and np.allclose(v, h["pde"] + h["ic"])
        L.append(v)
        used.append(dict(figure=NAME, route=route, conf=conf, run_id=rid,
                         seed=c.seed_of(rid), file=p))
    return np.array(L)


def main():
    used, out, ws_out = [], [], []
    fig, axes = plt.subplots(2, 2, figsize=(c.sx.WIDTH, 5.0), constrained_layout=True)
    for j, (route, tc, title) in enumerate(ROWS):
        ax = axes[0, j]
        for cf in ("scratch", "tapt"):
            L = totals(cf, route, tc, used)
            step = STEPS * (np.arange(L.shape[1]) + 1)
            m, lo, hi = L.mean(0), L.min(0), L.max(0)
            ax.fill_between(step, lo, hi, color=c.sx.COLOR[cf], alpha=0.18, lw=0)
            ax.plot(step, m, color=c.sx.COLOR[cf], ls=c.sx.LS[cf], lw=0.8, zorder=3)
            ax.plot(step[::500], m[::500], ls="", marker=c.sx.MARKER[cf], ms=3.6,
                    color=c.sx.COLOR[cf], mec="white", mew=0.4, zorder=4)
            for b in BND[cf]:
                ax.axvline(b, color=c.sx.COLOR[cf], ls=BND_LS[cf], lw=1.0, zorder=1)
            for i in range(L.shape[1]):
                out.append(dict(route=route, configuration=c.sx.LABEL[cf], epoch=i,
                                step=int(step[i]), total_mean=m[i], total_min=lo[i],
                                total_max=hi[i],
                                **{f"seed{s}": L[k, i] for k, s in enumerate(c.SEEDS)}))
        ax.set_yscale("log")
        ax.set_xlim(0, 18000)
        ax.set_xlabel("Optimiser step")
        ax.set_title(title, fontsize=9)
        if j == 0:
            ax.set_ylabel("Total loss (PDE + IC)")
        c.sx.panel_letter(ax, j)
        ax = axes[1, j]
        draw_window_start(ax, route, used, ws_out, figure=NAME)
        if j == 0:
            ax.set_ylabel("Loss (PDE + IC),\nfirst epoch of window")
        c.sx.panel_letter(ax, 2 + j)
    lo_ = min(a.get_ylim()[0] for a in axes[1]); hi_ = max(a.get_ylim()[1] for a in axes[1])
    for a in axes[1]:
        a.set_ylim(lo_, hi_)
    lo_ = min(a.get_ylim()[0] for a in axes[0]); hi_ = max(a.get_ylim()[1] for a in axes[0])
    for a in axes[0]:
        a.set_ylim(lo_, hi_)

    H = [Line2D([], [], color=c.sx.COLOR["scratch"], lw=1.2, marker=c.sx.MARKER["scratch"],
                ms=3.6),
         Line2D([], [], color=c.sx.COLOR["tapt"], lw=1.2, marker=c.sx.MARKER["tapt"], ms=3.6),
         Patch(color="0.6", alpha=0.3, lw=0),
         Line2D([], [], color=c.sx.COLOR["scratch"], ls=BND_LS["scratch"], lw=1.0),
         Line2D([], [], color=c.sx.COLOR["tapt"], ls=BND_LS["tapt"], lw=1.0)]
    Lb = ["(a, b) From scratch, seed mean", "(a, b) TAPT-PINN, seed mean",
          "(a, b) seed minimum to maximum",
          "From scratch window boundary (every 4500 steps)",
          "TAPT-PINN window boundary (every 3750 steps)"]
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    H += h2
    Lb += [f"(c, d) {x}" for x in l2]
    fig.legend(H, Lb, loc="outside lower center", ncol=2, framealpha=0.92, fontsize=8)
    c.save(fig, NAME)
    df = pd.concat([pd.DataFrame(out).assign(panel="a, b"),
                    pd.DataFrame(ws_out).assign(panel="c, d")], ignore_index=True)
    c.write_csv(NAME, df)
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
