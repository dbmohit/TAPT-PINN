#!/usr/bin/env python3
"""FigS_loss_split (SI; was Fig06_loss_history): PDE loss (a, b) and IC loss (c, d) against optimiser step.

Saved per-epoch histories (read from the training code before use):
  transfer runs  results/runs/<run>/histories_tl.npy, dict {total, pde, ic[, bound]},
                 each (5000,) = batch mean per epoch (adv_tl_ablate.py:747-750, 766-767)
  scratch runs   results/runs/<run>/loss_test<tc>_epochs6000.npy, (6000,) = PDE + IC per
                 epoch only (adv_used.py:459-463, 530; adv_ablate.py:590-594, 666).
                 PDE and IC are not saved separately -> From scratch is NOT AVAILABLE here.
Optimiser steps per epoch = 3: each window uses N_pde/4 = 50,000 collocation points in
batches of N_pde//10 = 20,000 (3 batches), zipped with 10 IC batches (zip stops at 3).
Transfer: 1250 epochs per window -> steps 3750, 7500, 11250 at the hand-offs, 15,000 total.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os, sys  # noqa: E401  (import path only: this script moved from figures/main)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main"))
import common as c

NAME = "FigS_loss_split"
COLS = [("GC", "C (from G)"), ("CS", "S (from C)")]
STEPS_PER_EPOCH = 3


def main():
    used, out = [], []
    fig, axes = plt.subplots(2, 2, figsize=(c.sx.WIDTH, 3.9), sharex=True,
                             constrained_layout=True)
    k = 0
    for row, key in enumerate(("pde", "ic")):
        for col, (route, title) in enumerate(COLS):
            ax = axes[row, col]
            ids = c.run_ids("tapt", route)
            H = []
            for rid, _ in ids:
                p = os.path.join(c.RUNS, rid, "histories_tl.npy")
                h = np.load(p, allow_pickle=True).item()
                H.append(h[key])
                if row == 0:
                    used.append(dict(figure=NAME, route=route, conf="tapt", run_id=rid,
                                     seed=c.seed_of(rid), file=p, keys="pde, ic"))
            H = np.array(H)
            step = STEPS_PER_EPOCH * (np.arange(H.shape[1]) + 1)
            m, lo, hi = H.mean(0), H.min(0), H.max(0)
            col_ = c.sx.COLOR["tapt"]
            ax.fill_between(step, lo, hi, color=col_, alpha=0.18, lw=0)
            ax.plot(step, m, color=col_, lw=0.9, )
            ax.set_yscale("log")
            for b in (3750, 7500, 11250):
                ax.axvline(b, color="0.55", ls=":", lw=0.6, zorder=1)
            if row == 0:
                ax.set_title(title, fontsize=8.5)
            if row == 1:
                ax.set_xlabel("Optimiser step")
            if col == 0:
                ax.set_ylabel("PDE loss" if key == "pde" else "IC loss")
            ax.set_xlim(0, 15000)
            ax.set_xticks([0, 5000, 10000, 15000])   # Fonts v3: thinned, labels touched
            c.sx.panel_letter(ax, 2 * row + col)
            for i in range(H.shape[1]):
                out.append(dict(route=route, loss=key, epoch=i, step=int(step[i]),
                                mean=m[i], min=lo[i], max=hi[i],
                                **{f"seed{c.seed_of(r)}": H[j, i]
                                   for j, (r, _) in enumerate(ids)}))
    from matplotlib.patches import Patch
    h = [axes[0, 0].get_lines()[0],
         Patch(color=c.sx.COLOR["tapt"], alpha=0.18, lw=0),
         Patch(color="none")]
    lab = [c.sx.LABEL["tapt"] + ", mean of three seeds", "Seed minimum to maximum",
           "From scratch: PDE and IC losses were not saved during training"]
    fig.legend(h, lab, loc="outside lower center", ncol=1, framealpha=0.92, fontsize=8)
    c.save(fig, NAME)
    c.write_csv(NAME, pd.DataFrame(out))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
