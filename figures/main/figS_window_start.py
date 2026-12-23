#!/usr/bin/env python3
"""Fig08_window_start: loss (PDE + IC) at the FIRST epoch of each window k = 1..4.

Per-epoch losses are saved for every run used (read from the training code first):
  scratch   loss_test<tc>_epochs6000.npy  (6000,) PDE + IC per epoch; windows start at
            epochs 0, 1500, 3000, 4500 ("Model boundaries: [0, 1500, 3000, 4500, 6000]"
            in every Stage A / RM scratch log)
  transfer  histories_tl.npy["total"]      (5000,) = pde + ic per epoch; windows start at
            epochs 0, 1250, 2500, 3750 (epw = 5000 // 4 in adv_tl_fixed.py /
            adv_tl_ablate.py; "Window 2" is logged right after epoch 1200)
Each value is the batch mean over the first epoch (3 optimiser steps) of the window.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

NAME = "FigS_window_start"
PANELS = [("GC", r"G$\rightarrow$C"), ("CS", r"C$\rightarrow$S")]
CONFS = ["scratch", "mis", "fwo", "tapt"]


def first_epoch_losses(conf, rid, tc):
    d = os.path.join(c.RUNS, rid)
    if conf == "scratch":
        p = os.path.join(d, f"loss_test{tc}_epochs6000.npy")
        L = np.load(p)
        assert L.shape == (6000,)
        return L[[0, 1500, 3000, 4500]], p
    p = os.path.join(d, "histories_tl.npy")
    h = np.load(p, allow_pickle=True).item()
    assert h["total"].shape == (5000,) and np.allclose(h["total"], h["pde"] + h["ic"])
    return h["total"][[0, 1250, 2500, 3750]], p


def draw_window_start(ax, route, used, out, figure=NAME):
    """Loss (PDE + IC) at the first epoch of each window, four configurations, seed dots,
    mean marker with SD whisker (lower whisker clipped on the log axis). Shared with
    Fig06_training (c, d)."""
    n = len(CONFS)
    tc = c.TARGET[route]
    for ci, cf in enumerate(CONFS):
        V = []
        for rid, _ in c.run_ids(cf, route):
            v, p = first_epoch_losses(cf, rid, tc)
            V.append(v)
            used.append(dict(figure=figure, route=route, conf=cf, run_id=rid,
                             seed=c.seed_of(rid), file=p))
            for k in range(4):
                out.append(dict(route=route, configuration=c.sx.LABEL[cf],
                                window=k + 1, run_id_seed=c.seed_of(rid),
                                loss_first_epoch=v[k]))
        V = np.array(V)
        x = np.arange(1, 5) + (ci - (n - 1) / 2) * 0.17
        m, sd = V.mean(0), V.std(0, ddof=1)
        lo = np.minimum(sd, m * 0.999)          # log axis: clip the lower SD whisker
        ax.errorbar(x, m, yerr=[lo, sd], fmt=c.sx.MARKER[cf], color=c.sx.COLOR[cf],
                    ms=4.5, lw=0.8, capsize=2, label=c.sx.LABEL[cf], zorder=3)
        for j in range(V.shape[0]):
            ax.scatter(x + 0.045, V[j], s=6, color="white", edgecolor=c.sx.COLOR[cf],
                       lw=0.6, zorder=4)
        for k in range(4):
            out.append(dict(route=route, configuration=c.sx.LABEL[cf], window=k + 1,
                            run_id_seed="mean", loss_first_epoch=m[k], sd_ddof1=sd[k]))
    ax.set_yscale("log")
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels([f"$k$ = {k}" for k in range(1, 5)])
    ax.set_xlabel("Window")
    ax.grid(axis="y", color="0.9", lw=0.5, which="major")
    for xb in (1.5, 2.5, 3.5):
        ax.axvline(xb, color="0.55", ls=":", lw=0.6, zorder=1)


def main():
    used, out = [], []
    fig, axes = plt.subplots(1, 2, figsize=(c.sx.WIDTH, 2.6), sharey=True,
                             constrained_layout=True)
    for pi, (route, title) in enumerate(PANELS):
        ax = axes[pi]
        draw_window_start(ax, route, used, out)
        ax.set_title(title, fontsize=8.5)
        c.sx.panel_letter(ax, pi)
    axes[0].set_ylabel("Loss (PDE + IC),\nfirst epoch of window")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, framealpha=0.92, fontsize=8)
    c.save(fig, NAME)
    c.write_csv(NAME, pd.DataFrame(out))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
