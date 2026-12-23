#!/usr/bin/env python3
"""linegrid.py -- the 4 x 3 grid shared by FigS01 (mass) and FigS02 (filament).

Rows: G (from scratch only), C from G, S from G, S from C. Columns: (1) alignment,
(2) design ablations, (3) bounds (row S from C only). Cells without runs: axis off and a
short note. Each configuration: seed mean (line, configuration style) and a light band from
the seed minimum to the seed maximum. One legend per column, under its bottom panel.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import supp_common as s

c, sx = s.c, s.sx

NOTE = "bounds were run\nfor S from C only"


def handle(conf):
    k = s.STYLE[conf]
    mfc = s.ss.MFC.get(k) or sx.COLOR[k]
    return Line2D([], [], color=sx.COLOR[k], marker=sx.MARKER[k], ls=sx.LS[k], lw=1.2,
                  ms=3.6, mfc=mfc, mew=0.9 if mfc == "white" else 1.0, label=s.LABEL[conf])


def draw_grid(series, xlab, ylab, fig_h=9.4, decorate=None, post=None):
    """series(conf, row) -> (x, Y[n_seeds, n_x], extra) or None.
    decorate(ax, row, col): reference lines; post(ax, row, col, conf, x, Y, extra): extra marks.
    Returns fig, axes dict {(row, col): ax}, data rows."""
    fig = plt.figure(figsize=(sx.WIDTH, fig_h), constrained_layout=True)
    gs = fig.add_gridspec(5, 3, height_ratios=[1, 1, 1, 1, 0.42])
    axes, rows, letter = {}, [], 0
    ref = None
    for i, row in enumerate(s.ROWS):
        for j in range(3):
            confs = s.cell_confs(j, row)
            if not confs:
                ax = fig.add_subplot(gs[i, j])
                axes[(row, j)] = ax
                s.empty_cell(ax, NOTE)
                if (row, j) == ("GS", 2):          # column 3 legend sits in this cell
                    ax.texts[-1].set_position((0.5, 0.86))
                if i == 0:
                    ax.set_title(f"({j + 1}) {s.COLS[j][0]}", fontsize=9, pad=3)
                continue
            share = ref if (j < 2 and ref is not None) else None
            ax = fig.add_subplot(gs[i, j], sharey=share, sharex=None)
            if j < 2 and ref is None:
                ref = ax
            axes[(row, j)] = ax
            if decorate:
                decorate(ax, row, j)
            for conf in confs:
                r = series(conf, row)
                if r is None:
                    continue
                x, Y, extra = r
                s.band(ax, x, Y, conf)
                s.line(ax, x, Y.mean(0), conf, ms=3.2, lw=1.15, zorder=3)
                if post:
                    post(ax, row, j, conf, x, Y, extra)
                for k, xv in enumerate(x):
                    rows.append(dict(row=s.ROW_LABEL[row], column=s.COLS[j][0],
                                     configuration=s.LABEL[conf], x=xv,
                                     mean=Y[:, k].mean(), seed_min=Y[:, k].min(),
                                     seed_max=Y[:, k].max(), n_seeds=len(Y),
                                     **{f"seed{sd}": Y[q, k] for q, sd in
                                        enumerate(extra["seeds"])}))
            sx.panel_letter(ax, letter, bbox=dict(boxstyle="square,pad=0.08", fc="white",
                                                  ec="none", alpha=0.9)); letter += 1
            if j == 0:
                ax.set_ylabel(f"{s.ROW_LABEL[row]}\n{ylab}")
            elif j == 1:
                plt.setp(ax.get_yticklabels(), visible=False)
            else:
                ax.set_ylabel(ylab)
            if i == 3:
                ax.set_xlabel(xlab)
            else:
                plt.setp(ax.get_xticklabels(), visible=False)
            if i == 0:
                ax.set_title(f"({j + 1}) {s.COLS[j][0]}", fontsize=9, pad=3)
    # one legend per column: columns 1, 2 in a legend row under the grid; column 3 in its
    # empty cell just above its only data panel (no legend lies on data)
    for j in range(3):
        H = [handle(k) for k in s.COLS[j][1]]
        if j < 2:
            lax = fig.add_subplot(gs[4, j]); lax.set_axis_off()
            lax.legend(handles=H, loc="upper center", bbox_to_anchor=(0.5, 1.0),
                       ncol=2 if j == 0 else 1, framealpha=0.92, fontsize=8,
                       handlelength=2.6, columnspacing=1.0, borderaxespad=0.0)
        else:
            axes[("GS", 2)].legend(handles=H, loc="lower center", bbox_to_anchor=(0.5, 0.0),
                                   ncol=1, framealpha=0.92, fontsize=8, handlelength=2.6,
                                   borderaxespad=0.0)
    return fig, axes, rows
