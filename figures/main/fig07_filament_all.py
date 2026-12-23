#!/usr/bin/env python3
"""Fig07_filament_all: filament preservation at maximum deformation, t = T/2 = 2.5.
Columns G, C, S. Row 1: From scratch maps at t = 2.5; row 2: TAPT-PINN maps (C from G, S from
C; the G cell holds a note: G is the source profile, trained from scratch only); maps use the
median-l2-at-T seed and the shared discrete field colour bar. Row 3: l_f(tau) at t = 2.5,
common y axis, line at 100 %, seed mean with a mean +- SD band:
  (a) G: From scratch, all valid A_PT-TC1 runs (seed 42 from folder 1; seeds 43 and 44 from
      mass_conservation_v1/repredict_mc: folder 1 holds only seed 42)
  (b) C (from G): From scratch, TAPT-PINN, Misaligned
  (c) S (from C): From scratch, TAPT-PINN, Misaligned, Hard
l_f = dm.filament(pred_fixed, h0, t_half_idx=6) (index 6 is t = 2.5, from window 3), with the
module's 19 thresholds tau = linspace(0.1, min(max h0, 1), 19); for G max h0 = 0.956.
Where a stored curve exists (folder 1 filament_lf_per_tau.csv which == 't2.5'; folder 2
filament_curves.json '<run>|lf_t2p5') it must equal the recomputed one."""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c
import map_layout as ml

NAME = "Fig07_filament_all"
F1_CURVES = os.path.join(c.F1, "filament_lf_per_tau.csv")
F2_CURVES = os.path.join(c.F2, "filament_curves.json")


def stored_curve(rid, folder):
    if folder == c.F1:
        d = pd.read_csv(F1_CURVES)
        d = d[(d.run_id == rid) & (d.which == "t2.5")].sort_values("tau")
        return (d.tau.to_numpy(), d.lf.to_numpy()) if len(d) else None
    if folder == c.F2:
        tau, lf = json.load(open(F2_CURVES))[f"{rid}|lf_t2p5"]
        return np.array(tau), np.array(lf)
    return None


def curves(conf, route, tc, used, panel):
    L, T = [], None
    for rid, f in c.run_ids(conf, route):
        r = c.dm.filament(c.pred(rid, f), c.h0(tc), t_half_idx=c.IDX[2.5])
        tau, lf = np.array(r["tau_vals"]), np.array(r["lf_vals"])
        st = stored_curve(rid, f)
        if st is not None:
            assert np.allclose(st[0], tau, atol=1e-12) and np.allclose(st[1], lf, atol=1e-9), rid
        L.append(lf); T = tau
        used.append(dict(figure=NAME, panel=panel, route=route, conf=conf, run_id=rid,
                         seed=c.seed_of(rid), file=f"{f}/{rid}/pred_fixed.npy" +
                         ("" if st is None else "; check: " + (F1_CURVES if f == c.F1 else F2_CURVES))))
    return T, np.array(L)


def main():
    used, out, means, means95 = [], [], {}, {}
    panels = [("a", 1, "GC", ["scratch_G"], "G, $t = T/2$"),
              ("b", 2, "GC", ["scratch", "tapt", "mis"], r"C (from G), $t = T/2$"),
              ("c", 3, "CS", ["scratch", "tapt", "mis", "hard"], r"S (from C), $t = T/2$")]
    # panel keys a, b, c above name the l_f panels in the CSV and checks; on the figure the
    # l_f panels carry letters after the five map panels
    # layout v2 (map_layout): maps exactly 2:1, sized from the page width; field bar between
    # maps and curves with the width of the three map columns; curve panels with the left and
    # right edges of the map columns, height 0.8 of a map row; one-line legend under them
    lay = ml.MapLayout(c.sx.WIDTH, nrows=2, ncols=3, field_cols=(0, 2), curves=True,
                       empty={(1, 0)})
    fig = lay.fig
    # rows 1 and 2: maps at t = 2.5, median-l2-at-T seed, discrete field colours
    map_rows = [("scratch", [("GC", 1, "scratch_G"), ("GC", 2, "scratch"), ("CS", 3, "scratch")]),
                ("tapt", [None, ("GC", 2, "tapt"), ("CS", 3, "tapt")])]
    col_title = ["G", "C (from G)", "S (from C)"]
    letter = 0
    csv_maps = []
    for i, (fam, cells) in enumerate(map_rows):
        for j, cell in enumerate(cells):
            if cell is None:
                lay.note(i, j, "source profile,\ntrained from scratch only", fontsize=8,
                         color="0.3")
                continue
            ax = lay.maps[i][j]
            route, tc, conf = cell
            rows = [(rid, f, c.l2_T(rid, f, tc)) for rid, f in c.run_ids(conf, route)]
            rid, f, l2 = c.median_seed(rows)
            h = c.pred(rid, f)[c.IDX[2.5]]
            im = c.draw_field(ax, h)
            first = (j == 0) or (i == 1 and j == 1)       # first map in its row
            # latitude tick labels on the left column only; the row-2 label (left cell
            # empty) sits at the same x as the row-1 label
            c.field_axes(ax, xlabel=(i == 1 or j == 0), ylabel=(j == 0))
            if j == 0:
                ax.set_ylabel(f"{c.sx.LABEL[fam]}\n" + r"$t = T/2$", labelpad=2)
            elif first:
                lay.row_label(i, f"{c.sx.LABEL[fam]}\n" + r"$t = T/2$")
            if i == 0:
                ax.set_title(col_title[j], fontsize=9, pad=3)
            c.sx.panel_letter(ax, letter, on_map=True); letter += 1
            used.append(dict(figure=NAME, panel=f"map {c.sx.LABEL[fam]} {col_title[j]}",
                             route=route, conf=conf, run_id=rid, seed=c.seed_of(rid),
                             file=f"{f}/{rid}/pred_fixed.npy (index 6, t = 2.5)",
                             note="median-l2-at-T seed; l2: " +
                                  ", ".join(f"{r[0]}={r[2]:.4f}" for r in rows)))
            csv_maps.append(c.field_rows(f"map t=2.5 | {c.sx.LABEL[fam]} | {col_title[j]}", h)
                            .assign(run_id=rid))
    c.field_colorbar(fig, im, cax=lay.fcb)
    axes = lay.curves                                   # (b), (c) share y with (a)
    top = 0
    for ax, (pl, tc, route, confs, title) in zip(axes, panels):
        ax.axhline(100, color=c.sx.EXACT_KW["color"], lw=0.8, ls=":", zorder=1)
        for cf in confs:
            tau, L = curves(cf, route, tc, used, pl)
            key = "scratch" if cf == "scratch_G" else cf
            m, sd = L.mean(0), L.std(0, ddof=1)
            top = max(top, (m + sd).max())
            ax.fill_between(tau, m - sd, m + sd, color=c.sx.COLOR[key], alpha=0.15, lw=0)
            c.line(ax, tau, m, key, ms=3.2, zorder=3)
            means[(pl, cf)] = L.mean(1)
            sel = tau <= 0.95 + 1e-12
            means95[(pl, cf)] = (L[:, sel].mean(1), int(sel.sum()), float(tau[sel][-1]))
            lab = c.sx.LABEL[key]
            for k, t in enumerate(tau):
                out.append(dict(panel=pl, profile=c.sx.PROFILE[tc], configuration=lab, tau=t,
                                lf_mean=m[k], lf_sd_ddof1=sd[k],
                                **{f"lf_seed{s}": L[j, k] for j, s in enumerate(c.SEEDS)}))
            out.append(dict(panel=pl, profile=c.sx.PROFILE[tc], configuration=lab,
                            tau="mean over 19 thresholds", lf_mean=means[(pl, cf)].mean(),
                            lf_sd_ddof1=means[(pl, cf)].std(ddof=1),
                            **{f"lf_seed{s}": v for s, v in zip(c.SEEDS, means[(pl, cf)])}))
        ax.set_xlabel(r"Threshold $\tau$, $t = T/2$")
        ax.set_xlim(0.07, 1.03)
        if pl != "a":
            plt.setp(ax.get_yticklabels(), visible=False)
        c.sx.panel_letter(ax, letter); letter += 1
    axes[0].set_ylabel(r"$\ell_f(\tau)$ (%)")
    # headroom 1.25 (was 1.1 with taller panels) so the panel letters sit above the curves
    axes[0].set_ylim(0, top * 1.4)          # Fonts v3: 10 pt letter needs 1.4
    lay.curve_legend(*axes[2].get_legend_handles_labels(), fontsize=8)   # (c) has all four
    lay.fit().check(NAME, c.DATA)
    c.save(fig, NAME)

    mm = {k: v.mean() for k, v in means.items()}
    c.check(NAME, "mean l_f C From scratch", mm[("b", "scratch")], "68.6", "lf")
    c.check(NAME, "mean l_f C TAPT-PINN", mm[("b", "tapt")], "96.8", "lf")
    c.check(NAME, "mean l_f C Misaligned", mm[("b", "mis")], "77.2", "lf")
    for cf in ("scratch", "tapt", "mis", "hard"):
        c.check(NAME, f"mean l_f S {c.sx.LABEL[cf]}", mm[("c", cf)], "92 to 95", "lf_range")
    g = means[("a", "scratch_G")]
    c.check(NAME, "mean l_f G From scratch seed 42 (folder 1 report 73.2)", g[0], "73.2", "lf",
            note=f"new G values (report): seeds 42/43/44 = {g[0]:.1f} / {g[1]:.1f} / {g[2]:.1f}, "
                 f"mean {g.mean():.1f} +- {g.std(ddof=1):.1f}")
    # mean l_f over tau <= 0.95 (all configurations) and the reference area A(tau, 0) at the
    # last threshold (C, S): A = sum(cos theta [h0 >= tau]) dA, exactly the A_true term of
    # dm.filament, which does not return it.
    extra = []
    for (pl, cf), (v, n, tmax) in means95.items():
        key = "scratch" if cf == "scratch_G" else cf
        extra.append(dict(panel=pl, profile={"a": "G", "b": "C", "c": "S"}[pl],
                          configuration=c.sx.LABEL[key],
                          tau=f"mean over tau <= 0.95 ({n} thresholds, last {tmax:.4f})",
                          lf_mean=v.mean(), lf_sd_ddof1=v.std(ddof=1),
                          **{f"lf_seed{s}": x for s, x in zip(c.SEEDS, v)}))
    sphere = float(np.sum(c.dm.cos_lat) * c.dm.dA)
    for tc in (2, 3):
        h0 = c.h0(tc)
        tau_last = float(np.linspace(0.10, min(float(h0.max()), 1.00), 19)[-1])
        mask = h0 >= tau_last
        A = float(np.sum(c.dm.cos_lat[mask]) * c.dm.dA)
        extra.append(dict(panel="reference", profile=c.sx.PROFILE[tc],
                          configuration="exact h0",
                          tau=f"A(tau, 0) at last threshold tau = {tau_last:.6f}",
                          ref_area=A, ref_area_grid_points=int(mask.sum()),
                          ref_area_fraction_of_sphere=A / sphere, h0_max=float(h0.max())))
    c.write_csv(NAME, pd.concat([pd.DataFrame(out), pd.DataFrame(extra), *csv_maps],
                                ignore_index=True))
    c.finish(NAME, used)


if __name__ == "__main__":
    main()
