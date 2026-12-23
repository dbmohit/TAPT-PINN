#!/usr/bin/env python3
"""
diagnostics_fixed.py -- time-dependent diagnostics on the re-predicted fields
(repredict_fixed/<run_id>/pred_fixed.npy, 13 times) for the runs that passed the t = 5 check.

Uses run_diagnostics and filament from analysis/diagnostics_matrix.py UNCHANGED:
  * filament(pred, h0, t_half_idx=i) at t = 2.5 (T/2) and t = 2.0
  * mass ratio M(t)/M_h0 (cos-theta weights, analytic h0) = run_diagnostics(pred[:i+1], h0)
    ["mass_ratio"], which divides the area-weighted mass of the last slice by that of h0
  * min / max of h per time; overshoot = max_t max h - max h0, undershoot = min h0 - min_t min h
  * boundary jump = max |h_end_of_window_k - h_start_of_window_k+1| on the grid
The same quantities are computed from the ORIGINAL 6-slice prediction (t = 0..5, old window
assignment) for comparison.  Writes per-run and per-config CSVs and the figures.
"""
import os
import sys
import csv
import glob
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (paths.py)
import paths  # noqa: E402
OUT = paths.OUT_PRED_FIRST
ROOT = paths.TAPT_DATA
RUNS = paths.RUNS
sys.path.insert(0, paths.DIAG)
import diagnostics_matrix as dm  # noqa: E402

plt.rcdefaults()  # diagnostics_matrix sets a global style on import; use plain matplotlib

TIMES = np.array([0, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 3.75, 4.0, 4.5, 5.0])
I_T2, I_T25 = 5, 6
BOUNDARIES = [1.25, 2.5, 3.75]
I_BND = [3, 6, 9]
T_OLD = np.arange(6.0)
assert TIMES[I_T2] == 2.0 and TIMES[I_T25] == 2.5 and list(TIMES[I_BND]) == BOUNDARIES

GROUP_COLS = ["stage", "test_case", "variant", "strategy"]
VARIANT_LABEL = {"": "pretrain", "single_hop": "single-hop TC1->TC%s",
                 "chained_from_B_TC2": "chained TC1->TC2->TC3",
                 "chained_from_PT_TC2": "chained PT-TC2->TC3"}


def config_label(stage, tc, variant, strategy):
    if stage == "A":
        return f"A PT-TC{tc} (scratch)"
    v = VARIANT_LABEL[variant]
    v = v % tc if "%s" in v else v
    return f"{stage} {v}, S{strategy}" if strategy != "unified" else f"{stage} {v}, Unified"


def series_metrics(pred, h0, times, prefix):
    """mass ratio, min, max per time + extreme over/undershoot with its time."""
    out = {}
    mass = np.array([dm.run_diagnostics(pred[:i+1], h0)["mass_ratio"] for i in range(len(pred))])
    hmin = pred.min(axis=(1, 2)); hmax = pred.max(axis=(1, 2))
    for t, m, a, b in zip(times, mass, hmin, hmax):
        out[f"{prefix}mass_t{t:g}"] = m
        out[f"{prefix}min_t{t:g}"] = a
        out[f"{prefix}max_t{t:g}"] = b
    i_o, i_u = int(np.argmax(hmax)), int(np.argmin(hmin))
    out[f"{prefix}overshoot"] = float(hmax[i_o] - h0.max())
    out[f"{prefix}overshoot_t"] = float(times[i_o])
    out[f"{prefix}undershoot"] = float(h0.min() - hmin[i_u])
    out[f"{prefix}undershoot_t"] = float(times[i_u])
    dev = np.abs(mass - 1.0); i_m = int(np.argmax(dev))
    out[f"{prefix}mass_maxdev"] = float(dev[i_m])
    out[f"{prefix}mass_maxdev_t"] = float(times[i_m])
    return out, mass, hmin, hmax


def per_run():
    inv = pd.read_csv(os.path.join(OUT, "inventory_repredict.csv"))
    old_csv = pd.read_csv(os.path.join(paths.LEGACY, "diagnostics_all.csv"))
    old_csv = old_csv.set_index("run_id")
    rows, series, lf_rows = [], {}, []
    for _, r in inv.iterrows():
        rid = r["run_id"]
        if r["status"] != "ok":
            print(f"[excluded] {rid}: {r['status']} {r.get('note', '')}")
            continue
        meta = json.load(open(os.path.join(RUNS, rid, "run_meta.json")))
        tc = int(meta["test_case"])
        h0 = dm.IC[tc](dm.X_g, dm.Y_g)
        pred = np.load(os.path.join(OUT, rid, "pred_fixed.npy"))
        pend = np.load(os.path.join(OUT, rid, "pred_boundary_end.npy"))
        assert pred.shape == (13, 150, 75) and np.allclose(np.load(os.path.join(OUT, rid, "times.npy")), TIMES)
        orig = np.load(os.path.join(RUNS, rid, meta["prediction_file"]))

        row = {k: meta.get(k, "") for k in ["run_id", "stage", "test_case", "source",
                                            "strategy", "seed", "variant"]}
        row["variant"] = row["variant"] or ""
        row["config"] = config_label(meta["stage"], tc, row["variant"], meta["strategy"])

        # filament (unchanged function), new at t=2.5 and t=2.0, old at original index 2 (t=2)
        f25 = dm.filament(pred, h0, t_half_idx=I_T25)
        f20 = dm.filament(pred, h0, t_half_idx=I_T2)
        fo = dm.filament(orig, h0, t_half_idx=2)
        for tag, f in (("t2.5", f25), ("t2.0", f20), ("old_t2", fo)):
            p = "fil_" + tag.replace(".", "p") + "_"
            row[p + "mean_lf"] = f["mean_lf"]
            row[p + "tau80"] = f["tau_80"]
            row[p + "tau0"] = f["tau_0"]
            for tau, v in zip(f["tau_vals"], f["lf_vals"]):
                lf_rows.append(dict(run_id=rid, config=row["config"], which=tag, tau=tau, lf=v))
        row["fil_old_csv_mean_lf"] = float(old_csv.loc[rid, "fil_mean_lf"]) if rid in old_csv.index else np.nan

        # mass / extrema series: new (13 times) and old (6 times, old window assignment)
        new, mass, hmin, hmax = series_metrics(pred, h0, TIMES, "")
        old, omass, ohmin, ohmax = series_metrics(orig, h0, T_OLD, "old_")
        row.update(new); row.update(old)

        # T-level diagnostics (unchanged function; t = 5 is the same field as before)
        dT = dm.run_diagnostics(pred, h0)
        for k in ["l2", "linf", "l_min", "l_max", "mass_ratio", "in_range_frac"]:
            row[f"T_{k}"] = dT[k]

        # hand-off jumps at window boundaries
        for b, ib, e in zip(BOUNDARIES, I_BND, pend):
            row[f"jump_t{b:g}"] = float(np.max(np.abs(e - pred[ib])))
            row[f"jump_rel_t{b:g}"] = row[f"jump_t{b:g}"] / float(h0.max() - h0.min())
        row["jump_max"] = max(row[f"jump_t{b:g}"] for b in BOUNDARIES)

        rows.append(row)
        series[rid] = dict(mass=mass, hmin=hmin, hmax=hmax, omass=omass, ohmin=ohmin,
                           ohmax=ohmax, row=row, h0min=float(h0.min()), h0max=float(h0.max()))
        print(f"[ok] {rid}: lf(2.5)={f25['mean_lf']:.1f} lf(2.0)={f20['mean_lf']:.1f} "
              f"old lf(2)={fo['mean_lf']:.1f} (csv {row['fil_old_csv_mean_lf']:.1f}) "
              f"jump_max={row['jump_max']:.3f}")
    return pd.DataFrame(rows), series, pd.DataFrame(lf_rows)


def aggregate(df):
    """seed mean, sample SD (ddof = 1), n per configuration -- as tab_ablation_summary.csv."""
    metric_cols = [c for c in df.columns if c not in
                   ["run_id", "stage", "test_case", "source", "strategy", "seed", "variant", "config"]]
    out = []
    for key, g in df.groupby(GROUP_COLS, sort=False):
        rec = dict(zip(GROUP_COLS, key))
        rec["config"] = g["config"].iloc[0]
        rec["n"] = len(g)
        for c in metric_cols:
            v = pd.to_numeric(g[c], errors="coerce").dropna()
            rec[f"{c}_mean"] = float(v.mean()) if len(v) else np.nan
            rec[f"{c}_std"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
            if len(v) != len(g):
                rec[f"{c}_n"] = len(v)
        out.append(rec)
    return pd.DataFrame(out)


def compare(agg):
    cols = ["stage", "test_case", "variant", "strategy", "config", "n",
            "fil_old_csv_mean_lf_mean", "fil_old_csv_mean_lf_std",
            "fil_old_t2_mean_lf_mean",
            "fil_t2p0_mean_lf_mean", "fil_t2p0_mean_lf_std",
            "fil_t2p5_mean_lf_mean", "fil_t2p5_mean_lf_std"]
    c = agg[cols].rename(columns={
        "fil_old_csv_mean_lf_mean": "old_fil_mean_lf_t2", "fil_old_csv_mean_lf_std": "old_fil_mean_lf_t2_sd",
        "fil_old_t2_mean_lf_mean": "old_fil_mean_lf_t2_recomputed",
        "fil_t2p0_mean_lf_mean": "new_fil_mean_lf_t2.0", "fil_t2p0_mean_lf_std": "new_fil_mean_lf_t2.0_sd",
        "fil_t2p5_mean_lf_mean": "new_fil_mean_lf_t2.5", "fil_t2p5_mean_lf_std": "new_fil_mean_lf_t2.5_sd"})
    c["diff_t2.0_minus_old"] = c["new_fil_mean_lf_t2.0"] - c["old_fil_mean_lf_t2"]
    c["diff_t2.5_minus_old"] = c["new_fil_mean_lf_t2.5"] - c["old_fil_mean_lf_t2"]
    return c


FIG_RUNS = [("1", "S1"), ("2", "S2"), ("3", "S3"), ("unified", "Unified")]


def figures(series):
    sel = {s: sorted(k for k in series if k.startswith(f"C_TC2to3_fromPT_strat{s}_seed"))
           for s, _ in FIG_RUNS}
    # (a) min / max time series with bounds
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    for ax, (s, lab) in zip(axes, FIG_RUNS):
        for j, rid in enumerate(sel[s]):
            S = series[rid]; c = f"C{j}"; seed = S["row"]["seed"]
            ax.plot(TIMES, S["hmax"], "-o", color=c, ms=3, label=f"max h, seed {seed}")
            ax.plot(TIMES, S["hmin"], "--s", color=c, ms=3, label=f"min h, seed {seed}")
        ax.axhline(1.0, color="k", lw=1); ax.axhline(0.1, color="k", lw=1)
        for b in BOUNDARIES:
            ax.axvline(b, color="0.7", lw=0.8, ls=":")
        ax.set_title(f"TC3 chained PT-TC2->TC3 (fromPT), {lab}")
        ax.set_xlabel("t"); ax.set_xticks([0, 1.25, 2.5, 3.75, 5])
    axes[0].set_ylabel("h"); axes[0].legend(fontsize=7)
    fig.suptitle("min h and max h over the 13 output times (re-predicted, own-window); "
                 "bounds 0.1 and 1.0 (black); window boundaries dotted")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_minmax_TC3_fromPT.png"), dpi=150)
    plt.close(fig)

    # (b) mass ratio
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    for ax, (s, lab) in zip(axes, FIG_RUNS):
        for j, rid in enumerate(sel[s]):
            S = series[rid]; c = f"C{j}"; seed = S["row"]["seed"]
            ax.plot(TIMES, S["mass"], "-o", color=c, ms=3, label=f"new, seed {seed}")
            ax.plot(T_OLD, S["omass"], "x", color=c, ms=7, label=f"old (t=0..5), seed {seed}")
        ax.axhline(1.0, color="k", lw=1)
        for b in BOUNDARIES:
            ax.axvline(b, color="0.7", lw=0.8, ls=":")
        ax.set_title(f"TC3 chained PT-TC2->TC3 (fromPT), {lab}")
        ax.set_xlabel("t"); ax.set_xticks([0, 1.25, 2.5, 3.75, 5])
    axes[0].set_ylabel("M(t) / M(h0)"); axes[0].legend(fontsize=7)
    fig.suptitle("Mass ratio M(t)/M(h0) (cos-theta weights, analytic h0): "
                 "lines = re-predicted, x = original prediction file")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_mass_TC3_fromPT.png"), dpi=150)
    plt.close(fig)


def main():
    df, series, lf = per_run()
    df.to_csv(os.path.join(OUT, "metrics_per_run_fixed.csv"), index=False)
    lf.to_csv(os.path.join(OUT, "filament_lf_per_tau.csv"), index=False)
    agg = aggregate(df)
    agg.to_csv(os.path.join(OUT, "metrics_by_config_fixed.csv"), index=False)
    compare(agg).to_csv(os.path.join(OUT, "compare_old_new.csv"), index=False)
    figures(series)
    print(f"\n{len(df)} runs scored; {len(agg)} configurations.")


if __name__ == "__main__":
    main()
