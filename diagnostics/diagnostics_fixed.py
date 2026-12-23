#!/usr/bin/env python3
"""
diagnostics_fixed.py -- time-dependent diagnostics on the re-predicted cubes.

Uses run_diagnostics() and filament() from rerun_exp/analysis/diagnostics_matrix.py
unchanged (imported, not copied). Reads repredict_fixed/<run_id>/*.npy and the original
prediction files (read-only). Writes into repredict_fixed/ only.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root (paths.py)
import paths  # noqa: E402
ROOT = paths.TAPT_DATA
RUNS = paths.RUNS
OUT = paths.OUT_PRED_SECOND
TAB = os.path.join(paths.LEGACY, "tab_ablation_summary.csv")
OLD_PER_RUN = os.path.join(paths.LEGACY, "metrics_per_run.csv")
sys.dont_write_bytecode = True   # do not write __pycache__ next to diagnostics_matrix.py
sys.path.insert(0, paths.DIAG)
import diagnostics_matrix as dm  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.rcdefaults()   # diagnostics_matrix sets a serif style on import; use plain matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KEYS = ["family", "config", "route", "arm"]
OLD_TIMES = np.arange(6.0)


def tlab(t):
    return f"t{t:g}".replace(".", "p")


def old_window_correct_idx(r, old_times):
    """Indices of the OLD cube whose slice came from the right window model (see brief)."""
    if r["prediction_file"] == "predictions_tl.npy":   # adv_tl_ablate.predict_multimodel
        return [0, 4, 5]
    return [0, 2, 3, 5]                                   # adv_ablate.predict (flattened blocks)


inv = pd.read_csv(os.path.join(OUT, "inventory_repredict.csv"))
bad = inv[inv.status != "ok"]
if len(bad):
    print("EXCLUDED (not ok):", bad.run_id.tolist())
inv = inv[inv.status == "ok"]

rows, series = [], {}
for r in inv.to_dict("records"):
    rid, tc = r["run_id"], int(r["test_case"])
    d = os.path.join(OUT, rid)
    pred = np.load(os.path.join(d, "pred_fixed.npy"))
    times = np.load(os.path.join(d, "times.npy"))
    pend = np.load(os.path.join(d, "pred_boundary_end.npy"))
    btimes = np.load(os.path.join(d, "boundary_times.npy"))
    old = np.load(os.path.join(RUNS, rid, r["prediction_file"]))
    assert pred.shape == (13, dm.NLON, dm.NLAT) and old.shape == (6, dm.NLON, dm.NLAT)

    h_true = dm.IC[tc](dm.X_g, dm.Y_g)
    h0min, h0max = float(h_true.min()), float(h_true.max())
    it = {float(t): i for i, t in enumerate(times)}

    out = dict(run_id=rid, family=r["family"], config=r["config"], route=r["route"],
               arm=r["arm"], seed=int(r["seed"]), test_case=tc,
               h0_min=h0min, h0_max=h0max)

    # consistency: old slices that came from the correct window must equal the new ones
    out["old_vs_new_maxabs_correct_slices"] = max(
        float(np.abs(old[j] - pred[it[float(OLD_TIMES[j])]]).max())
        for j in old_window_correct_idx(r, OLD_TIMES))
    # ... and the misassigned ones should not
    wrong = [j for j in range(6) if j not in old_window_correct_idx(r, OLD_TIMES)]
    out["old_vs_new_maxabs_misassigned_slices"] = max(
        float(np.abs(old[j] - pred[it[float(OLD_TIMES[j])]]).max()) for j in wrong)

    # at T (unchanged by construction)
    dT = dm.run_diagnostics(pred, h_true)
    for k in ("l2", "linf", "l_min", "l_max", "mass_ratio", "in_range_frac"):
        out[f"{k}_T"] = dT[k]

    # filament at t = 2.5 (T/2) and t = 2.0
    for t in (2.5, 2.0):
        f = dm.filament(pred, h_true, t_half_idx=it[t])
        out[f"fil_mean_lf_{tlab(t)}"] = f["mean_lf"]
        out[f"fil_tau80_{tlab(t)}"] = f["tau_80"]
        out[f"fil_tau0_{tlab(t)}"] = f["tau_0"]
        series[(rid, f"lf_{tlab(t)}")] = (f["tau_vals"], f["lf_vals"])
    f_old = dm.filament(old, h_true)          # default t_half_idx=2 -> t = 2 (old cube)
    out["old_fil_mean_lf_t2"] = f_old["mean_lf"]

    # mass vs analytic h0 mass, via run_diagnostics on the prefix ending at each time
    mr = [dm.run_diagnostics(pred[:i+1], h_true)["mass_ratio"] for i in range(len(times))]
    mr_old = [dm.run_diagnostics(old[:i+1], h_true)["mass_ratio"] for i in range(6)]
    for t, v in zip(times, mr):
        out[f"mass_ratio_{tlab(t)}"] = v
    dev = np.abs(np.array(mr) - 1.0)
    out["mass_maxdev"] = float(dev.max())
    out["mass_maxdev_t"] = float(times[dev.argmax()])
    dev_old = np.abs(np.array(mr_old) - 1.0)
    out["old_mass_maxdev"] = float(dev_old.max())
    out["old_mass_maxdev_t"] = float(OLD_TIMES[dev_old.argmax()])

    # extrema
    hmin = pred.reshape(len(times), -1).min(1)
    hmax = pred.reshape(len(times), -1).max(1)
    for t, a, b in zip(times, hmin, hmax):
        out[f"hmin_{tlab(t)}"] = float(a)
        out[f"hmax_{tlab(t)}"] = float(b)
    out["max_overshoot"] = float(hmax.max() - h0max)
    out["t_max_overshoot"] = float(times[hmax.argmax()])
    out["max_undershoot"] = float(h0min - hmin.min())
    out["t_max_undershoot"] = float(times[hmin.argmin()])
    ohmin, ohmax = old.reshape(6, -1).min(1), old.reshape(6, -1).max(1)
    out["old_max_overshoot"] = float(ohmax.max() - h0max)
    out["old_t_max_overshoot"] = float(OLD_TIMES[ohmax.argmax()])
    out["old_max_undershoot"] = float(h0min - ohmin.min())
    out["old_t_max_undershoot"] = float(OLD_TIMES[ohmin.argmin()])
    # including the end-of-window predictions at the hand-offs (for completeness)
    out["max_overshoot_incl_handoff"] = float(max(hmax.max(), pend.max()) - h0max)
    out["max_undershoot_incl_handoff"] = float(h0min - min(hmin.min(), pend.min()))

    # boundary jumps: end of window k vs start of window k+1
    jumps = []
    for j, b in enumerate(btimes):
        jmp = float(np.abs(pend[j] - pred[it[float(b)]]).max())
        out[f"jump_{tlab(b)}"] = jmp
        jumps.append(jmp)
    out["jump_max"] = max(jumps)

    series[(rid, "mass")] = mr
    series[(rid, "hmin")] = hmin.tolist()
    series[(rid, "hmax")] = hmax.tolist()
    rows.append(out)

per = pd.DataFrame(rows)

# ── cross-checks against the existing (old) tables ───────────────────────────
oldpr = pd.read_csv(OLD_PER_RUN)
oldpr = oldpr[~oldpr.in_trash.astype(bool)].set_index("run_id")
assert oldpr.index.is_unique
per["old_fil_check_vs_metrics_per_run"] = [
    abs(v - oldpr.loc[rid, "fil_mean_lf"]) for rid, v in zip(per.run_id, per.old_fil_mean_lf_t2)]
lab = oldpr.loc[per.run_id, KEYS].reset_index(drop=True)
assert (lab.values == per[KEYS].values).all(), "label mismatch with metrics_per_run.csv"
per["old_degenerate"] = oldpr.loc[per.run_id, "degenerate"].values

per.to_csv(os.path.join(OUT, "metrics_per_run_fixed.csv"), index=False)

# ── aggregation, as tab_ablation_summary.csv: seed mean, sample SD (ddof=1), n ─
TIMES = np.load(os.path.join(OUT, per.run_id[0], "times.npy"))
METRICS = (["fil_mean_lf_t2p5", "fil_tau80_t2p5", "fil_tau0_t2p5",
            "fil_mean_lf_t2", "fil_tau80_t2", "fil_tau0_t2", "old_fil_mean_lf_t2"]
           + [f"mass_ratio_{tlab(t)}" for t in TIMES] + ["mass_maxdev", "old_mass_maxdev"]
           + [f"hmin_{tlab(t)}" for t in TIMES] + [f"hmax_{tlab(t)}" for t in TIMES]
           + ["max_overshoot", "max_undershoot", "old_max_overshoot", "old_max_undershoot",
              "max_overshoot_incl_handoff", "max_undershoot_incl_handoff",
              "jump_t1p25", "jump_t2p5", "jump_t3p75", "jump_max",
              "l2_T", "l_min_T", "l_max_T", "mass_ratio_T"])
order = {"RB": 0, "RBx": 1, "RM": 2}
per["_o"] = per.family.map(order)
per = per.sort_values(["_o", "config", "route", "arm", "seed"]).drop(columns="_o")
agg = []
for key, g in per.groupby(KEYS, sort=False):
    a = dict(zip(KEYS, key))
    a.update(n=len(g), seeds=",".join(map(str, sorted(g.seed))),
             n_old_degenerate=int(g.old_degenerate.sum()),
             t_max_overshoot_by_seed=";".join(f"{t:g}" for t in g.t_max_overshoot),
             t_max_undershoot_by_seed=";".join(f"{t:g}" for t in g.t_max_undershoot),
             old_t_max_overshoot_by_seed=";".join(f"{t:g}" for t in g.old_t_max_overshoot),
             old_t_max_undershoot_by_seed=";".join(f"{t:g}" for t in g.old_t_max_undershoot),
             mass_maxdev_t_by_seed=";".join(f"{t:g}" for t in g.mass_maxdev_t))
    for m in METRICS:
        v = pd.to_numeric(g[m], errors="coerce").dropna()
        a[f"{m}_mean"] = float(v.mean()) if len(v) else np.nan
        a[f"{m}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
        if len(v) != len(g):
            a[f"{m}_n"] = len(v)          # e.g. tau80 undefined for some seeds
    agg.append(a)
BY = pd.DataFrame(agg)
BY.to_csv(os.path.join(OUT, "metrics_by_config_fixed.csv"), index=False)

# ── compare old vs new filament ───────────────────────────────────────────────
tab = pd.read_csv(TAB).rename(columns={"family": "family"})
cmp_rows = []
for a in agg:
    t = tab[(tab.family == a["family"]) & (tab.config == a["config"]) &
            (tab.route == a["route"]) & (tab.arm == a["arm"])]
    c = {k: a[k] for k in KEYS}
    c["n"] = a["n"]
    if len(t) == 1:
        c["old_fil_mean_lf_tab_mean"] = float(t.fil_mean_lf_mean.iloc[0])
        c["old_fil_mean_lf_tab_sd"] = float(t.fil_mean_lf_std.iloc[0])
        c["old_tab_n"] = int(t.n.iloc[0])
    else:
        c["old_fil_mean_lf_tab_mean"] = c["old_fil_mean_lf_tab_sd"] = np.nan
        c["old_tab_n"] = 0
    c["old_fil_mean_lf_recomputed_mean"] = a["old_fil_mean_lf_t2_mean"]
    c["old_fil_mean_lf_recomputed_sd"] = a["old_fil_mean_lf_t2_sd"]
    c["new_fil_mean_lf_t2_mean"] = a["fil_mean_lf_t2_mean"]
    c["new_fil_mean_lf_t2_sd"] = a["fil_mean_lf_t2_sd"]
    c["new_fil_mean_lf_t2p5_mean"] = a["fil_mean_lf_t2p5_mean"]
    c["new_fil_mean_lf_t2p5_sd"] = a["fil_mean_lf_t2p5_sd"]
    c["delta_t2_new_minus_old"] = c["new_fil_mean_lf_t2_mean"] - c["old_fil_mean_lf_tab_mean"]
    c["delta_t2p5_new_minus_old"] = c["new_fil_mean_lf_t2p5_mean"] - c["old_fil_mean_lf_tab_mean"]
    cmp_rows.append(c)
CMP = pd.DataFrame(cmp_rows)
CMP.to_csv(os.path.join(OUT, "compare_old_new.csv"), index=False)

# ── figures: TC3 RM fromPT none / soft / hard ────────────────────────────────
ARMS = ["none", "soft", "hard"]
COL = {"none": "tab:blue", "soft": "tab:orange", "hard": "tab:green"}
sel = {arm: per[(per.family == "RM") & (per.route == "fromPT") & (per.arm == arm)].run_id.tolist()
       for arm in ARMS}

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for ax, arm in zip(axes, ARMS):
    for i, rid in enumerate(sel[arm]):
        ax.plot(TIMES, series[(rid, "hmax")], "-o", ms=3, color="tab:red", alpha=0.8,
                label="max h" if i == 0 else None)
        ax.plot(TIMES, series[(rid, "hmin")], "-s", ms=3, color="tab:blue", alpha=0.8,
                label="min h" if i == 0 else None)
    ax.axhline(1.0, color="k", ls="--", lw=1, label="bounds 0.1 / 1.0")
    ax.axhline(0.1, color="k", ls="--", lw=1)
    for b in (1.25, 2.5, 3.75):
        ax.axvline(b, color="gray", ls=":", lw=0.8)
    ax.set_title(f"TC3 RM fromPT, bound={arm} (n={len(sel[arm])})")
    ax.set_xlabel("t")
    ax.set_xticks(TIMES)
    ax.set_xticklabels([f"{t:g}" for t in TIMES], rotation=90)
axes[0].set_ylabel("h")
h, l = axes[0].get_legend_handles_labels()
axes[0].legend(h, l, fontsize=7, loc="center left")
fig.suptitle("min/max of h per output time (each seed; dotted = window boundaries)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_minmax_TC3_RM_fromPT.png"), dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.5))
for arm in ARMS:
    for i, rid in enumerate(sel[arm]):
        ax.plot(TIMES, series[(rid, "mass")], "-o", ms=3, color=COL[arm], alpha=0.8,
                label=f"{arm}" if i == 0 else None)
ax.axhline(1.0, color="k", ls="--", lw=1)
for b in (1.25, 2.5, 3.75):
    ax.axvline(b, color="gray", ls=":", lw=0.8)
ax.set_xticks(TIMES)
ax.set_xticklabels([f"{t:g}" for t in TIMES], rotation=90)
ax.set_xlabel("t")
ax.set_ylabel("M(t) / M(h0)   (cos-theta weighted)")
ax.set_title("TC3 RM fromPT: mass ratio vs analytic h0 mass (one line per seed)")
ax.legend(title="bound")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_mass_TC3_RM_fromPT.png"), dpi=150)
plt.close(fig)

json.dump({f"{k[0]}|{k[1]}": v for k, v in series.items() if k[1] in ("lf_t2p5", "lf_t2")},
          open(os.path.join(OUT, "filament_curves.json"), "w"))

print("runs:", len(per))
print("max |old-new| on correctly-assigned old slices:",
      per.old_vs_new_maxabs_correct_slices.max())
print("min |old-new| on misassigned old slices:", per.old_vs_new_maxabs_misassigned_slices.min())
print("max |old fil recomputed - metrics_per_run fil|:", per.old_fil_check_vs_metrics_per_run.max())
print("max |old fil recomputed (config mean) - tab|:",
      (CMP.old_fil_mean_lf_recomputed_mean - CMP.old_fil_mean_lf_tab_mean).abs().max())
