#!/usr/bin/env python3
"""
mass_compute.py -- mass-conservation diagnostic for all valid runs (no training).

Definition (the paper's):
    grid   lambda = linspace(-pi, pi, 150), theta = linspace(-pi/2, pi/2, 75), indexing 'ij'
    M(t)   = sum_grid h(lambda, theta, t) * cos(theta)
    M0     = the same sum for the ANALYTIC initial condition h0 of the target test case
    E(t)   = (M(t) - M0) / M0,   M(t)/M0 = 1 + E(t)

Window-correct fields (13 output times + 3 end-of-window fields), three sources:
    folder 2   THESIS_FOR_PAPER/repredict_fixed/<run_id>/           (RB full/noPC, RBx, RM)
    folder 1   pro/rerun_exp/rerun_exp/repredict_fixed/<run_id>/     (Stage A/B/C, reused only
               where the model files and original prediction file are byte-identical to the
               THESIS_FOR_PAPER run folder)
    new        mass_conservation_v1/repredict_mc/<run_id>/           (Stage A/B/C runs that could
               not be reused, and all K = 1 runs)
RM_TC3_chainB_hard_* are excluded (exclusions.py).

Checks
    (1) folder 2: 1 + E(t) must equal mass_ratio_t* of repredict_fixed/metrics_per_run_fixed.csv
        to within 1e-12 at all 13 times; otherwise the script STOPS and writes the differences.
    (2) every reused folder-1 field: t = 5 slice equals the last slice of the original
        prediction file in THESIS_FOR_PAPER/results/runs to within 1e-10.

Writes mass_per_run.csv, mass_by_config.csv, _sources.json, _checks.json (used by the
figure / summary scripts). Run:  python scripts/mass_compute.py
"""
import os
import re
import sys
import csv
import json
import glob
import hashlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (paths.py)
import paths  # noqa: E402
OUT = paths.OUT_MASS
sys.path.insert(0, HERE)
from exclusions import is_excluded, EXCLUDE_RUNS  # noqa: E402

THESIS = paths.TAPT_DATA
RUNS = paths.RUNS
F2_DIR = paths.PRED_SECOND
F2_METRICS = os.path.join(F2_DIR, "metrics_per_run_fixed.csv")
PRO = paths.TAPT_DATA
F1_DIR = paths.PRED_FIRST
MC_DIR = os.path.join(paths.MASS, "repredict_mc")
TOL_CONSIST, TOL_SANITY = 1e-12, 1e-10

# ── grid, analytic h0 (same maths as diagnostics_matrix.IC / the training scripts) ──
NLON, NLAT = 150, 75
x_arr = np.linspace(-np.pi, np.pi, NLON)
y_arr = np.linspace(-np.pi / 2, np.pi / 2, NLAT)
X_g, Y_g = np.meshgrid(x_arr, y_arr, indexing="ij")
COS = np.cos(Y_g)
TIMES = np.array([0, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 3.75, 4.0, 4.5, 5.0])
BOUNDARIES = np.array([1.25, 2.5, 3.75])
lmbd1, tht1, lmbd2, tht2 = 5 * np.pi / 6, 0.0, 7 * np.pi / 6, 0.0


def _gc(lm, th, lc, tc):
    return np.arccos(np.clip(np.sin(th) * np.sin(tc) + np.cos(th) * np.cos(tc) * np.cos(lm - lc), -1, 1))


def h0_tc1(lm, th):
    X1, Y1, Z1 = np.cos(tht1) * np.cos(lmbd1), np.cos(tht1) * np.sin(lmbd1), np.sin(tht1)
    X2, Y2, Z2 = np.cos(tht2) * np.cos(lmbd2), np.cos(tht2) * np.sin(lmbd2), np.sin(tht2)
    Xp, Yp, Zp = np.cos(th) * np.cos(lm), np.cos(th) * np.sin(lm), np.sin(th)
    return 0.95 * (np.exp(-5 * ((Xp - X1) ** 2 + (Yp - Y1) ** 2 + (Zp - Z1) ** 2)) +
                   np.exp(-5 * ((Xp - X2) ** 2 + (Yp - Y2) ** 2 + (Zp - Z2) ** 2)))


def h0_tc2(lm, th):
    d1, d2 = _gc(lm, th, lmbd1, tht1), _gc(lm, th, lmbd2, tht2)
    b1 = np.where(d1 < 0.5, 0.5 * (1 + np.cos(np.pi * d1 / 0.5)), 0.0)
    b2 = np.where(d2 < 0.5, 0.5 * (1 + np.cos(np.pi * d2 / 0.5)), 0.0)
    return 0.1 + 0.9 * (b1 + b2)


def h0_tc3(lm, th):
    r, sw, sd = 0.5, 0.5 / 6, 5 * 0.5 / 12
    pd_ = lambda a, b: ((a - b + np.pi) % (2 * np.pi)) - np.pi
    d1, d2 = _gc(lm, th, lmbd1, tht1), _gc(lm, th, lmbd2, tht2)
    s1 = (np.abs(pd_(lm, lmbd1)) < sw) & ((th - tht1) > -sd)
    s2 = (np.abs(pd_(lm, lmbd2)) < sw) & ((th - tht2) < sd)
    return np.where(((d1 <= r) & ~s1) | ((d2 <= r) & ~s2), 1.0, 0.1)


H0 = {1: h0_tc1, 2: h0_tc2, 3: h0_tc3}
M0 = {tc: float(np.sum(f(X_g, Y_g) * COS)) for tc, f in H0.items()}


def mass(field):
    return float(np.sum(field * COS))


def tlab(t):
    return f"t{t:g}".replace(".", "p")


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None


# ── classification ──────────────────────────────────────────────────────────────
def classify(run_id, meta):
    """-> family, config, route, arm, K, folder."""
    st = meta.get("stage", "")
    tc = int(meta["test_case"])
    if st == "A":
        return "A", f"PT-TC{tc}", "scratch", "scratch", 4, "folder 1"
    if st in ("B", "C"):
        m = re.match(r"[BC]_TC(\d)to(\d)_(?:(chainB|fromPT)_)?strat(\w+?)_seed", run_id)
        cfg = f"TC{m.group(1)}to{m.group(2)}"
        route = "single_hop" if st == "B" else m.group(3)
        s = m.group(4)
        return st, cfg, route, ("unified" if s == "unified" else f"S{s}"), 4, "folder 1"
    if st == "RA":
        return "RA", f"PT-TC{tc}", "scratch", meta["arm"], int(meta["n_windows"]), "folder 2"
    if st in ("RB", "RBx"):
        cfg = re.match(r"RBx?_(TC\dto\d)_", run_id).group(1)
        arm = "misaligned" if st == "RBx" else meta["arm"]
        return st, cfg, "transfer", arm, int(meta["n_windows"]), "folder 2"
    if st == "RM":
        return "RM", "TC3", meta["route"], meta["bound_mode"], int(meta["n_windows"]), "folder 2"
    raise RuntimeError(f"unknown stage {st} for {run_id}")


# ── sources ─────────────────────────────────────────────────────────────────────
def collect_sources():
    src, notes = {}, {}
    f2 = pd.read_csv(os.path.join(F2_DIR, "inventory_repredict.csv"))
    for r in f2.itertuples():
        if r.status == "ok" and not is_excluded(r.run_id):
            src[r.run_id] = ("folder 2 repredict_fixed", os.path.join(F2_DIR, r.run_id))
    mc = pd.read_csv(os.path.join(MC_DIR, "inventory_repredict_mc.csv"))
    for r in mc.itertuples():
        if is_excluded(r.run_id):
            continue
        if r.status == "ok":
            src[r.run_id] = ("mass_conservation_v1 repredict_mc", os.path.join(MC_DIR, r.run_id))
        else:
            notes[r.run_id] = f"re-prediction failed: {r.note}"
    f1 = pd.read_csv(os.path.join(F1_DIR, "inventory_repredict.csv"))
    for r in f1.itertuples():
        if r.run_id in src or is_excluded(r.run_id):
            continue
        d = os.path.join(RUNS, r.run_id)
        if not os.path.isdir(d):
            notes[r.run_id] = "pro/ run not present in THESIS_FOR_PAPER/results/runs"
            continue
        files = r.model_files.split(";") + [r.prediction_file]
        bad = [f for f in files if md5(os.path.join(paths.RUNS, r.run_id, f)) !=
               md5(os.path.join(d, f))]
        if r.status != "ok" or bad:
            notes[r.run_id] = f"pro/ re-prediction not reusable ({r.status}; differing: {bad})"
            continue
        src[r.run_id] = ("folder 1 pro/repredict_fixed (reused)", os.path.join(F1_DIR, r.run_id))
    return src, notes


def main():
    src, notes = collect_sources()
    all_dirs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(RUNS, "*"))
                      if os.path.isdir(d) and os.path.basename(d) not in ("trash", ".claude"))
    excluded = [r for r in all_dirs if is_excluded(r)]
    no_field = [r for r in all_dirs if r not in src and not is_excluded(r)]

    rows, sanity_f1 = [], []
    for rid in sorted(src):
        label, d = src[rid]
        meta = json.load(open(os.path.join(RUNS, rid, "run_meta.json")))
        fam, cfg, route, arm, K, folder = classify(rid, meta)
        tc = int(meta["test_case"])
        pred = np.load(os.path.join(d, "pred_fixed.npy"))
        times = np.load(os.path.join(d, "times.npy"))
        assert pred.shape == (13, NLON, NLAT) and np.array_equal(times, TIMES), rid
        pe_path = os.path.join(d, "pred_boundary_end.npy")
        pend = np.load(pe_path) if (K == 4 and os.path.exists(pe_path)) else None
        if K == 4 and pend is None:
            raise RuntimeError(f"{rid}: K = 4 but no pred_boundary_end.npy")
        if label.startswith("folder 1"):
            orig = np.load(os.path.join(RUNS, rid, meta["prediction_file"]))
            dm = float(np.abs(pred[-1] - orig[-1]).max())
            sanity_f1.append((rid, dm))
        E = np.array([mass(pred[i]) / M0[tc] - 1.0 for i in range(13)])
        Eend = (np.array([mass(pend[j]) / M0[tc] - 1.0 for j in range(3)]) if pend is not None
                else np.full(3, np.nan))
        imax = int(np.argmax(np.abs(E)))
        rows.append({"run_id": rid, "folder": folder, "field_source": label, "family": fam,
                     "config": cfg, "route": route, "arm": arm, "K": K,
                     "seed": int(meta["seed"]), "test_case": tc,
                     **{f"E_{tlab(t)}": E[i] for i, t in enumerate(TIMES)},
                     **{f"E_end_{tlab(b)}": Eend[j] for j, b in enumerate(BOUNDARIES)},
                     "E_T": E[-1], "max_abs_E": float(np.abs(E).max()),
                     "t_of_max": float(TIMES[imax])})
    per = pd.DataFrame(rows)

    # ---- check (1): folder 2 against metrics_per_run_fixed.csv -------------------
    ref = pd.read_csv(F2_METRICS).set_index("run_id")
    f2 = per[per.field_source.str.startswith("folder 2")].set_index("run_id")
    diffs = []
    for rid, r in f2.iterrows():
        for t in TIMES:
            a = 1.0 + r[f"E_{tlab(t)}"]
            b = float(ref.loc[rid, f"mass_ratio_{tlab(t)}"])
            diffs.append((rid, float(t), abs(a - b)))
    worst = max(diffs, key=lambda x: x[2])
    n_ref = len(ref)
    consist = {"n_runs_checked": int(len(f2)), "n_runs_in_reference": int(n_ref),
               "n_values": len(diffs), "max_abs_diff": worst[2],
               "worst_run": worst[0], "worst_t": worst[1], "tolerance": TOL_CONSIST,
               "pass": bool(worst[2] <= TOL_CONSIST and len(f2) == n_ref)}
    sanity = {"n_reused_folder1": len(sanity_f1),
              "max_abs_t5_vs_original": max(d for _, d in sanity_f1) if sanity_f1 else None,
              "tolerance": TOL_SANITY,
              "fail": [r for r, d in sanity_f1 if d > TOL_SANITY]}
    json.dump({"consistency_folder2": consist, "sanity_reused_folder1": sanity},
              open(os.path.join(OUT, "_checks.json"), "w"), indent=1)
    print("consistency (folder 2 vs metrics_per_run_fixed):", consist)
    print("sanity (reused folder 1, t=5 vs original):", sanity)
    if not consist["pass"]:
        bad = sorted([d for d in diffs if d[2] > TOL_CONSIST], key=lambda x: -x[2])
        with open(os.path.join(OUT, "CONSISTENCY_FAILED.md"), "w") as f:
            f.write("# Consistency check FAILED -- stopped before writing tables/figures\n\n")
            f.write(f"{len(bad)} values differ by more than {TOL_CONSIST}:\n\n| run | t | |diff| |\n|---|---|---|\n")
            for b in bad[:200]:
                f.write(f"| {b[0]} | {b[1]:g} | {b[2]:.3e} |\n")
        sys.exit("consistency check failed; see CONSISTENCY_FAILED.md")
    if sanity["fail"]:
        sys.exit(f"t = 5 sanity check failed for reused runs {sanity['fail']}")

    per = per.sort_values(["folder", "family", "config", "route", "arm", "seed"])
    per.to_csv(os.path.join(OUT, "mass_per_run.csv"), index=False)

    # ---- by configuration ----------------------------------------------------------
    keys = ["folder", "family", "config", "route", "arm", "K"]
    agg = []
    for k, g in per.groupby(keys, sort=False):
        a = dict(zip(keys, k))
        a["n"] = len(g)
        a["seeds"] = ",".join(map(str, sorted(g.seed)))
        for m in ("E_T", "max_abs_E"):
            a[f"{m}_mean"] = float(g[m].mean())
            a[f"{m}_sd"] = float(g[m].std(ddof=1)) if len(g) > 1 else np.nan
        agg.append(a)
    pd.DataFrame(agg).to_csv(os.path.join(OUT, "mass_by_config.csv"), index=False)

    json.dump({"sources": {r: list(v) for r, v in src.items()},
               "excluded": {r: "never loaded its source checkpoint (Pretrained model not found "
                                "in every window); exclusions.py" for r in excluded},
               "not_used": {r: notes.get(r, "no window-correct field") for r in no_field},
               "M0": {str(k): v for k, v in M0.items()},
               "inputs": {"folder2_fields": F2_DIR, "folder2_reference": F2_METRICS,
                          "folder1_fields": F1_DIR, "new_fields": MC_DIR, "runs": RUNS}},
              open(os.path.join(OUT, "_sources.json"), "w"), indent=1)
    print(f"runs used {len(per)}; excluded {excluded}; without field {no_field}")
    print("by source:", per.field_source.value_counts().to_dict())


if __name__ == "__main__":
    main()
