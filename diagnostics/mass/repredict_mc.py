#!/usr/bin/env python3
"""
repredict_mc.py -- window-correct re-prediction for the mass-conservation study.
No training. Copy of diagnostics/first_set/repredict.py
(same TIMES, same window rule, same model-name rule, same Normalize and t = 5 checks),
with three changes:

  1. Run list. Only runs that have no reusable window-correct re-prediction:
       * Stage A/B/C runs of THESIS_FOR_PAPER/results/runs whose model files or original
         prediction file are not byte-identical to the ones the pro/ re-prediction used,
         or that pro/ did not re-predict at all;
       * every K = 1 run (RA noSplit/none, RB noSplit/none).
     Runs in THESIS_FOR_PAPER/repredict_fixed (RB full/noPC, RBx, RM) are not touched.
  2. K = 1 branch: one network over [0, 5], predicted directly at the 13 times. There is
     no hand-off, so no end-of-window field is written. Checks: the log has exactly one
     interval [0, 5], the Normalize layer covers [0, 5], and the t = 5 field matches the
     original prediction file (tolerance 1e-10). The integer-time slices 0..5 of the
     original file are also compared (all came from the same single network).
  3. Exclusions from exclusions.py (RM_TC3_chainB_hard_*) are dropped from every run list.

Reads (read-only): THESIS_FOR_PAPER/results/runs/<run_id>/, pro/ re-prediction inventory.
Writes:            mass_conservation_v1/repredict_mc/<run_id>/{pred_fixed.npy, times.npy,
                   pred_boundary_end.npy (K = 4 only), boundary_times.npy, window_of_time.npy,
                   repredict_info.json} and repredict_mc/inventory_repredict_mc.csv

Run (CPU, float64):  <python with TensorFlow> scripts/repredict_mc.py
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import re
import csv
import glob
import json
import sys
import hashlib

import numpy as np
import tensorflow as tf

tf.keras.backend.set_floatx("float64")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (paths.py)
import paths  # noqa: E402
sys.path.insert(1, paths.DIAG_FIRST)  # pinn_layers.py (first-set version)
from pinn_layers import CUSTOM_OBJECTS, Normalize  # noqa: E402
from exclusions import is_excluded  # noqa: E402

ROOT = paths.TAPT_DATA
RUNS = paths.RUNS
PRO = paths.TAPT_DATA
PRO_RP = paths.PRED_FIRST
OUT = os.path.join(paths.OUT_MASS, "repredict_mc")

# ── evaluation set-up (as in the original scripts) ────────────────────────────
NLON, NLAT = 150, 75
x_arr = np.linspace(-np.pi, np.pi, NLON)
y_arr = np.linspace(-np.pi/2, np.pi/2, NLAT)
X_g, Y_g = np.meshgrid(x_arr, y_arr, indexing="ij")

T_FINAL, K_EXPECTED, DT_WIN = 5.0, 4, 1.25
WINDOWS = [(0.0, 1.25), (1.25, 2.5), (2.5, 3.75), (3.75, 5.0)]
TIMES = np.array([0, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 3.75, 4.0, 4.5, 5.0])
BOUNDARIES = np.array([1.25, 2.5, 3.75])
SANITY_TOL = 1e-10


def window_of(t):
    """1-based window index; a boundary time goes to the window that starts there."""
    if t >= T_FINAL:
        return K_EXPECTED
    return min(K_EXPECTED, int(np.floor(t / DT_WIN)) + 1)


WIN_OF_TIME = np.array([window_of(t) for t in TIMES])
assert list(WIN_OF_TIME) == [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4], WIN_OF_TIME

ABC_RE = re.compile(r"(A_PT-TC\d|B_TC1to[23]_strat\w+?|C_TC2to3_(?:chainB|fromPT)_strat\w+?)_seed(\d+)")
K1_RE = re.compile(r"(RA_PT-TC\d|RB_TC\dto\d)_(noSplit|none)_seed(\d+)")


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None


def model_names(meta):
    tc = int(meta["test_case"])
    if meta["stage"] == "A":
        return [f"model{k}_test{tc}.h5" for k in range(1, 5)]
    if meta["strategy"] == "unified":
        return [f"unified_model{k}_tc{tc}.h5" for k in range(1, 5)]
    return [f"tl_model{k}_tc{tc}.h5" for k in range(1, 5)]


def model_names_k1(meta):
    tc = int(meta["test_case"])
    return [f"model1_test{tc}.h5"] if meta["stage"] == "RA" else [f"tl_model1_tc{tc}.h5"]


def parse_log(run_dir):
    """Use the newest log (file names carry a timestamp); report how many exist."""
    logs = sorted(glob.glob(os.path.join(run_dir, "*.log")))
    if not logs:
        raise RuntimeError("no .log file")
    txt = open(logs[-1], errors="replace").read()
    nw = re.findall(r"Number of time windows: (\d+)", txt)
    intervals = [(float(a), float(b)) for a, b in
                 re.findall(r"interval \[([0-9.]+), ([0-9.]+)\]", txt)]
    saved = re.findall(r"Saved(?: final model:)? (\S+\.h5)", txt)
    saved = [os.path.basename(s) for s in saved if "checkpoint" not in s]
    return os.path.basename(logs[-1]), len(logs), nw, intervals, saved


def predict_slice(model, t):
    tt = np.full((NLON*NLAT, 1), t, dtype=np.float64)
    xx = X_g.reshape(-1, 1).astype(np.float64)
    yy = Y_g.reshape(-1, 1).astype(np.float64)
    return model([tt, xx, yy]).numpy().reshape(NLON, NLAT)


def load_checked(path, lo, hi):
    m = tf.keras.models.load_model(path, custom_objects=CUSTOM_OBJECTS, compile=False)
    norm = [l for l in m.layers if isinstance(l, Normalize)]
    if len(norm) != 1:
        raise RuntimeError(f"{os.path.basename(path)}: {len(norm)} Normalize layers")
    if not (abs(norm[0].xmin - lo) < 0.01 and abs(norm[0].xmax - hi) < 0.01):
        raise RuntimeError(f"{os.path.basename(path)}: Normalize [{norm[0].xmin}, {norm[0].xmax}] "
                           f"does not match [{lo}, {hi}]")
    return m, f"[{norm[0].xmin:.6f},{norm[0].xmax:.6f}]"


def process(run_dir, k1):
    run_id = os.path.basename(run_dir)
    info = dict(run_id=run_id, status="", note="", K=1 if k1 else 4)
    meta = json.load(open(os.path.join(run_dir, "run_meta.json")))
    if meta["run_id"] != run_id:
        raise RuntimeError(f"run_meta run_id {meta['run_id']} != folder")
    info.update({k: meta.get(k, "") for k in
                 ["stage", "test_case", "source", "strategy", "seed", "variant", "arm"]},
                prediction_file=meta["prediction_file"])

    logname, n_logs, nw, intervals, saved = parse_log(run_dir)
    info.update(log_file=logname, n_log_files=n_logs, n_windows_log=",".join(nw),
                log_intervals=";".join(f"[{a:.2f},{b:.2f}]" for a, b in intervals))
    wins = [(0.0, 5.0)] if k1 else WINDOWS
    if [(round(a, 2), round(b, 2)) for a, b in intervals] != wins:
        raise RuntimeError(f"log intervals {intervals} != {wins}")
    if k1 and str(meta.get("n_windows", "")) != "1":
        raise RuntimeError(f"run_meta n_windows {meta.get('n_windows')} != 1")
    if not k1 and nw and nw != [str(K_EXPECTED)]:
        raise RuntimeError(f"log 'Number of time windows' {nw} != 4")

    names = model_names_k1(meta) if k1 else model_names(meta)
    if saved != names:
        raise RuntimeError(f"log 'Saved' model files {saved} != expected {names}")
    paths = [os.path.join(run_dir, n) for n in names]
    missing = [n for n, p in zip(names, paths) if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"missing model files: {missing}")
    info["model_files"] = ";".join(names)

    models = []
    for k, (p, (lo, hi)) in enumerate(zip(paths, wins), start=1):
        m, nstr = load_checked(p, lo, hi)
        info[f"norm_w{k}"] = nstr
        models.append(m)

    orig = np.load(os.path.join(run_dir, meta["prediction_file"]))
    if orig.shape != (6, NLON, NLAT):
        raise RuntimeError(f"original prediction shape {orig.shape}")

    if k1:
        pred = np.stack([predict_slice(models[0], t) for t in TIMES])
        wot = np.ones(len(TIMES), dtype=int)
        # all six integer-time slices of the original file came from this one network
        it = {float(t): i for i, t in enumerate(TIMES)}
        info["check_all6_maxabs"] = float(max(np.abs(pred[it[float(j)]] - orig[j]).max()
                                              for j in range(6)))
        pred_end = None
    else:
        pred = np.stack([predict_slice(models[k-1], t) for t, k in zip(TIMES, WIN_OF_TIME)])
        wot = WIN_OF_TIME
        # prediction of the window that ENDS at each boundary (window k for boundary k*1.25)
        pred_end = np.stack([predict_slice(models[i], b) for i, b in enumerate(BOUNDARIES)])

    dmax = float(np.max(np.abs(pred[-1] - orig[-1])))
    info["sanity_maxabs_t5"] = dmax
    info["sanity_pass"] = bool(dmax <= SANITY_TOL)

    od = os.path.join(OUT, run_id)
    os.makedirs(od, exist_ok=True)
    np.save(os.path.join(od, "pred_fixed.npy"), pred)
    np.save(os.path.join(od, "times.npy"), TIMES)
    if pred_end is not None:
        np.save(os.path.join(od, "pred_boundary_end.npy"), pred_end)
        np.save(os.path.join(od, "boundary_times.npy"), BOUNDARIES)
    np.save(os.path.join(od, "window_of_time.npy"), wot)
    info["status"] = "ok" if info["sanity_pass"] else "FAILED_SANITY"
    json.dump(info, open(os.path.join(od, "repredict_info.json"), "w"), indent=1)
    return info


def abc_needs_repredict():
    """Stage A/B/C run_ids whose pro/ re-prediction cannot be reused, with the reason."""
    inv = {r["run_id"]: r for r in csv.DictReader(open(os.path.join(PRO_RP, "inventory_repredict.csv")))}
    todo = {}
    for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
        rid = os.path.basename(d)
        if not ABC_RE.fullmatch(rid) or is_excluded(rid):
            continue
        r = inv.get(rid)
        if r is None:
            todo[rid] = "not re-predicted in pro/"
            continue
        if r["status"] != "ok":
            todo[rid] = f"pro/ status {r['status']}"
            continue
        files = r["model_files"].split(";") + [r["prediction_file"]]
        bad = [f for f in files
               if md5(os.path.join(paths.RUNS, rid, f)) != md5(os.path.join(d, f))]
        if bad:
            todo[rid] = "inputs differ from pro/ copy: " + ",".join(bad)
    return todo


def main():
    os.makedirs(OUT, exist_ok=True)
    todo = abc_needs_repredict()
    k1_runs = [os.path.basename(d) for d in sorted(glob.glob(os.path.join(RUNS, "*")))
               if K1_RE.fullmatch(os.path.basename(d)) and not is_excluded(d)]
    rows = []
    for rid, why in list(todo.items()) + [(r, "K = 1 run") for r in k1_runs]:
        k1 = bool(K1_RE.fullmatch(rid))
        try:
            info = process(os.path.join(RUNS, rid), k1)
        except Exception as e:  # strict: report, never fill in
            info = dict(run_id=rid, status="ERROR", note=str(e), K=1 if k1 else 4)
        info["reason_repredicted"] = why
        rows.append(info)
        print(f"[{info['status']}] {rid}  maxabs(t=5)={info.get('sanity_maxabs_t5', float('nan')):.3e}"
              f"  ({why}) {info['note']}", flush=True)

    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(os.path.join(OUT, "inventory_repredict_mc.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(r["status"] == "ok" for r in rows)
    print(f"\n{len(rows)} runs re-predicted; {n_ok} ok; "
          f"{len(rows) - n_ok} failed: {[r['run_id'] for r in rows if r['status'] != 'ok']}")


if __name__ == "__main__":
    main()
