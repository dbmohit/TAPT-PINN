#!/usr/bin/env python3
"""
repredict.py -- re-evaluate the saved window networks so every output time is
predicted by the network of its own time window. No training.

Reads (read-only):  results/runs/<run_id>/{run_meta.json, *.log, window .h5 files,
                    original prediction file}
Writes:             repredict_fixed/<run_id>/{pred_fixed.npy, times.npy,
                    pred_boundary_end.npy, boundary_times.npy, window_of_time.npy,
                    repredict_info.json}
                    repredict_fixed/sanity_check.csv, repredict_fixed/inventory_repredict.csv

Run with CUDA_VISIBLE_DEVICES="" (CPU), float64.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import re
import csv
import glob
import json
import sys

import numpy as np
import tensorflow as tf

tf.keras.backend.set_floatx("float64")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pinn_layers import CUSTOM_OBJECTS, Normalize  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root (paths.py)
import paths  # noqa: E402
ROOT = paths.TAPT_DATA
RUNS = paths.RUNS
OUT = paths.OUT_PRED_SECOND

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


# ── run selection ─────────────────────────────────────────────────────────────
def in_scope(run_id):
    """RB {full,noPC}, RBx misaligned, RM {fromPT,scratch} x {none,soft,hard}."""
    m = re.fullmatch(r"(RBx?|RM)_(TC\w+?)_(\w+)_seed(\d+)", run_id)
    if not m:
        return None
    fam, cfg, rest, seed = m.groups()
    if fam == "RB":
        if rest not in ("full", "noPC"):
            return None
        return dict(family=fam, config=cfg, route="transfer", arm=rest, seed=int(seed))
    if fam == "RBx":
        if rest != "misaligned":
            return None
        return dict(family=fam, config=cfg, route="transfer", arm=rest, seed=int(seed))
    route, _, arm = rest.partition("_")
    if route not in ("fromPT", "scratch") or arm not in ("none", "soft", "hard"):
        return None
    return dict(family=fam, config=cfg, route=route, arm=arm, seed=int(seed))


def parse_log(run_dir):
    logs = sorted(glob.glob(os.path.join(run_dir, "*.log")))
    if len(logs) != 1:
        raise RuntimeError(f"expected exactly one .log, found {len(logs)}")
    txt = open(logs[0], errors="replace").read()
    nw = re.findall(r"n_windows=(\d+)", txt)
    intervals = [(float(a), float(b)) for a, b in
                 re.findall(r"interval \[([0-9.]+), ([0-9.]+)\]", txt)]
    saved = re.findall(r"Saved(?: final model:)? (\S+\.h5)", txt)
    saved = [os.path.basename(s) for s in saved if "checkpoint" not in s]
    return os.path.basename(logs[0]), sorted(set(int(n) for n in nw)), intervals, saved


def predict_slice(model, t):
    tt = np.full((NLON*NLAT, 1), t, dtype=np.float64)
    xx = X_g.reshape(-1, 1).astype(np.float64)
    yy = Y_g.reshape(-1, 1).astype(np.float64)
    return model([tt, xx, yy]).numpy().reshape(NLON, NLAT)


def process(run_dir, labels):
    run_id = os.path.basename(run_dir)
    info = dict(run_id=run_id, **labels, status="", note="")
    meta = json.load(open(os.path.join(run_dir, "run_meta.json")))
    tc = int(meta["test_case"])
    K_meta = int(meta.get("n_windows", -1))
    info.update(test_case=tc, n_windows_meta=K_meta, prediction_file=meta["prediction_file"],
                bound_mode=meta.get("bound_mode", ""))
    if meta["run_id"] != run_id:
        raise RuntimeError(f"run_meta run_id {meta['run_id']} != folder")

    logname, nw_log, intervals, saved = parse_log(run_dir)
    info.update(log_file=logname, n_windows_log=",".join(map(str, nw_log)),
                log_intervals=";".join(f"[{a:.2f},{b:.2f}]" for a, b in intervals))
    if K_meta != K_EXPECTED or nw_log != [K_EXPECTED]:
        raise RuntimeError(f"K mismatch: meta={K_meta}, log={nw_log}")
    if [(round(a, 2), round(b, 2)) for a, b in intervals] != WINDOWS:
        raise RuntimeError(f"log intervals {intervals} != {WINDOWS}")

    # window model file names (pretraining vs transfer naming)
    if meta["prediction_file"] == "predictions_tl.npy":
        names = [f"tl_model{k}_tc{tc}.h5" for k in range(1, 5)]
    else:
        names = [f"model{k}_test{tc}.h5" for k in range(1, 5)]
    if saved != names:
        raise RuntimeError(f"log 'Saved' model files {saved} != expected {names}")
    paths = [os.path.join(run_dir, n) for n in names]
    missing = [n for n, p in zip(names, paths) if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"missing model files: {missing}")
    info["model_files"] = ";".join(names)

    models = []
    for k, p in enumerate(paths, start=1):
        m = tf.keras.models.load_model(p, custom_objects=CUSTOM_OBJECTS, compile=False)
        norm = [l for l in m.layers if isinstance(l, Normalize)]
        if len(norm) != 1:
            raise RuntimeError(f"{names[k-1]}: {len(norm)} Normalize layers")
        lo, hi = WINDOWS[k-1]
        if not (abs(norm[0].xmin - lo) < 0.01 and abs(norm[0].xmax - hi) < 0.01):
            raise RuntimeError(f"{names[k-1]}: Normalize [{norm[0].xmin}, {norm[0].xmax}] "
                               f"does not match window {k} [{lo}, {hi}]")
        info[f"norm_w{k}"] = f"[{norm[0].xmin:.6f},{norm[0].xmax:.6f}]"
        models.append(m)

    pred = np.stack([predict_slice(models[k-1], t) for t, k in zip(TIMES, WIN_OF_TIME)])
    # prediction of the window that ENDS at each boundary (window k for boundary k*1.25)
    pred_end = np.stack([predict_slice(models[i], b) for i, b in enumerate(BOUNDARIES)])

    # sanity check at t = T against the original prediction file
    orig = np.load(os.path.join(run_dir, meta["prediction_file"]))
    if orig.shape != (6, NLON, NLAT):
        raise RuntimeError(f"original prediction shape {orig.shape}")
    dmax = float(np.max(np.abs(pred[-1] - orig[-1])))
    info["sanity_maxabs_t5"] = dmax
    info["sanity_pass"] = bool(dmax <= SANITY_TOL)

    od = os.path.join(OUT, run_id)
    os.makedirs(od, exist_ok=True)
    np.save(os.path.join(od, "pred_fixed.npy"), pred)
    np.save(os.path.join(od, "times.npy"), TIMES)
    np.save(os.path.join(od, "pred_boundary_end.npy"), pred_end)
    np.save(os.path.join(od, "boundary_times.npy"), BOUNDARIES)
    np.save(os.path.join(od, "window_of_time.npy"), WIN_OF_TIME)
    info["status"] = "ok" if info["sanity_pass"] else "FAILED_SANITY"
    json.dump(info, open(os.path.join(od, "repredict_info.json"), "w"), indent=1)
    return info


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for d in sorted(glob.glob(os.path.join(RUNS, "*"))):
        if not os.path.isdir(d) or os.path.basename(d) == "trash":
            continue
        labels = in_scope(os.path.basename(d))
        if labels is None:
            continue
        try:
            info = process(d, labels)
        except Exception as e:  # strict: report, never fill in
            info = dict(run_id=os.path.basename(d), **labels, status="ERROR", note=str(e))
        rows.append(info)
        print(f"[{info['status']}] {info['run_id']}  "
              f"maxabs(t=5)={info.get('sanity_maxabs_t5', float('nan')):.3e}  {info['note']}",
              flush=True)

    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(os.path.join(OUT, "inventory_repredict.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(r["status"] == "ok" for r in rows)
    print(f"\n{len(rows)} runs in scope; {n_ok} ok; "
          f"{len(rows) - n_ok} excluded: {[r['run_id'] for r in rows if r['status'] != 'ok']}")


if __name__ == "__main__":
    main()
