#!/usr/bin/env python3
"""
exclusions.py -- the ONE place where figures_v3 excludes runs.

RM_TC3_chainB_hard_seed{42,43,44} never loaded their source checkpoint: every
window of every seed logs
    "Pretrained model not found: ./results/runs/B_TC1to2_strat1_seed42/model1_test2.h5"
(the source folder holds tl_model{k}_tc2.h5). They trained from random
initialisation and are not a valid chained-transfer result.

Nothing else is excluded. In particular the Stage-C runs C_TC2to3_chainB_* (no
bounds) DID load their source and stay in.

Every copied script imports this module and drops the excluded runs where runs
are listed (glob of run folders) or read (CSV / npz inputs).
"""
import os

EXCLUDE_RUNS = (
    "RM_TC3_chainB_hard_seed42",
    "RM_TC3_chainB_hard_seed43",
    "RM_TC3_chainB_hard_seed44",
)

# The configuration the three runs make up: family RM, config TC3, route chainB,
# bound mode (= "arm" in the RM tables) hard. Derived from nothing else.
EXCLUDE_CELL = {"family": "RM", "config": "TC3", "route": "chainB", "arm": "hard"}

_RUNS = frozenset(EXCLUDE_RUNS)


def _run_id_of(s):
    """Accepts a run_id, a run folder path, or an npz curve key 'run_id|loss'."""
    s = str(s).rstrip("/")
    return os.path.basename(s).split("|", 1)[0]


def is_excluded(run_id_or_config):
    """True for one of the three excluded runs, or for their configuration.

    Accepted forms
      str                         run_id, run folder path, or 'run_id|key'
      mapping / pandas row        with 'run_id', or with family/route/arm(/bound_mode)
      tuple (route, mode)         RM cell, e.g. ("chainB", "hard")
      tuple (family, route, mode)
      tuple (family, config, route, mode)
    """
    x = run_id_or_config
    if isinstance(x, str) or isinstance(x, os.PathLike):
        return _run_id_of(x) in _RUNS
    if isinstance(x, tuple) and not hasattr(x, "_fields"):   # plain tuple, not a row
        c = EXCLUDE_CELL
        if len(x) == 2:
            return (x[0], x[1]) == (c["route"], c["arm"])
        if len(x) == 3:
            return tuple(x) == (c["family"], c["route"], c["arm"])
        if len(x) == 4:
            return tuple(x) == (c["family"], c["config"], c["route"], c["arm"])
        return False
    get = (x.get if hasattr(x, "get") else (lambda k, d=None: getattr(x, k, d)))
    rid = get("run_id", None)
    if rid is not None and str(rid) == str(rid):          # not NaN
        return _run_id_of(rid) in _RUNS
    fam, route = get("family", None), get("route", None)
    mode = get("arm", None) or get("bound_mode", None)
    return (fam, route, mode) == (EXCLUDE_CELL["family"], EXCLUDE_CELL["route"],
                                  EXCLUDE_CELL["arm"])


def drop_excluded(df, col="run_id", label=""):
    """Drop excluded rows from a DataFrame (by run_id column); prints the count."""
    if col not in df.columns:
        return df
    mask = df[col].map(is_excluded).astype(bool)
    if mask.any():
        print(f"[exclusions] {label or 'table'}: dropped {int(mask.sum())} row(s) "
              f"of {len(df)}")
    return df[~mask].copy()


def drop_excluded_keys(mapping, label=""):
    """dict / NpzFile keyed by 'run_id|...' -> plain dict without excluded runs."""
    keys = list(mapping.keys()) if hasattr(mapping, "keys") else list(mapping.files)
    out = {k: mapping[k] for k in keys if not is_excluded(k)}
    n = len(keys) - len(out)
    if n:
        print(f"[exclusions] {label or 'curves'}: dropped {n} key(s)")
    return out


def drop_excluded_paths(paths, label=""):
    """List of run folders or run_meta.json paths -> without excluded runs."""
    out = []
    for p in paths:
        q = os.path.dirname(p) if str(p).endswith("run_meta.json") else p
        if not is_excluded(q):
            out.append(p)
    n = len(paths) - len(out)
    if n:
        print(f"[exclusions] {label or 'run list'}: dropped {n} run(s)")
    return out
