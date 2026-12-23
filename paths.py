"""paths.py -- the one place where TAPT-PINN v1.0 looks for its data and writes its output.

TAPT_DATA  folder of the unpacked data archive (Zenodo). Default: TAPT-PINN_data_v1.0 next to
           this repository. Set the environment variable TAPT_DATA to use another place.
TAPT_OUT   folder for everything the diagnostics and figure scripts write. Default: results/
           inside this repository (ignored by git). Set TAPT_OUT to use another place.

Scripts only read from TAPT_DATA and the repository, and only write below TAPT_OUT.
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")
TAPT_DATA = os.path.abspath(os.environ.get(
    "TAPT_DATA", os.path.join(os.path.dirname(REPO), "TAPT-PINN_data_v1.0")))
TAPT_OUT = os.path.abspath(os.environ.get("TAPT_OUT", os.path.join(REPO, "results")))

# ---- inputs: data archive ------------------------------------------------------------
RUNS = os.path.join(TAPT_DATA, "runs")                              # one folder per run
PRED_FIRST = os.path.join(TAPT_DATA, "repredict", "first_set")      # Stage A, B, C runs
PRED_SECOND = os.path.join(TAPT_DATA, "repredict", "second_set")    # RB, RBx, RM runs
MASS = os.path.join(TAPT_DATA, "mass")                              # mass_per_run.csv, repredict_mc/
LEGACY = os.path.join(TAPT_DATA, "legacy_comparison")               # older metric files (see README)

# ---- inputs: repository ----------------------------------------------------------------
METRICS = os.path.join(REPO, "data", "metrics")
V5 = os.path.join(METRICS, "V5_wallclock_per_run.csv")
DIAG = os.path.join(REPO, "diagnostics")
DIAG_FIRST = os.path.join(DIAG, "first_set")
DIAG_MASS = os.path.join(DIAG, "mass")
EXCLUSIONS = os.path.join(DIAG_MASS, "exclusions.py")
FIG_MAIN = os.path.join(REPO, "figures", "main")
FIG_SUPP = os.path.join(REPO, "figures", "supplement")

# ---- outputs -----------------------------------------------------------------------------
OUT_PRED_FIRST = os.path.join(TAPT_OUT, "repredict", "first_set")
OUT_PRED_SECOND = os.path.join(TAPT_OUT, "repredict", "second_set")
OUT_MASS = os.path.join(TAPT_OUT, "mass")
OUT_MAIN = os.path.join(TAPT_OUT, "figures_main")
OUT_SUPP = os.path.join(TAPT_OUT, "figures_supplement")
for _d in (OUT_MAIN, OUT_SUPP):
    for _s in ("figs", "data"):
        os.makedirs(os.path.join(_d, _s), exist_ok=True)
os.makedirs(OUT_MASS, exist_ok=True)

# Python installation in use (files opened there are not data reads)
PYENV = tuple({os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)})
