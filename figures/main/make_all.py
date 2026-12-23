#!/usr/bin/env python3
"""make_all.py -- build Fig03 to Fig13 and FigS_*, run the checks and write FIG_REPORT.md.

Run (from anywhere; plotting only, no training, nothing outside results_figs_v1 written):
    <python with numpy, pandas, matplotlib> -s -B make_all.py
Each figure script runs in its own process, so each has its own audited list of files read
(data/_reads_<fig>.txt). BASELINE_S=rm in the environment switches the slotted-cylinder
from-scratch baseline (default stageA); Fig04 and Fig07 CSVs always hold both.
"""
import os
import re
import sys
import glob
import json
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as c                       # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

FIGS = ["fig03_overview_best", "fig04_fields_final", "fig05_l2_routes", "fig06_training",
        "fig07_filament_all", "fig08_alignment", "fig09_range_time", "fig10_bounded_fields",
        "fig11_bound_cost", "fig12_mass", "fig13_design_checks", "figS_pcgrad", "figS_window_start",
        "figS_handoff", "figS_profile_final", "figS_loss_split", "fig06_training_ab"]
NAMES = ["Fig03_overview_best", "Fig04_fields_final", "Fig05_l2_routes", "Fig06_training",
         "Fig07_filament_all", "Fig08_alignment", "Fig09_range_time", "Fig10_bounded_fields",
         "Fig11_bound_cost", "Fig12_mass", "Fig13_design_checks", "FigS_pcgrad", "FigS_window_start",
         "FigS_handoff", "FigS_profile_final", "FigS_loss_split",
         "Fig06_training_A", "Fig06_training_B", "FigS_window_start_heatmap", "Fig06_training_old"]
FORBIDDEN = [("folder", re.I), ("RB", 0), ("RM", 0), ("TC1", 0), ("strat", 0), ("noSplit", 0), ("noPC", 0), ("--", 0),
             ("‒", 0), ("–", 0), ("—", 0), ("―", 0), ("⸺", 0)]


def run_figures():
    for f in FIGS:
        r = subprocess.run([sys.executable, "-s", "-B", os.path.join(HERE if os.path.exists(os.path.join(HERE, f + ".py")) else c.paths.FIG_SUPP, f + ".py")],
                           capture_output=True, text=True, cwd=HERE)
        print((r.stdout + r.stderr).strip().splitlines()[-1])
        if r.returncode:
            print(r.stderr); raise SystemExit(f"{f} failed")


def loss_inventory():
    """What every run folder in H/results/runs holds for loss histories (step 0.5)."""
    rows = []
    for d in sorted(glob.glob(os.path.join(c.RUNS, "*_seed*"))):
        rid = os.path.basename(d)
        names = sorted(os.listdir(d))
        if c.ex.is_excluded(rid):
            rows.append(dict(run_id=rid, note="EXCLUDED (exclusions.py): listed, not opened"))
            continue
        row = dict(run_id=rid, n_logs=sum(n.endswith(".log") for n in names),
                   checkpoint_loss_files=sum(n.startswith("checkpoint_loss") for n in names))
        for n in names:
            p = os.path.join(d, n)
            if re.fullmatch(r"loss_test\d_epochs\d+\.npy", n):
                row["loss_total_per_epoch"] = f"{n} {np.load(p).shape}"
            elif re.fullmatch(r"bound_loss_test\d_epochs\d+\.npy", n):
                row["bound_loss_per_epoch"] = f"{n} {np.load(p).shape}"
            elif n in ("histories_tl.npy", "histories_scratch.npy"):
                h = np.load(p, allow_pickle=True).item()
                row[n.replace(".npy", "")] = "; ".join(f"{k} {np.shape(v)}" for k, v in h.items())
        row["per_epoch_pde_and_ic_separately"] = "histories_tl" in row
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(c.DATA, "_loss_inventory.csv"), index=False)
    return df


def text_checks():
    res = []
    for n in NAMES:
        pdf = os.path.join(c.FIGS, n + ".pdf")
        txt = subprocess.run(["pdftotext", "-q", pdf, "-"], capture_output=True,
                             text=True).stdout
        from PIL import Image
        png_meta = " ".join(f"{k}={v}" for k, v in Image.open(
            os.path.join(c.FIGS, n + ".png")).text.items())
        hits = []
        for s, flag in FORBIDDEN:
            for where, t in (("pdf text", txt), ("png metadata", png_meta)):
                k = len(re.findall(re.escape(s), t, flag)) if flag else t.count(s)
                if k:
                    hits.append(f"{where}: {s!r} x{k}")
        res.append(dict(figure=n, pdf_text_chars=len(txt), hits="; ".join(hits) or "none"))
    return pd.DataFrame(res)


def runs_table(name):
    u = json.load(open(os.path.join(c.DATA, f"_runs_{name}.json")))
    return u


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and v != v) else
                                     (f"{v:.4g}" if isinstance(v, float) else str(v))
                                     for v in r) + " |")
    return "\n".join(out)


def main():
    run_figures()
    inv = loss_inventory()
    tx = text_checks()
    RUN_NAMES = [n for n in NAMES if not n.startswith(("Fig06_training_", "FigS_window_start_h"))]
    RUN_NAMES.append("Fig06_training_AB")     # fig06_training_ab.py writes one check/read list
    checks = pd.concat([pd.read_csv(os.path.join(c.DATA, f"_checks_{n}.csv")) for n in RUN_NAMES],
                       ignore_index=True)
    checks.to_csv(os.path.join(c.DATA, "_checks_all.csv"), index=False)
    reads = {}
    for n in RUN_NAMES:
        L = open(os.path.join(c.DATA, f"_reads_{n}.txt")).read().split("\n# other")[0]
        reads[n] = [l for l in L.splitlines()[1:] if l]
    allr = sorted({p for v in reads.values() for p in v})
    excl_hits = [p for p in allr if any(e in p for e in c.ex.EXCLUDE_RUNS) or "chainB_hard" in p]
    tx.to_csv(os.path.join(c.DATA, "_text_checks.csv"), index=False)
    json.dump(dict(n_files=len(allr), outside=[p for p in allr if not p.startswith(c.ALLOWED)],
                   excluded_hits=excl_hits), open(os.path.join(c.DATA, "_reads_summary.json"), "w"),
              indent=1)
    print(f"checks: {(checks.status == 'PASS').sum()} PASS, "
          f"{(checks.status != 'PASS').sum()} MISMATCH")
    print(tx.to_string(index=False))
    print(f"reads: {len(allr)} files, outside roots: "
          f"{sum(not p.startswith(c.ALLOWED) for p in allr)}, excluded: {len(excl_hits)}")
    fam = inv.assign(family=inv.run_id.str.replace(r"_seed\d+$", "", regex=True))
    fam.to_csv(os.path.join(c.DATA, "_loss_inventory.csv"), index=False)


if __name__ == "__main__":
    main()
