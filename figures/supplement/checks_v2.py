#!/usr/bin/env python3
"""checks_v2.py -- checks for the layout-v2 map figures FigS03_v2 to FigS08_v2 (2026-12-05).

  1. Seed-mean l2 at T of every map row (all 3 seeds, common.l2_T on the window-correct
     re-predictions, the runs of supp_common.ids) against the expected values, 3 decimals
     (tolerance 0.0005). Rows without an expected value are REPORTED.
  2. Reported without expected value: From scratch soft and hard (S), per seed: l2 at T,
     max |E| over the 13 times and E at t = 1.25 (mass_per_run.csv, analytic M0, as FigS01).
  3. Forbidden text in the v2 PDFs (pdftotext), PNG metadata and every row label as drawn
     (fieldgrid_v2.display).
Writes data/_checks_maps_v2.csv, data/_reported_scratch_bounds_v2.csv,
data/_text_checks_maps_v2.csv. Reads only; no figure is drawn."""
import os
import re
import sys
import subprocess
import importlib
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
import supp_common as s                  # noqa: E402
import fieldgrid_v2 as fg2               # noqa: E402
from maps_v2 import SCRIPTS              # noqa: E402

c = s.c
EXPECTED = {("scratch", "G"): "0.1347", ("scratch", "GC"): "0.2340", ("scratch", "CS"): "0.4632",
            ("tapt", "GC"): "0.0931", ("tapt", "GS"): "0.4014", ("tapt", "CS"): "0.3444",
            ("hard", "CS"): "0.2480", ("none", "CS"): "0.3437", ("soft", "CS"): "0.3610",
            ("mis", "GC"): "0.2049", ("mis", "CS"): "0.4446",
            ("fwo", "GC"): "0.1942", ("fwo", "GS"): "0.4761", ("fwo", "CS"): "0.4694",
            ("nopc", "GC"): "0.1053", ("nopc", "GS"): "0.4031", ("nopc", "CS"): "0.3412",
            ("scratch_k1", "G"): "0.0460", ("scratch_k1", "GC"): "0.2628",
            ("scratch_k1", "CS"): "0.7604",
            ("tapt_k1", "GC"): "0.0713", ("tapt_k1", "GS"): "0.4637", ("tapt_k1", "CS"): "0.5036",
            ("rm_none", "CS"): "0.4643"}
FORBIDDEN = [("folder", re.I), ("RB", 0), ("RM", 0), ("TC1", 0), ("strat", 0),
             ("noSplit", 0), ("noPC", 0), ("--", 0),
             ("‒", 0), ("–", 0), ("—", 0), ("―", 0), ("⸺", 0)]
tl = lambda t: f"E_t{t:g}".replace(".", "p")


def count(x, t, flag):
    return len(re.findall(re.escape(x), t, flag)) if flag else t.count(x)


def main():
    rows, labels = [], []
    for m in SCRIPTS:
        mod = importlib.import_module(m)
        for conf, row, lab in mod.ROWS:
            labels.append(fg2.display(lab))
            tc = s.ROW_TC[row]
            I = s.ids(conf, row)
            v = np.array([c.l2_T(rid, f, tc) for rid, f in I])
            exp = EXPECTED.get((conf, row))
            r = dict(figure=mod.NAME + "_v2", row=lab.replace("\n", " "),
                     item="seed-mean l2 at T", plotted=round(float(v.mean()), 6),
                     seeds=" ".join(f"{c.seed_of(rid)}:{x:.4f}" for (rid, _), x in zip(I, v)))
            if exp is None:
                r.update(expected="(none given)", tolerance=np.nan, status="REPORTED")
            else:
                ok = abs(v.mean() - float(exp)) <= 0.0005 + 1e-12
                r.update(expected=exp, tolerance=0.0005, status="PASS" if ok else "MISMATCH")
            rows.append(r)
    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(c.DATA, "_checks_maps_v2.csv"), index=False)

    per = pd.read_csv(os.path.join(c.MC, "mass_per_run.csv")).set_index("run_id")
    ecol = [tl(t) for t in c.TIMES]
    rep = []
    for conf, lab in (("rm_soft", "From scratch, soft bound (S)"),
                      ("rm_hard", "From scratch, hard bound (S)")):
        for rid, f in s.ids(conf, "CS"):
            E = per.loc[rid, ecol].to_numpy(float)
            rep.append(dict(configuration=lab, seed=c.seed_of(rid),
                            l2_T=c.l2_T(rid, f, 3), max_abs_E=float(np.abs(E).max()),
                            E_t1p25=float(per.loc[rid, "E_t1p25"])))
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(c.DATA, "_reported_scratch_bounds_v2.csv"), index=False)

    from PIL import Image
    tx = []
    for m in SCRIPTS:
        n = importlib.import_module(m).NAME + "_v2"
        txt = subprocess.run(["pdftotext", "-q", os.path.join(c.FIGS, n + ".pdf"), "-"],
                             capture_output=True, text=True).stdout
        meta = " ".join(f"{k}={v}" for k, v in Image.open(os.path.join(c.FIGS, n + ".png")).text.items())
        hits = [f"{w}: {x!r} x{count(x, t, fl)}" for x, fl in FORBIDDEN
                for w, t in (("pdf text", txt), ("png metadata", meta)) if count(x, t, fl)]
        tx.append(dict(figure=n, pdf_text_chars=len(txt), hits="; ".join(hits) or "none"))
    hits = [f"{l!r}: {x!r}" for l in labels for x, fl in FORBIDDEN if count(x, l, fl)]
    tx.append(dict(figure="row labels as drawn (v2)", pdf_text_chars=len(labels),
                   hits="; ".join(hits) or "none"))
    tx = pd.DataFrame(tx)
    tx.to_csv(os.path.join(c.DATA, "_text_checks_maps_v2.csv"), index=False)

    pd.set_option("display.width", 200)
    print(chk[["figure", "row", "plotted", "expected", "status", "seeds"]].to_string(index=False))
    print(f"l2: {(chk.status == 'PASS').sum()} PASS, {(chk.status == 'MISMATCH').sum()} MISMATCH, "
          f"{(chk.status == 'REPORTED').sum()} REPORTED")
    print(rep.round(6).to_string(index=False))
    print(tx.to_string(index=False))


if __name__ == "__main__":
    main()
