#!/usr/bin/env python3
"""make_all.py -- build FigS01 to FigS08 and TableS3, run the checks.

Run (plotting only; nothing outside supp_figs_v1 is written):
    python -s -B make_all.py
then the colour-vision check with a python that has colorspacious:
    <venv>/bin/python -s -B scripts/cvd_supp.py
Each script runs in its own process with its own audited read list (data/_reads_<name>.txt).
INCLUDE_CHAIN=1 in the environment adds the chained route (off by default).
"""
import os
import re
import sys
import json
import subprocess

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import supp_common as s                  # noqa: E402
import pandas as pd                      # noqa: E402

c = s.c
SCRIPTS = ["figS01_mass_all", "figS02_filament_all", "figS03_fields_scratch",
           "figS04_fields_tapt", "figS05_fields_alignment", "figS06_fields_pcgrad",
           "figS07_fields_single", "figS08_fields_bounds", "tableS3_all_diagnostics"]
NAMES = ["FigS01_mass_all", "FigS02_filament_all", "FigS03_fields_scratch",
         "FigS04_fields_tapt", "FigS05_fields_alignment", "FigS06_fields_pcgrad",
         "FigS07_fields_single", "FigS08_fields_bounds", "TableS3_all_diagnostics"]
FIGS = NAMES[:-1]
FORBIDDEN = [("folder", re.I), ("RB", 0), ("RM", 0), ("TC1", 0), ("strat", 0),
             ("noSplit", 0), ("noPC", 0), ("--", 0),
             ("‒", 0), ("–", 0), ("—", 0), ("―", 0), ("⸺", 0)]


def count(s_, t, flag):
    return len(re.findall(re.escape(s_), t, flag)) if flag else t.count(s_)


def text_checks():
    from PIL import Image
    res = []
    for n in FIGS:
        txt = subprocess.run(["pdftotext", "-q", os.path.join(c.FIGS, n + ".pdf"), "-"],
                             capture_output=True, text=True).stdout
        meta = " ".join(f"{k}={v}" for k, v in
                        Image.open(os.path.join(c.FIGS, n + ".png")).text.items())
        hits = [f"{w}: {f!r} x{count(f, t, fl)}" for f, fl in FORBIDDEN
                for w, t in (("pdf text", txt), ("png metadata", meta)) if count(f, t, fl)]
        res.append(dict(figure=n, pdf_text_chars=len(txt), hits="; ".join(hits) or "none"))
    # every label string the scripts can put on a figure
    labels = list(s.LABEL.values()) + list(s.ROW_LABEL.values()) + [k for k, _ in s.COLS]
    for fn in SCRIPTS[2:-1]:
        mod = __import__(fn)
        labels += [r[2] for r in mod.ROWS]
    hits = [f"{l!r}: {f!r}" for l in labels for f, fl in FORBIDDEN if count(f, l, fl)]
    res.append(dict(figure="label strings (all scripts)", pdf_text_chars=len(labels),
                    hits="; ".join(hits) or "none"))
    return pd.DataFrame(res)


def main():
    for f in SCRIPTS:
        r = subprocess.run([sys.executable, "-s", "-B", os.path.join(HERE, f + ".py")],
                           capture_output=True, text=True, cwd=HERE)
        print((r.stdout + r.stderr).strip().splitlines()[-1])
        if r.returncode:
            print(r.stderr); raise SystemExit(f"{f} failed")
    tx = text_checks()
    tx.to_csv(os.path.join(c.DATA, "_text_checks.csv"), index=False)
    checks = pd.concat([pd.read_csv(os.path.join(c.DATA, f"_checks_{n}.csv")) for n in NAMES],
                       ignore_index=True)
    checks.to_csv(os.path.join(c.DATA, "_checks_all.csv"), index=False)
    reads = {}
    for n in NAMES:
        L = open(os.path.join(c.DATA, f"_reads_{n}.txt")).read().split("\n# other")[0]
        reads[n] = [l for l in L.splitlines()[1:] if l]
    allr = sorted({p for v in reads.values() for p in v})
    excl = [p for p in allr if any(e in p for e in c.ex.EXCLUDE_RUNS) or "chainB_hard" in p]
    chain = [p for p in allr if "chainB" in p]
    json.dump(dict(n_files=len(allr), outside=[p for p in allr if not p.startswith(c.ALLOWED)],
                   excluded_hits=excl, chainB_reads=chain, include_chain=s.INCLUDE_CHAIN),
              open(os.path.join(c.DATA, "_reads_summary.json"), "w"), indent=1)
    print(f"checks: {(checks.status == 'PASS').sum()} PASS, "
          f"{(checks.status == 'MISMATCH').sum()} MISMATCH, "
          f"{(checks.status == 'REPORTED').sum()} REPORTED")
    print(tx.to_string(index=False))
    print(f"reads: {len(allr)} files, excluded: {len(excl)}, chainB: {len(chain)}")


if __name__ == "__main__":
    main()
