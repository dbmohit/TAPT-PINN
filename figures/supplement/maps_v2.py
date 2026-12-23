#!/usr/bin/env python3
"""maps_v2.py -- remake FigS03 to FigS08 with the tight map layout (fieldgrid_v2), layout only.

    python -s -B maps_v2.py            # all six, one process each
    python -s -B maps_v2.py figS03_fields_scratch

ROWS and NAME are imported from the unchanged v1 scripts (figS03_fields_scratch.py, ...), so
rows, labels and configurations are exactly those of v1. Outputs are <NAME>_v2.* in figs/ and
data/; no v1 file is written."""
import os
import sys
import importlib
import subprocess

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SCRIPTS = ["figS03_fields_scratch", "figS04_fields_tapt", "figS05_fields_alignment",
           "figS06_fields_pcgrad", "figS07_fields_single", "figS08_fields_bounds"]
HS = {}                                   # per-figure row gap (default map_layout.HS)


def one(mod_name):
    import fieldgrid_v2 as fg2
    mod = importlib.import_module(mod_name)
    kw = {"hs": HS[mod_name]} if mod_name in HS else {}
    fg2.make(mod.NAME, mod.ROWS, **kw)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        one(sys.argv[1])
    else:
        for m in SCRIPTS:
            r = subprocess.run([sys.executable, "-s", "-B", __file__, m], capture_output=True,
                               text=True, cwd=HERE)
            tail = (r.stdout + r.stderr).strip().splitlines()
            print(m, "OK" if r.returncode == 0 else "FAILED", "|", tail[-1] if tail else "")
            if r.returncode:
                print(r.stdout[-3000:], r.stderr[-3000:])
