#!/usr/bin/env python3
"""FigS08_fields_bounds: C to S no bound and soft; S from scratch with no bound, soft, hard (the hard row shows the collapse).
Layout, seed choice (median l2 at T), colours and error limits: fieldgrid.py."""
import sys
sys.dont_write_bytecode = True
import fieldgrid as fg

NAME = "FigS08_fields_bounds"
ROWS = [('none', 'CS', 'S from C\nTAPT-PINN\nno bound'),
        ('soft', 'CS', 'S from C\nTAPT-PINN\nsoft bound'),
        ('rm_none', 'CS', 'S from scratch\nno bound'),
        ('rm_soft', 'CS', 'S from scratch\nsoft bound'),
        ('rm_hard', 'CS', 'S from scratch\nhard bound')]


if __name__ == "__main__":
    fg.make(NAME, ROWS)
