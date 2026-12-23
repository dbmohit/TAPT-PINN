#!/usr/bin/env python3
"""FigS04_fields_tapt: TAPT-PINN G to C, G to S, C to S, and C to S with the hard bound.
Layout, seed choice (median l2 at T), colours and error limits: fieldgrid.py."""
import sys
sys.dont_write_bytecode = True
import fieldgrid as fg

NAME = "FigS04_fields_tapt"
ROWS = [('tapt', 'GC', 'C from G\nTAPT-PINN'),
        ('tapt', 'GS', 'S from G\nTAPT-PINN'),
        ('tapt', 'CS', 'S from C\nTAPT-PINN'),
        ('hard', 'CS', 'S from C\nTAPT-PINN\nhard bound')]


if __name__ == "__main__":
    fg.make(NAME, ROWS)
