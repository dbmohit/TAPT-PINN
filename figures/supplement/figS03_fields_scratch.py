#!/usr/bin/env python3
"""FigS03_fields_scratch: G, C, S from scratch.
Layout, seed choice (median l2 at T), colours and error limits: fieldgrid.py."""
import sys
sys.dont_write_bytecode = True
import fieldgrid as fg

NAME = "FigS03_fields_scratch"
ROWS = [('scratch', 'G', 'G\nfrom scratch'),
        ('scratch', 'GC', 'C\nfrom scratch'),
        ('scratch', 'CS', 'S\nfrom scratch')]


if __name__ == "__main__":
    fg.make(NAME, ROWS)
