#!/usr/bin/env python3
"""FigS06_fields_pcgrad: No projection (PCGrad off) G to C, G to S, C to S.
Layout, seed choice (median l2 at T), colours and error limits: fieldgrid.py."""
import sys
sys.dont_write_bytecode = True
import fieldgrid as fg

NAME = "FigS06_fields_pcgrad"
ROWS = [('nopc', 'GC', 'C from G\nno projection'),
        ('nopc', 'GS', 'S from G\nno projection'),
        ('nopc', 'CS', 'S from C\nno projection')]


if __name__ == "__main__":
    fg.make(NAME, ROWS)
