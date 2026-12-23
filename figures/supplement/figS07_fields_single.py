#!/usr/bin/env python3
"""FigS07_fields_single: Single network from scratch G, C, S; single network TAPT-PINN G to C, G to S, C to S.
Layout, seed choice (median l2 at T), colours and error limits: fieldgrid.py."""
import sys
sys.dont_write_bytecode = True
import fieldgrid as fg

NAME = "FigS07_fields_single"
ROWS = [('scratch_k1', 'G', 'G\nsingle network\nfrom scratch'),
        ('scratch_k1', 'GC', 'C\nsingle network\nfrom scratch'),
        ('scratch_k1', 'CS', 'S\nsingle network\nfrom scratch'),
        ('tapt_k1', 'GC', 'C from G\nsingle network\nTAPT-PINN'),
        ('tapt_k1', 'GS', 'S from G\nsingle network\nTAPT-PINN'),
        ('tapt_k1', 'CS', 'S from C\nsingle network\nTAPT-PINN')]


if __name__ == "__main__":
    fg.make(NAME, ROWS)
