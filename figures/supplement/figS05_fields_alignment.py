#!/usr/bin/env python3
"""FigS05_fields_alignment: Misaligned G to C, C to S; First-window-only G to C, G to S, C to S.
Layout, seed choice (median l2 at T), colours and error limits: fieldgrid.py."""
import sys
sys.dont_write_bytecode = True
import fieldgrid as fg

NAME = "FigS05_fields_alignment"
ROWS = [('mis', 'GC', 'C from G\nMisaligned'),
        ('mis', 'CS', 'S from C\nMisaligned'),
        ('fwo', 'GC', 'C from G\nFirst-window-only'),
        ('fwo', 'GS', 'S from G\nFirst-window-only'),
        ('fwo', 'CS', 'S from C\nFirst-window-only')]


if __name__ == "__main__":
    fg.make(NAME, ROWS)
