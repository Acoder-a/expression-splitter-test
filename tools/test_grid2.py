#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, "tools")
from expression_splitter import (imread_unicode, detect_panel, extract_fg,
                                 segment_grid, _tight_crop_group,
                                 group_by_dilation, score_groups, components)
import numpy as np

def grid_groups(fg, pw, ph):
    cells, nc, nr, info = segment_grid(fg)
    out = []
    for c in cells:
        g = _tight_crop_group(fg, c, pw, ph)
        if g: out.append(g)
    return out, info

def dilation_groups(img, fg, pw, ph):
    min_area = max(15, int(0.0008 * pw * ph))
    comps = components(fg, min_area)
    from expression_splitter import estimate_spacing
    cand = estimate_spacing(comps, pw, ph)
    best = None
    for r in cand:
        g = group_by_dilation(fg, r)
        sc, inf = score_groups(g, pw, ph)
        if best is None or sc > best[0]:
            best = (sc, g, r, inf)
    sc, groups, r, inf = best
    out = []
    for g in groups:
        gg = _tight_crop_group(fg, g, pw, ph)
        if gg: out.append(gg)
    return out

root = "E:/表情包大全/简笔画表情收集"
CH = " .:-=+*#%@"
for d in ["1","2","3","4","5","6"]:
    dd = os.path.join(root, d)
    for f in sorted(os.listdir(dd)):
        img = imread_unicode(os.path.join(dd, f))
        (px,py,pw,ph),pc = detect_panel(img)
        fg = extract_fg(img[py:py+ph,px:px+pw], pc)
        gg, info = grid_groups(fg, pw, ph)
        dg = dilation_groups(img, fg, pw, ph)
        print(f"DIR {d} {f[:16]} panel={pw}x{ph} GRID={len(gg)} (cg={info['n_col_gutters']} rg={info['n_row_gutters']} tc={info['thr_col']:.2f} tr={info['thr_row']:.2f}) DIL={len(dg)}")
