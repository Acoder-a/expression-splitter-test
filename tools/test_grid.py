#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, "tools")
from expression_splitter import imread_unicode, detect_panel, extract_fg
import numpy as np, cv2

def find_gutters(prof, total, thr=0.08, min_gutter=8, edge=6):
    gut = prof < thr
    segs = []; s = None
    for i, v in enumerate(gut):
        if v and s is None: s = i
        elif not v and s is not None: segs.append((s, i)); s = None
    if s is not None: segs.append((s, total))
    segs = [(a, b) for a, b in segs if b - a >= min_gutter]
    segs = [(a, b) for a, b in segs if a > edge and b < total - edge]
    return segs

def segment_grid(fg, thr=0.08, min_gutter=8):
    h, w = fg.shape
    colp = fg.sum(0).astype(float); colp /= (colp.max() + 1e-6)
    rowp = fg.sum(1).astype(float); rowp /= (rowp.max() + 1e-6)
    cg = find_gutters(colp, w, thr, min_gutter)
    rg = find_gutters(rowp, h, thr, min_gutter)
    xcuts = [0] + [(a + b) // 2 for a, b in cg] + [w]
    ycuts = [0] + [(a + b) // 2 for a, b in rg] + [h]
    cells = []
    for y0, y1 in zip(ycuts[:-1], ycuts[1:]):
        for x0, x1 in zip(xcuts[:-1], xcuts[1:]):
            cells.append((x0, y0, x1 - x0, y1 - y0))
    return cells, len(cg), len(rg)

root = "E:/表情包大全/简笔画表情收集"
for d in ["1", "2", "3", "4", "5", "6"]:
    dd = os.path.join(root, d)
    for f in sorted(os.listdir(dd))[:2]:
        img = imread_unicode(os.path.join(dd, f))
        (px, py, pw, ph), pc = detect_panel(img)
        crop = img[py:py+ph, px:px+pw]
        fg = extract_fg(crop, pc)
        cells, nc, nr = segment_grid(fg)
        # 过滤空格子
        real = 0
        for (x, y, cw, ch) in cells:
            sub = fg[y:y+ch, x:x+cw]
            if sub.sum() > max(30, cw*ch*0.01):
                real += 1
        print(f"DIR {d} {f[:16]} panel={pw}x{ph} cells={len(cells)} (nonempty={real}) cols~{nc} rows~{nr}")
