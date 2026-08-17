#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""定向验证之前失败的 3 张图（DIR5×2 彩色面板、DIR6×1 灰度+黑边）。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import cv2
from expression_splitter import (imread_unicode, split_image, extract_fg,
                                 detect_panel, color_diff)

FAILED = [
    r"E:/表情包大全/简笔画表情收集\5\73ab8b34042c3700ee09ae82db4f97f0.jpg",
    r"E:/表情包大全/简笔画表情收集\5\869a48e806af91f2f260633733e5c086.jpg",
    r"E:/表情包大全/简笔画表情收集\6\4919fdeac0b2e5cfb5744054cbd3649e.jpg",
]

def ascii_of(fg, cols=80, rows=48):
    h, w = fg.shape
    sx = max(1, w // cols); sy = max(1, h // rows)
    lines = []
    for y in range(0, h, sy):
        row = ""
        for x in range(0, w, sx):
            block = fg[y:y+sy, x:x+sx]
            row += "#" if block.mean() > 0.05 else " "
        lines.append(row)
    return "\n".join(lines)

for fp in FAILED:
    print("=" * 80)
    print("FILE:", fp)
    img = imread_unicode(fp)
    if img is None:
        print("  !! 无法读取"); continue
    print("  shape:", img.shape, "median_color:", np.median(img.reshape(-1,3),axis=0).astype(int).tolist())
    (px,py,pw,ph), pc = detect_panel(img)
    print("  panel:", (px,py,pw,ph), "panel_color:", [int(c) for c in pc])
    crop = img[py:py+ph, px:px+pw]
    fg = extract_fg(crop, pc)
    n_fg = int((fg > 0).sum())
    print("  fg_pixels:", n_fg, "(%.2f%% of panel)" % (100.0*n_fg/max(1,pw*ph)))
    try:
        groups, pbbox, pcolor, info = split_image(img)
        print("  METHOD:", info["method"], "N_GROUPS:", info["n_groups"])
        print("  grid_info:", info["grid"])
    except Exception as e:
        print("  EXCEPTION:", repr(e))
        groups = []
    print("  --- foreground ascii preview (panel) ---")
    print(ascii_of(fg))
    print()
