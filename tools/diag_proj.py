#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""验证表情网格是否存在可检测的行列 gutter（用前景投影找低谷）。"""
import os, sys
sys.path.insert(0, "tools")
from expression_splitter import imread_unicode, detect_panel, extract_fg
import numpy as np, cv2

root = "E:/表情包大全/简笔画表情收集"
for d in ["2", "3", "4", "5", "6"]:
    dd = os.path.join(root, d)
    f = sorted(os.listdir(dd))[0]
    img = imread_unicode(os.path.join(dd, f))
    (px, py, pw, ph), pc = detect_panel(img)
    crop = img[py:py+ph, px:px+pw]
    fg = extract_fg(crop, pc).astype(np.float32)
    colp = fg.sum(axis=0)          # 每列前景密度
    rowp = fg.sum(axis=1)          # 每行前景密度
    # 归一化
    def valleys(prof, name, W):
        prof = prof / (prof.max() + 1e-6)
        # 找低于 0.15 的连续段 = gutter
        below = prof < 0.15
        segs = []
        s = None
        for i, v in enumerate(below):
            if v and s is None: s = i
            elif not v and s is not None:
                segs.append((s, i)); s = None
        if s is not None: segs.append((s, len(below)))
        segs = [(a, b) for a, b in segs if b - a >= max(3, W*0.01)]
        print(f"   {name} gutters({len(segs)}): " + ", ".join(f"{a}-{b}" for a, b in segs[:40]))
        return segs
    print(f"\n##### DIR {d} {f[:16]} panel={pw}x{ph} fg_ratio={fg.sum()/(pw*ph):.3f}")
    colp = fg.sum(axis=0)
    rowp = fg.sum(axis=1)
    csegs = valleys(colp, "col", pw)
    rsegs = valleys(rowp, "row", ph)
    # 估算网格：gutter 中点将面板切片
    def cells(segs, total):
        if not segs:
            return 1
        cuts = [0] + [(a+b)//2 for a, b in segs] + [total]
        return len(cuts) - 1
    print(f"   => 估算网格 cols={cells(csegs,pw)} rows={cells(rsegs,ph)} 总≈{cells(csegs,pw)*cells(rsegs,ph)} 个表情/图")
