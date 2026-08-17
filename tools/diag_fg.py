#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""诊断：渲染失败图片的面板前景 mask 与灰度，定位为何只切出 1 个巨型组。"""
import os, sys
sys.path.insert(0, "tools")
from expression_splitter import imread_unicode, detect_panel, extract_fg, color_diff
import numpy as np, cv2

root = "E:/表情包大全/简笔画表情收集"
dirs = ["2", "3", "4", "5", "6"]
CH = " .:-=+*#%@"
for d in dirs:
    dd = os.path.join(root, d)
    f = os.listdir(dd)[0]
    img = imread_unicode(os.path.join(dd, f))
    h, w = img.shape[:2]
    (px, py, pw, ph), pc = detect_panel(img)
    crop = img[py:py+ph, px:px+pw]
    fg = extract_fg(crop, pc)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    areas = sorted(stats[1:, cv2.CC_STAT_AREA].tolist(), reverse=True)[:10]
    print(f"\n##### DIR {d} {f[:16]} {w}x{h} panel=({px},{py},{pw},{ph}) pc={[int(x) for x in pc]}")
    print(f"  fgpx={int(fg.sum())} fg_ratio={fg.sum()/(pw*ph):.3f} ncomp={n} top_areas={areas}")
    # fg mask ASCII
    sw = 80
    f2 = max(1, crop.shape[1] // sw)
    sh = max(1, int(crop.shape[0] * f2 / crop.shape[1]))
    sm = cv2.resize((fg > 0).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
    print("  -- FG MASK (1 component=?) --")
    for row in sm:
        print("  " + "".join("#" if v else "." for v in row))
    # intensity 5-level ASCII (see panel & dark strokes)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # 归一化到 CH
    lo, hi = int(gray.min()), int(gray.max())
    span = max(1, hi - lo)
    idx = ((gray.astype(np.float32) - lo) / span * (len(CH) - 1)).astype(np.int32)
    smg = cv2.resize(idx, (sw, sh), interpolation=cv2.INTER_NEAREST)
    print("  -- INTENSITY (dark=@) lo=%d hi=%d --" % (lo, hi))
    for row in smg:
        print("  " + "".join(CH[v] for v in row))
