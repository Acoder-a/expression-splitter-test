#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, "tools")
from expression_splitter import (imread_unicode, detect_panel, extract_fg,
                                 components, group_by_dilation, estimate_spacing,
                                 score_groups)
import numpy as np, cv2

root = "E:/表情包大全/简笔画表情收集"
targets = {"2": 0, "3": 0, "4": 0, "5": 0, "6": 0}
for d in targets:
    dd = os.path.join(root, d)
    f = sorted(os.listdir(dd))[0]
    img = imread_unicode(os.path.join(dd, f))
    h, w = img.shape[:2]
    (px, py, pw, ph), pc = detect_panel(img)
    crop = img[py:py+ph, px:px+pw]
    fg = extract_fg(crop, pc)
    min_area = max(15, int(0.0008 * pw * ph))
    comps = components(fg, min_area)
    print(f"\n##### DIR {d} {f[:16]} panel={pw}x{ph} pc={[int(x) for x in pc]} ncomp={len(comps)}")
    cand = estimate_spacing(comps, pw, ph)
    print(f"  cand_radii={[round(r,1) for r in cand]}")
    for r in cand:
        g = group_by_dilation(fg, r)
        sc, info = score_groups(g, pw, ph)
        print(f"  r={r:6.1f} n={len(g):3d} good={info['good']:3d} tiny={info['tiny']:3d} huge={info['huge']:3d} wide={info['wide']:2d} score={sc:.0f}")
    # 组件中心行列分布：看是否规则网格
    if comps:
        ys = np.array([c["cy"] for c in comps])
        xs = np.array([c["cx"] for c in comps])
        # 行聚类
        order = np.argsort(ys)
        rows = []; cur = [order[0]]
        for idx in order[1:]:
            if ys[idx] - ys[cur[-1]] < max(20, ph*0.05):
                cur.append(idx)
            else:
                rows.append(cur); cur = [idx]
        rows.append(cur)
        row_counts = [len(r) for r in rows]
        print(f"  行数={len(rows)} 每行组件数(前12)={row_counts[:12]}  中位组件尺寸={np.median([max(c['w'],c['h']) for c in comps]):.0f}")
