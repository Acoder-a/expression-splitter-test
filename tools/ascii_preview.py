#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ASCII 预览 + 结构分析：把前景 mask 降采样成字符画，便于在无多模态时理解版面。"""
import os, sys
import numpy as np
import cv2

SRC = r"E:\表情包大全\简笔画表情收集"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")

def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)

def global_mode_bg(img):
    # 量化到 5 位/通道后取众数
    small = cv2.resize(img, (200, 200), interpolation=cv2.INTER_AREA)
    q = (small // 32) * 32 + 16
    q = q.reshape(-1, 3).astype(np.int32)
    vals, counts = np.unique(q, axis=0, return_counts=True)
    return vals[counts.argmax()]

def fg_mask(img, bg, thr=40):
    diff = np.abs(img.astype(np.int32) - bg.astype(np.int32)).max(axis=2)
    return (diff > thr).astype(np.uint8)

def ascii_map(fg, Wc=70, Hc_cap=48):
    h, w = fg.shape
    Hc = max(8, min(Hc_cap, int(Wc * h / w * 0.45)))
    small = cv2.resize(fg, (Wc, Hc), interpolation=cv2.INTER_AREA)
    lines = []
    for y in range(Hc):
        row = "".join("#" if small[y, x] > 0.4 else " " for x in range(Wc))
        lines.append(row)
    return lines

def analyze(img, bg):
    h, w = img.shape[:2]
    fg = fg_mask(img, bg)
    # 大组件（候选 cell / 主内容）
    k = np.ones((3, 3), np.uint8)
    fo = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fo, 8)
    areas = [s[cv2.CC_STAT_AREA] for s in stats[1:]]
    big = [a for a in areas if a > 0.01 * w * h]
    content = np.zeros_like(fg)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 0.002 * w * h:
            content[labels == i] = 1
    ys, xs = np.where(content)
    if len(xs) == 0:
        cb = (0, 0, w, h)
    else:
        cb = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    # 投影找网格
    col_proj = content.sum(axis=0)
    row_proj = content.sum(axis=1)
    def find_gutters(proj):
        th = max(3, proj.max() * 0.15)
        gaps = []
        in_gap = False
        for i, v in enumerate(proj):
            if v < th:
                if not in_gap:
                    gaps.append([i, i]); in_gap = True
                else:
                    gaps[-1][1] = i
            else:
                in_gap = False
        return [(a, b) for a, b in gaps if b - a >= 3]
    gx = find_gutters(col_proj)
    gy = find_gutters(row_proj)
    return {
        "w": w, "h": h, "fg_ratio": round(float(fg.mean()), 3),
        "n_big": len(big), "big_areas": sorted([int(a) for a in big])[:12],
        "content_box": cb,
        "vgutters": len(gx), "hgutters": len(gy),
    }

def main():
    files = []
    for dp, dn, fn in os.walk(SRC):
        for f in fn:
            if f.lower().endswith(IMG_EXTS):
                files.append(os.path.join(dp, f))
    files = sorted(files)
    for p in files:
        img = imread_unicode(p)
        if img is None:
            print("ERR", p); continue
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        bg = global_mode_bg(img)
        fg = fg_mask(img, bg)
        a = analyze(img, bg)
        print("=" * 72)
        print(f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}  {a['w']}x{a['h']}  bg={tuple(int(x) for x in bg)}  fgr={a['fg_ratio']}  big={a['n_big']}  vgutter={a['vgutters']} hgutter={a['hgutters']}")
        print(f"  content_box={a['content_box']}  big_areas={a['big_areas']}")
        for ln in ascii_map(fg):
            print("  |" + ln + "|")

if __name__ == "__main__":
    main()
