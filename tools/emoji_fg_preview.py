#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""面板内表情前景 ASCII：定位浅色面板(裁掉黑边)，在面板内提取表情笔画(含彩色)，渲染成字符画。"""
import os, sys
import numpy as np
import cv2

SRC = r"E:\表情包大全\简笔画表情收集"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")

def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)

def panel_bbox(img, T_panel=38):
    """用中心区域中位数色定位浅色面板，返回其 bbox（裁掉深色外壳/状态栏）。"""
    h, w = img.shape[:2]
    # 中心 40% 区域取中位数色作为面板色
    cy0, cy1 = int(h*0.3), int(h*0.7)
    cx0, cx1 = int(w*0.3), int(w*0.7)
    center = img[cy0:cy1, cx0:cx1].reshape(-1, 3).astype(np.int32)
    panel_color = np.median(center, axis=0).astype(np.int32)
    diff = np.abs(img.astype(np.int32) - panel_color).max(axis=2)
    mask = (diff < T_panel).astype(np.uint8)
    # 最大连通域 = 面板
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return (0, 0, w, h), panel_color, None
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = 1 + int(np.argmax(areas))
    x = stats[big, cv2.CC_STAT_LEFT]; y = stats[big, cv2.CC_STAT_TOP]
    bw = stats[big, cv2.CC_STAT_WIDTH]; bh = stats[big, cv2.CC_STAT_HEIGHT]
    return (int(x), int(y), int(bw), int(bh)), panel_color, mask

def emoji_fg(crop, panel_color, T_fg=42):
    diff = np.abs(crop.astype(np.int32) - panel_color.astype(np.int32)).max(axis=2)
    return (diff > T_fg).astype(np.uint8)

def ascii_fg(fg, Wc=120):
    h, w = fg.shape
    Hc = max(8, int(Wc * h / w * 0.5))
    small = cv2.resize(fg, (Wc, Hc), interpolation=cv2.INTER_AREA)
    out = []
    for y in range(Hc):
        out.append("|" + "".join("#" if small[y, x] > 0.4 else " " for x in range(Wc)) + "|")
    return out

def main():
    files = []
    for dp, dn, fn in os.walk(SRC):
        for f in fn:
            if f.lower().endswith(IMG_EXTS):
                files.append(os.path.join(dp, f))
    files = sorted(files)
    for p in files[:6]:
        img = imread_unicode(p)
        if img is None:
            print("ERR", p); continue
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        (px, py, pw, ph), pc, _ = panel_bbox(img)
        crop = img[py:py+ph, px:px+pw]
        fg = emoji_fg(crop, pc)
        nf = int(fg.sum()); ratio = nf / (pw*ph)
        print("=" * (Wc_line := 122))
        print(f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}  full={img.shape[1]}x{img.shape[0]}  panel=({px},{py},{pw},{ph})  panel_color={tuple(int(c) for c in pc)}  fg_px={nf} fg_ratio={ratio:.3f}")
        for ln in ascii_fg(fg):
            print(ln)

if __name__ == "__main__":
    main()
