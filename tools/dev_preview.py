#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""开发预览：对若干图片跑分组管线，把检测到的 bounding box 编号画在 ASCII 上，便于文本核验。"""
import os, sys, json
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from expression_splitter import imread_unicode, detect_panel, extract_fg, split_image

SRC = r"E:\表情包大全\简笔画表情收集"

def draw_ascii_with_boxes(img_path, Wc=120):
    img = imread_unicode(img_path)
    if img is None:
        return ["ERR " + img_path]
    groups, panel_bbox, pc, info = split_image(img, debug=False)
    px, py, pw, ph = panel_bbox
    crop = img[py:py+ph, px:px+pw]
    fg = extract_fg(crop, pc)
    h, w = fg.shape
    Hc = max(8, int(Wc * h / w * 0.5))
    sx = Wc / w; sy = Hc / h
    grid = [[" "]*Wc for _ in range(Hc)]
    small = cv2.resize(fg, (Wc, Hc), interpolation=cv2.INTER_AREA)
    for y in range(Hc):
        for x in range(Wc):
            if small[y, x] > 0.4:
                grid[y][x] = "#"
    # 画框
    def box(g, ch):
        x0 = int(g["x"]*sx); y0 = int(g["y"]*sy)
        x1 = int((g["x"]+g["w"])*sx); y1 = int((g["y"]+g["h"])*sy)
        x0 = max(0, min(Wc-1, x0)); x1 = max(0, min(Wc-1, x1))
        y0 = max(0, min(Hc-1, y0)); y1 = max(0, min(Hc-1, y1))
        for x in range(x0, x1+1):
            if grid[y0][x] == " ": grid[y0][x] = ch
            if grid[y1][x] == " ": grid[y1][x] = ch
        for y in range(y0, y1+1):
            if grid[y][x0] == " ": grid[y][x0] = ch
            if grid[y][x1] == " ": grid[y][x1] = ch
    for i, g in enumerate(groups, 1):
        ch = str(i % 10)
        box(g, ch)
        # 在框左上角写编号
        x0 = max(0, min(Wc-1, int(g["x"]*sx)))
        y0 = max(0, min(Hc-1, int(g["y"]*sy)))
        if 0 <= y0 < Hc and 0 <= x0 < Wc:
            grid[y0][x0] = ch
    lines = ["=" * (Wc+2)]
    lines.append(f"{os.path.basename(os.path.dirname(img_path))}/{os.path.basename(img_path)}  panel=({px},{py},{pw},{ph})  n={len(groups)}  r={info['best_radius']:.0f}  score={info['score']:.0f}")
    d = info["score_detail"]
    lines.append(f"  good={d['good']} tiny={d['tiny']} huge={d['huge']} wide={d['wide']} med_w={d['med_w']:.0f} cand={[round(c) for c in info['cand_radii']]}")
    for row in grid:
        lines.append("|" + "".join(row) + "|")
    return lines

def main():
    files = []
    for dp, dn, fn in os.walk(SRC):
        for f in fn:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
                files.append(os.path.join(dp, f))
    files = sorted(files)
    targets = files[:6]
    for p in targets:
        for ln in draw_ascii_with_boxes(p):
            print(ln)

if __name__ == "__main__":
    main()
