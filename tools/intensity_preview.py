#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""灰度分级 ASCII：把图像按亮度映射成多级字符，便于观察'浅色面板内的深色表情笔画'。"""
import os, sys
import numpy as np
import cv2

SRC = r"E:\表情包大全\简笔画表情收集"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")
RAMP = " .:-=+*#%@"  # 10 级：暗->亮

def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)

def main():
    files = []
    for dp, dn, fn in os.walk(SRC):
        for f in fn:
            if f.lower().endswith(IMG_EXTS):
                files.append(os.path.join(dp, f))
    files = sorted(files)
    # 只跑前若干张代表图
    want = files[:8]
    for p in want:
        img = imread_unicode(p)
        if img is None:
            print("ERR", p); continue
        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        h, w = gray.shape
        Wc = 100
        Hc = max(10, int(Wc * h / w * 0.5))
        small = cv2.resize(gray, (Wc, Hc), interpolation=cv2.INTER_AREA)
        # 统计明暗
        print("=" * 78)
        print(f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}  {w}x{h}  gray mean={small.mean():.1f} min={small.min()} max={small.max()}")
        for y in range(Hc):
            row = ""
            for x in range(Wc):
                v = small[y, x]
                idx = int(v / 255 * 9)
                row += RAMP[idx]
            print("|" + row + "|")

if __name__ == "__main__":
    main()
