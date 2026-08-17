#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import cv2
from expression_splitter import imread_unicode, detect_panel

FAILED = [
    r"E:/表情包大全/简笔画表情收集\5\73ab8b34042c3700ee09ae82db4f97f0.jpg",
    r"E:/表情包大全/简笔画表情收集\5\869a48e806af91f2f260633733e5c086.jpg",
    r"E:/表情包大全/简笔画表情收集\6\4919fdeac0b2e5cfb5744054cbd3649e.jpg",
]
for fp in FAILED:
    print("=" * 70)
    print("FILE:", os.path.basename(fp))
    img = imread_unicode(fp)
    (px,py,pw,ph), pc = detect_panel(img)
    crop = img[py:py+ph, px:px+pw].astype(np.int32)
    print("shape", crop.shape, "panel_color", [int(c) for c in pc])
    lum = cv2.cvtColor(crop.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    print("LUM pct: min %d p1 %d med %d p99 %d max %d" % (
        np.percentile(lum,0), np.percentile(lum,1), np.percentile(lum,50),
        np.percentile(lum,99), np.percentile(lum,100)))
    # histogram of luminance
    hist = np.histogram(lum, bins=10, range=(0,255))[0]
    print("LUM hist(0-255 in 10 bins):", hist.tolist())
    # what fraction is "ink" (dark) vs "light"?
    dark = (lum < 90).mean()*100
    light = (lum > 200).mean()*100
    print("  %%dark(<90)=%.1f  %%light(>200)=%.1f" % (dark, light))
    # sample some dark and light pixel colors
    dmask = lum < 90
    lmask = lum > 200
    if dmask.any():
        dc = crop[dmask]; print("  DARK color mean BGR:", dc.mean(0).astype(int).tolist(),
                                "n=", int(dmask.sum()))
    if lmask.any():
        lc = crop[lmask]; print("  LIGHT color mean BGR:", lc.mean(0).astype(int).tolist(),
                                "n=", int(lmask.sum()))
