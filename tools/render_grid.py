#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os, sys, glob
sys.path.insert(0, "tools")
from expression_splitter import imread_unicode, detect_panel, extract_fg, segment_grid, _find_gutters
import numpy as np, cv2

root = "E:/表情包大全/简笔画表情收集"
targets = [("2","1c2c2b2d70fb3c3f410b407fd6cb3bc3"),
           ("4","3de57d346e8357155b575bc193eb"),
           ("1","073a95f44b0573eb4e529ec4a972a587"),
           ("6","14a0ae05339804785120fbfee8da")]
TH = 56  # target height
for d,k in targets:
    fs = glob.glob(os.path.join(root,d,k+"*"))[0]
    img = imread_unicode(fs)
    (px,py,pw,ph),pc = detect_panel(img)
    crop = img[py:py+ph,px:px+pw]
    fg = extract_fg(crop, pc)
    cells, nc, nr, info = segment_grid(fg)
    fct = max(1, ph//TH); W = max(1, pw//fct); H = ph//fct
    sm = cv2.resize((fg>0).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)
    colp = fg.sum(0).astype(np.float32); colp/=(colp.max()+1e-6)
    rowp = fg.sum(1).astype(np.float32); rowp/=(rowp.max()+1e-6)
    cg,_=_find_gutters(colp,pw,None,6); rg,_=_find_gutters(rowp,ph,None,6)
    cx_d=[int(x*W/pw) for x,_ in cg]; cy_d=[int(y*H/ph) for y,_ in rg]
    print(f"\n##### DIR {d} {k[:16]} panel={pw}x{ph} cells={len(cells)} cg={nc} rg={nr}")
    hdr=[" "]*W
    for c in cx_d:
        if 0<=c<W: hdr[c]="^"
    print("  "+"".join(hdr))
    for r in range(H):
        line=list("#" if sm[r,c] else " " for c in range(W))
        for c in cx_d:
            if 0<=c<W: line[c]="|"
        if r in cy_d:
            print("  "+"="*(W))
        else:
            print("  "+"".join(line))
