#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把实际切出的表情 PNG 渲染成 ASCII，确认是"完整表情"而非五官碎片。
用法: python tools/verify_outputs.py --output <batch_outputs> --per-dir 2 --limit 3
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2

def render_png(path, W=44):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        # 用 alpha 当 mask（透明=背景）
        mask = (img[:, :, 3] > 40)
        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
        fg = (mask & (gray < 200)).astype(np.uint8)
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        fg = (gray < 200).astype(np.uint8)
    h, w = fg.shape
    fct = max(1, w // W)
    H = max(1, h // fct)
    sm = cv2.resize(fg, (W, H), interpolation=cv2.INTER_NEAREST)
    return ["".join("#" if v else " " for v in row) for row in sm]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--per-dir", type=int, default=2)
    ap.add_argument("--limit", type=int, default=4)
    args = ap.parse_args()
    root = args.output
    for d in sorted(os.listdir(root)):
        dd = os.path.join(root, d)
        if not os.path.isdir(dd):
            continue
        print(f"\n========== DIR {d} ==========")
        shown = 0
        for imgdir in sorted(os.listdir(dd)):
            wd = os.path.join(dd, imgdir, "white")
            if not os.path.isdir(wd):
                continue
            pngs = sorted(os.listdir(wd))[:args.limit]
            for p in pngs:
                if shown >= args.per_dir * 4:
                    break
                lines = render_png(os.path.join(wd, p))
                if not lines:
                    continue
                print(f"  -- {imgdir[:20]}/{p} ({len(lines)}x{len(lines[0])}) --")
                for ln in lines:
                    print("    " + ln)
                shown += 1
            if shown >= args.per_dir * 4:
                break

if __name__ == "__main__":
    main()
