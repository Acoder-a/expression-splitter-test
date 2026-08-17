#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
表情合集批处理切割 (batch_split.py)
=====================================
用法:
  python batch_split.py INPUT --output OUTPUT [--no-transparent] [--limit N]

  INPUT : 数据集根目录（递归扫描 jpg/jpeg/png/webp/bmp）
  OUTPUT: 输出根目录

输出结构 (OUTPUT/<子目录>/<原图名>/):
  white/        expression_0001.png ...   (保留原始背景)
  transparent/  expression_0001.png ...   (背景转透明, RGBA)
  preview.jpg                             (原图上画框+编号)
  preview.txt                             (ASCII 核验, 供无 GUI 调试)
  metadata.json                           (检测元数据)

特性: 自适应参数搜索 + 启发式评分 + 容错(失败写入 reports/failed_images.txt)
"""
import os, sys, json, argparse, traceback, shutil
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from expression_splitter import (imread_unicode, split_image, crop_expression,
                                 extract_fg, color_diff, detect_panel, imwrite_unicode)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")

def json_safe(value):
    """Convert NumPy/OpenCV scalar and container types into JSON-native values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value

def make_preview_txt(img, groups, panel_bbox, info, Wc=120):
    px, py, pw, ph = panel_bbox
    crop = img[py:py+ph, px:px+pw]
    fg = extract_fg(crop, np.array(info["panel_color"]))
    h, w = fg.shape
    Hc = max(8, int(Wc * h / w * 0.5))
    sx, sy = Wc / w, Hc / h
    grid = [[" "] * Wc for _ in range(Hc)]
    small = cv2.resize(fg, (Wc, Hc), interpolation=cv2.INTER_AREA)
    for y in range(Hc):
        for x in range(Wc):
            if small[y, x] > 0.4:
                grid[y][x] = "#"
    def box(g, ch):
        x0 = max(0, min(Wc-1, int(g["x"]*sx))); x1 = max(0, min(Wc-1, int((g["x"]+g["w"])*sx)))
        y0 = max(0, min(Hc-1, int(g["y"]*sy))); y1 = max(0, min(Hc-1, int((g["y"]+g["h"])*sy)))
        for x in range(x0, x1+1):
            if grid[y0][x] == " ": grid[y0][x] = ch
            if grid[y1][x] == " ": grid[y1][x] = ch
        for y in range(y0, y1+1):
            if grid[y][x0] == " ": grid[y][x0] = ch
            if grid[y][x1] == " ": grid[y][x1] = ch
    for i, g in enumerate(groups, 1):
        box(g, str(i % 10))
        x0 = max(0, min(Wc-1, int(g["x"]*sx))); y0 = max(0, min(Hc-1, int(g["y"]*sy)))
        if 0 <= y0 < Hc and 0 <= x0 < Wc:
            grid[y0][x0] = str(i % 10)
    lines = ["=" * (Wc+2),
             f"n={len(groups)} r={info.get('best_radius',0):.0f} method={info.get('method','?')} panel=({px},{py},{pw},{ph})",
             f"detail={info.get('score_detail', info.get('grid', {}))}"]
    for row in grid:
        lines.append("|" + "".join(row) + "|")
    return "\n".join(lines)

def process_file(img_path, out_root, do_transparent=True):
    img = imread_unicode(img_path)
    if img is None:
        raise RuntimeError("无法解码图片")
    H, W = img.shape[:2]
    groups, panel_bbox, pc, info = split_image(img, debug=False)
    if not groups:
        raise RuntimeError("未检测到任何表情")
    px, py, pw, ph = panel_bbox
    # 输出目录：<OUTPUT>/<原图名不带扩展>/
    d = os.path.dirname(img_path)
    sub = os.path.basename(d)
    stem = os.path.splitext(os.path.basename(img_path))[0]
    out_dir = os.path.join(out_root, stem)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    original_ext = os.path.splitext(img_path)[1].lower() or ".jpg"
    original_output = "0" + original_ext
    shutil.copy2(img_path, os.path.join(out_dir, original_output))

    expressions = []
    for i, g in enumerate(groups, 1):
        gid = str(i)
        # 白底输出：从原图裁切（含原始背景）
        white_img = crop_expression(img, panel_bbox, g, transparent=False)
        white_path = os.path.join(out_dir, gid + ".png")
        imwrite_unicode(white_path, white_img)
        # 全局坐标（用于 metadata/preview）
        gx = px + g["x"]; gy = py + g["y"]
        expressions.append({
            "id": i, "x": int(gx), "y": int(gy),
            "width": int(g["w"]), "height": int(g["h"]),
            "output": gid + ".png",
        })

    # preview.jpg（原图上画框+编号）
    preview = img.copy()
    for i, g in enumerate(groups, 1):
        x0, y0, ww, hh = px + g["x"], py + g["y"], g["w"], g["h"]
        cv2.rectangle(preview, (x0, y0), (x0+ww, y0+hh), (0, 0, 255), max(2, int(ww*0.012)))
        cv2.putText(preview, str(i), (x0+4, y0+max(16, int(hh*0.12))),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.4, ww/300), (0, 0, 255), 2)
    preview_path = os.path.join(out_dir, "preview.jpg")
    imwrite_unicode(preview_path, preview)

    # preview.txt (ASCII)
    txt = make_preview_txt(img, groups, panel_bbox, info)
    with open(os.path.join(out_dir, "preview.txt"), "w", encoding="utf-8") as f:
        f.write(txt)

    # metadata.json
    meta = {
        "source": img_path,
        "original_output": original_output,
        "image_width": int(W), "image_height": int(H),
        "expression_count": len(expressions),
        "expressions": expressions,
        "algorithm": {
            "method": "panel_detect + fg_extract + grid_projection_split (+dilation_fallback) + tight_crop",
            "selection": info.get("method", "?"),
            "best_radius": info.get("best_radius", 0),
            "score_detail": info.get("score_detail", info.get("grid", {})),
            "candidate_radii": info.get("cand_radii", []),
            "panel": list(panel_bbox),
            "panel_color": info["panel_color"],
        },
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(json_safe(meta), f, ensure_ascii=False, indent=2)
    return len(expressions), out_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--output", required=True)
    ap.add_argument("--no-transparent", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_root = os.path.abspath(args.output)
    os.makedirs(out_root, exist_ok=True)
    # 失败日志固定写入项目 reports/ 目录
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    reports_dir = os.path.join(proj_root, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    failed_path = os.path.join(reports_dir, "failed_images.txt")

    # 收集文件
    files = []
    for dp, dn, fn in os.walk(args.input):
        for f in fn:
            if f.lower().endswith(IMG_EXTS):
                files.append(os.path.join(dp, f))
    files = sorted(files)
    if args.limit:
        files = files[:args.limit]

    total = len(files); ok = 0; fail = 0; expr_total = 0
    per_dir = {}
    with open(failed_path, "w", encoding="utf-8") as ff:
        for idx, p in enumerate(files, 1):
            sub = os.path.basename(os.path.dirname(p))
            try:
                n_expr, odir = process_file(p, out_root, do_transparent=not args.no_transparent)
                ok += 1; expr_total += n_expr
                per_dir[sub] = per_dir.get(sub, 0) + n_expr
                print(f"[{idx}/{total}] OK  {sub}/{os.path.basename(p)} -> {n_expr} expressions  ({odir})")
            except Exception as e:
                fail += 1
                msg = f"{p}\t{type(e).__name__}: {e}"
                ff.write(msg + "\n")
                print(f"[{idx}/{total}] FAIL {sub}/{os.path.basename(p)} -> {e}")

    # 统计报告
    summary = {"total": total, "ok": ok, "fail": fail, "expressions": expr_total,
               "per_dir": per_dir}
    with open(os.path.join(out_root, "batch_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n==== 批处理完成 ====")
    print(f"原始图片总数: {total}")
    print(f"成功处理: {ok}  失败: {fail}")
    print(f"总共提取完整表情: {expr_total}")
    print("分目录统计:")
    for k, v in sorted(per_dir.items()):
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
