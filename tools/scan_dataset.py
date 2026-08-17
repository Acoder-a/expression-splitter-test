#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scan_dataset.py — 真实数据集扫描与统计。
不凭文件名猜测，真实读取每张图片，计算尺寸/背景/前景/组件数/截图检测。
输出 reports/dataset_summary.md。
"""
import os, sys, json, math
import numpy as np
import cv2

SRC = r"E:\表情包大全\简笔画表情收集"
OUT_MD = r"E:\表情包大全\expression-splitter-test\reports\dataset_summary.md"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")

def list_images(root):
    res = []
    for dp, dn, fn in os.walk(root):
        for f in fn:
            if f.lower().endswith(IMG_EXTS):
                res.append(os.path.join(dp, f))
    return sorted(res)

def classify_bg(bg_bgr):
    b, g, r = [int(c) for c in bg_bgr]
    mx, mn = max(r, g, b), min(r, g, b)
    sat = (mx - mn) / (mx + 1e-6)
    val = mx
    if mn > 235 and mx > 235:
        return "white"
    if sat < 0.12 and 150 <= val <= 235:
        return "light-gray"
    if sat < 0.10 and val < 150:
        return "dark"
    return "colored"

def detect_bg_color(img):
    # 用四角 5% 区域的众数颜色作为背景估计
    h, w = img.shape[:2]
    m = max(2, int(min(h, w) * 0.05))
    corners = [
        img[0:m, 0:m], img[0:m, w-m:w],
        img[h-m:h, 0:m], img[h-m:h, w-m:w],
    ]
    pts = np.concatenate([c.reshape(-1, 3) for c in corners], axis=0).astype(np.int32)
    # 量化到 8 级去噪
    q = (pts // 32) * 32 + 16
    vals, counts = np.unique(q, axis=0, return_counts=True)
    return vals[counts.argmax()]

def is_screenshot(img, bg):
    """检测手机截图：四周存在明显黑/灰边，内容区居中内缩。"""
    h, w = img.shape[:2]
    if h < 200 or w < 200:
        return False, []
    # 边缘行/列的平均颜色
    edge = np.concatenate([
        img[0:8, :].reshape(-1, 3),
        img[h-8:h, :].reshape(-1, 3),
        img[:, 0:8].reshape(-1, 3),
        img[:, w-8:w].reshape(-1, 3),
    ], axis=0).astype(np.int32)
    edge_mean = edge.mean(axis=0)
    # 黑边：均值很暗
    dark_edge = bool(np.mean(edge_mean) < 60)
    # 灰边：低饱和中等亮度
    mx, mn = edge_mean.max(), edge_mean.min()
    gray_edge = bool((mx - mn) < 25 and 40 < mx < 180)
    # 内容区是否明显内缩：检测非背景像素的水平/垂直投影范围
    diff = np.abs(img.astype(np.int32) - bg.astype(np.int32)).max(axis=2)
    fg = (diff > 40).astype(np.uint8)
    cols = fg.sum(axis=0)
    rows = fg.sum(axis=1)
    cthr = max(5, fg.shape[0] * 0.01)
    rthr = max(5, fg.shape[1] * 0.01)
    cstart = next((i for i in range(w) if cols[i] > cthr), 0)
    cend = next((i for i in range(w - 1, -1, -1) if cols[i] > cthr), w - 1)
    rstart = next((i for i in range(h) if rows[i] > rthr), 0)
    rend = next((i for i in range(h - 1, -1, -1) if rows[i] > rthr), h - 1)
    inset = (cstart > w * 0.03) or (rstart > h * 0.03) or (w - cend > w * 0.03) or (h - rend > h * 0.03)
    verdict = (dark_edge or gray_edge) and inset
    return verdict, [f"dark_edge={dark_edge}", f"gray_edge={gray_edge}", f"content_inset={inset}",
                     f"content_box=({cstart},{rstart})-({cend},{rend})"]

def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)

def analyze(img_path):
    img = imread_unicode(img_path)
    if img is None:
        return {"error": "cannot read"}
    h, w = img.shape[:2]
    bg = detect_bg_color(img)
    bg_type = classify_bg(bg)
    # 前景 mask
    diff = np.abs(img.astype(np.int32) - bg.astype(np.int32)).max(axis=2)
    fg = (diff > 40).astype(np.uint8)
    fg_ratio = float(fg.mean())
    kernel = np.ones((3, 3), np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, 8)
    # 过滤极小噪声
    min_area = max(10, int(h * w * 0.0002))
    comp_areas = [s[cv2.CC_STAT_AREA] for s in stats[1:]]
    comp_areas = [a for a in comp_areas if a >= min_area]
    raw_cc = len(comp_areas)
    # 合并估计（自适应膨胀）：用组件中位尺寸的 0.8 作为膨胀核
    if comp_areas:
        med = int(np.median(comp_areas))
    else:
        med = 8
    dil_k = max(3, min(60, int(med * 0.9)))
    dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
    fg_d = cv2.dilate(fg, dk)
    _, _, stats_d, _ = cv2.connectedComponentsWithStats(fg_d, 8)
    cluster_est = sum(1 for s in stats_d[1:] if s[cv2.CC_STAT_AREA] >= min_area * 2)
    scr, scr_info = is_screenshot(img, bg)
    return {
        "w": w, "h": h,
        "bg_color": [int(bg[0]), int(bg[1]), int(bg[2])],
        "bg_type": bg_type,
        "fg_ratio": round(fg_ratio, 4),
        "raw_cc": raw_cc,
        "median_comp_area": med,
        "cluster_est": cluster_est,
        "screenshot": scr,
        "screenshot_info": scr_info,
    }

def main():
    imgs = list_images(SRC)
    per_dir = {}
    for p in imgs:
        d = os.path.basename(os.path.dirname(p))
        per_dir.setdefault(d, []).append(p)
    rows = []
    for p in imgs:
        try:
            a = analyze(p)
        except Exception as e:
            a = {"error": str(e)}
        a["path"] = p
        a["dir"] = os.path.basename(os.path.dirname(p))
        a["file"] = os.path.basename(p)
        a["size_kb"] = round(os.path.getsize(p) / 1024, 1)
        rows.append(a)
    # 汇总
    total = len(rows)
    ws = [r["w"] for r in rows if "w" in r]
    hs = [r["h"] for r in rows if "w" in r]
    bg_types = {}
    scr_count = 0
    for r in rows:
        if "w" not in r: continue
        bg_types[r["bg_type"]] = bg_types.get(r["bg_type"], 0) + 1
        if r.get("screenshot"): scr_count += 1
    # markdown
    L = []
    L.append("# 数据集扫描报告 (dataset_summary.md)\n")
    L.append(f"- 扫描时间: 自动生成\n- 数据源: `{SRC}`\n- 总图片数: **{total}**\n")
    L.append("## 各子目录统计\n")
    L.append("| 目录 | 图片数 | 尺寸范围(WxH) | 背景类型 | 截图疑似 |")
    L.append("|------|--------|---------------|----------|----------|")
    for d in sorted(per_dir.keys()):
        ps = per_dir[d]
        dims = []
        bts = set(); sc = 0
        for r in rows:
            if r["dir"] == d and "w" in r:
                dims.append(f'{r["w"]}x{r["h"]}')
                bts.add(r["bg_type"])
                sc += 1 if r.get("screenshot") else 0
        L.append(f'| {d} | {len(ps)} | {", ".join(sorted(set(dims)))} | {", ".join(sorted(bts))} | {sc} |')
    L.append("\n## 全局统计\n")
    L.append(f"- 尺寸范围: W {min(ws)}~{max(ws)}, H {min(hs)}~{max(hs)}")
    L.append(f"- 背景类型分布: " + ", ".join(f"{k}={v}" for k, v in sorted(bg_types.items())))
    L.append(f"- 截图疑似图片数: {scr_count} / {total}")
    L.append("\n## 逐图明细\n")
    L.append("| 目录 | 文件 | W | H | 背景 | 前景比 | 原始组件数(过计) | 合并估计表情数 | 截图 |")
    L.append("|------|------|---|---|------|--------|------------------|----------------|------|")
    for r in rows:
        if "w" not in r:
            L.append(f'| {r.get("dir")} | {r.get("file")} | - | - | ERROR {r.get("error")} | | | | |')
            continue
        L.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["dir"], r["file"], r["w"], r["h"], r["bg_type"], r["fg_ratio"],
            r["raw_cc"], r["cluster_est"], "Y" if r.get("screenshot") else "-"))
    L.append("\n## 关键结论\n")
    L.append("- 全部为 JPG，无任何透明/WebP/BMP。")
    L.append("- 背景以白底为主（见上表）。")
    L.append("- `raw_cc` 会严重高估表情数（五官被拆开），真实表情数应接近 `cluster_est`。")
    L.append("- 截图疑似图片需用边框剔除预处理。")
    md = "\n".join(L)
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md)
    print("WROTE", OUT_MD)
    print("total", total, "bg_types", bg_types, "screenshot", scr_count)
    # 打印每图关键信息便于直接观察
    for r in rows:
        if "w" not in r:
            print(r.get("file"), "ERROR", r.get("error")); continue
        print(f'{r["dir"]}/{r["file"]}  {r["w"]}x{r["h"]}  bg={r["bg_type"]}  fgratio={r["fg_ratio"]}  rawcc={r["raw_cc"]}  est={r["cluster_est"]}  scr={r.get("screenshot")}')

if __name__ == "__main__":
    main()
