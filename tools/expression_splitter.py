#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
完整表情分组核心模块 (expression_splitter)
===========================================
思路（基于 spritesheet-parser 的 blob/distance 合并 + 表情空间先验）：
  1. 面板定位：用中心区域中位数色定位浅色内容面板，裁掉手机黑边/状态栏。
  2. 前景提取：在面板内提取"与面板色差异大"的像素（含深色与彩色笔画）。
  3. 表情分组：连通分量 -> 自适应形态学膨胀 -> 再连通 -> 候选多组参数 -> 启发式评分选最优 -> 过宽框自动纵向切分。
  4. 输出：原图裁切（白底）+ 透明背景（保守）。

所有函数均为纯 OpenCV/NumPy，不依赖 GUI。
"""
import os
import numpy as np
import cv2
from sklearn.cluster import KMeans

# ----------------------------- 工具 -----------------------------
def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img

def color_diff(img, color):
    """逐像素与参考色的最大通道差 (H,W)。"""
    return np.abs(img.astype(np.int32) - np.array(color, dtype=np.int32)).max(axis=2)

def _quantize(img, k=5, max_samples=30000):
    """用 KMeans 把图像颜色量化为 k 个聚类。返回 (labels HxW, centers kx3 float32)。"""
    h, w = img.shape[:2]
    pixels = img.reshape(-1, 3).astype(np.float32)
    sample = pixels
    if len(pixels) > max_samples:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(pixels), max_samples, replace=False)
        sample = pixels[idx]
    km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    km.fit(sample)
    labels = km.predict(pixels).reshape(h, w)
    centers = km.cluster_centers_.astype(np.float32)
    return labels, centers

def imwrite_unicode(path, img):
    """OpenCV 在 Windows 下无法直接写非 ASCII 路径，改用 imencode + 字节落盘。"""
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        ext = ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True

# ----------------------------- 面板定位 -----------------------------
def detect_panel(img, T_panel=40):
    """返回 (x,y,w,h) 面板 bbox 与代表背景色的 panel_color。
    思路：KMeans 颜色量化 -> 找包含图像中心的最大连通域 -> 该域即为面板背景。
    可自适应黑底/白底/灰底/彩色底等任意背景。"""
    h, w = img.shape[:2]
    labels, centers = _quantize(img, k=5)
    cx, cy = w // 2, h // 2

    best_center = None; best_center_area = 0
    best_any = None; best_any_area = 0
    for c in range(len(centers)):
        mask = (labels == c).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            continue
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            x = stats[i, cv2.CC_STAT_LEFT]; bw = stats[i, cv2.CC_STAT_WIDTH]
            y = stats[i, cv2.CC_STAT_TOP]; bh = stats[i, cv2.CC_STAT_HEIGHT]
            if area > best_any_area:
                best_any_area = area; best_any = (c, i, x, y, bw, bh)
            if x <= cx < x + bw and y <= cy < y + bh and area > best_center_area:
                best_center_area = area; best_center = (c, i, x, y, bw, bh)

    chosen = best_center if best_center is not None else best_any
    if chosen is None:
        return (0, 0, w, h), np.median(img.reshape(-1, 3), axis=0).astype(np.int32)

    c, _, x, y, bw, bh = chosen
    # 轻微内缩，避免把面板边缘的强阴影/边框算进来
    pad = max(2, int(0.005 * min(bw, bh)))
    x = min(w - 1, x + pad); y = min(h - 1, y + pad)
    bw = max(1, bw - 2 * pad); bh = max(1, bh - 2 * pad)
    return (x, y, bw, bh), centers[c].astype(np.int32)

# ----------------------------- 前景提取 -----------------------------
def extract_fg(crop, panel_color, T_fg=40, open_k=2):
    """前景 = 与背景色（panel_color）所属聚类差异大的像素。
    先在面板内做颜色量化，把与 panel_color 相近的聚类都视作背景，
    其余聚类（及距背景聚类足够远的渐变像素）作为前景。"""
    labels, centers = _quantize(crop, k=5)
    # 背景聚类：与 panel_color 颜色相近的聚类
    diff_to_panel = np.abs(centers - np.array(panel_color, dtype=np.float32)).max(axis=1)
    bg_idx = np.where(diff_to_panel < T_fg)[0]
    if len(bg_idx) == 0:
        bg_idx = np.array([int(np.argmin(diff_to_panel))])

    # 每个像素到最近背景聚类中心的距离
    bg_centers = centers[bg_idx]
    # vectorized: (H,W,1,3) - (1,1,B,3)
    d = np.linalg.norm(crop[:, :, None, :].astype(np.float32) - bg_centers[None, None, :, :], axis=3)
    dist = d.min(axis=2)
    fg = (dist > T_fg).astype(np.uint8)

    if open_k > 0:
        k = np.ones((open_k, open_k), np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    return fg

# ----------------------------- 连通分量 -----------------------------
def components(fg, min_area):
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, 8)
    comps = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT]); y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH]); h = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[i, 0]); cy = float(centroids[i, 1])
        comps.append({"x": x, "y": y, "w": w, "h": h, "area": int(a), "cx": cx, "cy": cy})
    return comps

# ----------------------------- 分组（膨胀+CCL） -----------------------------
def group_by_dilation(fg, radius):
    """膨胀后连通 -> 返回 list of bbox dict。"""
    r = max(1, int(round(radius)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
    dilated = cv2.dilate(fg, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, 8)
    groups = []
    for i in range(1, n):
        x = int(stats[i, cv2.CC_STAT_LEFT]); y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH]); h = int(stats[i, cv2.CC_STAT_HEIGHT])
        groups.append({"x": x, "y": y, "w": w, "h": h})
    return groups

# ----------------------------- 网格投影分割（sticker-sheet） -----------------------------
def _adaptive_thr(prof):
    """基于投影上半数密度的自适应 gutter 阈值。"""
    p = np.sort(prof)
    # 上 50% 的中位数 ~= 典型"有内容"密度
    upper = p[len(p) // 2:]
    if len(upper) == 0:
        return 0.1
    level = float(np.median(upper))
    return float(np.clip(0.45 * level, 0.08, 0.35))

def _find_gutters(prof, total, thr=None, min_gutter=6, edge=4):
    """prof: 归一化到 [0,1] 的投影。返回 gutter 段列表 (a,b)。"""
    if thr is None:
        thr = _adaptive_thr(prof)
    gut = prof < thr
    segs = []; s = None
    for i, v in enumerate(gut):
        if v and s is None:
            s = i
        elif not v and s is not None:
            segs.append((s, i)); s = None
    if s is not None:
        segs.append((s, total))
    segs = [(a, b) for a, b in segs if b - a >= min_gutter]
    segs = [(a, b) for a, b in segs if a > edge and b < total - edge]
    return segs, thr

def _content_bands(gutters, total, edge=2):
    """由空带(gutters)反推内容带（相邻空带之间）。"""
    cuts = [0] + [((a + b) // 2) for a, b in gutters] + [total]
    bands = []
    for i in range(len(cuts) - 1):
        y0, y1 = cuts[i], cuts[i + 1]
        if y1 - y0 >= max(6, total * 0.02):
            bands.append((y0, y1))
    return bands

def _select_spaced_gutters(gutters, total, min_spacing, edge_margin):
    """从候选空带中选出间距足够大的切线，忽略脸内部的小空白缝。"""
    selected = []
    for a, b in gutters:
        c = (a + b) // 2
        width = b - a
        if c <= edge_margin or c >= total - edge_margin:
            continue
        if selected and c - selected[-1][2] < min_spacing:
            # 同一局部区域里保留更宽的空带，通常更像真实行/列间隔。
            if width > selected[-1][3]:
                selected[-1] = (a, b, c, width)
            continue
        selected.append((a, b, c, width))
    return [(a, b) for a, b, _, _ in selected]

def segment_dense_grid(fg, min_gutter=5):
    """密集表情合集分割。

    对白底/浅底的密集脸谱图，脸内部五官之间有大量空白，逐行列投影会把眼睛、
    嘴巴切碎。这个分支先用全局列投影找稳定大列，再按列宽约束筛选稀疏行缝。
    """
    h, w = fg.shape
    colp = fg.sum(0).astype(np.float32); colp /= (colp.max() + 1e-6)
    rowp = fg.sum(1).astype(np.float32); rowp /= (rowp.max() + 1e-6)

    best = None
    for thr in (0.08, 0.10, 0.12, 0.15, 0.18, 0.20):
        cg, _ = _find_gutters(colp, w, thr, min_gutter=max(min_gutter, int(w * 0.004)))
        if not (2 <= len(cg) <= 12):
            continue
        xbands = _content_bands(cg, w)
        if len(xbands) < 3:
            continue
        col_ws = np.array([b - a for a, b in xbands], dtype=np.float32)
        med_col = float(np.median(col_ws))
        if med_col <= 0:
            continue
        col_cv = float(np.std(col_ws) / (med_col + 1e-6))
        if col_cv > 0.45:
            continue

        rg_all, _ = _find_gutters(rowp, h, thr, min_gutter=max(min_gutter, int(h * 0.003)))
        rg = _select_spaced_gutters(
            rg_all, h,
            min_spacing=max(30, 0.58 * med_col),
            edge_margin=max(8, 0.35 * med_col),
        )
        ybands = _content_bands(rg, h)
        if len(ybands) < 3:
            continue
        row_hs = np.array([b - a for a, b in ybands], dtype=np.float32)
        med_row = float(np.median(row_hs))
        row_cv = float(np.std(row_hs) / (med_row + 1e-6))

        cells = []
        valid = 0
        tiny = 0
        for y0, y1 in ybands:
            for x0, x1 in xbands:
                c = {"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0)}
                sub = fg[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]]
                if sub.sum() == 0:
                    continue
                valid += 1
                ys, xs = np.where(sub > 0)
                if len(xs) and (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1) < 0.18 * med_col * med_row:
                    tiny += 1
                cells.append(c)
        if valid < 3:
            continue

        grid_reg = col_cv + row_cv
        tiny_penalty = tiny / max(1, valid)
        score = valid * 4 - grid_reg * 12 - tiny_penalty * 20
        candidate = (score, cells, {
            "n_rows": len(ybands),
            "n_cols": len(xbands),
            "n_col_gutters": len(cg),
            "n_row_gutters": len(rg),
            "thr": thr,
            "col_cv": col_cv,
            "row_cv": row_cv,
            "valid_cells": valid,
            "tiny_cells": tiny,
        })
        if best is None or candidate[0] > best[0]:
            best = candidate

    if best is None:
        return [], {"reason": "no_dense_grid"}
    return best[1], best[2]

def segment_loose_grid(fg, min_gutter=8):
    """宽松网格分割。

    用于五官散件组成的表情图：同一表情内的眉眼口腮红可能互不连通，
    且列宽不完全一致。这里找的是大间距的版面单元，不追求规则等宽。
    """
    h, w = fg.shape
    colp = fg.sum(0).astype(np.float32); colp /= (colp.max() + 1e-6)
    rowp = fg.sum(1).astype(np.float32); rowp /= (rowp.max() + 1e-6)

    best = None
    for cthr in (0.02, 0.04, 0.06, 0.08, 0.10):
        cg_all, _ = _find_gutters(colp, w, cthr, min_gutter=max(min_gutter, int(w * 0.008)))
        cg_all = [(a, b) for a, b in cg_all if a > 0.06 * w and b < 0.94 * w]
        cg = _select_spaced_gutters(
            cg_all, w,
            min_spacing=max(80, 0.10 * w),
            edge_margin=max(20, 0.05 * w),
        )
        xbands = _content_bands(cg, w)
        if not (4 <= len(xbands) <= 8):
            continue

        for rthr in (0.02, 0.04, 0.06, 0.08, 0.10, 0.15):
            rg_all, _ = _find_gutters(rowp, h, rthr, min_gutter=max(min_gutter, int(h * 0.006)))
            rg_all = [(a, b) for a, b in rg_all if a > 0.06 * h and b < 0.94 * h]
            rg = _select_spaced_gutters(
                rg_all, h,
                min_spacing=max(110, 0.075 * h),
                edge_margin=max(30, 0.05 * h),
            )
            ybands = _content_bands(rg, h)
            if not (5 <= len(ybands) <= 14):
                continue

            cells = []
            valid = 0
            tiny = 0
            for y0, y1 in ybands:
                for x0, x1 in xbands:
                    c = {"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0)}
                    sub = fg[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]]
                    count = int(sub.sum())
                    if count < max(12, 0.001 * c["w"] * c["h"]):
                        continue
                    valid += 1
                    ys, xs = np.where(sub > 0)
                    if len(xs):
                        bw = int(xs.max() - xs.min() + 1)
                        bh = int(ys.max() - ys.min() + 1)
                        if bw * bh < 0.08 * c["w"] * c["h"]:
                            tiny += 1
                    cells.append(c)
            if valid < 20:
                continue

            col_ws = np.array([b - a for a, b in xbands], dtype=np.float32)
            row_hs = np.array([b - a for a, b in ybands], dtype=np.float32)
            col_cv = float(np.std(col_ws) / (np.median(col_ws) + 1e-6))
            row_cv = float(np.std(row_hs) / (np.median(row_hs) + 1e-6))
            tiny_ratio = tiny / max(1, valid)
            # 宽松网格允许列宽变化，但惩罚过多小碎块。
            score = valid * 3 - tiny_ratio * 40 - row_cv * 10 - col_cv * 6
            candidate = (score, cells, {
                "n_rows": len(ybands),
                "n_cols": len(xbands),
                "n_col_gutters": len(cg),
                "n_row_gutters": len(rg),
                "thr_col": cthr,
                "thr_row": rthr,
                "col_cv": col_cv,
                "row_cv": row_cv,
                "valid_cells": valid,
                "tiny_cells": tiny,
            })
            if best is None or candidate[0] > best[0]:
                best = candidate

    if best is None:
        return [], {"reason": "no_loose_grid"}
    return best[1], best[2]

def _merge_cells_pairwise(cells, info):
    """把宽松网格中的相邻两列合成一个表情单元。"""
    n_cols = int(info.get("n_cols", 0))
    n_rows = int(info.get("n_rows", 0))
    if n_cols < 6 or n_cols % 2 != 0 or n_rows < 3:
        return cells, info

    rows = {}
    for c in cells:
        rows.setdefault(c["y"], []).append(c)

    merged = []
    for y in sorted(rows):
        row = sorted(rows[y], key=lambda c: c["x"])
        if len(row) != n_cols:
            return cells, info
        for i in range(0, len(row), 2):
            a, b = row[i], row[i + 1]
            x0 = min(a["x"], b["x"])
            y0 = min(a["y"], b["y"])
            x1 = max(a["x"] + a["w"], b["x"] + b["w"])
            y1 = max(a["y"] + a["h"], b["y"] + b["h"])
            merged.append({"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0)})

    out_info = dict(info)
    out_info["paired_cols"] = True
    out_info["n_cols"] = n_cols // 2
    out_info["valid_cells"] = len(merged)
    return merged, out_info

def segment_rows_then_cols(fg, min_gutter=5):
    """先按行空带切出内容行，再在每行带内做列投影找表情缝隙。
    适合表情在行内紧贴、但相邻表情间有背景缝隙的合集大图。
    返回 (cells, info)。"""
    h, w = fg.shape
    rowp = fg.sum(1).astype(np.float32); rowp /= (rowp.max() + 1e-6)
    rsegs, tr = _find_gutters(rowp, h, None, min_gutter)
    bands = _content_bands(rsegs, h)
    cells = []
    n_cg_total = 0
    for (y0, y1) in bands:
        band = fg[y0:y1, :]
        colp = band.sum(0).astype(np.float32); colp /= (colp.max() + 1e-6)
        csegs, tc = _find_gutters(colp, w, None, min_gutter)
        n_cg_total += len(csegs)
        xcuts = [0] + [((a + b) // 2) for a, b in csegs] + [w]
        for x0, x1 in zip(xcuts[:-1], xcuts[1:]):
            cells.append({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0})
    info = {"n_rows": len(bands), "n_col_gutters": n_cg_total,
            "thr_row": tr, "thr_col": None}
    return cells, info

def segment_grid(fg, min_gutter=6):
    """基于前景投影找行列 gutter，切成网格格子（面板局部坐标）。
    返回 (cells, n_col_gutters, n_row_gutters, info)。"""
    h, w = fg.shape
    colp = fg.sum(0).astype(np.float32); colp /= (colp.max() + 1e-6)
    rowp = fg.sum(1).astype(np.float32); rowp /= (rowp.max() + 1e-6)
    cg, tc = _find_gutters(colp, w, None, min_gutter)
    rg, tr = _find_gutters(rowp, h, None, min_gutter)
    xcuts = [0] + [(a + b) // 2 for a, b in cg] + [w]
    ycuts = [0] + [(a + b) // 2 for a, b in rg] + [h]
    cells = []
    for y0, y1 in zip(ycuts[:-1], ycuts[1:]):
        for x0, x1 in zip(xcuts[:-1], xcuts[1:]):
            cells.append({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0})
    info = {"n_col_gutters": len(cg), "n_row_gutters": len(rg),
            "thr_col": tc, "thr_row": tr}
    return cells, len(cg), len(rg), info

def _tight_crop_group(fg, g, pw, ph, pad_ratio=0.10, min_side_ratio=0.03, clamp_to_group=False):
    """把一个 bbox 紧致裁到前景并加 padding；返回 None 表示空/无效。"""
    sub = fg[g["y"]:g["y"] + g["h"], g["x"]:g["x"] + g["w"]]
    ys, xs = np.where(sub > 0)
    if len(xs) == 0:
        return None
    tx = g["x"] + int(xs.min()); ty = g["y"] + int(ys.min())
    tw = int(xs.max() - xs.min() + 1); th = int(ys.max() - ys.min() + 1)
    fill = len(xs) / max(1, tw * th)
    if fill < 0.04:
        return None
    min_side = min_side_ratio * min(pw, ph)
    if min(tw, th) < min_side:
        return None
    pad_x = int(tw * pad_ratio); pad_y = int(th * pad_ratio)
    x0 = tx - pad_x; y0 = ty - pad_y
    x1 = tx + tw + pad_x; y1 = ty + th + pad_y
    if clamp_to_group:
        x0 = max(g["x"], x0); y0 = max(g["y"], y0)
        x1 = min(g["x"] + g["w"], x1); y1 = min(g["y"] + g["h"], y1)
    else:
        x0 = max(0, x0); y0 = max(0, y0)
        x1 = min(pw, x1); y1 = min(ph, y1)
    return {"x": int(x0), "y": int(y0), "w": int(max(1, x1 - x0)), "h": int(max(1, y1 - y0))}

# ----------------------------- 自适应参数估计 -----------------------------
def estimate_spacing(comps, panel_w, panel_h):
    """基于组件中心估计表情间距（候选膨胀半径）。"""
    if len(comps) < 2:
        return [8, 12, 18, 25]
    # 水平相邻中心距的中位数（按行分桶）
    ys = np.array([c["cy"] for c in comps])
    xs = np.array([c["cx"] for c in comps])
    # 简单：把所有组件中心做行聚类（y 接近为同行）
    order = np.argsort(ys)
    rows = []
    cur = [order[0]]
    for idx in order[1:]:
        if ys[idx] - ys[cur[-1]] < max(20, panel_h*0.05):
            cur.append(idx)
        else:
            rows.append(cur); cur = [idx]
    rows.append(cur)
    gaps = []
    for r in rows:
        rx = sorted(xs[r])
        for a, b in zip(rx[:-1], rx[1:]):
            gaps.append(b - a)
    if not gaps:
        # 退化：用组件平均尺寸
        med = np.median([max(c["w"], c["h"]) for c in comps])
        return [med*0.3, med*0.5, med*0.7, med]
    gmed = float(np.median(gaps))
    # 膨胀半径候选：小于间隙的一半，避免桥接相邻表情
    cands = [gmed*0.25, gmed*0.4, gmed*0.55, gmed*0.7]
    return [max(4.0, c) for c in cands]

# ----------------------------- 评分 -----------------------------
def score_groups(groups, panel_w, panel_h):
    if not groups:
        return -1e9, {}
    ws = np.array([g["w"] for g in groups])
    hs = np.array([g["h"] for g in groups])
    areas = ws * hs
    aspects = np.maximum(ws, hs) / np.maximum(1, np.minimum(ws, hs))
    med_w = float(np.median(ws)); med_h = float(np.median(hs))
    # 合理的表情尺寸范围（相对面板）
    min_side = 0.03 * min(panel_w, panel_h)   # 太小=五官碎片
    max_side = 0.6 * max(panel_w, panel_h)    # 太大=合并过度
    good = 0; tiny = 0; huge = 0; wide = 0
    for g, w, h, a, asp in zip(groups, ws, hs, areas, aspects):
        if min(w, h) < min_side or max(w, h) > max_side or asp > 3.0:
            if min(w, h) < min_side:
                tiny += 1
            else:
                huge += 1
            continue
        good += 1
        if w > 1.8 * med_w and med_w > 0:   # 明显比正常宽 -> 可能是两个合并
            wide += 1
    # 评分：奖励合理表情数，惩罚碎片/过大/过宽
    score = good * 10 - tiny * 6 - huge * 8 - wide * 12
    # 一致性：尺寸方差小更好（同一套表情大小接近）
    if good > 0:
        cv = (np.std(ws) + np.std(hs)) / (med_w + med_h + 1e-6)
        score -= cv * 5
    return float(score), {"good": good, "tiny": tiny, "huge": huge, "wide": wide,
                          "n": len(groups), "med_w": med_w, "med_h": med_h, "med_h_set": True}

# ----------------------------- 过宽切分 -----------------------------
def _split_on_gutter(g, fg, axis, med):
    """axis='w' 纵向空列切分；axis='h' 横向空行切分。med 为正常尺寸用于判断是否过宽/过高。"""
    if axis == 'w' and g["w"] <= 1.6 * med:
        return [g]
    if axis == 'h' and g["h"] <= 1.6 * med:
        return [g]
    sub = fg[g["y"]:g["y"]+g["h"], g["x"]:g["x"]+g["w"]]
    if axis == 'w':
        proj = sub.sum(axis=0); th = max(1, proj.max() * 0.08); minlen = max(4, g["w"]*0.04)
    else:
        proj = sub.sum(axis=1); th = max(1, proj.max() * 0.08); minlen = max(4, g["h"]*0.04)
    best = None; best_depth = -1; in_gap = False; gs = 0
    for i, v in enumerate(proj):
        if v <= th:
            if not in_gap:
                gs = i; in_gap = True
            else:
                d = i - gs
                if d > best_depth and d >= minlen:
                    best_depth = d; best = (gs + i) // 2
        else:
            in_gap = False
    if best is None:
        return [g]
    if axis == 'w':
        return [{"x": g["x"], "y": g["y"], "w": best, "h": g["h"]},
                {"x": g["x"]+best, "y": g["y"], "w": g["w"]-best, "h": g["h"]}]
    else:
        return [{"x": g["x"], "y": g["y"], "w": g["w"], "h": best},
                {"x": g["x"], "y": g["y"]+best, "w": g["w"], "h": g["h"]-best}]

def split_wide(groups, fg, med_w):
    out = []
    for g in groups:
        out.extend(_split_on_gutter(g, fg, 'w', med_w))
    return out

def split_tall(groups, fg, med_h):
    out = []
    for g in groups:
        out.extend(_split_on_gutter(g, fg, 'h', med_h))
    return out

# ----------------------------- 过切合并（修复被 gutter 误分的脸） -----------------------------
def _merge_oversplit(groups, med_factor=0.55, max_merge_factor=1.7):
    """把明显过小的格子（可能是被误切的脸的一半）合并到最近邻，
    仅当合并后尺寸仍合理（避免把两个正常脸合并）。"""
    if len(groups) < 2:
        return groups
    gs = [dict(g) for g in groups]
    ws = [g["w"] for g in gs]; hs = [g["h"] for g in gs]
    med_w = float(np.median(ws)); med_h = float(np.median(hs))
    changed = True
    while changed:
        changed = False
        for i in range(len(gs)):
            g = gs[i]
            if g is None:
                continue
            small = (g["w"] * g["h"]) < (med_factor ** 2) * med_w * med_h
            if not small:
                continue
            best_j = None; best_d = 1e9
            gx0, gx1 = g["x"], g["x"] + g["w"]; gy0, gy1 = g["y"], g["y"] + g["h"]
            for j in range(len(gs)):
                h = gs[j]
                if j == i or h is None:
                    continue
                hx0, hx1 = h["x"], h["x"] + h["w"]; hy0, hy1 = h["y"], h["y"] + h["h"]
                dx = max(0, max(gx0, hx0) - min(gx1, hx1))
                dy = max(0, max(gy0, hy0) - min(gy1, hy1))
                d = dx + dy
                if d < best_d:
                    best_d = d; best_j = j
            if best_j is None:
                continue
            h = gs[best_j]
            nx = min(gx0, h["x"]); ny = min(gy0, h["y"])
            nw = max(gx1, h["x"] + h["w"]) - nx; nh = max(gy1, h["y"] + h["h"]) - ny
            if nw <= max_merge_factor * med_w and nh <= max_merge_factor * med_h:
                gs[best_j] = {"x": nx, "y": ny, "w": nw, "h": nh}
                gs[i] = None
                changed = True
        gs = [x for x in gs if x is not None]
    return gs

def _looks_fragmented(groups, panel_w, panel_h):
    """判断当前分组是否明显把五官当成表情碎片。"""
    if len(groups) < 20:
        return False
    ws = np.array([g["w"] for g in groups], dtype=np.float32)
    hs = np.array([g["h"] for g in groups], dtype=np.float32)
    small_side = 0.065 * min(panel_w, panel_h)
    smallish = (ws < small_side) | (hs < small_side)
    skinny = np.maximum(ws, hs) / np.maximum(1, np.minimum(ws, hs)) > 2.2
    return float(np.mean(smallish | skinny)) > 0.28

def _trim_cell_to_content(fg, cell, pad_ratio=0.10, min_content_ratio=0.01):
    """在单个网格格子内裁到内容，但保留格子边界，不跨到邻格。"""
    sub = fg[cell["y"]:cell["y"] + cell["h"], cell["x"]:cell["x"] + cell["w"]]
    ys, xs = np.where(sub > 0)
    if len(xs) == 0:
        return None
    fill = len(xs) / max(1, cell["w"] * cell["h"])
    if fill < min_content_ratio:
        return None
    tx = cell["x"] + int(xs.min()); ty = cell["y"] + int(ys.min())
    tw = int(xs.max() - xs.min() + 1); th = int(ys.max() - ys.min() + 1)
    # 密集合集里文字、腮红、泪滴等弱元素很容易离主体较远，因此 padding 稍大一些。
    pad_x = int(max(tw, cell["w"] * 0.12) * pad_ratio)
    pad_y = int(max(th, cell["h"] * 0.12) * pad_ratio)
    x0 = max(cell["x"], tx - pad_x)
    y0 = max(cell["y"], ty - pad_y)
    x1 = min(cell["x"] + cell["w"], tx + tw + pad_x)
    y1 = min(cell["y"] + cell["h"], ty + th + pad_y)
    return {"x": int(x0), "y": int(y0), "w": int(max(1, x1 - x0)), "h": int(max(1, y1 - y0))}

# ----------------------------- 主入口 -----------------------------
def split_image(img, params=None, debug=False):
    """对单张图返回 (groups_local, panel_bbox, panel_color, info)。
       groups_local 为面板局部坐标的 bbox dict。"""
    if params is None:
        params = {}
    T_panel = params.get("T_panel", 40)
    T_fg = params.get("T_fg", 46)
    open_k = params.get("open_k", 3)
    pad_ratio = params.get("pad_ratio", 0.10)
    min_area_ratio = params.get("min_area_ratio", 0.0008)  # 组件最小面积占面板比

    (px, py, pw, ph), panel_color = detect_panel(img, T_panel)
    crop = img[py:py+ph, px:px+pw]
    fg = extract_fg(crop, panel_color, T_fg, open_k)
    min_area = max(15, int(min_area_ratio * pw * ph))
    comps = components(fg, min_area)

    # ---- 主方法：先按行切，再在行内按列缝隙切（适合紧贴表情合集） ----
    cells, ginfo = segment_rows_then_cols(fg, min_gutter=5)
    if len(cells) < 3:
        # 退化回退：全局网格投影
        cells, nc, nr, ginfo = segment_grid(fg, min_gutter=6)
    grid_groups = []
    for c in cells:
        g = _tight_crop_group(fg, c, pw, ph, pad_ratio)
        if g:
            grid_groups.append(g)
    # 过宽/过高再切分（恢复被合并的两个相邻表情）
    if grid_groups:
        mw = float(np.median([g["w"] for g in grid_groups]))
        mh = float(np.median([g["h"] for g in grid_groups]))
        for _ in range(3):
            before = len(grid_groups)
            grid_groups = split_wide(grid_groups, fg, mw)
            grid_groups = split_tall(grid_groups, fg, mh)
            if len(grid_groups) == before:
                break
    grid_groups = _merge_oversplit(grid_groups)
    method = "rows_then_cols" if len(cells) >= 3 else "grid"
    best_r = 0.0
    groups = grid_groups
    clamp_final = False

    # 密集白底表情合集：投影缝容易落在五官内部，导致大量碎片。
    if _looks_fragmented(groups, pw, ph):
        dense_cells, dense_info = segment_dense_grid(fg)
        dense_groups = [dict(c) for c in dense_cells]
        dense_ok = (
            dense_groups
            and dense_info.get("valid_cells", 0) >= 12
            and dense_info.get("n_cols", 0) >= 3
            and dense_info.get("n_rows", 0) >= 3
            and dense_info.get("col_cv", 1.0) < 0.35
            and dense_info.get("row_cv", 1.0) < 0.35
        )
        if dense_ok:
            groups = dense_groups
            method = "dense_grid"
            ginfo = dense_info
            clamp_final = True
        else:
            loose_cells, loose_info = segment_loose_grid(fg)
            loose_ok = (
                loose_cells
                and loose_info.get("valid_cells", 0) >= 20
                and loose_info.get("n_cols", 0) >= 4
                and loose_info.get("n_rows", 0) >= 5
                and loose_info.get("tiny_cells", 999) / max(1, loose_info.get("valid_cells", 1)) < 0.45
            )
            if loose_ok:
                loose_cells, loose_info = _merge_cells_pairwise(loose_cells, loose_info)
                groups = [dict(c) for c in loose_cells]
                method = "loose_grid"
                ginfo = loose_info
                clamp_final = True

    # ---- 退化（格子太少）时回退到 膨胀合并 + 评分 ----
    if len(groups) < 3:
        cand_radii = estimate_spacing(comps, pw, ph)
        best = None
        for r in cand_radii:
            g = group_by_dilation(fg, r)
            sc, info = score_groups(g, pw, ph)
            if debug:
                info["radius"] = r
            if best is None or sc > best[0]:
                best = (sc, g, r, info)
        sc, dg, best_r, best_info = best
        med_w = best_info.get("med_w", 0); med_h = best_info.get("med_h", 0)
        dg = split_wide(dg, fg, med_w)
        dg = split_tall(dg, fg, med_h)
        dil_groups = []
        for g in dg:
            gg = _tight_crop_group(fg, g, pw, ph, pad_ratio)
            if gg:
                dil_groups.append(gg)
        if len(dil_groups) >= len(groups):
            groups = dil_groups; method = "dilation"
            ginfo = {"fallback_radius": best_r, "score": sc, "score_detail": best_info}

    # ---- 最终紧致裁切 + 过滤（idempotent） ----
    if groups:
        med_w = float(np.median([g["w"] for g in groups]))
        med_h = float(np.median([g["h"] for g in groups]))
    else:
        med_w = med_h = 0.0
    final = []
    for g in groups:
        if clamp_final:
            final.append(g)
            continue
        else:
            gg = _tight_crop_group(fg, g, pw, ph, pad_ratio)
        if gg is None:
            continue
        w, h = gg["w"], gg["h"]
        # 误检条过滤：实心条 / 细长横条 / 细长竖条
        sub = fg[gg["y"]:gg["y"] + h, gg["x"]:gg["x"] + w]
        fy, fx = np.where(sub > 0)
        if len(fx) > 0:
            fw = int(fx.max() - fx.min() + 1); fh = int(fy.max() - fy.min() + 1)
            fill = len(fx) / max(1, fw * fh)
        else:
            fill = 0
        if fill > 0.40:
            continue                      # 实心区域（UI 分隔条等）
        if med_h > 0 and h < 0.5 * med_h and w > 3 * h:
            continue                      # 细长横条
        if med_w > 0 and w < 0.5 * med_w and h > 3 * w:
            continue                      # 细长竖条
        final.append(gg)

    info = {"panel": (px, py, pw, ph), "panel_color": [int(c) for c in panel_color],
            "method": method, "best_radius": best_r, "n_groups": len(final),
            "grid": ginfo, "cand_radii": [float(x) for x in estimate_spacing(comps, pw, ph)]}
    return final, (px, py, pw, ph), panel_color, info

# ----------------------------- 输出裁切 -----------------------------
def crop_expression(img, panel_bbox, group, transparent=False, panel_color=None, T_trans=26):
    px, py, pw, ph = panel_bbox
    gx, gy, gw, gh = group["x"], group["y"], group["w"], group["h"]
    x0 = px + gx; y0 = py + gy
    sub = img[y0:y0+gh, x0:x0+gw].copy()
    if transparent and panel_color is not None:
        diff = color_diff(sub, panel_color)
        alpha = (diff > T_trans).astype(np.uint8) * 255
        # 保留边缘平滑：对 alpha 做轻微膨胀避免锯齿镂空
        alpha = cv2.dilate(alpha, np.ones((2, 2), np.uint8))
        b, g, r = cv2.split(sub)
        return cv2.merge([b, g, r, alpha])
    return sub
