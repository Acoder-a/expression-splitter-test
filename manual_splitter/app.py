#!/usr/bin/env python
"""Local browser editor for precise expression-sheet splitting."""

from __future__ import annotations

import argparse
import json
import math
import re
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

try:
    from manual_splitter.emotion_classifier import (
        EMOTION_GROUPS,
        MODEL_ID,
        EmotionClassifierError,
        get_emotion_classifier,
    )
except ModuleNotFoundError:  # Supports `python manual_splitter/app.py` from the project root.
    from emotion_classifier import (  # type: ignore[no-redef]
        EMOTION_GROUPS,
        MODEL_ID,
        EmotionClassifierError,
        get_emotion_classifier,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATIC_ROOT = Path(__file__).resolve().parent / "static"
EXPORT_ROOT = PROJECT_ROOT / "test_outputs" / "manual_exports"
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_FILE_SIZE = 40 * 1024 * 1024
MAX_GRID_SIZE = 40
MAX_BOXES = 500
MAX_LABEL_LENGTH = 30

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE


def decode_image(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法读取这张图片，请使用 JPG、PNG、WEBP 或 BMP。")
    return image


def write_image(path: Path, image: np.ndarray, suffix: str | None = None) -> None:
    image_suffix = (suffix or path.suffix or ".png").lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if image_suffix in {".jpg", ".jpeg"} else []
    ok, encoded = cv2.imencode(image_suffix, image, params)
    if not ok:
        raise ValueError(f"无法写入图片：{path.name}")
    encoded.tofile(str(path))


def parse_lines(raw: str, expected: int, axis_name: str) -> list[float]:
    try:
        values = [float(value) for value in json.loads(raw)]
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"{axis_name}网格线数据无效。") from exc
    if len(values) != expected + 1:
        raise ValueError(f"{axis_name}网格线数量与行列设置不一致。")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError(f"{axis_name}网格线必须位于图片范围内。")
    if any(right - left < 0.001 for left, right in zip(values, values[1:])):
        raise ValueError(f"{axis_name}网格线必须从小到大排列，且不能重叠。")
    return values


def parse_boxes(raw: str) -> list[dict[str, float]]:
    try:
        loaded = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("自由框选数据无效。") from exc
    if not isinstance(loaded, list) or not 1 <= len(loaded) <= MAX_BOXES:
        raise ValueError(f"请至少框选 1 个区域，最多可框选 {MAX_BOXES} 个。")

    boxes: list[dict[str, float]] = []
    for index, item in enumerate(loaded, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 个框选区域数据无效。")
        try:
            box = {key: float(item[key]) for key in ("x0", "y0", "x1", "y1")}
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"第 {index} 个框选区域数据无效。") from exc
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in box.values()):
            raise ValueError(f"第 {index} 个框选区域超出图片范围。")
        if box["x1"] - box["x0"] < 0.001 or box["y1"] - box["y0"] < 0.001:
            raise ValueError(f"第 {index} 个框选区域太小或坐标顺序错误。")
        boxes.append(box)
    return boxes


def safe_name(filename: str) -> str:
    stem = Path(filename).stem.strip() or "expression_sheet"
    cleaned = re.sub(r"[^0-9A-Za-z_-]+", "_", stem).strip("_")
    return cleaned[:48] or "expression_sheet"


def safe_emotion_name(label: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", label.strip()).strip(" ._")
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("情绪标签不能只包含空格或文件名特殊字符。")
    return cleaned[:MAX_LABEL_LENGTH]


def unique_output_dir(name: str) -> Path:
    EXPORT_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = EXPORT_ROOT / f"{timestamp}_{name}"
    candidate = base
    counter = 2
    while candidate.exists() or candidate.with_suffix(".zip").exists():
        candidate = EXPORT_ROOT / f"{base.name}_{counter}"
        counter += 1
    return candidate


def pixel_lines(values: list[float], size: int) -> list[int]:
    if len(values) > size + 1:
        raise ValueError("图片像素尺寸太小，无法容纳这么多网格线。")
    result = [int(round(value * size)) for value in values]
    result[0] = min(max(result[0], 0), size - 1)
    result[-1] = min(max(result[-1], 1), size)
    for index in range(1, len(result)):
        result[index] = max(result[index], result[index - 1] + 1)
    result[-1] = min(result[-1], size)
    return result


def pixel_boxes(boxes: list[dict[str, float]], width: int, height: int) -> list[tuple[int, int, int, int]]:
    result = []
    for index, box in enumerate(boxes, start=1):
        x0 = min(max(int(round(box["x0"] * width)), 0), width - 1)
        y0 = min(max(int(round(box["y0"] * height)), 0), height - 1)
        x1 = min(max(int(round(box["x1"] * width)), x0 + 1), width)
        y1 = min(max(int(round(box["y1"] * height)), y0 + 1), height)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"第 {index} 个框选区域没有可裁剪的像素。")
        result.append((x0, y0, x1, y1))
    return result


def label_style(image: np.ndarray) -> tuple[int, float, int]:
    height, width = image.shape[:2]
    thickness = max(2, round(min(height, width) / 500))
    font_scale = max(0.5, min(height, width) / 1500)
    return thickness, font_scale, max(1, thickness)


def draw_grid_preview(image: np.ndarray, xs: list[int], ys: list[int]) -> np.ndarray:
    preview = image.copy()
    height, width = preview.shape[:2]
    thickness, font_scale, label_thickness = label_style(preview)
    red = (0, 0, 255)
    for x in xs:
        draw_x = min(max(x, 0), width - 1)
        cv2.line(preview, (draw_x, ys[0]), (draw_x, min(ys[-1], height - 1)), red, thickness)
    for y in ys:
        draw_y = min(max(y, 0), height - 1)
        cv2.line(preview, (xs[0], draw_y), (min(xs[-1], width - 1), draw_y), red, thickness)

    index = 1
    for row in range(len(ys) - 1):
        for column in range(len(xs) - 1):
            cv2.putText(
                preview,
                str(index),
                (xs[column] + 6, min(ys[row + 1] - 6, ys[row] + max(20, thickness * 8))),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                red,
                label_thickness,
                cv2.LINE_AA,
            )
            index += 1
    return preview


def draw_box_preview(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    preview = image.copy()
    height, width = preview.shape[:2]
    thickness, font_scale, label_thickness = label_style(preview)
    red = (0, 0, 255)
    for index, (x0, y0, x1, y1) in enumerate(boxes, start=1):
        cv2.rectangle(
            preview,
            (x0, y0),
            (min(x1 - 1, width - 1), min(y1 - 1, height - 1)),
            red,
            thickness,
        )
        cv2.putText(
            preview,
            str(index),
            (x0 + 6, min(y1 - 6, y0 + max(20, thickness * 8))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            red,
            label_thickness,
            cv2.LINE_AA,
        )
    return preview


def create_zip(folder: Path) -> Path:
    zip_path = folder.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*"), key=lambda item: str(item.relative_to(folder))):
            if path.is_file():
                archive.write(path, arcname=f"{folder.name}/{path.relative_to(folder)}")
    return zip_path


def parse_split_request():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        raise ValueError("请先选择一张图片。")

    suffix = Path(uploaded.filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError("仅支持 JPG、PNG、WEBP 和 BMP 图片。")

    mode = request.form.get("mode", "grid")
    if mode == "grid":
        rows = int(request.form.get("rows", "0"))
        columns = int(request.form.get("columns", "0"))
        if not 1 <= rows <= MAX_GRID_SIZE or not 1 <= columns <= MAX_GRID_SIZE:
            raise ValueError(f"行列数必须在 1 到 {MAX_GRID_SIZE} 之间。")
        x_values = parse_lines(request.form.get("x_lines", ""), columns, "纵向")
        y_values = parse_lines(request.form.get("y_lines", ""), rows, "横向")
        normalized_boxes = None
    elif mode == "boxes":
        rows = columns = None
        x_values = y_values = None
        normalized_boxes = parse_boxes(request.form.get("boxes", ""))
    else:
        raise ValueError("未知的切割模式。")

    data = uploaded.read()
    image = decode_image(data)
    height, width = image.shape[:2]
    if mode == "grid":
        xs = pixel_lines(x_values, width)
        ys = pixel_lines(y_values, height)
        regions = [
            (xs[column], ys[row], xs[column + 1], ys[row + 1], row + 1, column + 1)
            for row in range(rows)
            for column in range(columns)
        ]
        preview = draw_grid_preview(image, xs, ys)
    else:
        boxes = pixel_boxes(normalized_boxes, width, height)
        regions = [(x0, y0, x1, y1, None, None) for x0, y0, x1, y1 in boxes]
        preview = draw_box_preview(image, boxes)

    crops = [image[y0:y1, x0:x1] for x0, y0, x1, y1, _row, _column in regions]
    for index, crop in enumerate(crops, start=1):
        if crop.size == 0:
            raise ValueError(f"第 {index} 个区域为空，请重新调整边界。")

    return {
        "uploaded": uploaded,
        "suffix": suffix,
        "mode": mode,
        "rows": rows,
        "columns": columns,
        "x_values": x_values,
        "y_values": y_values,
        "normalized_boxes": normalized_boxes,
        "data": data,
        "image": image,
        "regions": regions,
        "crops": crops,
        "preview": preview,
    }


def parse_emotion_reviews(raw: str, expected_count: int) -> list[dict]:
    try:
        loaded = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("情绪复核数据无效。") from exc
    if not isinstance(loaded, list) or len(loaded) != expected_count:
        raise ValueError("情绪复核数量与切割图片数量不一致。")

    reviews = []
    for expected_id, item in enumerate(loaded, start=1):
        if not isinstance(item, dict) or item.get("id") != expected_id:
            raise ValueError(f"第 {expected_id} 张图片的情绪复核数据无效。")
        if item.get("confirmed") is not True:
            raise ValueError(f"第 {expected_id} 张图片尚未确认情绪。")
        label = str(item.get("label", "")).strip()
        if not label:
            raise ValueError(f"第 {expected_id} 张图片没有情绪标签。")
        if len(label) > MAX_LABEL_LENGTH:
            raise ValueError(f"第 {expected_id} 张图片的情绪标签不能超过 {MAX_LABEL_LENGTH} 个字符。")
        predicted_label = str(item.get("predicted_label", "")).strip()[:MAX_LABEL_LENGTH]
        confidence = item.get("confidence")
        if confidence is not None:
            try:
                confidence = round(float(confidence), 4)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"第 {expected_id} 张图片的模型置信度无效。") from exc
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f"第 {expected_id} 张图片的模型置信度无效。")
        reviews.append({
            "id": expected_id,
            "label": label,
            "safe_label": safe_emotion_name(label),
            "predicted_label": predicted_label,
            "confidence": confidence,
            "confirmed": True,
        })
    return reviews


@app.get("/")
def index():
    return send_from_directory(STATIC_ROOT, "index.html")


@app.get("/static/<path:filename>")
def static_file(filename: str):
    return send_from_directory(STATIC_ROOT, filename)


@app.get("/exports/<path:filename>")
def exported_file(filename: str):
    return send_from_directory(EXPORT_ROOT, filename)


@app.get("/api/emotions")
def emotion_options():
    return jsonify(model_id=MODEL_ID, groups=EMOTION_GROUPS)


@app.post("/api/classify")
def classify_crops():
    try:
        split = parse_split_request()
        classifier = get_emotion_classifier()
        predictions = classifier.classify(split["crops"])
    except (TypeError, ValueError) as exc:
        return jsonify(error=str(exc)), 400
    except EmotionClassifierError as exc:
        return jsonify(error=str(exc)), 503
    except Exception as exc:
        app.logger.exception("Emotion classification failed")
        return jsonify(error=f"情绪识别失败：{exc}"), 500

    results = [{"id": index, **prediction} for index, prediction in enumerate(predictions, start=1)]
    return jsonify(
        ok=True,
        count=len(results),
        model_id=MODEL_ID,
        device=classifier.device_name,
        results=results,
    )


@app.post("/api/export")
def export_crops():
    try:
        split = parse_split_request()
        emotion_enabled = request.form.get("emotion_enabled", "false").lower() == "true"
        reviews = (
            parse_emotion_reviews(request.form.get("emotion_reviews", ""), len(split["regions"]))
            if emotion_enabled else None
        )
    except (TypeError, ValueError) as exc:
        return jsonify(error=str(exc)), 400

    uploaded = split["uploaded"]
    mode = split["mode"]
    output_dir = unique_output_dir(safe_name(uploaded.filename))
    output_dir.mkdir(parents=True)
    original_name = f"0{split['suffix']}"
    (output_dir / original_name).write_bytes(split["data"])
    write_image(output_dir / "preview.jpg", split["preview"], ".jpg")

    records = []
    classifications = []
    label_summary_lines = []
    for index, ((x0, y0, x1, y1, row, column), crop) in enumerate(
        zip(split["regions"], split["crops"]), start=1
    ):
        filename = f"{index}.png"
        write_image(output_dir / filename, crop, ".png")
        record = {
            "id": index,
            "x": x0,
            "y": y0,
            "width": x1 - x0,
            "height": y1 - y0,
            "output": filename,
        }
        if mode == "grid":
            record.update(row=row, column=column)
        if reviews:
            review = reviews[index - 1]
            classified_name = f"{review['safe_label']}_{index:04d}.png"
            emotion_root = output_dir / "情绪分类" / review["safe_label"]
            image_dir = emotion_root / "图片"
            label_dir = emotion_root / "标签"
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            write_image(image_dir / classified_name, crop, ".png")
            label_name = f"{Path(classified_name).stem}.txt"
            confidence_text = "无" if review["confidence"] is None else f"{review['confidence']:.4f}"
            label_text = (
                f"{classified_name}：{review['label']}\n"
                f"来源切图：{filename}\n"
                f"模型建议：{review['predicted_label'] or '无'}\n"
                f"模型置信度：{confidence_text}\n"
                "人工确认：是\n"
            )
            (label_dir / label_name).write_text(label_text, encoding="utf-8")
            classification = {
                "id": index,
                "source_crop": filename,
                "emotion": review["label"],
                "predicted_emotion": review["predicted_label"],
                "confidence": review["confidence"],
                "confirmed": True,
                "image_output": str((image_dir / classified_name).relative_to(output_dir)),
                "label_output": str((label_dir / label_name).relative_to(output_dir)),
            }
            classifications.append(classification)
            record["emotion"] = review["label"]
            record["classified_output"] = classification["image_output"]
            label_summary_lines.append(f"{classified_name}：{review['label']}")
        records.append(record)

    metadata = {
        "mode": mode,
        "source_filename": uploaded.filename,
        "original_output": original_name,
        "preview_output": "preview.jpg",
        "expression_count": len(records),
        "expressions": records,
    }
    if mode == "grid":
        metadata.update(
            rows=split["rows"], columns=split["columns"],
            normalized_grid={"x": split["x_values"], "y": split["y_values"]},
        )
    else:
        metadata["normalized_boxes"] = split["normalized_boxes"]
    if reviews:
        emotion_root = output_dir / "情绪分类"
        (emotion_root / "标签汇总.txt").write_text("\n".join(label_summary_lines) + "\n", encoding="utf-8")
        (emotion_root / "分类明细.json").write_text(
            json.dumps(classifications, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        metadata.update(
            emotion_classification={
                "enabled": True,
                "model_id": MODEL_ID,
                "human_review_required": True,
                "confirmed_count": len(classifications),
                "records": classifications,
            }
        )

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    zip_path = create_zip(output_dir)

    return jsonify(
        ok=True,
        count=len(records),
        classified=bool(reviews),
        emotion_count=len(classifications),
        mode=mode,
        output_dir=str(output_dir),
        preview_url=f"/exports/{output_dir.name}/preview.jpg",
        zip_url=f"/exports/{zip_path.name}",
    )


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify(error="图片超过 40 MB，请先压缩后再上传。"), 413


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the manual expression splitter")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
