#!/usr/bin/env python
"""Re-split the 45 reviewed failures using whole-expression layout cells.

The earlier connected-component approach split disconnected facial features.
These sheets have stable layouts, so this tool records the reviewed layout for
each source and crops one complete expression per cell.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np


# id: (columns, rows, left, top, right, bottom), coordinates are normalized.
# The bounds deliberately exclude titles, borders, watermarks and large blank
# tails while keeping all facial features belonging to each expression.
LAYOUTS = {
    "04eb423408ee443db626e2a5c09784ba": (5, 7, .01, .02, .99, .94),
    "06d2988087d00003e1f6f95d14e6ff02": (2, 4, .02, .03, .98, .91),
    "137687fa292ef263dbba44ce771cf194": (4, 5, .02, .04, .98, .92),
    "1b1d7ac7227a4e2eaed06b5f9d3ce5f9": (3, 3, .02, .06, .98, .79),
    "28d3c3f4dff1980171564b892640d238": (3, 3, .02, .12, .98, .80),
    "29073af58fa623cf4dbb26cd7107f97e": (4, 5, .03, .15, .97, .94),
    "2abb89d9a1f33bace3c69e2d954ccf10": (4, 5, .01, .14, .99, .95),
    "2e73d7bd17c488e2b3bb470eaa681ae4": (3, 3, .03, .08, .97, .91),
    "31dce42f30f54450138fb636cf7fb9b6": (4, 5, .02, .14, .98, .99),
    "33ef57315bbe5be355bcf9fd64adf0fe": (3, 4, .02, .07, .98, .86),
    "3710a8826e22fd8c980510757fc349e7": (3, 4, .08, .07, .92, .98),
    "386498b4e3ced498a4512a1dee6f0e72": (3, 7, .01, .01, .99, .99),
    "4396c0c136c0fa1bc66f806c255047f1": (3, 4, .03, .08, .97, .98),
    "48a05bb3dd28fe76de913605e23eb2b3": (3, 3, .02, .11, .98, .97),
    "4958df4eee0e8568ec7ef8b2fb375669": (2, 3, .08, .23, .92, .87),
    "55de5bb2ebc7fdc7175a9111bcd4287a": (8, 5, .01, .01, .99, .99),
    "5bb8b05364840848055c3755436b0860": (8, 7, .01, .02, .99, .94),
    "5d4fb60aebf1917f3995ee06278364b7": (5, 4, .03, .06, .97, .93),
    "673b55762d963d253d86217fbce69653": (3, 4, .03, .08, .97, .98),
    "6952d871be0c85af0cd65656beca11bb": (3, 4, .03, .04, .97, .94),
    "6eb5751e361eb6ae9153d59ee249aa4e": (4, 5, .02, .04, .98, .94),
    "7005ea84f1a98c2f907e5a997b02beba": (4, 5, .03, .18, .97, .99),
    "786f1d35c4207b6f66e4294386f3265a": (3, 4, .03, .08, .97, .98),
    "91a1d8db75c4abdd8f33eff453aa994b": (4, 5, .01, .02, .99, .99),
    "9605e5f674696ac65f632e061648fb3d": (4, 5, .02, .02, .98, .99),
    "96eb0dde2a427fae243b894bfc52da44": (4, 5, .03, .22, .97, .99),
    "9aa37f29ee809edb5ba22a93d5b1b94b": (4, 5, .02, .03, .98, .93),
    "9b0f7b2e5a366d42bf47f5ad9d376663": (10, 9, .01, .01, .99, .98),
    "9be323b5aea9b0e608465ad7887f0fc3": (2, 6, .18, .04, .82, .91),
    "9d99de5f4156b79f27e6fcb1e4f6f652": (3, 3, .02, .05, .98, .96),
    "9df0954433258d34602e980f693a42ee": (3, 4, .11, .12, .89, .95),
    "af62c13faeb5b7ef649dc571f0f7cfa5": (4, 5, .01, .01, .99, .99),
    "b60584ccfad0b8ff6e545eec66f566fa": (2, 3, .08, .23, .92, .88),
    "b6642e165e563c350b5aa91776af28b4": (3, 3, .04, .12, .96, .85),
    "bf78ebee00840f2cc0ca5156610c4008": (4, 5, .03, .04, .97, .99),
    "c0cf9cff39095f632dd63ce258397c47": (4, 5, .02, .02, .98, .94),
    "c496a77bcc3963ac7ae5282e73d6879c": (4, 5, .02, .02, .98, .99),
    "c5456cde03921f163633990661c27164": (2, 4, .05, .03, .95, .94),
    "c631b43a2d2eb23397d4a0a61cef8249": (4, 5, .02, .02, .98, .99),
    "d4dca4a40c2f0432fd9eb5e9ffb60f03": (2, 3, .08, .23, .92, .88),
    "f04c73add510fd1d901442ffcec84b66": (2, 4, .03, .03, .97, .98),
    "f1862de93bdfed452bdb613f1c105185": (3, 4, .06, .05, .94, .91),
    "f874d975abe909c1190f7e4ee8d510ef": (3, 8, .02, .01, .98, .99),
    "fa61ab170c2d9dda34f84eb389aecfa7": (4, 6, .02, .01, .98, .97),
    "ff23eab20d91e48bb95e2d76ec4541b4": (4, 5, .04, .08, .96, .99),
}


# These reviewed sheets use regular rows and columns. Projection refinement can
# snap a boundary onto a nearby eyebrow, eye or mouth, so keep exact equal
# divisions inside the reviewed outer bounds.
STRICT_GRID_CASES = {
    "137687fa292ef263dbba44ce771cf194",
    "31dce42f30f54450138fb636cf7fb9b6",
    "3710a8826e22fd8c980510757fc349e7",
    "386498b4e3ced498a4512a1dee6f0e72",
    "4396c0c136c0fa1bc66f806c255047f1",
    "48a05bb3dd28fe76de913605e23eb2b3",
    "4958df4eee0e8568ec7ef8b2fb375669",
    "55de5bb2ebc7fdc7175a9111bcd4287a",
    "673b55762d963d253d86217fbce69653",
    "7005ea84f1a98c2f907e5a997b02beba",
    "786f1d35c4207b6f66e4294386f3265a",
    "91a1d8db75c4abdd8f33eff453aa994b",
    "9605e5f674696ac65f632e061648fb3d",
    "96eb0dde2a427fae243b894bfc52da44",
    "9b0f7b2e5a366d42bf47f5ad9d376663",
    "9be323b5aea9b0e608465ad7887f0fc3",
    "9d99de5f4156b79f27e6fcb1e4f6f652",
    "9df0954433258d34602e980f693a42ee",
    "b60584ccfad0b8ff6e545eec66f566fa",
    "bf78ebee00840f2cc0ca5156610c4008",
    "c496a77bcc3963ac7ae5282e73d6879c",
    "c631b43a2d2eb23397d4a0a61cef8249",
    "d4dca4a40c2f0432fd9eb5e9ffb60f03",
    "f04c73add510fd1d901442ffcec84b66",
    "f874d975abe909c1190f7e4ee8d510ef",
    "ff23eab20d91e48bb95e2d76ec4541b4",
}


# Some sheets change column count between rows and cannot use one global grid.
ROW_LAYOUTS = {
    "04eb423408ee443db626e2a5c09784ba": ([5, 5, 5, 5, 6, 6, 6], .01, .02, .99, .94),
    "5bb8b05364840848055c3755436b0860": ([8, 8, 8, 7, 7, 7, 7], .01, .02, .99, .94),
}


ROW_X_BOUNDS = {
    "5bb8b05364840848055c3755436b0860": [
        (.01, .99), (.01, .99), (.01, .99),
        (.01, .92), (.01, .92), (.01, .92), (.01, .92),
    ],
}


# A few irregular sheets intentionally leave an empty slot between expressions.
SKIP_CELLS = {
    "9b0f7b2e5a366d42bf47f5ad9d376663": {26, 35, 45, 55},
}


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not decode {path}")
    return image


def write_image(path: Path, image: np.ndarray, ext: str | None = None) -> None:
    suffix = ext or path.suffix or ".png"
    params = [cv2.IMWRITE_JPEG_QUALITY, 94] if suffix.lower() in {".jpg", ".jpeg"} else []
    ok, encoded = cv2.imencode(suffix, image, params)
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    encoded.tofile(str(path))


def locate_source() -> Path:
    candidates = []
    for directory in (Path.home() / "Desktop").glob("*/原图"):
        count = sum(p.stem in LAYOUTS for p in directory.iterdir() if p.is_file())
        candidates.append((count, directory))
    if not candidates:
        raise RuntimeError("Could not locate the reviewed originals directory")
    count, directory = max(candidates)
    if count != len(LAYOUTS):
        raise RuntimeError(f"Only found {count}/{len(LAYOUTS)} reviewed originals")
    return directory


def foreground_mask(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    edge = max(3, min(height, width) // 30)
    border = np.concatenate((
        image[:edge].reshape(-1, 3),
        image[-edge:].reshape(-1, 3),
        image[:, :edge].reshape(-1, 3),
        image[:, -edge:].reshape(-1, 3),
    ))
    background = np.median(border, axis=0)
    distance = np.max(np.abs(image.astype(np.float32) - background), axis=2)
    return distance > 22


def refined_splits(projection: np.ndarray, start: int, end: int, sections: int) -> np.ndarray:
    if sections == 1:
        return np.array([start, end], dtype=int)
    cell = (end - start) / sections
    window = max(3, round(cell * .035))
    kernel = np.ones(window, dtype=np.float32) / window
    smooth = np.convolve(projection.astype(np.float32), kernel, mode="same")
    splits = [start]
    for index in range(1, sections):
        target = start + index * cell
        radius = cell * .34
        low = max(splits[-1] + round(cell * .35), round(target - radius))
        high = min(end - round((sections - index) * cell * .35), round(target + radius))
        positions = np.arange(low, high + 1)
        costs = smooth[positions]
        minimum = float(costs.min())
        near_minimum = positions[costs <= minimum + max(.0001, float(np.median(costs) - minimum) * .05)]
        split = int(near_minimum[np.argmin(np.abs(near_minimum - target))])
        splits.append(split)
    splits.append(end)
    return np.asarray(splits, dtype=int)


def adaptive_grid_boxes(
    image: np.ndarray,
    row_columns: list[int],
    bounds: tuple,
    row_x_bounds: list[tuple[float, float]] | None = None,
) -> list[tuple[int, int, int, int]]:
    left, top, right, bottom = bounds
    height, width = image.shape[:2]
    x0, x1 = round(left * width), round(right * width)
    y0, y1 = round(top * height), round(bottom * height)
    mask = foreground_mask(image)
    row_projection = np.mean(mask[:, x0:x1], axis=1)
    ys = refined_splits(row_projection, y0, y1, len(row_columns))
    boxes = []
    for row, columns in enumerate(row_columns):
        column_projection = np.mean(mask[ys[row]:ys[row + 1], :], axis=0)
        row_x0, row_x1 = x0, x1
        if row_x_bounds:
            row_x0 = round(row_x_bounds[row][0] * width)
            row_x1 = round(row_x_bounds[row][1] * width)
        xs = refined_splits(column_projection, row_x0, row_x1, columns)
        for column in range(columns):
            boxes.append((int(xs[column]), int(ys[row]), int(xs[column + 1]), int(ys[row + 1])))
    return boxes


def grid_boxes(
    image: np.ndarray,
    spec: tuple,
    strict: bool = False,
) -> list[tuple[int, int, int, int]]:
    columns, rows, left, top, right, bottom = spec
    if strict:
        height, width = image.shape[:2]
        xs = np.rint(np.linspace(left * width, right * width, columns + 1)).astype(int)
        ys = np.rint(np.linspace(top * height, bottom * height, rows + 1)).astype(int)
        return [
            (int(xs[column]), int(ys[row]), int(xs[column + 1]), int(ys[row + 1]))
            for row in range(rows)
            for column in range(columns)
        ]
    return adaptive_grid_boxes(image, [columns] * rows, (left, top, right, bottom))


def row_grid_boxes(
    image: np.ndarray,
    spec: tuple,
    row_x_bounds: list[tuple[float, float]] | None = None,
) -> list[tuple[int, int, int, int]]:
    row_columns, left, top, right, bottom = spec
    return adaptive_grid_boxes(image, row_columns, (left, top, right, bottom), row_x_bounds)


def foreground_fraction(image: np.ndarray) -> float:
    height, width = image.shape[:2]
    edge = max(2, min(height, width) // 24)
    border = np.concatenate((
        image[:edge].reshape(-1, 3),
        image[-edge:].reshape(-1, 3),
        image[:, :edge].reshape(-1, 3),
        image[:, -edge:].reshape(-1, 3),
    ))
    background = np.median(border, axis=0)
    distance = np.max(np.abs(image.astype(np.float32) - background), axis=2)
    return float(np.mean(distance > 28))


def make_crop_sheet(crops: list[np.ndarray], row_columns: list[int]) -> np.ndarray:
    columns = max(row_columns)
    rows = len(row_columns)
    tile_width, tile_height = 240, 220
    sheet = np.full((rows * tile_height, columns * tile_width, 3), 255, dtype=np.uint8)

    index = 0
    for row, count in enumerate(row_columns):
        for column in range(count):
            crop = crops[index]
            index += 1
            available_width = tile_width - 24
            available_height = tile_height - 34
            scale = min(available_width / crop.shape[1], available_height / crop.shape[0])
            resized = cv2.resize(
                crop,
                (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))),
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
            )
            x = column * tile_width + (tile_width - resized.shape[1]) // 2
            y = row * tile_height + 25 + (available_height - resized.shape[0]) // 2
            sheet[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
            cv2.rectangle(
                sheet,
                (column * tile_width, row * tile_height),
                ((column + 1) * tile_width - 1, (row + 1) * tile_height - 1),
                (220, 220, 220),
                1,
            )
            cv2.putText(
                sheet,
                str(index),
                (column * tile_width + 8, row * tile_height + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                .58,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
    return sheet


def main() -> None:
    source = locate_source()
    root = source.parent / "重新切割"
    root.mkdir(parents=True, exist_ok=True)
    found = {p.stem: p for p in source.iterdir() if p.is_file()}

    summary = {}
    suspicious = []
    for case_id, spec in LAYOUTS.items():
        original = found[case_id]
        image = read_image(original)
        row_layout = ROW_LAYOUTS.get(case_id)
        boxes = (
            row_grid_boxes(image, row_layout, ROW_X_BOUNDS.get(case_id))
            if row_layout else grid_boxes(image, spec, case_id in STRICT_GRID_CASES)
        )
        source_rows = list(row_layout[0]) if row_layout else [spec[0]] * spec[1]
        skipped = SKIP_CELLS.get(case_id, set())
        if skipped:
            boxes = [box for source_index, box in enumerate(boxes, 1) if source_index not in skipped]
            display_rows = []
            source_index = 1
            for row_count in source_rows:
                display_rows.append(sum(
                    index not in skipped
                    for index in range(source_index, source_index + row_count)
                ))
                source_index += row_count
        else:
            display_rows = source_rows
        out_dir = root / case_id
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        shutil.copy2(original, out_dir / f"0{original.suffix.lower()}")

        preview = image.copy()
        records = []
        crops = []
        for index, (x0, y0, x1, y1) in enumerate(boxes, 1):
            crop = image[y0:y1, x0:x1]
            crops.append(crop)
            write_image(out_dir / f"{index}.png", crop, ".png")
            thickness = max(2, round(min(image.shape[:2]) / 500))
            cv2.rectangle(preview, (x0, y0), (x1 - 1, y1 - 1), (0, 0, 255), thickness)
            cv2.putText(
                preview,
                str(index),
                (x0 + 5, min(y1 - 5, y0 + 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                .65,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            content_fraction = foreground_fraction(crop)
            if content_fraction < .001:
                suspicious.append({"case": case_id, "expression": index, "content_fraction": content_fraction})
            records.append({
                "id": index,
                "x": x0,
                "y": y0,
                "width": x1 - x0,
                "height": y1 - y0,
                "content_fraction": round(content_fraction, 6),
                "output": f"{index}.png",
            })

        write_image(out_dir / "preview.jpg", preview, ".jpg")
        write_image(out_dir / "crops_preview.jpg", make_crop_sheet(crops, display_rows), ".jpg")
        metadata = {
            "source": str(original),
            "original_output": f"0{original.suffix.lower()}",
            "expression_count": len(records),
            "expressions": records,
            "algorithm": {
                "method": (
                    "reviewed_strict_grid"
                    if case_id in STRICT_GRID_CASES
                    else "reviewed_whole_expression_grid"
                ),
                "layout": list(row_layout) if row_layout else list(spec),
                "skipped_empty_source_cells": sorted(skipped),
            },
        }
        (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        summary[case_id] = len(records)
        print(f"{case_id}: {len(records)} complete expression cells")

    (root / "batch_summary.json").write_text(
        json.dumps(
            {
                "total": len(summary),
                "expressions": sum(summary.values()),
                "possible_empty_crops": suspicious,
                "per_image": summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Output: {root}")


if __name__ == "__main__":
    main()
