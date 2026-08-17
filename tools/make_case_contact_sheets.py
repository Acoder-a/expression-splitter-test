#!/usr/bin/env python
"""Build compact contact sheets for visually checking the failed cases."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def write_image(path, image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    encoded.tofile(str(path))


def find_resplit_root(desktop):
    summaries = sorted(desktop.rglob("batch_summary.json"))
    if not summaries:
        raise FileNotFoundError("Could not locate the resplit batch summary on Desktop")
    return summaries[0].parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--previews", action="store_true")
    parser.add_argument("--crops", action="store_true")
    args = parser.parse_args()

    desktop = Path.home() / "Desktop"
    if args.crops:
        root = find_resplit_root(desktop)
        paths = sorted(root.glob("*/crops_preview.jpg"))
        output = Path("test_outputs") / "resplit_crops_contact_sheets"
    elif args.previews:
        root = find_resplit_root(desktop)
        paths = sorted(root.glob("*/preview.jpg"))
        output = Path("test_outputs") / "resplit_preview_contact_sheets"
    else:
        candidates = [path.parent for path in desktop.rglob("0.jpg")]
        if not candidates:
            raise FileNotFoundError("Could not locate reviewed source images on Desktop")
        source = sorted(candidates)[0]
        paths = sorted(source.glob("*"))
        output = Path("test_outputs") / "failed_case_contact_sheets"
    output.mkdir(parents=True, exist_ok=True)

    tile_w, tile_h = 360, 450
    cols, rows = 3, 3
    for page, start in enumerate(range(0, len(paths), cols * rows), 1):
        canvas = np.full((rows * tile_h, cols * tile_w, 3), 245, np.uint8)
        for local, path in enumerate(paths[start : start + cols * rows]):
            source_image = read_image(path)
            if source_image is None:
                continue
            scale = min((tile_w - 16) / source_image.shape[1], (tile_h - 56) / source_image.shape[0])
            resized = cv2.resize(
                source_image,
                (max(1, int(source_image.shape[1] * scale)), max(1, int(source_image.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
            row, col = divmod(local, cols)
            x = col * tile_w + (tile_w - resized.shape[1]) // 2
            y = row * tile_h + 42 + (tile_h - 48 - resized.shape[0]) // 2
            canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
            case_id = path.parent.name if (args.previews or args.crops) else path.stem
            cv2.putText(
                canvas,
                f"{start + local + 1:02d}  {case_id[:8]}",
                (col * tile_w + 10, row * tile_h + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )
        write_image(output / f"page_{page:02d}.jpg", canvas)


if __name__ == "__main__":
    main()
