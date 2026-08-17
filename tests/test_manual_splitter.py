from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from manual_splitter.app import app


def sample_image() -> bytes:
    image = np.full((120, 160, 3), 255, dtype=np.uint8)
    cv2.circle(image, (40, 30), 16, (0, 0, 0), 3)
    cv2.circle(image, (120, 30), 16, (0, 0, 0), 3)
    cv2.circle(image, (40, 90), 16, (0, 0, 0), 3)
    cv2.circle(image, (120, 90), 16, (0, 0, 0), 3)
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("Could not encode test image")
    return encoded.tobytes()


class ManualSplitterTests(unittest.TestCase):
    def setUp(self) -> None:
        app.config.update(TESTING=True)
        self.client = app.test_client()

    def test_frontend_assets_are_available(self) -> None:
        for url in ("/", "/static/app.js", "/static/styles.css"):
            response = self.client.get(url)
            self.assertEqual(response.status_code, 200)
            response.close()

    def test_export_writes_original_preview_crops_metadata_and_zip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            export_root = Path(temporary_directory)
            with patch("manual_splitter.app.EXPORT_ROOT", export_root):
                response = self.client.post(
                    "/api/export",
                    data={
                        "image": (io.BytesIO(sample_image()), "faces.jpg"),
                        "rows": "2",
                        "columns": "2",
                        "x_lines": json.dumps([0, 0.5, 1]),
                        "y_lines": json.dumps([0, 0.5, 1]),
                    },
                    content_type="multipart/form-data",
                )

            self.assertEqual(response.status_code, 200, response.get_json())
            payload = response.get_json()
            output_dir = Path(payload["output_dir"])
            self.assertEqual(payload["count"], 4)
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                {"0.jpg", "1.png", "2.png", "3.png", "4.png", "preview.jpg", "metadata.json"},
            )
            metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["mode"], "grid")
            self.assertEqual(metadata["expression_count"], 4)
            zip_path = output_dir.with_suffix(".zip")
            self.assertTrue(zip_path.is_file())
            with zipfile.ZipFile(zip_path) as archive:
                names = set(archive.namelist())
            self.assertIn(f"{output_dir.name}/0.jpg", names)
            self.assertIn(f"{output_dir.name}/preview.jpg", names)
            self.assertIn(f"{output_dir.name}/4.png", names)

    def test_rejects_invalid_grid_order(self) -> None:
        response = self.client.post(
            "/api/export",
            data={
                "image": (io.BytesIO(sample_image()), "faces.jpg"),
                "rows": "2",
                "columns": "2",
                "x_lines": json.dumps([0, 0.8, 0.4]),
                "y_lines": json.dumps([0, 0.5, 1]),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("不能重叠", response.get_json()["error"])

    def test_free_boxes_export_uses_box_order_and_exact_pixel_bounds(self) -> None:
        boxes = [
            {"x0": 0.05, "y0": 0.1, "x1": 0.45, "y1": 0.4},
            {"x0": 0.5, "y0": 0.5, "x1": 0.95, "y1": 0.95},
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            export_root = Path(temporary_directory)
            with patch("manual_splitter.app.EXPORT_ROOT", export_root):
                response = self.client.post(
                    "/api/export",
                    data={
                        "image": (io.BytesIO(sample_image()), "faces.jpg"),
                        "mode": "boxes",
                        "boxes": json.dumps(boxes),
                    },
                    content_type="multipart/form-data",
                )

            self.assertEqual(response.status_code, 200, response.get_json())
            payload = response.get_json()
            output_dir = Path(payload["output_dir"])
            self.assertEqual(payload["count"], 2)
            self.assertEqual(payload["mode"], "boxes")

            first = cv2.imdecode(np.fromfile(output_dir / "1.png", dtype=np.uint8), cv2.IMREAD_COLOR)
            second = cv2.imdecode(np.fromfile(output_dir / "2.png", dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(first.shape[:2], (36, 64))
            self.assertEqual(second.shape[:2], (54, 72))

            metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["mode"], "boxes")
            self.assertEqual(metadata["normalized_boxes"], boxes)
            self.assertNotIn("normalized_grid", metadata)
            self.assertEqual(metadata["expressions"][0]["width"], 64)
            self.assertEqual(metadata["expressions"][1]["height"], 54)
            self.assertTrue(output_dir.with_suffix(".zip").is_file())

    def test_rejects_invalid_or_empty_free_boxes(self) -> None:
        for boxes in ([], [{"x0": 0.8, "y0": 0.1, "x1": 0.2, "y1": 0.5}]):
            with self.subTest(boxes=boxes):
                response = self.client.post(
                    "/api/export",
                    data={
                        "image": (io.BytesIO(sample_image()), "faces.jpg"),
                        "mode": "boxes",
                        "boxes": json.dumps(boxes),
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(response.status_code, 400)

    def test_emotion_options_and_classification_endpoint(self) -> None:
        options = self.client.get("/api/emotions")
        self.assertEqual(options.status_code, 200)
        self.assertIn("开心", options.get_json()["groups"]["积极愉悦"])

        class FakeClassifier:
            device_name = "Test GPU"

            def classify(self, crops):
                return [
                    {
                        "label": "开心",
                        "confidence": 0.81,
                        "candidates": [
                            {"label": "开心", "confidence": 0.81},
                            {"label": "兴奋", "confidence": 0.12},
                        ],
                    }
                    for _crop in crops
                ]

        with patch("manual_splitter.app.get_emotion_classifier", return_value=FakeClassifier()):
            response = self.client.post(
                "/api/classify",
                data={
                    "image": (io.BytesIO(sample_image()), "faces.jpg"),
                    "rows": "2",
                    "columns": "2",
                    "x_lines": json.dumps([0, 0.5, 1]),
                    "y_lines": json.dumps([0, 0.5, 1]),
                },
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200, response.get_json())
        payload = response.get_json()
        self.assertEqual(payload["count"], 4)
        self.assertEqual(payload["device"], "Test GPU")
        self.assertEqual(payload["results"][0]["label"], "开心")

    def test_emotion_export_requires_every_crop_to_be_confirmed(self) -> None:
        reviews = [
            {"id": index, "label": "开心", "confirmed": index != 3}
            for index in range(1, 5)
        ]
        response = self.client.post(
            "/api/export",
            data={
                "image": (io.BytesIO(sample_image()), "faces.jpg"),
                "rows": "2",
                "columns": "2",
                "x_lines": json.dumps([0, 0.5, 1]),
                "y_lines": json.dumps([0, 0.5, 1]),
                "emotion_enabled": "true",
                "emotion_reviews": json.dumps(reviews, ensure_ascii=False),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("第 3 张图片尚未确认", response.get_json()["error"])

    def test_confirmed_emotions_are_exported_with_images_labels_and_recursive_zip(self) -> None:
        reviews = [
            {
                "id": 1,
                "label": "开心",
                "predicted_label": "开心",
                "confidence": 0.82,
                "confirmed": True,
            },
            {
                "id": 2,
                "label": "无语",
                "predicted_label": "困惑",
                "confidence": 0.43,
                "confirmed": True,
            },
            {
                "id": 3,
                "label": "自定义复杂情绪",
                "predicted_label": "尴尬",
                "confidence": 0.31,
                "confirmed": True,
            },
            {
                "id": 4,
                "label": "开心",
                "predicted_label": "兴奋",
                "confidence": 0.55,
                "confirmed": True,
            },
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            export_root = Path(temporary_directory)
            with patch("manual_splitter.app.EXPORT_ROOT", export_root):
                response = self.client.post(
                    "/api/export",
                    data={
                        "image": (io.BytesIO(sample_image()), "faces.jpg"),
                        "rows": "2",
                        "columns": "2",
                        "x_lines": json.dumps([0, 0.5, 1]),
                        "y_lines": json.dumps([0, 0.5, 1]),
                        "emotion_enabled": "true",
                        "emotion_reviews": json.dumps(reviews, ensure_ascii=False),
                    },
                    content_type="multipart/form-data",
                )

            self.assertEqual(response.status_code, 200, response.get_json())
            payload = response.get_json()
            output_dir = Path(payload["output_dir"])
            self.assertTrue(payload["classified"])
            self.assertEqual(payload["emotion_count"], 4)
            happy_image = output_dir / "情绪分类" / "开心" / "图片" / "开心_0001.png"
            happy_label = output_dir / "情绪分类" / "开心" / "标签" / "开心_0001.txt"
            custom_image = output_dir / "情绪分类" / "自定义复杂情绪" / "图片" / "自定义复杂情绪_0003.png"
            self.assertTrue(happy_image.is_file())
            self.assertTrue(custom_image.is_file())
            label_text = happy_label.read_text(encoding="utf-8")
            self.assertIn("开心_0001.png：开心", label_text)
            self.assertIn("人工确认：是", label_text)
            self.assertTrue((output_dir / "情绪分类" / "标签汇总.txt").is_file())

            metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["emotion_classification"]["confirmed_count"], 4)
            self.assertEqual(metadata["expressions"][1]["emotion"], "无语")

            with zipfile.ZipFile(output_dir.with_suffix(".zip")) as archive:
                names = set(archive.namelist())
            relative = happy_image.relative_to(output_dir).as_posix()
            self.assertIn(f"{output_dir.name}/{relative}", names)


if __name__ == "__main__":
    unittest.main()
