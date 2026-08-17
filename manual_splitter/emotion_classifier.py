"""Zero-shot emotion classification for cartoon expression crops."""

from __future__ import annotations

from collections.abc import Sequence
from threading import Lock

import cv2
import numpy as np


MODEL_ID = "OFA-Sys/chinese-clip-vit-base-patch16"

EMOTION_GROUPS: dict[str, list[str]] = {
    "积极愉悦": [
        "开心", "微笑", "大笑", "兴奋", "狂喜", "惊喜", "喜爱", "心动",
        "崇拜", "得意", "调皮", "害羞", "感动", "满足", "放松", "期待",
    ],
    "悲伤低落": [
        "悲伤", "难过", "哭泣", "委屈", "失望", "绝望", "孤独", "痛苦",
    ],
    "愤怒厌恶": [
        "生气", "愤怒", "暴怒", "烦躁", "厌恶", "嫌弃", "不屑", "鄙视", "嫉妒",
    ],
    "恐惧焦虑": ["害怕", "恐惧", "紧张", "焦虑", "担忧", "慌张"],
    "惊讶认知": ["震惊", "吃惊", "困惑", "疑问", "怀疑", "思考"],
    "中性复杂": [
        "平静", "无语", "无奈", "尴尬", "冷漠", "认真", "疲惫", "困倦",
        "傲娇", "撒娇", "呆萌", "发呆",
    ],
}

EMOTION_LABELS = [label for labels in EMOTION_GROUPS.values() for label in labels]
PROMPT_TEMPLATES = (
    "一张表现{label}情绪的卡通人物面部表情",
    "这个卡通表情表达的是{label}",
)


class EmotionClassifierError(RuntimeError):
    """Raised when the local classifier cannot be loaded or used."""


class EmotionClassifier:
    """Chinese-CLIP classifier with cached text embeddings and batched inference."""

    def __init__(self, labels: Sequence[str] = EMOTION_LABELS) -> None:
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from transformers import ChineseCLIPConfig, ChineseCLIPModel, ChineseCLIPProcessor
        except ImportError as exc:
            raise EmotionClassifierError(
                "情绪模型依赖不完整，请安装 torch、transformers 和 huggingface_hub。"
            ) from exc

        self.torch = torch
        self.labels = list(labels)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

        try:
            config = ChineseCLIPConfig.from_pretrained(MODEL_ID)
            self.processor = ChineseCLIPProcessor.from_pretrained(MODEL_ID, use_fast=False)
            checkpoint = hf_hub_download(MODEL_ID, "pytorch_model.bin")
            model = ChineseCLIPModel(config)
            # The checkpoint is the official model file. weights_only avoids loading arbitrary objects.
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            missing, unexpected = model.load_state_dict(state, strict=False)
            unexpected = [key for key in unexpected if not key.endswith("position_ids")]
            if missing or unexpected:
                raise EmotionClassifierError(
                    f"情绪模型权重不匹配（缺少 {len(missing)}，多出 {len(unexpected)}）。"
                )
            self.model = model.to(self.device).eval()
            self.text_features = self._build_text_features()
        except EmotionClassifierError:
            raise
        except Exception as exc:
            raise EmotionClassifierError(f"无法加载情绪模型：{exc}") from exc

    def _move_inputs(self, inputs: dict) -> dict:
        return {key: value.to(self.device) for key, value in inputs.items()}

    def _build_text_features(self):
        torch = self.torch
        prompts = [
            template.format(label=label)
            for label in self.labels
            for template in PROMPT_TEMPLATES
        ]
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True)
        inputs = self._move_inputs(inputs)
        with torch.inference_mode():
            outputs = self.model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                token_type_ids=inputs.get("token_type_ids"),
                return_dict=True,
            )
            features = self.model.text_projection(outputs.last_hidden_state[:, 0, :])
            features = features / features.norm(p=2, dim=-1, keepdim=True)
            features = features.reshape(len(self.labels), len(PROMPT_TEMPLATES), -1).mean(dim=1)
            features = features / features.norm(p=2, dim=-1, keepdim=True)
        return features

    def classify(self, crops: Sequence[np.ndarray], batch_size: int = 16) -> list[dict]:
        if not crops:
            return []

        torch = self.torch
        results: list[dict] = []
        for start in range(0, len(crops), batch_size):
            batch = [
                cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                for crop in crops[start : start + batch_size]
            ]
            inputs = self._move_inputs(self.processor(images=batch, return_tensors="pt"))
            with torch.inference_mode():
                vision = self.model.vision_model(pixel_values=inputs["pixel_values"], return_dict=True)
                image_features = self.model.visual_projection(vision.pooler_output)
                image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
                logits = image_features @ self.text_features.t()
                logits = logits * self.model.logit_scale.exp()
                probabilities = logits.softmax(dim=-1).cpu()

            for row in probabilities:
                top_values, top_indices = torch.topk(row, min(3, len(self.labels)))
                candidates = [
                    {"label": self.labels[int(index)], "confidence": round(float(value), 4)}
                    for value, index in zip(top_values, top_indices)
                ]
                results.append(
                    {
                        "label": candidates[0]["label"],
                        "confidence": candidates[0]["confidence"],
                        "candidates": candidates,
                    }
                )
        return results


_classifier: EmotionClassifier | None = None
_classifier_lock = Lock()


def get_emotion_classifier() -> EmotionClassifier:
    global _classifier
    if _classifier is None:
        with _classifier_lock:
            if _classifier is None:
                _classifier = EmotionClassifier()
    return _classifier
