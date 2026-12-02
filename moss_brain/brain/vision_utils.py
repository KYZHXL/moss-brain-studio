"""Vision helpers for Qwen3.5 VLM grounding (zero-torchvision 2x2 patch merger + [0, 1000] box parsing)."""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import torch
from PIL import Image


def extract_boxes_0_1000(text: str) -> tuple[list[list[float]], list[Any], str, str]:
    """Parse JSON list of [x1, y1, x2, y2] boxes (0..1000 or 0..1) into normalized [0, 1] xyxy coordinates."""
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", clean, flags=re.S)
    raw_boxes: list[Any] = []
    if m:
        try:
            obj = json.loads(m.group(0))
            cand = obj.get("boxes") or obj.get("bboxes") or obj.get("bbox_2d")
            if isinstance(cand, list):
                if cand and isinstance(cand[0], (int, float)) and len(cand) == 4:
                    raw_boxes = [cand]
                else:
                    for it in cand:
                        if isinstance(it, dict) and isinstance(it.get("bbox_2d"), list) and len(it["bbox_2d"]) == 4:
                            raw_boxes.append(it["bbox_2d"])
                        elif isinstance(it, list) and len(it) == 4:
                            raw_boxes.append(it)
        except Exception:
            pass
    if not raw_boxes:
        for grp in re.findall(
            r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]",
            clean,
        ):
            raw_boxes.append([float(v) for v in grp])
    norm: list[list[float]] = []
    scale_detected = "0_1000"
    for b in raw_boxes:
        x0, y0, x1, y1 = [float(v) for v in b]
        if max(x0, y0, x1, y1) <= 1.0:
            scale_detected = "0_1"
        else:
            x0, y0, x1, y1 = x0 / 1000.0, y0 / 1000.0, x1 / 1000.0, y1 / 1000.0
        x0, x1 = max(0.0, min(1.0, x0)), max(0.0, min(1.0, x1))
        y0, y1 = max(0.0, min(1.0, y0)), max(0.0, min(1.0, y1))
        if x0 < x1 and y0 < y1:
            norm.append([round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)])
    return norm, raw_boxes, scale_detected, clean


def qwen35_vision_patches(im: Image.Image, target_w: int = 448, target_h: int = 640) -> tuple[torch.Tensor, list[int], int]:
    """Exact Qwen3.5 2x2 spatial patch merger preprocessing without requiring torchvision."""
    gw = max(32, (target_w // 32) * 32)
    gh = max(32, (target_h // 32) * 32)
    arr = np.array(im.convert("RGB").resize((gw, gh), Image.Resampling.LANCZOS), dtype=np.float32)
    img = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).div_(255.0)
    img = (img - 0.5) / 0.5
    ph, pw = gh // 16, gw // 16
    patches = img.expand(2, -1, -1, -1).reshape(1, 2, 3, ph // 2, 2, 16, pw // 2, 2, 16)
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(ph * pw, -1).contiguous()
    return patches, [1, ph, pw], (ph * pw) // 4
