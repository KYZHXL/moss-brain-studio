"""Compile a SceneSpec into a prompt for OpenMOSS' frozen text encoder.

Layout follows OpenMOSS/MOSS-Image USERGUIDE.md, "Layout Prompts (Experimental)".
https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md#layout-prompts-experimental
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from moss_brain.contracts.scene_schema import Entity, SceneSpec
from moss_brain.contracts.validators import validate_scene, validate_token_budget

BACKENDS = ("natural", "json_layout", "hybrid")


def _words(value: str) -> str:
    return value.replace("_", " ")


def _location(entity: Entity) -> str:
    x0, y0, x1, y1 = entity.bbox_xyxy
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    horizontal = "left" if x < 0.4 else "right" if x > 0.6 else "center"
    vertical = "upper " if y < 0.34 else "lower " if y > 0.66 else ""
    return vertical + horizontal


def _entity_caption(entity: Entity) -> str:
    description = [entity.subject]
    for key, value in sorted(entity.attributes.items()):
        description.append(f"{_words(key)}: {value}")
    return ", ".join(description)


def _visual_context(scene: SceneSpec) -> str:
    parts = []
    for settings in (scene.camera, scene.lighting, scene.style):
        parts.append(", ".join(_words(val) for _, val in sorted(settings.items())))
    names = {e.id: f"the {e.subject} ({_location(e)})" for e in scene.entities}
    for r in scene.relations:
        parts.append(f"{names[r.subject]} {_words(r.predicate)} {names[r.object]}")
    for c in scene.constraints:
        clause = c.text
        if c.entity_id is not None:
            clause = f"{names[c.entity_id]}: {clause}"
            if c.attribute is not None:
                clause += f" ({_words(c.attribute)}: {c.value})"
        parts.append(clause)
    return ". ".join(part.rstrip(". ") for part in parts) + "."


def _natural(scene, context):
    parts = []
    depths = sorted({e.depth_order for e in scene.entities})
    for e in scene.entities:
        pos = _location(e)
        if len(depths) > 1:
            plane = ("foreground" if e.depth_order == depths[0] else
                     "background" if e.depth_order == depths[-1] else "middle distance")
            pos += " " + plane
        parts.append(f"At the {pos}, {_entity_caption(e)}.")
    return " ".join([*parts, context])


def _moss_box(box, width, height):
    x0, y0, x1, y1 = box
    return [math.floor(y0 * height) - height // 2, math.floor(x0 * width) - width // 2,
            math.ceil(y1 * height) - height // 2, math.ceil(x1 * width) - width // 2]


def _layout(scene, context, hybrid):
    width, height = (int(x) for x in scene.aspect_ratio.split("x"))
    items = []
    for e in sorted(scene.entities, key=lambda e: e.depth_order):
        if hybrid and e.role == "background":
            continue
        item = {"label": "text" if e.role == "text" else "object",
                "caption": e.subject if hybrid else _entity_caption(e),
                "bbox": _moss_box(e.bbox_xyxy, width, height)}
        if e.role == "text" and "text" in e.attributes:
            item["text"] = e.attributes["text"]
        items.append(item)
    layout = {"items": items, "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}
    if hybrid:
        return _natural(scene, context) + "\n" + json.dumps(layout, ensure_ascii=False, separators=(",", ":"))
    layout["summary"] = {"canvas": "single", "caption": context}
    return json.dumps(layout, ensure_ascii=False, separators=(",", ":"))


def compile_scene(raw: dict | SceneSpec, backend: str, tokenizer, max_tokens: int = 4096) -> str:
    """Return the exact model-facing prompt. Never silently truncate a plan."""
    scene = validate_scene(raw)
    if backend not in BACKENDS:
        raise ValueError(f"unknown compiler backend {backend!r}")
    context = _visual_context(scene)
    prompt = _natural(scene, context) if backend == "natural" else _layout(scene, context, backend == "hybrid")
    validate_token_budget(prompt, tokenizer, max_tokens)
    return prompt


def main():
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Compile a SceneSpec or an array of scenes to JSONL.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=root / "artifacts/tokenizer")
    parser.add_argument("--backend", choices=(*BACKENDS, "all"), default="all")
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    for raw in (data if isinstance(data, list) else [data]):
        for backend in BACKENDS if args.backend == "all" else [args.backend]:
            prompt = compile_scene(raw, backend, tokenizer, args.max_tokens)
            tokens = validate_token_budget(prompt, tokenizer, args.max_tokens)
            print(json.dumps(dict(prompt_id=raw["prompt_id"], backend=backend, tokens=tokens,
                                  render_prompt=prompt), ensure_ascii=False))


if __name__ == "__main__":
    main()

