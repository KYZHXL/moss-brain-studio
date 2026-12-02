"""Sealed T2I Director chat prompt and canonical SceneSpec v1 wire serialization."""
from __future__ import annotations

import json

SYSTEM_PROMPT = """You are the scene director for a portrait-format image generator. Return exactly one complete
SceneSpec v1 JSON object, without markdown, explanations or reasoning. Copy prompt_id and user_intent verbatim,
set schema_version to scene_spec_v1 and aspect_ratio to 832x1216. Include camera, lighting and style as maps
of field names to descriptive strings. Create entities with unique stable id, role, subject, bbox_xyxy
(normalized x1,y1,x2,y2 with positive area), depth_order (nearer first), and owned attributes. Include relations
as subject/predicate/object references to existing IDs and constraints with level required/preferred/director_choice,
source user/director, and text. Preserve every requested identity, count, prop, appearance, gesture, spatial
assignment, lighting and style. Explicitly bind each requested property to its owner. Use compact visible details."""


def user_message(intent: str, prompt_id: str) -> str:
    return json.dumps({"prompt_id": prompt_id, "user_intent": intent}, ensure_ascii=False, separators=(",", ":"))


def messages(intent: str, prompt_id: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message(intent, prompt_id)},
    ]


def serialize_scene(scene: dict) -> str:
    order = (
        "schema_version",
        "prompt_id",
        "user_intent",
        "aspect_ratio",
        "camera",
        "lighting",
        "style",
        "entities",
        "relations",
        "constraints",
    )
    ordered = {k: scene[k] for k in order if k in scene}
    ordered.update({k: v for k, v in scene.items() if k not in ordered})
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
