"""Phase 2C natural compiler with deterministic anti-hallucination guardrails for MOSS-Image.

Guardrails included in `compile_scene(..., apply_guardrails=True)`:
  1. Scenic/atmospheric nouns (e.g. sunset/sky/falling leaves/snow/rain/晚霞/枫叶) are never folded
     into a character's `with <prop>` clause or bogus `wears`/`holds` relations unless explicitly held.
  2. Director gesture/interaction boilerplate (`with room for the visible gesture`, `and the point
     where they interact`) is automatically neutralized when the user's prompt did not ask for a
     hand gesture or object-contact interaction, preventing unrequested extreme foreshortening hands.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re
import unicodedata

from moss_brain.contracts.compiler_legacy import _location, _words, compile_scene as _legacy_compile
from moss_brain.contracts.scene_schema import Entity, SceneSpec
from moss_brain.contracts.validators import validate_scene, validate_token_budget

SUBJECTS = {"primary_subject", "secondary_subject"}

_EXPLICIT_GESTURE_RE = re.compile(
    r"(?:手|指|握|拿|捧|牵|抱|举|伸|抓|接住|比心|比耶|挥|摸|扶|提着|提灯|托|捏|拉|推|递|互动|触碰|"
    r"\b(?:hand|hands|finger|fingers|gesture|gesturing|hold|holding|held|grab|grabbing|reach|reaching|"
    r"catch|catching|touch|touching|point|pointing|wave|waving|hug|hugging|carry|carrying|lift|lifting|"
    r"interact|interacting|clasp|clasping)\b)",
    re.I,
)

_SCENIC_NON_PROP_RE = re.compile(
    r"(?:晚霞|朝霞|霞光|落日|夕阳|日落|日出|天空|云彩|云朵|星空|银河|月光|阳光|日光|雨丝|雨滴|细雨|暴雨|"
    r"雪花|飞雪|飘雪|风|雾|薄雾|枫叶|红叶|落叶|樱花|花瓣|树叶|树枝|树下|大树|森林|海面|海浪|夕照|"
    r"\b(?:sunset|sunrise|twilight|dusk|dawn|afterglow|sky|clouds?|sunlight|moonlight|starlight|"
    r"rain|raindrops?|snow|snowflakes?|wind|fog|mist|maple\s+lea(?:f|ves)|falling\s+lea(?:f|ves)|"
    r"autumn\s+lea(?:f|ves)|cherry\s+blossoms?|petals?|foliage|trees?)\b)",
    re.I,
)

_ATMOSPHERIC_WEAR_BLOCK_RE = re.compile(
    r"(?:晚霞|朝霞|霞光|落日|夕阳|日落|日出|天空|云彩|星空|银河|月光|阳光|雨|雪|风|雾|大树|树下|"
    r"\b(?:sunset|sunrise|twilight|dusk|dawn|afterglow|sky|clouds?|sunlight|moonlight|starlight|rain|snow|wind|fog|mist)\b)",
    re.I,
)

_GESTURE_BOILERPLATE_RULES = (
    (
        re.compile(r"\bsingle-subject portrait with room for the visible gesture\b", re.I),
        "single-subject portrait with natural relaxed posture",
    ),
    (
        re.compile(r"\bwith room for the visible gesture\b", re.I),
        "with natural relaxed posture",
    ),
    (
        re.compile(r"\bincluding both forms and the point where they interact\b", re.I),
        "with balanced cinematic framing",
    ),
    (
        re.compile(r"\band the point where they interact\b", re.I),
        "with balanced framing",
    ),
    (
        re.compile(r"\bat the point where they interact\b", re.I),
        "in balanced framing",
    ),
)


def _user_requested_gesture(intent: str) -> bool:
    return bool(_EXPLICIT_GESTURE_RE.search(intent or ""))


def _is_scenic_non_prop(subject: str) -> bool:
    return bool(_SCENIC_NON_PROP_RE.search(subject or ""))


def _is_atmospheric_unwearable(subject: str) -> bool:
    return bool(_ATMOSPHERIC_WEAR_BLOCK_RE.search(subject or ""))


def sanitize_director_prompt_text(prompt: str, user_intent: str) -> str:
    """Strip hallucinated gesture/interaction boilerplate when user_intent did not ask for gestures."""
    if _user_requested_gesture(user_intent):
        return prompt
    out = prompt
    for pat, repl in _GESTURE_BOILERPLATE_RULES:
        out = pat.sub(repl, out)
    # Also remove bogus 'wears the <atmospheric>' clauses if already rendered
    out = re.sub(
        r"\bthe\s+[^.]+?\s+wears\s+the\s+[^.]+?(?:晚霞|朝霞|落日|夕阳|天空|sunset|dusk|sky)[^.]*\.\s*",
        "",
        out,
        flags=re.I,
    )
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def _entity_caption(entity: Entity) -> str:
    detail = (
        f"{_words(key)}: {value}"
        for key, value in sorted(entity.attributes.items())
        if value.strip() != entity.subject.strip()
    )
    return ", ".join([entity.subject, *detail])


def _fold_props(scene: SceneSpec, *, apply_guardrails: bool = True):
    subjects = [e for e in scene.entities if e.role in SUBJECTS]
    entities_by_id = {e.id: e for e in scene.entities}
    allow_scenic_hold = _user_requested_gesture(scene.user_intent)

    held = set()
    for r in scene.relations:
        if r.predicate in {"holds", "wears"}:
            obj = entities_by_id.get(r.object)
            if apply_guardrails and obj is not None:
                if r.predicate == "wears" and _is_atmospheric_unwearable(obj.subject):
                    continue
                if r.predicate == "holds" and _is_scenic_non_prop(obj.subject) and not allow_scenic_hold:
                    continue
            held.add(r.object)

    folded, attached = set(), defaultdict(list)
    for prop in scene.entities:
        if prop.role != "object":
            continue
        if apply_guardrails and _is_scenic_non_prop(prop.subject) and prop.id not in held:
            # Never fold scenic/atmospheric elements (sunset, falling leaves, sky) into `with ...`
            continue
        if prop.id in held:
            folded.add(prop.id)
            continue
        x0, y0, x1, y1 = prop.bbox_xyxy
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        candidates = []
        for owner in subjects:
            left, top, right, bottom = owner.bbox_xyxy
            if left <= x <= right and top <= y <= bottom:
                overlap = (min(right, x1) - max(left, x0)) * (min(bottom, y1) - max(top, y0))
                distance = (x - (left + right) / 2) ** 2 + (y - (top + bottom) / 2) ** 2
                candidates.append((-overlap, distance, owner.id, owner))
        if candidates:
            owner = min(candidates, key=lambda item: item[:3])[3]
            folded.add(prop.id)
            if prop.subject.casefold() not in owner.subject.casefold():
                attached[owner.id].append(_entity_caption(prop))
    return folded, attached


def _compact(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKC", text).casefold()
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def _natural(scene: SceneSpec, *, apply_guardrails: bool = True) -> str:
    folded, attached = _fold_props(scene, apply_guardrails=apply_guardrails)
    visible = [e for e in scene.entities if e.id not in folded]
    depths = sorted({e.depth_order for e in visible})
    parts = []
    for e in visible:
        pos = _location(e)
        if len(depths) >= 2:
            if e.depth_order == depths[0]:
                plane = "foreground"
            elif e.depth_order == depths[-1] and e.role not in SUBJECTS:
                plane = "background"
            else:
                plane = "middle distance"
            pos += " " + plane
        caption = _entity_caption(e)
        for prop in attached[e.id]:
            caption += ", with " + prop
        parts.append(f"At the {pos}, {caption}.")

    settings = [", ".join(_words(v) for _, v in sorted(m.items())) for m in (scene.camera, scene.lighting, scene.style)]
    if apply_guardrails and not _user_requested_gesture(scene.user_intent):
        settings = [sanitize_director_prompt_text(s, scene.user_intent) for s in settings]

    structural = _compact(" ".join(settings))
    context = list(settings)
    entities = {e.id: e for e in scene.entities}
    names = {e.id: f"the {e.subject} ({_location(e)})" for e in scene.entities}
    allow_scenic_hold = _user_requested_gesture(scene.user_intent)

    for r in scene.relations:
        obj = entities[r.object]
        if apply_guardrails:
            if r.predicate == "wears" and _is_atmospheric_unwearable(obj.subject):
                continue
            if r.predicate == "holds" and _is_scenic_non_prop(obj.subject) and not allow_scenic_hold:
                continue
        target = names[r.object]
        if r.object in folded and r.predicate in {"holds", "wears"}:
            target = f"the {_entity_caption(obj)} ({_location(obj)})"
        context.append(f"{names[r.subject]} {_words(r.predicate)} {target}")

    for c in scene.constraints:
        norm = _compact(c.text)
        if c.source == "director" and norm and norm in structural:
            continue
        clause = c.text
        if c.entity_id is not None:
            clause = f"{names[c.entity_id]}: {clause}"
            if c.attribute is not None:
                clause += f" ({_words(c.attribute)}: {c.value})"
        context.append(clause)
    prompt = " ".join([*parts, ". ".join(s.rstrip(". ") for s in context if s.strip()) + "."])
    if apply_guardrails:
        prompt = sanitize_director_prompt_text(prompt, scene.user_intent)
    return prompt


def compile_scene(
    raw: dict | SceneSpec,
    backend: str,
    tokenizer,
    max_tokens: int = 4096,
    *,
    apply_guardrails: bool = True,
) -> str:
    if backend != "natural":
        return _legacy_compile(raw, backend, tokenizer, max_tokens)
    prompt = _natural(validate_scene(raw), apply_guardrails=apply_guardrails)
    validate_token_budget(prompt, tokenizer, max_tokens)
    return prompt


def main():
    import argparse
    import json
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description="Compile SceneSpec v1 to a budget-checked natural prompt.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--tokenizer", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--backend", choices=("natural",), default="natural")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--no-guardrails", action="store_true")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    data = json.loads(args.input.read_text(encoding="utf-8-sig"))
    for scene in (data if isinstance(data, list) else [data]):
        prompt = compile_scene(scene, args.backend, tokenizer, args.max_tokens, apply_guardrails=not args.no_guardrails)
        tokens = validate_token_budget(prompt, tokenizer, args.max_tokens)
        print(
            json.dumps(
                {"prompt_id": scene["prompt_id"], "backend": args.backend, "tokens": tokens, "render_prompt": prompt},
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
