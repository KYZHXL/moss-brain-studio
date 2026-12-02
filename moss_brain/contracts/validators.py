"""Validate SceneSpec at the plan boundary and token budgets at the render boundary."""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import asdict
from typing import Any

from moss_brain.contracts.scene_schema import BBox, Constraint, Entity, Relation, SceneSpec


class SceneValidationError(ValueError):
    pass


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SceneValidationError(f"{path}: expected nonempty string")
    return value.strip()


def _array(value: Any, path: str) -> list | tuple:
    if not isinstance(value, (list, tuple)):
        raise SceneValidationError(f"{path}: expected array")
    return value


def _object(value, path, required, optional=()):
    if not isinstance(value, dict):
        raise SceneValidationError(f"{path}: expected object")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise SceneValidationError(f"{path}: missing {sorted(missing)}, unexpected {list(extra)}")
    return value


def _attributes(value, path, *, allow_empty=False):
    if not isinstance(value, dict) or (not allow_empty and not value):
        raise SceneValidationError(f"{path}: expected {'a' if allow_empty else 'a nonempty'} string map")
    result = {}
    for key, item in value.items():
        key = _text(key, path)
        if key in result:
            raise SceneValidationError(f"{path}: duplicate key {key!r}")
        result[key] = _text(item, f"{path}.{key}")
    return result


def validate_bbox(value, path="bbox_xyxy") -> BBox:
    coords = _array(value, path)
    if len(coords) != 4 or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in coords):
        raise SceneValidationError(f"{path}: expected four finite normalized numbers in [0,1]")
    x0, y0, x1, y1 = coords
    if x0 >= x1 or y0 >= y1:
        raise SceneValidationError(f"{path}: empty or inverted xyxy box")
    return tuple(float(x) for x in coords)


def _identifier(value, path):
    value = _text(value, path)
    if not re.fullmatch(r"[\w-]+", value):
        raise SceneValidationError(f"{path}: expected an identifier")
    return value


def _entities(raw, boxes):
    if not isinstance(boxes, dict):
        raise SceneValidationError("layout_boxes: expected entity_id -> normalized xyxy")
    entities = {}
    for i, item in enumerate(_array(raw, "entities")):
        path = f"entities[{i}]"
        _object(item, path, ("id", "role", "subject", "depth_order", "attributes"), ("bbox_xyxy",))
        eid = _identifier(item["id"], path + ".id")
        if eid in entities:
            raise SceneValidationError(f"{path}: duplicate id {eid}")
        bbox = validate_bbox(item.get("bbox_xyxy", boxes.get(eid)), path + ".bbox_xyxy")
        if eid in boxes and validate_bbox(boxes[eid], f"layout_boxes.{eid}") != bbox:
            raise SceneValidationError(f"{path}: conflicting boxes for {eid}")
        depth = item["depth_order"]
        if type(depth) is not int or depth < 0:
            raise SceneValidationError(f"{path}.depth_order: expected nonnegative integer (nearest first)")
        attrs = _attributes(item["attributes"], path + ".attributes", allow_empty=True)
        entities[eid] = Entity(eid, _text(item["role"], path + ".role"),
                               _text(item["subject"], path + ".subject"), bbox, depth, attrs)
    if not entities or boxes.keys() - entities.keys():
        raise SceneValidationError("layout_boxes: expected at least one entity and an owner for every box")
    return entities


def _check_spatial(rel, entities):
    a = entities[rel.subject]
    b = entities[rel.object]
    ax, ay, ar, ab = a.bbox_xyxy
    bx, by, br, bb = b.bbox_xyxy
    predicate = rel.predicate
    ordered = {
        "left_of": ax + ar < bx + br, "right_of": ax + ar > bx + br,
        "above": ay + ab < by + bb, "below": ay + ab > by + bb,
        "in_front_of": a.depth_order < b.depth_order, "behind": a.depth_order > b.depth_order,
    }
    overlaps = max(ax, bx) < min(ar, br) and max(ay, by) < min(ab, bb)
    if predicate.startswith("occludes"):
        valid = overlaps and a.depth_order < b.depth_order
    elif predicate in ("overlaps", "overlaps_with"):
        valid = overlaps
    else:
        valid = ordered.get(predicate, True)
    if not valid:
        raise SceneValidationError(f"relation {rel}: conflicts with box or depth order")


def _relations(raw, entities):
    result = []
    for i, item in enumerate(_array(raw, "relations")):
        path = f"relations[{i}]"
        keys = ("subject", "predicate", "object")
        _object(item, path, keys)
        relation = Relation(*(_text(item[key], f"{path}.{key}") for key in keys))
        if relation.subject not in entities or relation.object not in entities:
            missing = sorted({relation.subject, relation.object} - entities.keys())
            raise SceneValidationError(f"{path}: unknown entity {missing}; declared IDs: {list(entities)}")
        if relation.subject == relation.object:
            raise SceneValidationError(f"{path}: self relation")
        _check_spatial(relation, entities)
        result.append(relation)
    return tuple(result)


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).rstrip(".。!")


def _constraints(raw, entities):
    result, claims, polarities = [], {}, {}
    for i, item in enumerate(_array(raw, "constraints")):
        path = f"constraints[{i}]"
        _object(item, path, ("level", "source", "text"), ("entity_id", "attribute", "value"))
        level = item["level"]
        if level not in ("required", "preferred", "director_choice"):
            raise SceneValidationError(f"{path}.level: unsupported constraint level")
        source, caption = (_text(item[key], f"{path}.{key}") for key in ("source", "text"))
        owner, attr, value = (item.get(k) for k in ("entity_id", "attribute", "value"))
        if owner is not None:
            owner = _identifier(owner, path + ".entity_id")
            if owner not in entities:
                raise SceneValidationError(f"{path}.entity_id: unknown entity {owner}")
        if attr is not None or value is not None:
            if owner is None:
                raise SceneValidationError(f"{path}: attribute constraints require entity_id")
            attr, value = _text(attr, path + ".attribute"), _text(value, path + ".value")
            if level == "required":
                key = (owner, attr)
                existing = claims.get(key, entities[owner].attributes.get(attr))
                if existing is not None and _normalized(value) != _normalized(existing):
                    raise SceneValidationError(f"{path}: contradictory required value for {owner}.{attr}")
                claims[key] = value
        if level == "required":
            # Free text admits explicit negation checks. Use structured claims
            # for exact cross-constraint attribute consistency, including Chinese.
            body = _normalized(caption)
            negation = re.match(r"^(?:no\s+|not\s+|without\s+|禁止|不得|不要|不能有)", body)
            key = (owner, body[negation.end():].strip() if negation else body)
            negative = bool(negation)
            if key in polarities and polarities[key] != negative:
                raise SceneValidationError(f"{path}: contradictory required statements")
            polarities[key] = negative
        result.append(Constraint(level, source, caption, owner, attr, value))
    return tuple(result)


def validate_scene(raw: dict | SceneSpec) -> SceneSpec:
    """Accept the sealed wire representation or revalidate an in-memory SceneSpec."""
    if isinstance(raw, SceneSpec):
        raw = asdict(raw)
    fields = ("schema_version", "prompt_id", "user_intent", "aspect_ratio", "entities",
              "camera", "lighting", "style", "relations", "constraints")
    _object(raw, "scene", fields, ("layout_boxes",))
    if raw["schema_version"] != "scene_spec_v1" or raw["aspect_ratio"] != "832x1216":
        raise SceneValidationError("expected scene_spec_v1 and Sprint-1 canvas 832x1216")
    entities = _entities(raw["entities"], raw.get("layout_boxes", {}))
    return SceneSpec(raw["schema_version"], _identifier(raw["prompt_id"], "prompt_id"),
                     _text(raw["user_intent"], "user_intent"), raw["aspect_ratio"],
                     *(_attributes(raw[key], key) for key in ("camera", "lighting", "style")),
                     tuple(entities.values()), _relations(raw["relations"], entities),
                     _constraints(raw["constraints"], entities))


def validate_token_budget(prompt: str, tokenizer, max_tokens: int = 4096) -> int:
    """Match official encode_prompt template and count before its truncation."""
    if type(max_tokens) is not int or not 1 <= max_tokens <= 4096:
        raise ValueError("MOSS max_tokens must be an integer between 1 and 4096")
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True)
    count = len(tokenizer(formatted, truncation=False)["input_ids"])
    if count > max_tokens:
        raise SceneValidationError(f"templated prompt requires {count} tokens, limit is {max_tokens}")
    return count

