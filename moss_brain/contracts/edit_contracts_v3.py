"""Phase 3 Sprint 3 Production EditPlan v3 Contracts, Unified Drop-Ref Positive-Only Prompt Compiler,
Cross-Shot Keep-Head Support, and Disk-Persisted Atomic SessionLedger.

Strictly extends (never mutates) Sprint 2 frozen artifacts and Phase 2B scene_schema.py.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Literal

from moss_brain.contracts.scene_schema import BBox, Relation, SceneState

Decision = Literal["edit", "reject_regen", "needs_review", "noop"]
OpKind = Literal[
    "repair_to_spec",
    "local_attr_edit",
    "outfit_change",
    "relight",
    "erase_object",
    "bg_replace",
    "new_shot_keep_identity",
    "none",
]
RouteHint = Literal[
    "in_place_local",
    "global_preserve",
    "erase_or_replace",
    "cross_shot_keep_head",
    "none",
]
ReasonCode = Literal[
    "spec_mismatch",
    "user_requested_edit",
    "extra_object",
    "major_anatomy_defect",
    "target_ambiguous",
    "already_clean",
    "new_shot_continuity",
]

VALID_DECISIONS = frozenset({"edit", "reject_regen", "needs_review", "noop"})
VALID_OP_KINDS = frozenset({
    "repair_to_spec",
    "local_attr_edit",
    "outfit_change",
    "relight",
    "erase_object",
    "bg_replace",
    "new_shot_keep_identity",
    "none",
})
VALID_ROUTES = frozenset({
    "in_place_local",
    "global_preserve",
    "erase_or_replace",
    "cross_shot_keep_head",
    "none",
})
VALID_REASONS = frozenset({
    "spec_mismatch",
    "user_requested_edit",
    "extra_object",
    "major_anatomy_defect",
    "target_ambiguous",
    "already_clean",
    "new_shot_continuity",
})


class ContractViolationError(ValueError):
    """Raised when an EditPlan v3 violates schema, FL06, coordinate, or state-write invariants."""


def has_valid_content(value: Any) -> bool:
    """FL06 permanent fix: require >=1 Unicode letter/digit (L*/N*) after NFKC normalization."""
    if not isinstance(value, str):
        return False
    normalized = unicodedata.normalize("NFKC", value)
    return any(unicodedata.category(ch)[0] in {"L", "N"} for ch in normalized)


def parse_box_1000(box: Any) -> BBox:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ContractViolationError(f"Expected 4-element bbox, got {box!r}")
    coords = []
    for v in box:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ContractViolationError(f"BBox coordinate must be int in [0,1000], got {v!r}")
        if v < 0 or v > 1000:
            raise ContractViolationError(f"BBox coordinate out of [0,1000]: {v}")
        coords.append(v)
    x0, y0, x1, y1 = coords
    if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
        raise ContractViolationError(f"Non-positive or inverted bbox_1000: {coords}")
    return (x0 / 1000.0, y0 / 1000.0, x1 / 1000.0, y1 / 1000.0)


@dataclass(frozen=True)
class AttributeDelta:
    entity_id: str
    scope: Literal["shot", "identity"]
    key: str
    value: str


@dataclass(frozen=True)
class FillSpec:
    fill_content: str
    style: str
    lighting: str
    color_temp: str


@dataclass(frozen=True)
class EditPlanV3:
    decision: Decision
    op_kind: OpKind
    target_ref: str
    route_hint: RouteHint
    reason_code: ReasonCode
    regions_1000: tuple[tuple[int, int, int, int], ...]
    preserve_entity_ids: tuple[str, ...]
    attribute_deltas: tuple[AttributeDelta, ...]
    fill_spec: FillSpec | None
    change_summary_en: str

    @property
    def regions_norm(self) -> tuple[BBox, ...]:
        return tuple(parse_box_1000(b) for b in self.regions_1000)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "op_kind": self.op_kind,
            "target_ref": self.target_ref,
            "route_hint": self.route_hint,
            "reason_code": self.reason_code,
            "regions_1000": [list(b) for b in self.regions_1000],
            "preserve_entity_ids": list(self.preserve_entity_ids),
            "attribute_deltas": [asdict(d) for d in self.attribute_deltas],
            "fill_spec": asdict(self.fill_spec) if self.fill_spec is not None else None,
            "change_summary_en": self.change_summary_en,
        }


@dataclass(frozen=True)
class TrustedEditContext:
    source_image_path: str
    source_image_sha256: str
    base_state_version: str
    user_request_zh: str
    authorized_identity_writes: frozenset[tuple[str, str]] = frozenset()
    allow_scene_edit: bool = True


def scene_state_from_dict(raw: dict[str, Any]) -> SceneState:
    return SceneState(
        version=str(raw["version"]),
        shot_id=str(raw["shot_id"]),
        identity_attributes=copy.deepcopy(raw["identity_attributes"]),
        shot_attributes=copy.deepcopy(raw["shot_attributes"]),
        relations=tuple(Relation(r[0], r[1], r[2]) for r in raw.get("relations", [])),
        occlusion_order=tuple(raw.get("occlusion_order", [])),
        assets=tuple(raw.get("assets", [])),
    )


def scene_state_to_dict(state: SceneState) -> dict[str, Any]:
    return {
        "version": state.version,
        "shot_id": state.shot_id,
        "identity_attributes": copy.deepcopy(state.identity_attributes),
        "shot_attributes": copy.deepcopy(state.shot_attributes),
        "relations": [[r.subject, r.predicate, r.object] for r in state.relations],
        "occlusion_order": list(state.occlusion_order),
        "assets": list(state.assets),
    }


def scene_spec_to_scene_state_v1(scene_spec: dict[str, Any], shot_id: str | None = None) -> SceneState:
    """Deterministically convert a Phase 2C validated SceneSpec v1 dict into a Phase 3 canonical SceneState v1."""
    entities = scene_spec.get("entities") or []
    id_attrs: dict[str, dict[str, str]] = {}
    shot_attrs: dict[str, dict[str, str]] = {}
    occ_items: list[tuple[int, str]] = []

    char_entities = [e for e in entities if e.get("role") in ("primary_subject", "secondary_subject")]
    if not char_entities and entities:
        char_entities = [entities[0]]

    for idx, ent in enumerate(char_entities, 1):
        eid = str(ent.get("id") or f"subject{idx}").strip()
        subj = str(ent.get("subject") or "character").strip()
        attrs = ent.get("attributes") or {}
        hair = str(attrs.get("hair") or attrs.get("hair_color") or "").strip()
        eyes = str(attrs.get("eyes") or attrs.get("eye_color") or "").strip()
        outfit = str(attrs.get("outfit") or attrs.get("clothing") or "").strip()
        pose = str(attrs.get("pose") or attrs.get("action") or "").strip()
        held = str(attrs.get("held_item") or attrs.get("prop") or attrs.get("item") or "").strip()

        # Build concise concrete visual summary for Stage 2 native grounding & E1 preservation clauses
        summary_parts = [p for p in (hair, subj) if p]
        summary = " ".join(summary_parts) if summary_parts else subj

        id_entry: dict[str, str] = {"summary": summary}
        if hair:
            id_entry["hair_color"] = hair
        if eyes:
            id_entry["eye_color"] = eyes
        id_attrs[eid] = id_entry

        shot_entry: dict[str, str] = {}
        if outfit:
            shot_entry["outfit"] = outfit
        if pose:
            shot_entry["pose"] = pose
        if held:
            shot_entry["held_item"] = held
        for k, v in attrs.items():
            if k not in ("hair", "hair_color", "eyes", "eye_color", "outfit", "clothing", "pose", "action", "held_item", "prop", "item"):
                sv = str(v).strip()
                if sv:
                    shot_entry[str(k)] = sv
        if not shot_entry:
            shot_entry["appearance"] = summary
        shot_attrs[eid] = shot_entry
        occ_items.append((int(ent.get("depth_order", idx)), eid))

    lighting = scene_spec.get("lighting") or {}
    light_str = ", ".join(str(x).strip() for x in (lighting.get("primary"), lighting.get("time_of_day")) if x)
    shot_attrs["scene_environment"] = {
        "setting": str(scene_spec.get("user_intent") or "anime scene").strip(),
        "lighting": light_str or "natural anime lighting",
    }

    rels = []
    for r in scene_spec.get("relations") or []:
        if isinstance(r, dict) and all(k in r for k in ("subject", "predicate", "object")):
            rels.append(Relation(str(r["subject"]), str(r["predicate"]), str(r["object"])))
        elif isinstance(r, (list, tuple)) and len(r) == 3:
            rels.append(Relation(str(r[0]), str(r[1]), str(r[2])))

    occ_items.sort(key=lambda t: t[0])
    return SceneState(
        version="v1",
        shot_id=shot_id or f"{scene_spec.get('prompt_id', 't2i')}_shot1",
        identity_attributes=id_attrs,
        shot_attributes=shot_attrs,
        relations=tuple(rels),
        occlusion_order=tuple(eid for _, eid in occ_items),
        assets=(),
    )


def parse_and_validate_edit_plan_v3(raw: dict[str, Any], state: SceneState) -> EditPlanV3:
    """Strictly parse raw JSON dict into validated EditPlanV3 against SceneState closed enums."""
    if not isinstance(raw, dict):
        raise ContractViolationError("EditPlanV3 must be a JSON object")
    required_keys = {
        "decision",
        "op_kind",
        "target_ref",
        "route_hint",
        "reason_code",
        "regions_1000",
        "preserve_entity_ids",
        "attribute_deltas",
        "fill_spec",
        "change_summary_en",
    }
    missing = required_keys - set(raw.keys())
    extra = set(raw.keys()) - required_keys
    if missing or extra:
        raise ContractViolationError(f"EditPlanV3 key mismatch: missing={sorted(missing)}, extra={sorted(extra)}")

    decision = raw["decision"]
    op_kind = raw["op_kind"]
    target_ref = raw["target_ref"]
    route_hint = raw["route_hint"]
    reason_code = raw["reason_code"]
    if decision not in VALID_DECISIONS:
        raise ContractViolationError(f"Invalid decision: {decision!r}")
    if op_kind not in VALID_OP_KINDS:
        raise ContractViolationError(f"Invalid op_kind: {op_kind!r}")
    if route_hint not in VALID_ROUTES:
        raise ContractViolationError(f"Invalid route_hint: {route_hint!r}")
    if reason_code not in VALID_REASONS:
        raise ContractViolationError(f"Invalid reason_code: {reason_code!r}")

    known_entities = set(state.identity_attributes.keys()) | set(state.shot_attributes.keys())
    valid_targets = known_entities | {"scene_environment", "extra_observed_object"}
    if not isinstance(target_ref, str) or target_ref not in valid_targets:
        raise ContractViolationError(f"Unknown target_ref {target_ref!r}; valid={sorted(valid_targets)}")

    if not has_valid_content(raw["change_summary_en"]):
        raise ContractViolationError(f"FL06 violation: empty/punctuation-only change_summary_en={raw['change_summary_en']!r}")

    raw_regions = raw["regions_1000"]
    if not isinstance(raw_regions, list) or len(raw_regions) > 3:
        raise ContractViolationError(f"regions_1000 must be a list of 0..3 boxes, got {raw_regions!r}")
    parsed_regions = []
    for box in raw_regions:
        parse_box_1000(box)
        parsed_regions.append(tuple(int(v) for v in box))

    raw_pres = raw["preserve_entity_ids"]
    if not isinstance(raw_pres, list):
        raise ContractViolationError("preserve_entity_ids must be a list")
    pres_ids = []
    for eid in raw_pres:
        if not isinstance(eid, str) or eid not in known_entities:
            raise ContractViolationError(f"Invalid preserve_entity_id: {eid!r}")
        if eid not in pres_ids:
            pres_ids.append(eid)

    raw_deltas = raw["attribute_deltas"]
    if not isinstance(raw_deltas, list):
        raise ContractViolationError("attribute_deltas must be a list")
    deltas = []
    for item in raw_deltas:
        if not isinstance(item, dict) or set(item.keys()) != {"entity_id", "scope", "key", "value"}:
            raise ContractViolationError(f"Malformed attribute_delta: {item!r}")
        eid = item["entity_id"]
        if eid not in (known_entities | {"scene_environment"}):
            raise ContractViolationError(f"Delta references unknown entity_id: {eid!r}")
        if item["scope"] not in ("shot", "identity"):
            raise ContractViolationError(f"Invalid delta scope: {item['scope']!r}")
        if not has_valid_content(item["key"]) or not has_valid_content(item["value"]):
            raise ContractViolationError(f"FL06 violation in attribute_delta: {item!r}")
        deltas.append(AttributeDelta(eid, item["scope"], item["key"].strip(), item["value"].strip()))

    raw_fill = raw["fill_spec"]
    fill_spec = None
    if raw_fill is not None:
        if not isinstance(raw_fill, dict) or set(raw_fill.keys()) != {"fill_content", "style", "lighting", "color_temp"}:
            raise ContractViolationError(f"Malformed fill_spec: {raw_fill!r}")
        for fk in ("fill_content", "style", "lighting", "color_temp"):
            if not has_valid_content(raw_fill[fk]):
                raise ContractViolationError(f"FL06 violation in fill_spec.{fk}: {raw_fill[fk]!r}")
        fill_spec = FillSpec(
            raw_fill["fill_content"].strip(),
            raw_fill["style"].strip(),
            raw_fill["lighting"].strip(),
            raw_fill["color_temp"].strip(),
        )

    if decision != "edit":
        if op_kind != "none" or route_hint != "none":
            raise ContractViolationError(f"Non-edit decision {decision!r} must have op_kind='none' and route_hint='none'")
        if deltas:
            raise ContractViolationError(f"Non-edit decision {decision!r} must not emit attribute_deltas")
    else:
        if op_kind == "none" or route_hint == "none":
            raise ContractViolationError("decision='edit' requires concrete op_kind and route_hint")
        if op_kind == "new_shot_keep_identity" and route_hint != "cross_shot_keep_head":
            raise ContractViolationError("op_kind='new_shot_keep_identity' must use route_hint='cross_shot_keep_head'")
        if route_hint == "cross_shot_keep_head" and op_kind != "new_shot_keep_identity":
            raise ContractViolationError("route_hint='cross_shot_keep_head' must use op_kind='new_shot_keep_identity'")
        if route_hint == "cross_shot_keep_head" and target_ref not in state.identity_attributes:
            raise ContractViolationError(f"cross_shot_keep_head requires a character target_ref in identity_attributes, got {target_ref!r}")
        if op_kind in ("erase_object", "bg_replace") and fill_spec is None:
            raise ContractViolationError(f"op_kind={op_kind!r} requires structured fill_spec to prevent style drift")

    return EditPlanV3(
        decision=decision,
        op_kind=op_kind,
        target_ref=target_ref,
        route_hint=route_hint,
        reason_code=reason_code,
        regions_1000=tuple(parsed_regions),
        preserve_entity_ids=tuple(pres_ids),
        attribute_deltas=tuple(deltas),
        fill_spec=fill_spec,
        change_summary_en=raw["change_summary_en"].strip(),
    )


def _next_version(version: str) -> str:
    if version.startswith("v") and version[1:].isdigit():
        return f"v{int(version[1:]) + 1}"
    return f"{version}_next"


def _next_shot_id(shot_id: str, new_version: str) -> str:
    base = re.sub(r"_shot\d+$", "", shot_id)
    m = re.search(r"_shot(\d+)$", shot_id)
    n = int(m.group(1)) + 1 if m else 2
    return f"{base}_shot{n}"


def apply_edit_plan_deterministic_v3(
    state: SceneState,
    plan: EditPlanV3,
    ctx: TrustedEditContext,
) -> tuple[SceneState, dict[str, Any]]:
    """Deterministic state machine enforcing diff(S_old, S_cand) <= AllowedPaths(op_kind, trusted_ctx)."""
    if state.version != ctx.base_state_version:
        raise ContractViolationError(f"Stale state version: state={state.version}, ctx={ctx.base_state_version}")

    if plan.decision != "edit":
        return state, {
            "execute_paintbrush": False,
            "decision": plan.decision,
            "reason_code": plan.reason_code,
            "state_changed": False,
            "old_version": state.version,
            "new_version": state.version,
            "applied_deltas": [],
            "protected_entities": sorted(set(state.identity_attributes) | set(state.shot_attributes)),
            "source_image_sha256": ctx.source_image_sha256,
        }

    new_id = copy.deepcopy(state.identity_attributes)
    new_shot = copy.deepcopy(state.shot_attributes)
    applied = []

    for d in plan.attribute_deltas:
        if plan.op_kind == "repair_to_spec":
            raise ContractViolationError(
                f"repair_to_spec must NOT mutate canonical SceneState (attempted delta {d})"
            )
        if plan.op_kind == "erase_object" and plan.target_ref == "extra_observed_object":
            raise ContractViolationError(
                f"Erasing an extra_observed_object must NOT mutate canonical SceneState (attempted delta {d})"
            )
        if d.scope == "identity":
            if (d.entity_id, d.key) not in ctx.authorized_identity_writes:
                existing = new_id.get(d.entity_id, {}).get(d.key)
                if existing is not None:
                    raise ContractViolationError(
                        f"Unauthorized identity_attributes write ({d.entity_id}.{d.key}); "
                        f"SceneState {state.version} already has {d.entity_id}.{d.key}={existing!r}. "
                        f"If repairing to match spec, use op_kind='repair_to_spec' and attribute_deltas=[]!"
                    )
                raise ContractViolationError(
                    f"Unauthorized identity_attributes write ({d.entity_id}.{d.key}); "
                    f"authorized={sorted(ctx.authorized_identity_writes)}"
                )
            if d.entity_id not in new_id:
                raise ContractViolationError(f"Cannot create new entity {d.entity_id} in identity_attributes")
            old_val = new_id[d.entity_id].get(d.key)
            new_id[d.entity_id][d.key] = d.value
            applied.append({"path": f"identity.{d.entity_id}.{d.key}", "old": old_val, "new": d.value})
            continue

        # Shot scope writes
        if plan.op_kind in ("bg_replace", "relight"):
            if d.entity_id != "scene_environment" or not ctx.allow_scene_edit:
                raise ContractViolationError(
                    f"op_kind={plan.op_kind} may only modify scene_environment shot_attributes, got {d.entity_id}"
                )
        elif plan.op_kind in ("local_attr_edit", "outfit_change"):
            if d.entity_id != plan.target_ref:
                raise ContractViolationError(
                    f"op_kind={plan.op_kind} targeting {plan.target_ref} attempted out-of-scope write on {d.entity_id}"
                )
        elif plan.op_kind == "new_shot_keep_identity":
            if d.entity_id not in (plan.target_ref, "scene_environment"):
                raise ContractViolationError(
                    f"op_kind=new_shot_keep_identity targeting {plan.target_ref} may only modify {plan.target_ref} or scene_environment shot_attributes, got {d.entity_id}"
                )
            if d.entity_id == "scene_environment" and not ctx.allow_scene_edit:
                raise ContractViolationError("Scene edit not allowed in TrustedEditContext")
        else:
            raise ContractViolationError(f"Disallowed delta {d} for op_kind={plan.op_kind}")

        if d.entity_id not in new_shot:
            new_shot[d.entity_id] = {}
        old_val = new_shot[d.entity_id].get(d.key)
        new_shot[d.entity_id][d.key] = d.value
        applied.append({"path": f"shot.{d.entity_id}.{d.key}", "old": old_val, "new": d.value})

    all_chars = sorted(k for k in (set(state.identity_attributes) | set(state.shot_attributes)) if k != "scene_environment")
    if plan.op_kind in ("bg_replace", "relight", "erase_object"):
        protected_entities = all_chars
    else:
        protected_entities = [e for e in all_chars if e != plan.target_ref]

    for e in all_chars:
        if e != plan.target_ref:
            assert new_id.get(e) == state.identity_attributes.get(e), f"Invariant breach on identity.{e}"
            assert new_shot.get(e) == state.shot_attributes.get(e), f"Invariant breach on shot.{e}"

    new_ver = _next_version(state.version)
    new_shot_id = _next_shot_id(state.shot_id, new_ver) if plan.op_kind == "new_shot_keep_identity" else state.shot_id
    candidate = SceneState(
        version=new_ver,
        shot_id=new_shot_id,
        identity_attributes=new_id,
        shot_attributes=new_shot,
        relations=state.relations,
        occlusion_order=state.occlusion_order,
        assets=state.assets,
    )
    audit = {
        "execute_paintbrush": True,
        "decision": plan.decision,
        "op_kind": plan.op_kind,
        "route_selected": plan.route_hint,
        "state_changed": bool(applied) or (new_shot_id != state.shot_id),
        "old_version": state.version,
        "new_version": candidate.version,
        "old_shot_id": state.shot_id,
        "new_shot_id": new_shot_id,
        "applied_deltas": applied,
        "protected_entities": protected_entities,
        "source_image_sha256": ctx.source_image_sha256,
    }
    return candidate, audit


def build_stage2_grounding_query_v3(plan: EditPlanV3, state: SceneState) -> str:
    """100% general native Qwen3.5 'Locate <concrete visual phrase>' query builder
    for ALL spatial routes (in_place_local, erase_or_replace, cross_shot_keep_head).
    """
    route = plan.route_hint
    op = plan.op_kind
    summary = plan.change_summary_en.strip()
    id_attrs = state.identity_attributes
    shot_attrs = state.shot_attributes
    target_ref = plan.target_ref
    subj = id_attrs.get(target_ref, {}).get("summary", "the subject")
    preserve_ids = plan.preserve_entity_ids or ()
    preserve_desc = ", ".join(
        f"{id_attrs[eid].get('summary', eid)}" for eid in preserve_ids if eid in id_attrs
    ) or "the preserved subject"

    if route == "cross_shot_keep_head":
        return (
            "Locate ONLY the character's head, face, and hair (for identity anchoring; exclude shoulders, torso, outfit, and legs) "
            "as ONE single tight bounding box."
        )

    if route == "in_place_local":
        if re.search(r"\b(eye|eyes|iris|irises)\b", summary, flags=re.I):
            is_small_nonhuman = bool(re.search(r"\b(cat|dog|pet|bird|fox|rabbit|animal)\b", subj, flags=re.I))
            if is_small_nonhuman:
                return f"Locate the head and both eyes of the {subj} (a single tight box covering the entire head and both eyes)."
            return f"Locate the {subj}'s two eyes (a single tight box covering both eyes)."
        return f"Locate the exact edited region on the {subj} described as: {summary} (a single tight box)."

    if route == "erase_or_replace" and op == "bg_replace":
        return (
            f"Locate each foreground character to keep unchanged ({preserve_desc}). "
            "Return one tight box per foreground character covering them completely from head to bottom edge."
        )

    if route == "erase_or_replace" and op == "erase_object":
        return (
            f"Edit task: {summary}\n"
            f"Locate the ENTIRE unwanted area containing ALL objects/people/foliage to remove—from the top edge down to the bottom edge including feet, shoes, and shadows—"
            f"while strictly excluding {preserve_desc} to preserve. You may return 1 unified region box if they form one continuous side/background area."
        )

    if route == "erase_or_replace":
        if plan.attribute_deltas:
            d0 = plan.attribute_deltas[0]
            old_val = shot_attrs.get(d0.entity_id, {}).get(d0.key) or id_attrs.get(d0.entity_id, {}).get(d0.key) or "the held object"
            return (
                f"Locate the {old_val}, the hands gripping its handle, and the space directly below its handle "
                f"needed for the replacement ({d0.value}) as ONE single bounding box."
            )
        return f"Locate the complete object/prop to replace and its gripping hand/handle area as ONE single bounding box: {summary}"

    raise ValueError(f"Route {route} does not need Stage 2 spatial grounding")


def _extract_positive_replacement_target(summary: str) -> str | None:
    """For 'Replace/Swap/Change <old_prop> with/to/into <new_prop>', return ONLY '<new_prop>'
    so deleted old-texture words (e.g. 'painted floral') NEVER re-enter a ref-dropped diffusion prompt.
    """
    clean = summary.strip().rstrip(".")
    m = re.search(
        r"^(?:replace|swap|change|turn|substitute)\s+.+?\s+(?:with|into|for|to)\s+(.+)$",
        clean,
        flags=re.I,
    )
    if m:
        return re.sub(r"^(?:a|an)\s+", "", m.group(1).strip(), flags=re.I)
    return None


def compile_e1_instruction_v3(plan: EditPlanV3, state: SceneState) -> str:
    """Unified Sprint 3 Paintbrush Prompt Compiler enforcing:
    1. Eye/iris bloom hygiene ('glowing' -> 'clear vibrant/bright', no internal IDs).
    2. Unified Drop-Ref Positive-Only Prompt Law for BOTH `erase_object` AND `erase_or_replace` prop swaps.
    3. Canonical identity reinforcement for `cross_shot_keep_head` (including updated eye/hair traits!).
    """
    op = plan.op_kind
    route = plan.route_hint
    summary = plan.change_summary_en.strip()
    fill = plan.fill_spec
    id_attrs = state.identity_attributes
    target_ref = plan.target_ref

    # 1. Strip internal identifier / state-version jargon & eye-bloom 'glowing' triggers
    summary = re.sub(r"\s*to match canonical SceneState v\d+\.?", ".", summary, flags=re.I).strip()
    for eid in id_attrs:
        if "_" in eid:
            desc = id_attrs[eid].get("summary") or "the character"
            summary = re.sub(rf"\bthe\s+{re.escape(eid)}'s\b", f"the {desc}'s", summary)
            summary = re.sub(rf"\b{re.escape(eid)}'s\b", f"the {desc}'s", summary)
            summary = re.sub(rf"\b{re.escape(eid)}\b", desc, summary)

    if re.search(r"\b(eye|eyes|iris|irises)\b", summary, flags=re.I):
        summary = re.sub(r"\bbright\s+glowing\b", "clear vibrant", summary, flags=re.I)
        summary = re.sub(r"\bglowing\b", "clear bright", summary, flags=re.I)

    # 2. Cross-shot Keep-Head new shot compiler (identity anchored on head ref_kv + latest canonical SceneState!)
    if route == "cross_shot_keep_head":
        attrs = id_attrs.get(target_ref, {})
        subj = attrs.get("summary", "the character")
        traits = []
        if attrs.get("hair_color"):
            traits.append(f"{attrs['hair_color']} hair")
        if attrs.get("eye_color"):
            ec = re.sub(r"\bglowing\b", "clear vibrant", str(attrs["eye_color"]), flags=re.I)
            traits.append(f"{ec} eyes")
        trait_str = f" with {', '.join(traits)}" if traits else ""
        return (
            f"Create a new high-detail Japanese anime illustration shot of the exact same {subj}{trait_str} "
            f"from the reference head, strictly preserving her exact facial features, eye shape, {attrs.get('hair_color', '')} hair, bangs, and head silhouette. "
            f"{summary.rstrip('.')}. "
            f"Keep crisp consistent Japanese anime cel-shaded illustration style, clean anatomy, and natural lighting."
        )

    # Build preservation clauses for in-place / global / erase-replace edits
    preserve_clauses = []
    all_chars = [k for k in id_attrs if k != "scene_environment"]
    for eid in all_chars:
        desc = id_attrs[eid].get("summary") or eid
        if eid != target_ref or op in ("bg_replace", "relight", "erase_object"):
            preserve_clauses.append(f"{desc} completely unchanged")
        else:
            preserve_clauses.append(f"{desc}'s facial identity, hair, and overall pose")
    if op in ("bg_replace", "relight"):
        preserve_clauses.append("the characters' left-right positions, held items, and crisp Japanese anime illustration style")
    else:
        preserve_clauses.append("the existing background, lighting, framing, and crisp Japanese anime illustration style")
    preserve_str = "Strictly preserve " + ", ".join(preserve_clauses) + "."

    # 3A. Drop-Ref Positive-Only Law for `erase_object`
    if op == "erase_object" and fill is not None:
        fc = fill.fill_content.strip().rstrip(".")
        return (
            f"Fill the edited region with a completely deserted, unobstructed {fc}, "
            f"showing only clean empty architecture and floor with zero people and zero foliage, "
            f"rendered in crisp Japanese {fill.style} illustration style with {fill.lighting} and {fill.color_temp} matching the untouched side. "
            f"{preserve_str}"
        )

    # 3B. Drop-Ref Positive-Only Law for `erase_or_replace` prop replacement (fixes S2_07 old-texture echo!)
    if route == "erase_or_replace" and op == "local_attr_edit":
        pos_target = _extract_positive_replacement_target(summary)
        if pos_target:
            return (
                f"In the edited region, cleanly draw a plain, completely blank, unadorned {pos_target}, "
                f"naturally held by the character's hands with clean fingers and seamless integration into the surrounding outfit and lighting. "
                f"{preserve_str}"
            )

    parts = [summary.rstrip(".") + "."]
    if fill is not None:
        parts.append(
            f"Fill the edited region with {fill.fill_content}, rendered in {fill.style} "
            f"with {fill.lighting} and {fill.color_temp} matching the rest of the illustration."
        )
    parts.append(preserve_str)
    return " ".join(parts)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SessionLedger:
    """Disk-persisted atomic staging / commit / rollback ledger for multi-turn visual editing sessions."""

    def __init__(self, ledger_path: Path):
        self.ledger_path = Path(ledger_path)
        self.data: dict[str, Any] = {}
        self._staged: dict[str, Any] | None = None
        if self.ledger_path.is_file():
            self.data = json.loads(self.ledger_path.read_text(encoding="utf-8-sig"))

    @classmethod
    def create(
        cls,
        session_dir: Path,
        initial_state: SceneState,
        initial_image_path: Path,
        session_name: str = "session",
    ) -> "SessionLedger":
        session_dir = Path(session_dir)
        session_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = session_dir / "ledger.json"
        bj = timezone(timedelta(hours=8))
        img_sha = sha256_file(initial_image_path)
        ledger = cls(ledger_path)
        ledger.data = {
            "session_name": session_name,
            "created_at_beijing": datetime.now(bj).strftime("%Y-%m-%d %H:%M:%S+08:00"),
            "history": [
                {
                    "turn_index": 0,
                    "version": initial_state.version,
                    "shot_id": initial_state.shot_id,
                    "state": scene_state_to_dict(initial_state),
                    "image_path": str(initial_image_path),
                    "image_sha256": img_sha,
                    "identity_anchor_image": str(initial_image_path),
                    "status": "committed",
                    "decision": "init",
                }
            ],
            "events": [],
        }
        ledger.save()
        return ledger

    def save(self) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.ledger_path)

    @property
    def current(self) -> dict[str, Any]:
        return self.data["history"][-1]

    @property
    def current_state(self) -> SceneState:
        return scene_state_from_dict(self.current["state"])

    @property
    def next_turn_index(self) -> int:
        return len(self.data["events"]) + 1

    def stage(self, plan: EditPlanV3, ctx: TrustedEditContext) -> tuple[SceneState, dict[str, Any]]:
        if self._staged is not None:
            raise RuntimeError("A candidate state is already staged; commit or rollback first")
        cand, audit = apply_edit_plan_deterministic_v3(self.current_state, plan, ctx)
        self._staged = {"candidate_state": cand, "audit": audit, "plan": plan, "ctx": ctx}
        return cand, audit

    def commit_noop_or_guard(self, user_request_zh: str) -> dict[str, Any]:
        """Record a 0-GPU non-edit decision (noop / reject_regen / needs_review) without mutating history."""
        if self._staged is None:
            raise RuntimeError("Nothing staged")
        st = self._staged
        assert not st["audit"]["execute_paintbrush"], "Use commit_edit() for edit turns"
        bj = timezone(timedelta(hours=8))
        ev = {
            "turn_index": self.next_turn_index,
            "timestamp_beijing": datetime.now(bj).strftime("%Y-%m-%d %H:%M:%S+08:00"),
            "user_request_zh": user_request_zh,
            "decision": st["plan"].decision,
            "reason_code": st["plan"].reason_code,
            "executed_gpu": False,
            "state_version_before": self.current["version"],
            "state_version_after": self.current["version"],
            "audit": st["audit"],
        }
        self.data["events"].append(ev)
        self._staged = None
        self.save()
        return ev

    def commit_edit(
        self,
        user_request_zh: str,
        output_image_path: Path,
        compiled_instruction_en: str,
        metrics: dict[str, Any],
        update_identity_anchor: bool = False,
    ) -> dict[str, Any]:
        if self._staged is None:
            raise RuntimeError("Nothing staged")
        st = self._staged
        cand: SceneState = st["candidate_state"]
        img_sha = sha256_file(output_image_path)
        bj = timezone(timedelta(hours=8))
        # If an authorized identity write succeeded (e.g. eye color changed), promote new image as identity anchor!
        has_id_write = any(d["path"].startswith("identity.") for d in st["audit"].get("applied_deltas", []))
        anchor_img = str(output_image_path) if (update_identity_anchor or has_id_write) else self.current["identity_anchor_image"]
        turn_idx = self.next_turn_index
        entry = {
            "turn_index": turn_idx,
            "timestamp_beijing": datetime.now(bj).strftime("%Y-%m-%d %H:%M:%S+08:00"),
            "version": cand.version,
            "shot_id": cand.shot_id,
            "state": scene_state_to_dict(cand),
            "image_path": str(output_image_path),
            "image_sha256": img_sha,
            "identity_anchor_image": anchor_img,
            "status": "committed",
            "decision": "edit",
            "op_kind": st["plan"].op_kind,
            "route_selected": st["plan"].route_hint,
            "compiled_instruction_en": compiled_instruction_en,
            "audit": st["audit"],
            "metrics": metrics,
        }
        self.data["history"].append(entry)
        self.data["events"].append({
            "turn_index": turn_idx,
            "timestamp_beijing": entry["timestamp_beijing"],
            "user_request_zh": user_request_zh,
            "decision": "edit",
            "op_kind": st["plan"].op_kind,
            "route_selected": st["plan"].route_hint,
            "executed_gpu": True,
            "state_version_before": st["audit"]["old_version"],
            "state_version_after": cand.version,
            "image_path": str(output_image_path),
            "image_sha256": img_sha,
            "identity_anchor_updated": has_id_write or update_identity_anchor,
        })
        self._staged = None
        self.save()
        return entry

    def rollback_staged(self, reason: str) -> dict[str, Any]:
        if self._staged is None:
            return {"rolled_back": False, "reason": "nothing_staged"}
        dropped_v = self._staged["candidate_state"].version
        self._staged = None
        self.data["events"].append({
            "turn_index": self.next_turn_index,
            "decision": "rollback_staged",
            "dropped_version": dropped_v,
            "reason": reason,
            "executed_gpu": False,
        })
        self.save()
        return {"rolled_back": True, "dropped_version": dropped_v, "reason": reason}

    def rollback_last_committed(self, reason: str = "user_rollback") -> dict[str, Any]:
        if len(self.data["history"]) <= 1:
            raise RuntimeError("Cannot rollback initial v1 state")
        dropped = self.data["history"].pop()
        self.data["events"].append({
            "turn_index": self.next_turn_index,
            "decision": "rollback_committed",
            "dropped_version": dropped["version"],
            "restored_version": self.current["version"],
            "reason": reason,
        })
        self.save()
        return {"dropped_version": dropped["version"], "restored_version": self.current["version"]}
