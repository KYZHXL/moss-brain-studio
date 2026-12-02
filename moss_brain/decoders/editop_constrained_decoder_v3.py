"""Phase 3 Sprint 3 Constrained EditPlanV3 LogitsProcessor.

Extends Sprint 2 EditPlanState / EditPlanLogitsProcessor with:
1. Production v3 enums (`new_shot_keep_identity`, `cross_shot_keep_head`, `new_shot_continuity`).
2. Op-conditioned token-time `AllowedPaths(op_kind)` enforcement:
   - `bg_replace` / `relight` -> `attribute_deltas` may ONLY target `scene_environment` (`scope="shot"`).
   - `repair_to_spec` / `erase_object` / `none` -> `attribute_deltas` MUST close as `[]`.
   - `local_attr_edit` / `outfit_change` -> `attribute_deltas` may ONLY target `target_ref`.
   - `new_shot_keep_identity` -> `attribute_deltas` may ONLY target `{target_ref, scene_environment}`.
3. FL06 NFKC L/N quote-blocking, [0,1000] int bboxes, and dynamic per-request entity enums.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable

from moss_brain.decoders import editop_constrained_decoder as s2_dec

STATIC_ENUMS_V3 = {
    "decision": ("edit", "reject_regen", "needs_review", "noop"),
    "op_kind": (
        "repair_to_spec",
        "local_attr_edit",
        "outfit_change",
        "relight",
        "erase_object",
        "bg_replace",
        "new_shot_keep_identity",
        "none",
    ),
    "route_hint": (
        "in_place_local",
        "global_preserve",
        "erase_or_replace",
        "cross_shot_keep_head",
        "none",
    ),
    "reason_code": (
        "spec_mismatch",
        "user_requested_edit",
        "extra_object",
        "major_anatomy_defect",
        "target_ambiguous",
        "already_clean",
        "new_shot_continuity",
    ),
    "scope": ("shot", "identity"),
}


class EditPlanStateV3(s2_dec.EditPlanState):
    def __init__(self, entity_ids: Iterable[str]):
        super().__init__(entity_ids)
        entities = tuple(sorted(dict.fromkeys(str(e) for e in entity_ids if e != "scene_environment")))
        self.enums = {
            **STATIC_ENUMS_V3,
            "target_ref": tuple(sorted(set(entities) | {"scene_environment", "extra_observed_object"})),
            "preserve_entity": entities,
            "delta_entity": tuple(sorted(set(entities) | {"scene_environment"})),
        }
        self.decoded_op_kind = ""
        self.decoded_target_ref = ""
        self.current_delta_entity = ""

    def _finish_value(self):
        if self.stack:
            fr = self.stack[-1]
            if fr.kind == "plan":
                if fr.key == "op_kind":
                    self.decoded_op_kind = self.content
                elif fr.key == "target_ref":
                    self.decoded_target_ref = self.content
            elif fr.kind == "delta" and fr.key == "entity_id":
                self.current_delta_entity = self.content
        super()._finish_value()

    def _allowed_delta_entities(self) -> tuple[str, ...]:
        op = self.decoded_op_kind
        tgt = self.decoded_target_ref
        all_de = set(self.enums["delta_entity"])
        if op in ("repair_to_spec", "erase_object", "none"):
            return ()
        if op in ("bg_replace", "relight"):
            return ("scene_environment",) if "scene_environment" in all_de else ()
        if op in ("local_attr_edit", "outfit_change"):
            return (tgt,) if tgt in all_de else ()
        if op == "new_shot_keep_identity":
            return tuple(sorted(({tgt, "scene_environment"}) & all_de))
        return self.enums["delta_entity"]

    def _value(self, kind: str, c: str):
        if kind == "delta" and not self._allowed_delta_entities():
            raise s2_dec._Invalid()
        if kind == "delta_entity":
            if c != '"':
                raise s2_dec._Invalid()
            self._start_string(False, self._allowed_delta_entities(), require_ln=False)
            return
        if kind == "scope":
            if c != '"':
                raise s2_dec._Invalid()
            if self.current_delta_entity == "scene_environment" or self.decoded_op_kind in (
                "bg_replace",
                "relight",
                "outfit_change",
                "new_shot_keep_identity",
            ):
                self._start_string(False, ("shot",), require_ln=False)
            else:
                self._start_string(False, self.enums["scope"], require_ln=False)
            return
        super()._value(kind, c)


class EditPlanLogitsProcessorV3(s2_dec.EditPlanLogitsProcessor):
    def __init__(self, tokenizer, entity_ids: Iterable[str], eos_token_id=None):
        super().__init__(tokenizer, entity_ids=entity_ids, eos_token_id=eos_token_id)

    def __call__(self, input_ids, scores):
        batch, width = input_ids.shape
        if self.start_width is None:
            self.start_width = width
            self.states = [EditPlanStateV3(self.entity_ids) for _ in range(batch)]
            self.traces = [[] for _ in range(batch)]
            self.expected = [None] * batch
            self.ended = [False] * batch
        return super().__call__(input_ids, scores)
