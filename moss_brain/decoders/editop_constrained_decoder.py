"""Zero-dependency greedy token-time EditPlan grammar decoder for Qwen3.5 ByteLevel BPE.

Key upgrades over Phase 2C SceneSpecLogitsProcessor:
1. Per-request dynamic closed-set enums (entity IDs from SceneState v1).
2. Native [0, 1000] integer bounding box arrays (0..3 boxes of 4 ints, no floats/booleans).
3. FL06 permanent fix INSIDE the decoder state machine: free-text strings cannot close their
   quote until at least one NFKC Unicode letter/digit (category L* or N*) has been emitted.
4. Zero duplicate keys and lazy descending top-k validation (0 overhead on greedy fast path).
"""
from __future__ import annotations

import codecs
import copy
import json
import sys
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import torch
from transformers import LogitsProcessor
from moss_brain.decoders.scenespec_constrained_decoder import _Pieces, ESCAPE, HEX, WS

ROOT_FIELDS = (
    ("decision", "decision"),
    ("op_kind", "op_kind"),
    ("target_ref", "target_ref"),
    ("route_hint", "route_hint"),
    ("reason_code", "reason_code"),
    ("regions_1000", "regions"),
    ("preserve_entity_ids", "preserve_list"),
    ("attribute_deltas", "delta_list"),
    ("fill_spec", "nullable_fill"),
    ("change_summary_en", "content_text"),
)
DELTA_FIELDS = (
    ("entity_id", "delta_entity"),
    ("scope", "scope"),
    ("key", "content_text"),
    ("value", "content_text"),
)
FILL_FIELDS = (
    ("fill_content", "content_text"),
    ("style", "content_text"),
    ("lighting", "content_text"),
    ("color_temp", "content_text"),
)

STATIC_ENUMS = {
    "decision": ("edit", "reject_regen", "needs_review", "noop"),
    "op_kind": (
        "repair_to_spec",
        "local_attr_edit",
        "outfit_change",
        "relight",
        "erase_object",
        "bg_replace",
        "none",
    ),
    "route_hint": ("in_place_local", "global_preserve", "erase_or_replace", "none"),
    "reason_code": (
        "spec_mismatch",
        "user_requested_edit",
        "extra_object",
        "major_anatomy_defect",
        "target_ambiguous",
        "already_clean",
    ),
    "scope": ("shot", "identity"),
}


class _Invalid(ValueError):
    pass


def _is_ln_char(c: str) -> bool:
    norm = unicodedata.normalize("NFKC", c)
    return any(unicodedata.category(ch)[0] in {"L", "N"} for ch in norm)


@dataclass(frozen=True, slots=True)
class _Frame:
    kind: str
    phase: str
    seen: frozenset[str] = frozenset()
    key: str = ""
    count: int = 0


class EditPlanState:
    """Persistent incremental parser for EditPlan JSON with dynamic entity enums and FL06 L/N guard."""

    def __init__(self, entity_ids: Iterable[str]):
        entities = tuple(sorted(dict.fromkeys(str(e) for e in entity_ids if e != "scene_environment")))
        self.enums = {
            **STATIC_ENUMS,
            "target_ref": tuple(sorted(set(entities) | {"scene_environment", "extra_observed_object"})),
            "preserve_entity": entities,
            "delta_entity": tuple(sorted(set(entities) | {"scene_environment"})),
        }
        self.stack = [_Frame("document", "value")]
        self.pending = b""
        self.mode = ""
        self.capture = False
        self.content = ""
        self.has_ln = False
        self.require_ln = False
        self.choices = None
        self.escape = ""
        self.int_buf = ""
        self.literal_target = ""
        self.literal_pos = 0

    @property
    def complete(self) -> bool:
        return not self.stack and not self.mode and not self.pending

    def advance(self, data: bytes):
        if not isinstance(data, bytes) or not data or self.complete:
            return None
        new = copy.copy(self)
        new.stack = self.stack.copy()
        try:
            chunk = self.pending + data
            chars, consumed = codecs.utf_8_decode(chunk, "strict", False)
            new.pending = b""
            for c in chars:
                new._char(c)
            new.pending = chunk[consumed:]
            if new.pending and (new.mode not in ("key", "string") or new.escape or new.choices is not None):
                return None
        except (_Invalid, UnicodeDecodeError):
            return None
        return new

    def _obj_schema(self, kind: str):
        if kind == "plan":
            return ROOT_FIELDS
        if kind == "delta":
            return DELTA_FIELDS
        if kind == "fill":
            return FILL_FIELDS
        raise _Invalid()

    def _next_ordered_key(self, fr: _Frame):
        schema = self._obj_schema(fr.kind)
        remaining = tuple(k for k, _ in schema if k not in fr.seen)
        # Strict deterministic field order minimizes branching and keeps greedy 0-intervention high
        return remaining[:1]

    def _may_close(self, fr: _Frame) -> bool:
        if fr.kind in ("plan", "delta", "fill"):
            return len(fr.seen) == len(self._obj_schema(fr.kind))
        if fr.kind == "box4":
            return fr.count == 4
        if fr.kind == "regions":
            return 0 <= fr.count <= 3
        if fr.kind in ("preserve_list", "delta_list"):
            return True
        return False

    def _finish_value(self):
        fr = self.stack[-1]
        if fr.kind == "document":
            self.stack.pop()
        else:
            self.stack[-1] = replace(fr, phase="after", count=fr.count + 1)

    def _close(self):
        fr = self.stack.pop()
        if not self._may_close(fr):
            raise _Invalid()
        self._finish_value()

    def _start_string(self, is_key: bool, options, require_ln: bool = False):
        if options == ():
            raise _Invalid()
        self.mode = "key" if is_key else "string"
        self.capture = is_key or options is not None
        self.choices = options
        self.content = ""
        self.escape = ""
        self.has_ln = False
        self.require_ln = require_ln

    def _decoded(self, c: str):
        if _is_ln_char(c):
            self.has_ln = True
        if self.capture:
            self.content += c
        if self.choices is not None:
            self.choices = tuple(k for k in self.choices if k.startswith(self.content))
            if not self.choices:
                raise _Invalid()

    def _string(self, c: str):
        if self.escape == "\\":
            if c == "u":
                self.escape = "u"
                return
            if c not in ESCAPE:
                raise _Invalid()
            self.escape = ""
            self._decoded(ESCAPE[c])
            return
        if self.escape:
            if c not in HEX:
                raise _Invalid()
            self.escape += c.lower()
            digits = self.escape[1:]
            if self.choices is not None:
                nextchars = {s[len(self.content)] for s in self.choices if len(s) > len(self.content)}
                if not any(format(ord(ch), "04x").startswith(digits) for ch in nextchars):
                    raise _Invalid()
            if len(digits) == 4:
                self.escape = ""
                self._decoded(chr(int(digits, 16)))
            return
        if c == "\\":
            if self.choices is not None and all(s == self.content for s in self.choices):
                raise _Invalid()
            self.escape = "\\"
        elif c == '"':
            if self.choices is not None:
                if self.content not in self.choices:
                    raise _Invalid()
            elif self.require_ln and not self.has_ln:
                # FL06 hard block: forbid closing quote if no Unicode Letter/Number emitted yet!
                raise _Invalid()
            if self.mode == "key":
                key = self.content
                fr = self.stack[-1]
                if key in fr.seen:
                    raise _Invalid()
                self.stack[-1] = replace(fr, phase="colon", key=key, seen=fr.seen | {key})
            else:
                self._finish_value()
            self.mode = ""
        elif ord(c) < 32:
            raise _Invalid()
        else:
            self._decoded(c)

    def _int_0_1000(self, c: str):
        if c in "0123456789":
            if self.int_buf == "0":
                raise _Invalid()  # no leading zeros like 05
            cand = self.int_buf + c
            if len(cand) > 4 or int(cand) > 1000:
                raise _Invalid()
            self.int_buf = cand
        elif c in WS + ",]":
            if not self.int_buf:
                raise _Invalid()
            self.mode = ""
            self.int_buf = ""
            self._finish_value()
            self._char(c)
        else:
            raise _Invalid()

    def _literal(self, c: str):
        if c != self.literal_target[self.literal_pos]:
            raise _Invalid()
        self.literal_pos += 1
        if self.literal_pos == len(self.literal_target):
            self.mode = ""
            self._finish_value()

    def _value(self, kind: str, c: str):
        if kind == "int1000":
            if c not in "0123456789":
                raise _Invalid()
            self.mode = "int1000"
            self.int_buf = c
        elif kind == "content_text":
            if c != '"':
                raise _Invalid()
            self._start_string(False, None, require_ln=True)
        elif kind in self.enums:
            if c != '"':
                raise _Invalid()
            self._start_string(False, self.enums[kind], require_ln=False)
        elif kind == "nullable_fill":
            if c == "n":
                self.mode = "literal"
                self.literal_target = "null"
                self.literal_pos = 1
            elif c == "{":
                self.stack.append(_Frame("fill", "open"))
            else:
                raise _Invalid()
        elif kind in ("regions", "box4", "preserve_list", "delta_list"):
            if c != "[":
                raise _Invalid()
            self.stack.append(_Frame(kind, "open"))
        elif kind in ("plan", "delta", "fill"):
            if c != "{":
                raise _Invalid()
            self.stack.append(_Frame(kind, "open"))
        else:
            raise _Invalid()

    def _array_item_kind(self, arr_kind: str) -> str:
        return {
            "regions": "box4",
            "box4": "int1000",
            "preserve_list": "preserve_entity",
            "delta_list": "delta",
        }[arr_kind]

    def _char(self, c: str):
        if self.mode in ("key", "string"):
            self._string(c)
            return
        if self.mode == "int1000":
            self._int_0_1000(c)
            return
        if self.mode == "literal":
            self._literal(c)
            return
        if not self.stack:
            raise _Invalid()
        if c in WS:
            return
        fr = self.stack[-1]
        if fr.kind == "document":
            self._value("plan", c)
            return
        is_array = fr.kind in ("regions", "box4", "preserve_list", "delta_list")
        closer = "]" if is_array else "}"
        if fr.phase == "after":
            if c == closer:
                self._close()
            elif c == ",":
                if fr.kind == "box4" and fr.count >= 4:
                    raise _Invalid()
                if fr.kind == "regions" and fr.count >= 3:
                    raise _Invalid()
                if not is_array and self._next_ordered_key(fr) == ():
                    raise _Invalid()
                self.stack[-1] = replace(fr, phase="next")
            else:
                raise _Invalid()
        elif fr.phase in ("open", "next"):
            if c == closer and fr.phase == "open":
                self._close()
            elif is_array:
                if fr.kind == "preserve_list" and not self.enums["preserve_entity"]:
                    raise _Invalid()
                self._value(self._array_item_kind(fr.kind), c)
            elif c == '"':
                self._start_string(True, self._next_ordered_key(fr), require_ln=False)
            else:
                raise _Invalid()
        elif fr.phase == "colon":
            if c != ":":
                raise _Invalid()
            self.stack[-1] = replace(fr, phase="value")
        else:
            field_map = dict(self._obj_schema(fr.kind))
            self._value(field_map[fr.key], c)


class EditPlanLogitsProcessor(LogitsProcessor):
    """Greedy constrained LogitsProcessor for EditPlan JSON with dynamic entity IDs and FL06 guard."""

    def __init__(self, tokenizer, entity_ids: Iterable[str], eos_token_id=None):
        self.pieces = _Pieces(tokenizer)
        self.entity_ids = tuple(entity_ids)
        eos = tokenizer.eos_token_id if eos_token_id is None else eos_token_id
        self.eos = {eos} if isinstance(eos, int) else set(eos)
        if not self.eos:
            raise ValueError("An EOS token ID is required")
        self.states = []
        self.traces = []
        self.expected = []
        self.ended = []
        self.step = 0
        self.start_width = None

    def _advance(self, state: EditPlanState, token: int):
        if token in self.eos:
            return state if state.complete else None
        piece = self.pieces.bytes(token)
        return state.advance(piece) if piece else None

    def __call__(self, input_ids, scores):
        batch, width = input_ids.shape
        if self.start_width is None:
            self.start_width = width
            self.states = [EditPlanState(self.entity_ids) for _ in range(batch)]
            self.traces = [[] for _ in range(batch)]
            self.expected = [None] * batch
            self.ended = [False] * batch
        if batch != len(self.states) or width != self.start_width + self.step:
            raise ValueError("EditPlanLogitsProcessor expects one greedy stream per row")

        observed = torch.stack((input_ids[:, -1], scores.argmax(dim=-1)), dim=1).tolist()
        result = scores
        for row, (previous, best) in enumerate(observed):
            if self.ended[row]:
                continue
            if self.step and previous != self.expected[row]:
                raise RuntimeError("External sampler altered a constrained greedy token")
            state = self.states[row]
            chosen = best
            next_state = self._advance(state, best)
            if next_state is None:
                ordered = torch.argsort(scores[row], descending=True, stable=True).tolist()
                rejected = []
                for candidate in ordered:
                    next_state = self._advance(state, candidate)
                    if next_state is not None:
                        chosen = candidate
                        break
                    rejected.append(candidate)
                if next_state is None or not torch.isfinite(scores[row, chosen]).item():
                    raise ValueError("No finite-logit token can extend this EditPlan")
                if result is scores:
                    result = scores.clone()
                result[row, rejected] = -float("inf")
                self.traces[row].append(
                    {
                        "step_idx": self.step,
                        "rejected_token_id": best,
                        "chosen_token_id": chosen,
                        "rejected_token_text": self.pieces.display(best),
                        "chosen_token_text": self.pieces.display(chosen),
                    }
                )
            self.expected[row] = chosen
            self.ended[row] = chosen in self.eos
            self.states[row] = next_state
        self.step += 1
        return result
