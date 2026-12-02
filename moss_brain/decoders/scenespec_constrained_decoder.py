"""Greedy, token-time SceneSpec v1 wire grammar for a Qwen byte-level BPE tokenizer.

The parser has no knowledge of prompts, entity IDs, predicates or spatial meaning.
Call a fresh processor for each left-padded greedy batch; traces are indexed by row.
"""
from __future__ import annotations

import codecs
import copy
import json
from dataclasses import dataclass, replace
from functools import lru_cache

import torch
from transformers import LogitsProcessor

ROOT = {
    "schema_version": "version", "prompt_id": "text", "user_intent": "text",
    "aspect_ratio": "aspect", "camera": "map", "lighting": "map", "style": "map",
    "entities": "entities", "relations": "relations", "constraints": "constraints",
}
ENTITY = {
    "id": "text", "role": "text", "subject": "text", "attributes": "attrs",
    "bbox_xyxy": "bbox", "depth_order": "integer",
}
RELATION = {"subject": "text", "predicate": "text", "object": "text"}
CONSTRAINT = {
    "level": "level", "source": "text", "text": "text", "entity_id": "text",
    "attribute": "text", "value": "text",
}
OBJECTS = {"scene": ROOT, "entity": ENTITY, "relation": RELATION, "constraint": CONSTRAINT}
MAPS = ("attrs", "map")
ITEM = {"entities": "entity", "relations": "relation", "constraints": "constraint", "bbox": "number"}
ENUM = {"version": ("scene_spec_v1",), "aspect": ("832x1216",),
        "level": ("required", "preferred", "director_choice")}
WS = " \t\r\n"
ESCAPE = {'"':'"', "\\":"\\", "/":"/", "b":"\b", "f":"\f", "n":"\n", "r":"\r", "t":"\t"}
HEX = "0123456789abcdefABCDEF"


class _Invalid(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class _Frame:
    kind: str
    phase: str
    seen: frozenset[str] = frozenset()
    key: str = ""
    count: int = 0

    def key_options(self):
        if self.kind in MAPS:
            return None
        fields = OBJECTS[self.kind]
        if self.kind == "scene":
            return tuple(k for k in fields if k not in self.seen)[:1]
        return tuple(k for k in fields if k not in self.seen)

    def may_close(self):
        if self.kind == "map":
            return self.count > 0
        if self.kind in ("attrs", "relations"):
            return True
        if self.kind == "bbox":
            return self.count == 4
        if self.kind in ("entities", "constraints"):
            return self.count > 0
        if self.kind == "constraint":
            required = {"level", "source", "text"}
            if self.seen & {"attribute", "value"}:
                required.update(("entity_id", "attribute", "value"))
            return required <= self.seen
        return self.seen == OBJECTS[self.kind].keys()


class SceneSpecState:
    """Persistent parse cursor. advance() returns a successor, or None for an invalid prefix."""
    def __init__(self):
        self.stack = [_Frame("document", "value")]
        self.pending = b""
        self.mode = ""
        self.capture = False
        self.content = ""
        self.nonblank = False
        self.choices = None
        self.escape = ""
        self.number_state = ""
        self.integer = False

    @property
    def complete(self):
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

    def _finish_value(self):
        fr = self.stack[-1]
        if fr.kind == "document":
            self.stack.pop()
        else:
            self.stack[-1] = replace(fr, phase="after", count=fr.count + 1)

    def _close(self):
        fr = self.stack.pop()
        if not fr.may_close():
            raise _Invalid()
        self._finish_value()

    def _start_string(self, key, options):
        if options == ():
            raise _Invalid()
        self.mode = "key" if key else "string"
        self.capture = key or options is not None
        self.choices = options
        self.content = self.escape = ""
        self.nonblank = False

    def _decoded(self, c):
        if not c.isspace():
            self.nonblank = True
        if self.capture:
            self.content += c
        if self.choices is not None:
            self.choices = tuple(k for k in self.choices if k.startswith(self.content))
            if not self.choices:
                raise _Invalid()

    def _string(self, c):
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
            if not self.nonblank or (self.choices is not None and self.content not in self.choices):
                raise _Invalid()
            if self.mode == "key":
                key = self.content
                fr = self.stack[-1]
                if fr.kind in MAPS:
                    # Match json.loads' surrogate-pair equivalence and validator key trimming.
                    key = key.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass").strip()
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

    def _number(self, c):
        s = self.number_state
        digit = c in "0123456789"
        if s == "minus" and digit:
            self.number_state = "zero" if c == "0" else "whole"
        elif s == "whole" and digit:
            pass
        elif s in ("zero", "whole") and not self.integer and c == ".":
            self.number_state = "dot"
        elif s in ("dot", "fraction") and digit:
            self.number_state = "fraction"
        elif s in ("zero", "whole", "fraction") and not self.integer and c in "eE":
            self.number_state = "exp"
        elif s == "exp" and c in "+-":
            self.number_state = "exp_sign"
        elif s in ("exp", "exp_sign", "exp_digits") and digit:
            self.number_state = "exp_digits"
        elif s in ("zero", "whole", "fraction", "exp_digits") and c in WS + ",]}":
            self.mode = ""
            self._finish_value()
            self._char(c)
        else:
            raise _Invalid()

    def _value(self, kind, c):
        if kind in ("integer", "number"):
            if c not in "-0123456789":
                raise _Invalid()
            self.mode = "number"
            self.integer = kind == "integer"
            self.number_state = "minus" if c == "-" else "zero" if c == "0" else "whole"
        elif kind in ENUM or kind == "text":
            if c != '"':
                raise _Invalid()
            self._start_string(False, ENUM.get(kind))
        elif kind in ITEM:
            if c != "[":
                raise _Invalid()
            self.stack.append(_Frame(kind, "open"))
        else:
            if c != "{":
                raise _Invalid()
            self.stack.append(_Frame(kind, "open"))

    def _char(self, c):
        if self.mode in ("key", "string"):
            self._string(c)
            return
        if self.mode == "number":
            self._number(c)
            return
        if not self.stack:
            raise _Invalid()
        if c in WS:
            return
        fr = self.stack[-1]
        if fr.kind == "document":
            self._value("scene", c)
            return
        array = fr.kind in ITEM
        closer = "]" if array else "}"
        if fr.phase == "after":
            if c == closer:
                self._close()
            elif c == ",":
                if fr.kind == "bbox" and fr.count == 4:
                    raise _Invalid()
                if not array and fr.key_options() == ():
                    raise _Invalid()
                self.stack[-1] = replace(fr, phase="next")
            else:
                raise _Invalid()
        elif fr.phase in ("open", "next"):
            if c == closer and fr.phase == "open":
                self._close()
            elif array:
                self._value(ITEM[fr.kind], c)
            elif c == '"':
                self._start_string(True, fr.key_options())
            else:
                raise _Invalid()
        elif fr.phase == "colon":
            if c != ":":
                raise _Invalid()
            self.stack[-1] = replace(fr, phase="value")
        else:
            self._value("text" if fr.kind in MAPS else OBJECTS[fr.kind][fr.key], c)


def _byte_alphabet():
    # Inverse of GPT/Qwen ByteLevel BPE: bytes that are not printable Latin-1
    # use consecutive Unicode code points above U+00FF in vocabulary piece names.
    keep = [*range(33,127), *range(161,173), *range(174,256)]
    mapping = {chr(i): i for i in keep}
    extras = (b for b in range(256) if chr(b) not in mapping)
    for n, b in enumerate(extras):
        mapping[chr(256+n)] = b
    return mapping


_BYTE = _byte_alphabet()


class _Pieces:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.added = tokenizer.get_added_vocab()
        self.special = set(tokenizer.all_special_ids)
        self.size = len(tokenizer)
        backend = tokenizer.backend_tokenizer
        decoder = json.loads(backend.decoder.__getstate__())
        if decoder.get("type") != "ByteLevel":
            raise TypeError("A Qwen ByteLevel BPE tokenizer is required")
        self.bytes = lru_cache(maxsize=32768)(self._bytes)

    def _bytes(self, token):
        if token < 0 or token >= self.size or token in self.special:
            return None
        piece = self.tokenizer.convert_ids_to_tokens(token)
        if piece is None:
            return None
        if piece in self.added:
            return piece.encode("utf-8")
        return bytes(_BYTE[c] for c in piece)

    def display(self, token):
        b = self.bytes(token)
        if b is None:
            return self.tokenizer.convert_ids_to_tokens(token) or f"<id:{token}>"
        return b.decode("utf-8", errors="backslashreplace")


class SceneSpecLogitsProcessor(LogitsProcessor):
    """One processor per greedy generation batch. Never sample or use beam search."""
    def __init__(self, tokenizer, eos_token_id=None):
        self.pieces = _Pieces(tokenizer)
        eos = tokenizer.eos_token_id if eos_token_id is None else eos_token_id
        self.eos = {eos} if isinstance(eos, int) else set(eos)
        if not self.eos:
            raise ValueError("An EOS ID is required")
        self.states = []
        self.traces = []
        self.expected = []
        self.ended = []
        self.step = 0
        self.start_width = None

    def _advance(self, state, token):
        if token in self.eos:
            return state if state.complete else None
        piece = self.pieces.bytes(token)
        return state.advance(piece) if piece else None

    def __call__(self, input_ids, scores):
        batch, width = input_ids.shape
        if self.start_width is None:
            self.start_width = width
            self.states = [SceneSpecState() for _ in range(batch)]
            self.traces = [[] for _ in range(batch)]
            self.expected = [None] * batch
            self.ended = [False] * batch
        if batch != len(self.states) or width != self.start_width + self.step:
            raise ValueError("Processor expects one ordinary greedy generation stream per row")

        # One device transfer for the entire batch on the fast path.
        observed = torch.stack((input_ids[:, -1], scores.argmax(dim=-1)), dim=1).tolist()
        result = scores
        for row, (previous, best) in enumerate(observed):
            if self.ended[row]:
                continue
            if self.step and previous != self.expected[row]:
                raise RuntimeError("Another sampler changed a grammar-checked greedy token")
            state = self.states[row]
            chosen = best
            next_state = self._advance(state, best)
            if next_state is None:
                # Stable ties reproduce argmax's smallest vocabulary index.
                ordered = torch.argsort(scores[row], descending=True, stable=True).tolist()
                rejected = []
                for candidate in ordered:
                    next_state = self._advance(state, candidate)
                    if next_state is not None:
                        chosen = candidate
                        break
                    rejected.append(candidate)
                if next_state is None or not torch.isfinite(scores[row, chosen]).item():
                    raise ValueError("No finite-logit token can extend this SceneSpec")
                if result is scores:
                    result = scores.clone()
                result[row, rejected] = -float("inf")
                self.traces[row].append(dict(step_idx=self.step, rejected_token_id=best, chosen_token_id=chosen,
                                              rejected_token_text=self.pieces.display(best),
                                              chosen_token_text=self.pieces.display(chosen)))
            self.expected[row] = chosen
            self.ended[row] = chosen in self.eos
            self.states[row] = next_state
        self.step += 1
        return result
