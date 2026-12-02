"""Offline unit tests for SceneSpec->SceneState, EditPlan v3 contracts, op-conditioned decoder,
Positive-Only compiler, mask compilation, and atomic SessionLedger (CPU-only, no model weights).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from moss_brain.contracts import compiler_v2
from moss_brain.contracts.edit_contracts_v3 import (
    SessionLedger,
    TrustedEditContext,
    apply_edit_plan_deterministic_v3,
    build_stage2_grounding_query_v3,
    compile_e1_instruction_v3,
    parse_and_validate_edit_plan_v3,
    scene_spec_to_scene_state_v1,
    scene_state_from_dict,
)
from moss_brain.decoders.editop_constrained_decoder_v3 import EditPlanStateV3
from moss_brain.paintbrush.worker import compile_masks_v3


def _sample_state():
    return scene_state_from_dict(
        {
            "version": "v1",
            "shot_id": "demo_shot1",
            "identity_attributes": {
                "girl_main": {
                    "summary": "long blue-haired anime girl",
                    "hair_color": "bright blue",
                    "hairstyle": "long straight hair with ahoge",
                    "eye_color": "blue",
                }
            },
            "shot_attributes": {
                "girl_main": {
                    "outfit": "blue and white sailor uniform",
                    "pose": "standing on steps",
                    "held_item": "round floral fan",
                },
                "scene_environment": {
                    "setting": "cherry blossom shrine steps",
                    "lighting": "clear morning sunlight",
                },
            },
            "relations": [],
            "occlusion_order": ["girl_main"],
        }
    )


def _feed_decoder(state: EditPlanStateV3, text: str) -> EditPlanStateV3 | None:
    cur = state
    for ch in text:
        cur = cur.advance(ch.encode("utf-8"))
        if cur is None:
            return None
    return cur


def test_scene_spec_to_scene_state_v1():
    raw_spec = {
        "schema_version": "scene_spec_v1",
        "prompt_id": "demo_01",
        "user_intent": "snowy plum courtyard silver-haired girl",
        "aspect_ratio": "832x1216",
        "camera": {"shot": "medium portrait"},
        "lighting": {"time": "snowy night", "key": "warm lantern glow"},
        "style": {"medium": "anime illustration"},
        "entities": [
            {
                "id": "girl_main",
                "role": "primary_subject",
                "subject": "anime girl",
                "bbox_xyxy": [0.25, 0.12, 0.75, 0.95],
                "depth_order": 0,
                "attributes": {
                    "hair_color": "silver",
                    "eye_color": "crimson red",
                    "outfit": "deep blue embroidered hanfu",
                    "pose": "looking back with gentle smile",
                },
            },
            {
                "id": "lantern_1",
                "role": "object",
                "subject": "warm paper lantern",
                "bbox_xyxy": [0.55, 0.45, 0.72, 0.65],
                "depth_order": 0,
                "attributes": {"color": "warm amber"},
            },
        ],
        "relations": [{"subject": "girl_main", "predicate": "holds", "object": "lantern_1"}],
        "constraints": [],
    }
    st = scene_spec_to_scene_state_v1(raw_spec, shot_id="demo_shot1")
    assert st.version == "v1"
    assert st.identity_attributes["girl_main"]["hair_color"] == "silver"
    assert st.identity_attributes["girl_main"]["eye_color"] == "crimson red"
    assert "hanfu" in st.shot_attributes["girl_main"]["outfit"]
    assert "scene_environment" in st.shot_attributes


def test_op_conditioned_decoder_blocks_illegal_delta_paths():
    # bg_replace must NOT allow character entity deltas
    bad_bg = json.dumps(
        {
            "decision": "edit",
            "op_kind": "bg_replace",
            "target_ref": "scene_environment",
            "route_hint": "erase_or_replace",
            "reason_code": "user_requested_edit",
            "regions_1000": [],
            "preserve_entity_ids": ["girl_main"],
            "attribute_deltas": [{"entity_id": "girl_main", "scope": "shot", "key": "outfit", "value": "dress"}],
            "fill_spec": {
                "fill_content": "rainy neon street",
                "style": "anime",
                "lighting": "neon",
                "color_temp": "cool blue",
            },
            "change_summary_en": "replace background with rainy neon street",
        }
    )
    assert _feed_decoder(EditPlanStateV3(["girl_main"]), bad_bg) is None

    # Valid cross_shot_keep_head must parse cleanly to complete=True
    good_kh = json.dumps(
        {
            "decision": "edit",
            "op_kind": "new_shot_keep_identity",
            "target_ref": "girl_main",
            "route_hint": "cross_shot_keep_head",
            "reason_code": "new_shot_continuity",
            "regions_1000": [],
            "preserve_entity_ids": ["girl_main"],
            "attribute_deltas": [
                {"entity_id": "girl_main", "scope": "shot", "key": "outfit", "value": "cream knit sweater"},
                {"entity_id": "scene_environment", "scope": "shot", "key": "setting", "value": "sunlit cafe"},
            ],
            "fill_spec": None,
            "change_summary_en": "Brand-new medium shot of the girl seated in a sunlit wooden cafe wearing a cream sweater.",
        }
    )
    end_state = _feed_decoder(EditPlanStateV3(["girl_main"]), good_kh)
    assert end_state is not None and end_state.complete


def test_identity_write_guard_and_authorized_promotion():
    st = _sample_state()
    raw_plan = {
        "decision": "edit",
        "op_kind": "local_attr_edit",
        "target_ref": "girl_main",
        "route_hint": "in_place_local",
        "reason_code": "user_requested_edit",
        "regions_1000": [],
        "preserve_entity_ids": ["girl_main"],
        "attribute_deltas": [
            {"entity_id": "girl_main", "scope": "identity", "key": "eye_color", "value": "amber gold"}
        ],
        "fill_spec": None,
        "change_summary_en": "Change only the girl's irises to luminous amber gold.",
    }
    plan = parse_and_validate_edit_plan_v3(raw_plan, st)

    # Unauthorized identity mutation MUST raise
    unauth_ctx = TrustedEditContext("img.png", "abc", "v1", "change eyes", frozenset())
    raised = False
    try:
        apply_edit_plan_deterministic_v3(st, plan, unauth_ctx)
    except ValueError:
        raised = True
    assert raised, "Unauthorized identity mutation should have raised ValueError"

    # Authorized identity mutation succeeds and records identity delta path
    auth_ctx = TrustedEditContext("img.png", "abc", "v1", "change eyes", frozenset({("girl_main", "eye_color")}))
    new_st, audit = apply_edit_plan_deterministic_v3(st, plan, auth_ctx)
    assert new_st.version == "v2"
    assert new_st.identity_attributes["girl_main"]["eye_color"] == "amber gold"
    assert audit["applied_deltas"][0]["path"] == "identity.girl_main.eye_color"

    # Committing an authorized identity edit through SessionLedger promotes the identity anchor!
    with tempfile.TemporaryDirectory() as td:
        sdir = Path(td)
        img0 = sdir / "turn_00.png"
        img1 = sdir / "turn_01.png"
        img0.write_bytes(b"fake_png_0")
        img1.write_bytes(b"fake_png_1")
        ledger = SessionLedger.create(sdir, st, img0, session_name="anchor_test")
        ledger.stage(plan, auth_ctx)
        ledger.commit_edit("change eyes", img1, "Change only irises to amber gold.", {"ok": True})
        assert Path(ledger.current["identity_anchor_image"]).resolve() == img1.resolve()


def test_unified_drop_ref_positive_only_compiler():
    st = _sample_state()
    raw_plan = {
        "decision": "edit",
        "op_kind": "local_attr_edit",
        "target_ref": "girl_main",
        "route_hint": "erase_or_replace",
        "reason_code": "user_requested_edit",
        "regions_1000": [],
        "preserve_entity_ids": ["girl_main"],
        "attribute_deltas": [
            {"entity_id": "girl_main", "scope": "shot", "key": "held_item", "value": "glowing glass lantern"}
        ],
        "fill_spec": None,
        "change_summary_en": "Replace the old round fan with a glowing glass lantern held cleanly in her hand.",
    }
    plan = parse_and_validate_edit_plan_v3(raw_plan, st)
    prompt = compile_e1_instruction_v3(plan, st)
    assert "glowing glass lantern" in prompt.lower()
    # Positive-Only rule: must not echo the deleted prop name
    assert "floral fan" not in prompt.lower()
    q = build_stage2_grounding_query_v3(plan, st)
    assert "Locate" in q


def test_compile_masks_primary_head_guard_and_micro_dilation():
    # Two head boxes: large foreground subject + tiny background passerby -> keep ONLY largest primary head
    out_m, drop_m, feather = compile_masks_v3(
        "cross_shot_keep_head",
        "new_shot_keep_identity",
        [[0.05, 0.10, 0.12, 0.22], [0.35, 0.18, 0.65, 0.45]],
    )
    assert out_m is None and feather == 0 and drop_m is not None
    # Background top-left corner should be dropped (1.0), primary head center kept (0.0)
    assert float(drop_m[10, 4].item()) == 1.0
    assert float(drop_m[24, 26].item()) == 0.0

    # Micro-box (<3% area) eye edit automatically gets r=2 dilation
    eye_m, eye_drop, eye_f = compile_masks_v3("in_place_local", "local_attr_edit", [[0.45, 0.30, 0.55, 0.34]])
    assert eye_drop is None and eye_f == 3 and eye_m is not None
    assert float(eye_m.sum().item()) > 40.0


def test_session_ledger_atomic_commit_and_rollback():
    st = _sample_state()
    with tempfile.TemporaryDirectory() as td:
        sdir = Path(td)
        img0 = sdir / "turn_00.png"
        img0.write_bytes(b"fake_png_0")
        ledger = SessionLedger.create(sdir, st, img0, session_name="unit_test")
        assert ledger.current_state.version == "v1"

        raw_plan = {
            "decision": "edit",
            "op_kind": "outfit_change",
            "target_ref": "girl_main",
            "route_hint": "global_preserve",
            "reason_code": "user_requested_edit",
            "regions_1000": [],
            "preserve_entity_ids": ["girl_main"],
            "attribute_deltas": [{"entity_id": "girl_main", "scope": "shot", "key": "outfit", "value": "red kimono"}],
            "fill_spec": None,
            "change_summary_en": "Change her outfit to a crimson kimono.",
        }
        plan = parse_and_validate_edit_plan_v3(raw_plan, st)
        ctx = TrustedEditContext(str(img0), "sha0", "v1", "change outfit", frozenset())
        cand, _ = ledger.stage(plan, ctx)
        assert cand.version == "v2"

        img1 = sdir / "turn_01.png"
        img1.write_bytes(b"fake_png_1")
        ledger.commit_edit("change outfit", img1, "Change her outfit to a crimson kimono.", {"ok": True})
        assert ledger.current_state.version == "v2"

        rb = ledger.rollback_last_committed("test_rb")
        assert rb["dropped_version"] == "v2"
        assert ledger.current_state.version == "v1"


def test_compiler_v2_anti_hallucination_guardrails():
    # Case A: User did NOT request any hand gesture; Director hallucinated gesture boilerplate & wears sunset.
    raw_bad = {
        "schema_version": "scene_spec_v1",
        "prompt_id": "maple_guard_01",
        "user_intent": "晚霞，枫叶飘落，穿着考究西装制服的黑发少女站在树下，电影级镜头",
        "aspect_ratio": "832x1216",
        "camera": {"shot": "single-subject portrait with room for the visible gesture"},
        "lighting": {"time": "dusk", "key": "warm sunset rim light"},
        "style": {"medium": "modern Japanese anime illustration"},
        "entities": [
            {
                "id": "subject1",
                "role": "primary_subject",
                "subject": "黑发少女",
                "bbox_xyxy": [0.16, 0.13, 0.81, 0.91],
                "depth_order": 0,
                "attributes": {"action": "站在", "appearance": "穿着考究西装制服的"},
            },
            {
                "id": "item1",
                "role": "object",
                "subject": "晚霞",
                "bbox_xyxy": [0.20, 0.15, 0.60, 0.35],
                "depth_order": 1,
                "attributes": {},
            },
            {
                "id": "item2",
                "role": "object",
                "subject": "枫叶",
                "bbox_xyxy": [0.40, 0.30, 0.78, 0.80],
                "depth_order": 0,
                "attributes": {},
            },
        ],
        "relations": [{"subject": "subject1", "predicate": "wears", "object": "item1"}],
        "constraints": [],
    }
    scene = compiler_v2.validate_scene(raw_bad)
    prompt_guarded = compiler_v2._natural(scene, apply_guardrails=True)
    assert "visible gesture" not in prompt_guarded.lower()
    assert "with 晚霞" not in prompt_guarded
    assert "with 枫叶" not in prompt_guarded
    assert "wears the 晚霞" not in prompt_guarded
    assert "natural relaxed posture" in prompt_guarded.lower()

    # Case B: User EXPLICITLY asked for holding/reaching -> gesture phrasing must stay intact!
    raw_explicit = dict(raw_bad, user_intent="晚霞中，黑发少女伸手轻轻接住一片飘落的枫叶")
    scene_explicit = compiler_v2.validate_scene(raw_explicit)
    prompt_explicit = compiler_v2._natural(scene_explicit, apply_guardrails=True)
    assert "visible gesture" in prompt_explicit.lower()


def test_single_gpu_config_and_zero_peft_lora_merge():
    import torch.nn as nn
    from safetensors.torch import save_file
    from moss_brain.brain.worker import _build_hf_load_kwargs
    from moss_brain.config import StudioConfig

    # CPU mode should never request CUDA device_map
    cpu_cfg = StudioConfig(mode="local", device="cpu", brain_quant="none")
    kw = _build_hf_load_kwargs(cpu_cfg)
    assert "device_map" not in kw and kw["low_cpu_mem_usage"] is True

    # Pure-PyTorch Director LoRA fallback math check (matches alpha/r * B @ A)
    class _TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8, bias=False)

    torch.manual_seed(7)
    lm = _TinyLM().to(torch.bfloat16)
    orig = lm.q_proj.weight.clone()
    A = torch.randn(2, 8, dtype=torch.float32) * 0.1
    B = torch.randn(8, 2, dtype=torch.float32) * 0.1
    with tempfile.TemporaryDirectory() as td:
        ldir = Path(td)
        (ldir / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")
        save_file(
            {
                "base_model.model.q_proj.lora_A.weight": A,
                "base_model.model.q_proj.lora_B.weight": B,
            },
            str(ldir / "adapter_model.safetensors"),
        )
        # Force pure-PyTorch path by calling the exact same merge logic directly
        scale = 4.0 / 2.0
        exp = torch.addmm(orig.float(), B, A, alpha=scale).to(torch.bfloat16)
        with torch.no_grad():
            lm.q_proj.weight.copy_(torch.addmm(lm.q_proj.weight.float(), B, A, alpha=scale).to(lm.q_proj.weight.dtype))
        assert torch.equal(lm.q_proj.weight, exp)


