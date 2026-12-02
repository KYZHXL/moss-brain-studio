"""Unified Visual Brain Worker (runs locally on a single GPU or remotely over SSH).

Provides four modes:
  - `init-t2i`   : Qwen3.5-9B (+ optional Director DPO v2.2 LoRA) + SceneSpecLogitsProcessor
                   -> compiler_v2 natural prompt + canonical SceneState v1 + optional MOSS condition.
  - `plan-turn`  : Stage 1 (EditPlanLogitsProcessorV3 + deterministic SceneState v3)
                   -> Stage 2 (decoupled native Qwen3.5 grounding)
                   -> Stage 2.5 (CPU ONNX ISNet for bg_replace)
                   -> Stage 3 (Drop-Ref Positive-Only prompt compiler + optional MOSS condition).
  - `isnet-only` : Standalone Apache-2.0 CPU ISNet anime foreground/background matting (~0.21s, 0 VRAM).
  - `encode-only`: Frozen MOSS text_encoder condition export (`condition.safetensors`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

# Avoid experimental ROCm AOTriton visual-attention instability on AMD GPUs (no-op on CUDA).
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0")

import torch
from PIL import Image, ImageDraw
from safetensors.torch import save_file

from moss_brain.brain.isnet import run_isnet_cpu
from moss_brain.brain.vision_utils import extract_boxes_0_1000, qwen35_vision_patches
from moss_brain.config import StudioConfig
from moss_brain.vram import compute_brain_gpu_cap_gib, configure_vram_limit, resolve_brain_quant
from moss_brain.contracts import compiler_v2, director_prompt
from moss_brain.contracts.edit_contracts_v3 import (
    TrustedEditContext,
    apply_edit_plan_deterministic_v3,
    build_stage2_grounding_query_v3,
    compile_e1_instruction_v3,
    parse_and_validate_edit_plan_v3,
    scene_spec_to_scene_state_v1,
    scene_state_from_dict,
    scene_state_to_dict,
)
from moss_brain.decoders.editop_constrained_decoder_v3 import EditPlanLogitsProcessorV3
from moss_brain.decoders.scenespec_constrained_decoder import SceneSpecLogitsProcessor


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def _release_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _input_device(model) -> torch.device:
    """Return the device of the first non-meta parameter (safe under device_map='auto')."""
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_hf_load_kwargs(cfg: StudioConfig, *, allow_quant: bool = True) -> dict:
    """Build single-GPU-safe `from_pretrained` kwargs across 8 GiB / 12-16 GiB / 24 GiB+ GPUs.

    - >=22 GiB VRAM: loads fully on GPU 0 in BF16.
    - 12-16 GiB VRAM with `brain_quant='4bit'` (or `'auto'` when bitsandbytes is installed):
      loads Qwen3.5-9B NF4 (~6.5-7.5 GiB) fully on GPU 0.
    - <=10 GiB VRAM (e.g. 8 GiB RTX 4060/3070/3060 Ti): NEVER forces `device_map={'': 0}` (even in 4bit),
      because Qwen3.5-9B's vision tower + LM head + KV cache exceed 8 GiB on Windows; uses `device_map='auto'`
      with a conservative GPU weight cap (~4.8-5.4 GiB) + CPU RAM spill for overflow layers.
    """
    kwargs: dict = {
        "local_files_only": cfg.local_files_only,
        "low_cpu_mem_usage": True,
    }
    if cfg.device == "cpu" or not torch.cuda.is_available():
        kwargs["dtype"] = torch.bfloat16
        return kwargs

    phys_gib, eff_gib = configure_vram_limit(cfg.vram_limit_gib, device_index=0)
    resolved_quant = resolve_brain_quant(cfg.brain_quant, eff_gib) if allow_quant else "none"

    if allow_quant and resolved_quant in ("4bit", "8bit"):
        try:
            from transformers import BitsAndBytesConfig
        except Exception as exc:
            raise RuntimeError(
                f"brain_quant={resolved_quant!r} requires `bitsandbytes` (`pip install bitsandbytes`)."
            ) from exc
        if resolved_quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=eff_gib < 13.0,
            )

        if eff_gib >= 11.5:
            kwargs["device_map"] = {"": 0}
        else:
            gpu_cap = compute_brain_gpu_cap_gib(eff_gib, cfg.vram_headroom_gib, quant=resolved_quant)
            kwargs["device_map"] = "auto"
            kwargs["max_memory"] = {0: f"{gpu_cap:.2f}GiB", "cpu": "64GiB"}
            print(
                f"[MOSS-BRAIN] 8GB-safe {resolved_quant} hybrid offload active "
                f"(VRAM={eff_gib:.1f}/{phys_gib:.1f} GiB -> GPU cap {gpu_cap:.2f} GiB + CPU spill).",
                flush=True,
            )
        return kwargs

    kwargs["dtype"] = torch.bfloat16
    if eff_gib >= 22.0:
        kwargs["device_map"] = {"": 0}
    else:
        gpu_cap = compute_brain_gpu_cap_gib(eff_gib, cfg.vram_headroom_gib, quant="none")
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {0: f"{gpu_cap:.2f}GiB", "cpu": "64GiB"}
        print(
            f"[MOSS-BRAIN] Single-GPU auto-offload active "
            f"(VRAM={eff_gib:.1f}/{phys_gib:.1f} GiB -> GPU cap {gpu_cap:.2f} GiB + CPU). "
            f"Tip: set `brain_quant: 4bit` (with bitsandbytes + peft) to keep more layers on GPU.",
            flush=True,
        )
    return kwargs


def _attach_director_lora(base, lora_path: Path):
    """Load PEFT LoRA via `peft` when available, or merge standard LoRA weights directly in pure PyTorch."""
    try:
        from peft import PeftModel

        model = PeftModel.from_pretrained(base, str(lora_path), is_trainable=False, autocast_adapter_dtype=True)
        model.eval()
        return model
    except ImportError:
        from safetensors import safe_open

        cfg_p = lora_path / "adapter_config.json"
        wt_p = lora_path / "adapter_model.safetensors"
        acfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        scale = float(acfg["lora_alpha"]) / float(acfg["r"])
        pairs: dict[str, dict[str, str]] = {}
        with safe_open(str(wt_p), framework="pt", device="cpu") as f:
            for k in f.keys():
                if ".lora_A." in k:
                    stem = k.split(".lora_A.")[0]
                    pairs.setdefault(stem, {})["A"] = k
                elif ".lora_B." in k:
                    stem = k.split(".lora_B.")[0]
                    pairs.setdefault(stem, {})["B"] = k
            merged = 0
            for stem, ab in pairs.items():
                mod_path = stem
                for pref in ("base_model.model.", "model."):
                    if mod_path.startswith(pref):
                        cand = mod_path[len(pref) :]
                        try:
                            base.get_submodule(cand)
                            mod_path = cand
                            break
                        except AttributeError:
                            pass
                sub = base.get_submodule(mod_path)
                w = sub.weight
                if w.device.type == "meta":
                    raise RuntimeError(f"Cannot merge LoRA onto meta tensor {mod_path}; install `peft` for offloaded LoRA.")
                if w.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                    raise RuntimeError(
                        f"Cannot pure-PyTorch merge LoRA onto quantized tensor {mod_path} ({w.dtype}); "
                        f"install `peft` (`pip install peft`) when using 4bit/8bit quantization."
                    )
                a = f.get_tensor(ab["A"]).to(device=w.device, dtype=torch.float32)
                b = f.get_tensor(ab["B"]).to(device=w.device, dtype=torch.float32)
                with torch.no_grad():
                    w.copy_(torch.addmm(w.float(), b, a, alpha=scale).to(w.dtype))
                merged += 1
        print(f"[MOSS-BRAIN] Merged {merged} Director LoRA layers in pure PyTorch (peft not installed).", flush=True)
        base.eval()
        return base


def build_stage1_prompt(
    user_request_zh: str,
    state,
    auth_identity_writes: list[list[str]],
    retry_error: str | None = None,
) -> str:
    entities = sorted(k for k in state.identity_attributes if k != "scene_environment")
    state_json = json.dumps(
        {
            "version": state.version,
            "shot_id": state.shot_id,
            "identity_attributes": state.identity_attributes,
            "shot_attributes": state.shot_attributes,
        },
        ensure_ascii=False,
    )
    auth_id = [f"{e}.{k}" for e, k in auth_identity_writes]
    rules = f"""<|vision_start|><|image_pad|><|vision_end|>
You are the Visual Brain Planner (v3) for an anime image editing & multi-shot storyboard system. Inspect the image, canonical SceneState {state.version}, and user request, then output ONE strict JSON EditPlan object.

SceneState {state.version}: {state_json}
Valid character entity IDs: {entities}
Authorized identity_attributes writes from user: {auth_id}
User request: {user_request_zh}

Rules:
1. Control decisions (CHECK THESE FIRST BEFORE PLANNING ANY EDIT!):
   - SEVERE ANATOMY REJECT: If the user asks to reject severe multi-joint skeletal/ground-clipping defects, output decision="reject_regen", op_kind="none", route_hint="none", reason_code="major_anatomy_defect", regions_1000=[], attribute_deltas=[], fill_spec=null.
   - ALREADY CLEAN NO-OP: If the image already matches the canonical spec and the user says do not edit if already clean/consistent, output decision="noop", op_kind="none", route_hint="none", reason_code="already_clean", regions_1000=[], attribute_deltas=[], fill_spec=null.
   - AMBIGUOUS TARGET GUARD (STRICT!): If there are 2 or more character entities AND the user uses a vague reference like "那个人"/"这个人"/"他"/"that person" without naming position, hair color, gender, or unique garment, output decision="needs_review", op_kind="none", route_hint="none", reason_code="target_ambiguous", regions_1000=[], attribute_deltas=[], fill_spec=null.
2. Edit routing when decision="edit":
   - cross_shot_keep_head: When the user explicitly asks to switch to a BRAND-NEW shot / new storyboard scene / new camera angle + new pose + new outfit + new environment while keeping the SAME character's face, hair, and identity:
     * MUST set op_kind="new_shot_keep_identity", route_hint="cross_shot_keep_head", reason_code="new_shot_continuity", target_ref="<character_id>", preserve_entity_ids=["<character_id>"], regions_1000=[], fill_spec=null.
     * Update shot.<character_id>.outfit, pose, held_item and shot.scene_environment.setting / lighting in attribute_deltas. NEVER mutate identity_attributes unless listed in Authorized identity_attributes writes!
     * Write change_summary_en in vivid concrete English describing the new pose, new outfit, held items, new setting, lighting, and framing.
   - in_place_local: Small local surface/eye-color edit keeping pose, outfit, and background unchanged.
     * If repairing back to canonical SceneState value: op_kind="repair_to_spec", reason_code="spec_mismatch", attribute_deltas=[].
     * If changing to a NEW value explicitly listed in Authorized identity_attributes writes: op_kind="local_attr_edit", reason_code="user_requested_edit", emit ONLY that authorized identity delta.
   - global_preserve: Full outfit change (op_kind="outfit_change") or scene relighting (op_kind="relight") in the SAME framing/pose. Set fill_spec=null.
   - erase_or_replace:
     * Removing extra people/branches not in SceneState: op_kind="erase_object", target_ref="extra_observed_object", reason_code="extra_object", attribute_deltas=[], MUST provide fill_spec describing ONLY the clean empty background matching the kept side's anime style/lighting/tone.
     * Replacing a held prop with conflicting texture: op_kind="local_attr_edit", route_hint="erase_or_replace", update shot.<entity>.held_item, fill_spec=null.
     * Replacing background while preserving foreground character(s) in the SAME pose/outfit/framing: op_kind="bg_replace", target_ref="scene_environment", route_hint="erase_or_replace", preserve_entity_ids=[all kept characters], update shot.scene_environment.setting (and lighting if changed), MUST provide fill_spec describing the new anime background, lighting, and color temperature.
3. Output ONLY raw JSON with exact keys in order: decision, op_kind, target_ref, route_hint, reason_code, regions_1000, preserve_entity_ids, attribute_deltas, fill_spec, change_summary_en."""
    if retry_error:
        rules += f"\nPREVIOUS ATTEMPT REJECTED BY VALIDATOR: {retry_error}\nFix ONLY that contract error and output valid JSON."
    return rules


def run_vlm_generate(model, tok, pad_id: int, im: Image.Image, prompt_text: str, max_new_tokens: int, logits_processor=None):
    patches, grid_thw, img_tokens = qwen35_vision_patches(im, target_w=448, target_h=640)
    formatted = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    raw_ids = tok(formatted, add_special_tokens=False).input_ids
    ids: list[int] = []
    for t in raw_ids:
        ids.extend([t] * img_tokens if t == pad_id else [t])
    in_dev = _input_device(model)
    input_ids = torch.tensor([ids], device=in_dev, dtype=torch.long)
    kwargs = dict(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        pixel_values=patches.to(device=in_dev, dtype=torch.bfloat16),
        image_grid_thw=torch.tensor([grid_thw], device=in_dev, dtype=torch.long),
        mm_token_type_ids=input_ids.eq(pad_id).long(),
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    if logits_processor is not None:
        kwargs["logits_processor"] = [logits_processor]
    t0 = time.monotonic()
    with torch.inference_mode():
        out_ids = model.generate(**kwargs)
    dt = round(time.monotonic() - t0, 2)
    gen_text = tok.decode(out_ids[0, input_ids.shape[1] :], skip_special_tokens=True).strip()
    return gen_text, dt


def encode_moss_prompt(prompt: str, out_path: Path, cfg: StudioConfig) -> dict:
    from transformers import AutoModel, AutoTokenizer

    if not cfg.moss_image_dir:
        raise ValueError("`moss_image_dir` (MOSS_BRAIN_MOSS_DIR) is required to encode MOSS conditions.")
    moss_dir = Path(cfg.moss_image_dir).expanduser()
    mtok = AutoTokenizer.from_pretrained(str(moss_dir / "tokenizer"), local_files_only=cfg.local_files_only)
    mte = AutoModel.from_pretrained(
        str(moss_dir / "text_encoder"),
        **_build_hf_load_kwargs(cfg, allow_quant=False),
    ).eval()
    mte_dev = _input_device(mte)

    def _menc(txt: str):
        formatted = mtok.apply_chat_template(
            [{"role": "user", "content": txt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        ids = mtok(formatted, add_special_tokens=False).input_ids
        input_ids = torch.tensor([ids], device=mte_dev, dtype=torch.long)
        mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            out = mte(
                input_ids=input_ids,
                attention_mask=mask,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state.detach().cpu().contiguous()
        return out, mask.bool().cpu().contiguous()

    t0 = time.monotonic()
    pe, pm = _menc(prompt)
    ne, nm = _menc("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"positive": pe, "positive_mask": pm, "negative": ne, "negative_mask": nm}, str(out_path))
    dt = round(time.monotonic() - t0, 2)
    del mte, mtok
    _release_gpu()
    return {"prompt": prompt, "shape": list(pe.shape), "seconds": dt, "sha256": sha256_file(out_path)}


def run_init_t2i(
    prompt_text: str,
    shot_id: str,
    out_dir: Path,
    cfg: StudioConfig,
    skip_encode: bool = False,
    max_new_tokens: int = 3072,
) -> dict:
    """Run T2I Director (`Qwen3.5-9B` + optional `director_dpo_v2_2` LoRA + `SceneSpecLogitsProcessor`)."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    tok = AutoTokenizer.from_pretrained(cfg.qwen_model_dir, local_files_only=cfg.local_files_only, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForImageTextToText.from_pretrained(
        cfg.qwen_model_dir,
        **_build_hf_load_kwargs(cfg, allow_quant=True),
    ).eval()

    text_eos = getattr(getattr(base.config, "text_config", base.config), "eos_token_id", tok.eos_token_id)
    stops = [x for x in dict.fromkeys([text_eos, tok.eos_token_id]) if isinstance(x, int)]

    arm_name = "qwen35_base_struct"
    model = base
    if cfg.director_lora_dir:
        lora_path = Path(cfg.director_lora_dir).expanduser()
        if lora_path.exists():
            model = _attach_director_lora(base, lora_path)
            arm_name = f"{lora_path.name}_struct"
        else:
            print(f"[MOSS-BRAIN] Warning: director_lora_dir not found ({lora_path}); falling back to base Qwen3.5-9B.", flush=True)

    turns = director_prompt.messages(prompt_text.strip(), shot_id)
    chat_text = tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tok([chat_text], padding=True, truncation=False, return_tensors="pt").to(_input_device(model))
    width = inputs.input_ids.shape[1]
    processor = SceneSpecLogitsProcessor(tok, eos_token_id=stops)

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.pad_token_id,
            eos_token_id=stops,
            logits_processor=[processor],
            return_dict_in_generate=False,
        )

    gen_ids = out[0, width:].cpu().tolist()
    cut = len(gen_ids)
    for pos, token_id in enumerate(gen_ids):
        if token_id in stops:
            cut = pos
            break
    raw_text = tok.decode(gen_ids[:cut], skip_special_tokens=False, clean_up_tokenization_spaces=False).strip()
    raw_scene = json.loads(raw_text)
    render_prompt = compiler_v2.compile_scene(raw_scene, "natural", tok, 4096)
    dt_dir = round(time.monotonic() - t0, 2)
    state_v1 = scene_spec_to_scene_state_v1(raw_scene, shot_id=f"{shot_id}_shot1")
    interventions = len(processor.traces[0]) if processor.traces else 0

    del model, base, tok
    _release_gpu()

    enc_rep = None
    if not skip_encode:
        enc_rep = encode_moss_prompt(render_prompt, out_dir / "condition.safetensors", cfg)

    bundle = {
        "ok": True,
        "director_arm": arm_name,
        "director_seconds": dt_dir,
        "intervened_tokens": interventions,
        "user_prompt": prompt_text.strip(),
        "scene_spec": raw_scene,
        "render_prompt": render_prompt,
        "scene_state_v1": scene_state_to_dict(state_v1),
        "encode_receipt": enc_rep,
    }
    write_json(out_dir / "init_t2i_bundle.json", bundle)
    return bundle


def run_plan_turn(req: dict, out_dir: Path, cfg: StudioConfig, skip_encode: bool = False) -> dict:
    """Run Stage 1 (EditPlanV3) -> Stage 2 (Grounding) -> Stage 2.5 (ISNet) -> Stage 3 (Compiler + optional Encode)."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path(req["source_image"])
    anchor_path = Path(req.get("identity_anchor_image") or req["source_image"])
    state = scene_state_from_dict(req["scene_state"])
    user_req = req.get("user_request_zh") or req.get("user_request") or ""
    auth_id_list = req.get("authorized_identity_writes", [])
    entity_ids = sorted(k for k in state.identity_attributes if k != "scene_environment")

    src_im = Image.open(src_path).convert("RGB")
    ctx = TrustedEditContext(
        source_image_path=str(src_path),
        source_image_sha256=sha256_file(src_path),
        base_state_version=state.version,
        user_request_zh=user_req,
        authorized_identity_writes=frozenset((e, k) for e, k in auth_id_list),
    )

    tok = AutoTokenizer.from_pretrained(cfg.qwen_model_dir, local_files_only=cfg.local_files_only)
    model = AutoModelForImageTextToText.from_pretrained(
        cfg.qwen_model_dir,
        **_build_hf_load_kwargs(cfg, allow_quant=True),
    ).eval()
    pad_id = int(model.config.image_token_id)

    # Stage 1: Constrained EditPlanV3 (Pass 1 + optional 1 validator retry)
    p1_prompt = build_stage1_prompt(user_req, state, auth_id_list)
    proc1 = EditPlanLogitsProcessorV3(tok, entity_ids=entity_ids)
    raw_text, dt1 = run_vlm_generate(model, tok, pad_id, src_im, p1_prompt, max_new_tokens=480, logits_processor=proc1)
    traces1 = proc1.traces[0]
    err1, err2 = None, None
    plan, cand_state, audit = None, None, None
    dt2, traces2 = 0.0, []
    try:
        plan = parse_and_validate_edit_plan_v3(json.loads(raw_text), state)
        cand_state, audit = apply_edit_plan_deterministic_v3(state, plan, ctx)
    except Exception as exc:
        err1 = str(exc)
        p2_prompt = build_stage1_prompt(user_req, state, auth_id_list, retry_error=err1)
        proc2 = EditPlanLogitsProcessorV3(tok, entity_ids=entity_ids)
        raw_text, dt2 = run_vlm_generate(model, tok, pad_id, src_im, p2_prompt, max_new_tokens=480, logits_processor=proc2)
        traces2 = proc2.traces[0]
        try:
            plan = parse_and_validate_edit_plan_v3(json.loads(raw_text), state)
            cand_state, audit = apply_edit_plan_deterministic_v3(state, plan, ctx)
        except Exception as exc2:
            err2 = str(exc2)

    if plan is None or audit is None or cand_state is None:
        bundle = {"ok": False, "err1": err1, "err2": err2, "raw_text": raw_text}
        write_json(out_dir / "plan_bundle.json", bundle)
        del model, tok
        _release_gpu()
        raise RuntimeError(f"Brain planning failed both passes: err1={err1} | err2={err2}")

    bundle = {
        "ok": True,
        "stage1_seconds": round(dt1 + dt2, 2),
        "stage1_retried": err1 is not None,
        "stage1_interventions": len(traces1) + len(traces2),
        "plan": plan.to_dict(),
        "audit": audit,
        "candidate_state": scene_state_to_dict(cand_state),
        "ref_image_role": "none",
        "stage2_query": None,
        "stage2_regions_1000": [],
        "stage2_regions_norm": [],
        "stage2_seconds": 0.0,
        "isnet_report": None,
        "compiled_instruction_en": None,
        "encode_receipt": None,
    }

    if not audit["execute_paintbrush"]:
        del model, tok
        _release_gpu()
        write_json(out_dir / "plan_bundle.json", bundle)
        return bundle

    if plan.route_hint == "cross_shot_keep_head":
        ref_im_path = anchor_path
        bundle["ref_image_role"] = "identity_anchor"
    else:
        ref_im_path = src_path
        bundle["ref_image_role"] = "source_current"
    ref_im = Image.open(ref_im_path).convert("RGB")

    # Stage 2: Dedicated native grounding for spatial routes
    if plan.route_hint in ("in_place_local", "erase_or_replace", "cross_shot_keep_head"):
        _release_gpu()
        qtext = build_stage2_grounding_query_v3(plan, state)
        g_prompt = (
            "<|vision_start|><|image_pad|><|vision_end|>\n"
            f"{qtext}\n"
            'Return ONLY a JSON object with key "boxes" containing a list of integer bounding boxes '
            "[x1, y1, x2, y2] in normalized 0 to 1000 coordinates (where 0 is left/top and 1000 is right/bottom). "
            "No explanation."
        )
        g_text, g_dt = run_vlm_generate(model, tok, pad_id, ref_im, g_prompt, max_new_tokens=160, logits_processor=None)
        pred_norm, _, _, _ = extract_boxes_0_1000(g_text)
        if not pred_norm and plan.regions_1000:
            pred_norm = [[v / 1000.0 for v in b] for b in plan.regions_1000]
        if not pred_norm:
            del model, tok
            _release_gpu()
            raise RuntimeError(f"Stage 2 grounding returned no boxes for route={plan.route_hint}: raw={g_text!r}")
        pred_1000 = [[int(round(v * 1000)) for v in b] for b in pred_norm]
        bundle["stage2_query"] = qtext
        bundle["stage2_regions_1000"] = pred_1000
        bundle["stage2_regions_norm"] = pred_norm
        bundle["stage2_seconds"] = g_dt

        ov = ref_im.resize((416, 608), Image.Resampling.LANCZOS)
        dr = ImageDraw.Draw(ov)
        ow, oh = ov.size
        for x0, y0, x1, y1 in pred_norm:
            dr.rectangle([x0 * ow, y0 * oh, x1 * ow, y1 * oh], outline=(255, 50, 50), width=4)
        ov.save(out_dir / "grounding_overlay.png")

    del model, tok
    _release_gpu()

    # Stage 2.5: Live CPU ISNet for bg_replace
    if plan.op_kind == "bg_replace":
        _, isnet_rep = run_isnet_cpu(
            ref_im,
            onnx_path=cfg.isnet_onnx_path or None,
            out_npy=out_dir / "isnet_alpha.npy",
            out_preview=out_dir / "isnet_preview.png",
            local_files_only=cfg.local_files_only,
        )
        bundle["isnet_report"] = isnet_rep

    # Stage 3: Unified Drop-Ref Positive-Only prompt compilation + optional MOSS condition export
    compiled = compile_e1_instruction_v3(plan, cand_state if plan.route_hint == "cross_shot_keep_head" else state)
    bundle["compiled_instruction_en"] = compiled
    if not skip_encode:
        bundle["encode_receipt"] = encode_moss_prompt(compiled, out_dir / "condition.safetensors", cfg)

    write_json(out_dir / "plan_bundle.json", bundle)
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser(description="MOSS Brain Studio - Visual Brain Worker (local or remote SSH).")
    ap.add_argument("--mode", required=True, choices=["plan-turn", "encode-only", "init-t2i", "isnet-only"])
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--request", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--prompt", type=str)
    ap.add_argument("--prompt-file", type=Path)
    ap.add_argument("--shot-id", type=str, default="init_t2i")
    ap.add_argument("--image", type=Path)
    ap.add_argument("--out-path", type=Path)
    ap.add_argument("--skip-encode", action="store_true")
    args = ap.parse_args()

    cfg = StudioConfig.load(args.config)

    if args.mode == "plan-turn":
        if not args.request or not args.out_dir:
            ap.error("--request and --out-dir are required for plan-turn")
        req = json.loads(args.request.read_text(encoding="utf-8-sig"))
        run_plan_turn(req, args.out_dir, cfg, skip_encode=args.skip_encode)
    elif args.mode == "init-t2i":
        if not args.out_dir:
            ap.error("--out-dir is required for init-t2i")
        prompt_text = args.prompt
        if args.prompt_file:
            prompt_text = args.prompt_file.read_text(encoding="utf-8-sig").strip()
        if not prompt_text:
            ap.error("--prompt or --prompt-file is required for init-t2i")
        run_init_t2i(prompt_text, args.shot_id, args.out_dir, cfg, skip_encode=args.skip_encode)
    elif args.mode == "isnet-only":
        if not args.image or not args.out_dir:
            ap.error("--image and --out-dir are required for isnet-only")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        im = Image.open(args.image).convert("RGB")
        _, rep = run_isnet_cpu(
            im,
            onnx_path=cfg.isnet_onnx_path or None,
            out_npy=args.out_dir / "isnet_alpha.npy",
            out_preview=args.out_dir / "isnet_preview.png",
            local_files_only=cfg.local_files_only,
        )
        write_json(args.out_dir / "isnet_report.json", rep)
        print(json.dumps(rep, ensure_ascii=False), flush=True)
    else:
        if not args.prompt or not args.out_path:
            ap.error("--prompt and --out-path are required for encode-only")
        rep = encode_moss_prompt(args.prompt, args.out_path, cfg)
        print(json.dumps(rep, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
