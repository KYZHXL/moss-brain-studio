"""Native ComfyUI Nodes for MOSS Brain Studio (Single-GPU local default + optional SSH offload).

Nodes:
  1. MOSSBrainRefTokenDropPatch : Zero-dependency native ComfyUI MODEL patcher for Pre-Layer-0
                                  Reference Token Drop / Keep-Head preserving exact 4D-RoPE coordinates.
  2. MOSSBrainDirector          : T2I Director (Qwen3.5-9B + optional Director DPO v2.2 LoRA +
                                  SceneSpecLogitsProcessor) -> render_prompt + SceneState v1 JSON.
  3. MOSSBrainEditPlanner       : Visual Brain Planner v3 (Stage 1 EditPlan + Stage 2 Grounding +
                                  CPU ISNet + Drop-Ref Positive-Only Compiler) -> native prompt & MASKs.
  4. MOSSBrainISNetMask         : Standalone Apache-2.0 skytnt/anime-seg CPU ONNX matte (~0.21s, 0 VRAM).
  5. MOSSBrainStudioBridge      : Bridge to `python -m moss_brain.cli` with automatic ComfyUI VRAM handoff.
"""
from __future__ import annotations

import gc
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import comfy.model_management
import comfy.model_prefetch
import comfy.utils
import folder_paths
from comfy.ldm.modules.diffusionmodules.util import timestep_embedding

# Allow running directly when repo root is adjacent (comfyui_custom_nodes/moss_brain_studio/nodes.py)
_REPO_CANDIDATE = Path(__file__).resolve().parents[2]
if (_REPO_CANDIDATE / "moss_brain").is_dir() and str(_REPO_CANDIDATE) not in sys.path:
    sys.path.insert(0, str(_REPO_CANDIDATE))


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _run_cmd(cmd: list[str], timeout: int = 600) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(
            f"Command failed ({r.returncode}): {' '.join(cmd)}\nSTDERR:\n{r.stderr}\nSTDOUT:\n{r.stdout}"
        )
    return r.stdout


def _ssh_base(ssh_host: str, ssh_key: str) -> list[str]:
    if not ssh_host.strip():
        raise ValueError("`ssh_host` (or MOSS_BRAIN_SSH_HOST) is required when backend='remote_ssh'.")
    cmd = ["ssh"]
    if ssh_key.strip():
        cmd += ["-i", str(Path(ssh_key.strip()).expanduser())]
    cmd.append(ssh_host.strip())
    return cmd


def _scp_base(ssh_host: str, ssh_key: str) -> list[str]:
    if not ssh_host.strip():
        raise ValueError("`ssh_host` (or MOSS_BRAIN_SSH_HOST) is required when backend='remote_ssh'.")
    cmd = ["scp"]
    if ssh_key.strip():
        cmd += ["-i", str(Path(ssh_key.strip()).expanduser())]
    return cmd


def _comfy_image_to_pil(img_tensor: torch.Tensor) -> Image.Image:
    arr = img_tensor[0].detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).round().astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return Image.fromarray(arr, mode="RGB")


def _pil_to_comfy_image(im: Image.Image) -> torch.Tensor:
    arr = np.array(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _rasterize_boxes_mask(boxes_norm: list[list[float]], h_px: int, w_px: int, dilate_tokens: int = 0) -> torch.Tensor:
    gh, gw = max(1, h_px // 16), max(1, w_px // 16)
    grid = torch.zeros((1, 1, gh, gw), dtype=torch.float32)
    for x0, y0, x1, y1 in boxes_norm:
        xa = max(0, int(math.floor(x0 * gw)))
        ya = max(0, int(math.floor(y0 * gh)))
        xb = min(gw, int(math.ceil(x1 * gw)))
        yb = min(gh, int(math.ceil(y1 * gh)))
        if xa < xb and ya < yb:
            grid[:, :, ya:yb, xa:xb] = 1.0
    if dilate_tokens > 0:
        k = 2 * dilate_tokens + 1
        grid = F.max_pool2d(grid, kernel_size=k, stride=1, padding=dilate_tokens)
    mask_px = F.interpolate(grid, size=(h_px, w_px), mode="nearest").squeeze(1)
    return mask_px.clamp(0.0, 1.0)


def _gaussian_feather_mask(mask_1hw: torch.Tensor, radius_tokens: int = 3) -> torch.Tensor:
    if radius_tokens <= 0:
        return mask_1hw.clamp(0.0, 1.0)
    _, h_px, w_px = mask_1hw.shape
    gh, gw = max(1, h_px // 16), max(1, w_px // 16)
    grid = F.interpolate(mask_1hw.unsqueeze(1).float(), size=(gh, gw), mode="area")
    t = torch.arange(-radius_tokens, radius_tokens + 1, dtype=torch.float32)
    sigma = max(radius_tokens / 2.0, 1e-4)
    kernel = torch.exp(-0.5 * (t / sigma) ** 2)
    kernel = kernel / kernel.sum()
    horiz = F.conv2d(F.pad(grid, (radius_tokens, radius_tokens, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
    soft = F.conv2d(F.pad(horiz, (0, 0, radius_tokens, radius_tokens), mode="replicate"), kernel.view(1, 1, -1, 1))
    return F.interpolate(soft, size=(h_px, w_px), mode="bilinear", align_corners=False).squeeze(1).clamp(0.0, 1.0)


def _compile_comfy_masks_for_bundle(bundle: dict, h_px: int, w_px: int, isnet_alpha: np.ndarray | None, bg_dilate: int = 1):
    plan = bundle["plan"]
    route = plan["route_hint"]
    op_kind = plan["op_kind"]
    boxes = bundle.get("stage2_regions_norm") or []

    full_ones = torch.ones((1, h_px, w_px), dtype=torch.float32)
    full_zeros = torch.zeros((1, h_px, w_px), dtype=torch.float32)

    if not bundle["audit"].get("execute_paintbrush", False) or route == "global_preserve":
        return full_ones, full_zeros

    if route == "in_place_local":
        raw = _rasterize_boxes_mask(boxes, h_px, w_px, dilate_tokens=0)
        if float(raw.mean().item()) < 0.03:
            raw = _rasterize_boxes_mask(boxes, h_px, w_px, dilate_tokens=2)
        return _gaussian_feather_mask(raw, radius_tokens=3), full_zeros

    if route == "cross_shot_keep_head":
        if not boxes:
            return full_ones, full_zeros
        primary = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        x0, y0, x1, y1 = primary
        if (y1 - y0) > 0.42:
            y1 = min(1.0, y0 + 0.30)
        keep_head = _rasterize_boxes_mask([[x0, y0, x1, y1]], h_px, w_px, dilate_tokens=1)
        ref_drop = (1.0 - keep_head).clamp(0.0, 1.0)
        return full_ones, ref_drop

    if route == "erase_or_replace":
        if op_kind == "bg_replace" and isnet_alpha is not None:
            gh, gw = max(1, h_px // 16), max(1, w_px // 16)
            alpha_t = torch.from_numpy(isnet_alpha.astype(np.float32))[None, None]
            fg_grid = F.interpolate(alpha_t, size=(gh, gw), mode="area")
            bg_grid = (fg_grid < 0.5).float()
            if bg_dilate > 0:
                k = 2 * bg_dilate + 1
                bg_grid = F.max_pool2d(bg_grid, kernel_size=k, stride=1, padding=bg_dilate)
            if boxes:
                pres_px = _rasterize_boxes_mask(boxes, h_px, w_px, dilate_tokens=1)
                pres_grid = F.interpolate(pres_px.unsqueeze(1), size=(gh, gw), mode="nearest")
                core_fg = ((fg_grid > 0.85) & (pres_grid > 0.5)).float()
                bg_grid = (bg_grid * (1.0 - core_fg)).clamp(0.0, 1.0)
            bg_px = F.interpolate(bg_grid, size=(h_px, w_px), mode="nearest").squeeze(1)
            return _gaussian_feather_mask(bg_px, radius_tokens=2), bg_px

        raw = _rasterize_boxes_mask(boxes, h_px, w_px, dilate_tokens=1)
        return _gaussian_feather_mask(raw, radius_tokens=3), raw

    return full_ones, full_zeros


class MOSSBrainRefTokenDropPatch:
    """Native ComfyUI MODEL patcher for Pre-Layer-0 Reference Token Drop & Keep-Head.

    Works completely locally on ANY ComfyUI MOSS-Image setup (MOSS-Image-SFT, community fine-tunes,
    E1_chinoll, stacked LoraLoaders) with 0 extra VRAM and ~85% smaller ref_kv cache during Keep-Head.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enable": ("BOOLEAN", {"default": True}),
                "invert_mask": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "False: mask=1 DROPS ref tokens (erase / bg_replace / EditPlanner output). True: mask=1 KEEPS ref tokens (manual MaskEditor Keep-Head).",
                    },
                ),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.05}),
            },
            "optional": {
                "ref_drop_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "patch_info")
    FUNCTION = "apply_patch"
    CATEGORY = "MOSS Brain Studio"

    def apply_patch(self, model, enable: bool, invert_mask: bool, threshold: float, ref_drop_mask=None):
        if not enable or ref_drop_mask is None:
            return (model, "bypassed (no ref_drop_mask)")

        mask_cpu = ref_drop_mask.detach().float().cpu()
        if mask_cpu.ndim == 2:
            mask_cpu = mask_cpu.unsqueeze(0)
        mask_11hw = mask_cpu[:1].unsqueeze(1)  # [1, 1, H, W]
        if invert_mask:
            mask_11hw = 1.0 - mask_11hw

        drop_frac = float((mask_11hw > threshold).float().mean().item())
        if drop_frac < 1e-4:
            return (model, "bypassed (0% tokens dropped)")

        m = model.clone()
        dm = m.model.diffusion_model

        def masked_preprocess_refs(refs, transformer_options={}):
            batch = max(ref.shape[0] for ref in refs)
            x_parts = []
            pe_parts = []
            full_pe = dm.rope(0, 0, 0, refs[0].device, transformer_options, [ref.shape[-2:] for ref in refs])
            offset = 0
            for idx, ref in enumerate(refs):
                rh, rw = ref.shape[-2], ref.shape[-1]
                n_tok = rh * rw
                x_i = dm.video_embedder(comfy.utils.repeat_to_batch_size(ref, batch).flatten(2).transpose(1, 2))
                pe_i = full_pe[:, offset : offset + n_tok]
                offset += n_tok
                if idx == 0:
                    drop_hw = F.interpolate(mask_11hw.to(device=ref.device), size=(rh, rw), mode="area").reshape(-1)
                    keep = torch.nonzero(drop_hw <= threshold, as_tuple=False).squeeze(-1)
                    if keep.numel() == 0:
                        keep = torch.tensor([n_tok // 2], device=ref.device, dtype=torch.long)
                    x_i = x_i[:, keep]
                    pe_i = pe_i[:, keep]
                x_parts.append(x_i)
                pe_parts.append(pe_i)

            x = torch.cat(x_parts, dim=1)
            pe = torch.cat(pe_parts, dim=1)
            vec = dm.time_embedding(timestep_embedding(torch.zeros(1, device=x.device), 256).to(x.dtype))
            mod = dm.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
            kv = x.new_empty((x.shape[0], len(dm.layers), 2) + x.shape[1:])
            prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(dm.layers), x.device, transformer_options)
            for i, block in enumerate(dm.layers):
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, block, x.dtype)
                x = block(x, mod, pe, transformer_options, kv_out=kv[:, i])
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None)
            return kv

        m.add_object_patch("diffusion_model.preprocess_refs", masked_preprocess_refs)
        info = f"active (drop={drop_frac*100:.1f}%, keep={(1.0-drop_frac)*100:.1f}%, invert={invert_mask})"
        return (m, info)


class MOSSBrainDirector:
    """T2I Director (`Qwen3.5-9B` + optional `director_dpo_v2_2` LoRA + SceneSpecLogitsProcessor).

    Outputs a natural MOSS-ready `render_prompt` for native ComfyUI `CLIPTextEncode` AND an auto-compiled
    canonical `SceneState v1` JSON ready for multi-turn editing.
    Supports `local` (single GPU with automatic VRAM handoff) and optional `remote_ssh` offload.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "user_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "雪夜古风庭院，一名银发红瞳少女身穿深蓝绣金汉服，手持暖黄纸灯笼站在绽放的红梅树下回眸微笑。",
                    },
                ),
                "shot_id": ("STRING", {"default": "shot_01"}),
                "backend": (["local", "remote_ssh"], {"default": "local"}),
            },
            "optional": {
                "qwen_model_dir": ("STRING", {"default": _env("MOSS_BRAIN_QWEN_DIR", "Qwen/Qwen3.5-9B")}),
                "director_lora_dir": ("STRING", {"default": _env("MOSS_BRAIN_DIRECTOR_LORA", "")}),
                "brain_quant": (["none", "auto", "4bit", "8bit"], {"default": _env("MOSS_BRAIN_QUANT", "none") or "none"}),
                "ssh_host": ("STRING", {"default": _env("MOSS_BRAIN_SSH_HOST", "")}),
                "ssh_key": ("STRING", {"default": _env("MOSS_BRAIN_SSH_KEY", "")}),
                "remote_python": ("STRING", {"default": _env("MOSS_BRAIN_REMOTE_PYTHON", "python3")}),
                "remote_work_dir": ("STRING", {"default": _env("MOSS_BRAIN_REMOTE_WORK_DIR", "~/moss-brain-studio-runs")}),
                "vram_limit_gib": (
                    "FLOAT",
                    {
                        "default": float(_env("MOSS_BRAIN_VRAM_LIMIT_GIB", "0") or 0.0),
                        "min": 0.0,
                        "max": 128.0,
                        "step": 0.5,
                        "tooltip": "0 = auto-detect GPU VRAM; set 8.0 to enforce strict 8 GiB low-VRAM budgeting.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("render_prompt", "scene_state_v1_json", "scene_spec_json")
    FUNCTION = "direct"
    CATEGORY = "MOSS Brain Studio"

    def direct(
        self,
        user_prompt: str,
        shot_id: str,
        backend: str,
        qwen_model_dir: str = "Qwen/Qwen3.5-9B",
        director_lora_dir: str = "",
        brain_quant: str = "none",
        ssh_host: str = "",
        ssh_key: str = "",
        remote_python: str = "python3",
        remote_work_dir: str = "~/moss-brain-studio-runs",
        vram_limit_gib: float = 0.0,
    ):
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            if backend == "local":
                from moss_brain.brain.worker import run_init_t2i
                from moss_brain.config import StudioConfig

                comfy.model_management.unload_all_models()
                comfy.model_management.soft_empty_cache()

                cfg = StudioConfig.load()
                if qwen_model_dir.strip():
                    cfg.qwen_model_dir = qwen_model_dir.strip()
                if director_lora_dir.strip():
                    cfg.director_lora_dir = director_lora_dir.strip()
                if brain_quant in ("auto", "none", "4bit", "8bit"):
                    cfg.brain_quant = brain_quant  # type: ignore[assignment]
                if float(vram_limit_gib) > 0.0:
                    cfg.vram_limit_gib = float(vram_limit_gib)
                try:
                    bundle = run_init_t2i(user_prompt, shot_id, tdir, cfg, skip_encode=True)
                finally:
                    gc.collect()
                    comfy.model_management.soft_empty_cache()
            else:
                tag = f"comfy_dir_{int(time.time())}"
                remote_dir = f"{remote_work_dir.rstrip('/')}/{tag}"
                pfile = tdir / "prompt.txt"
                pfile.write_text(user_prompt.strip() + "\n", encoding="utf-8")
                _run_cmd(_ssh_base(ssh_host, ssh_key) + [f"mkdir -p {shlex.quote(remote_dir)}"])
                _run_cmd(_scp_base(ssh_host, ssh_key) + [str(pfile), f"{ssh_host.strip()}:{remote_dir}/prompt.txt"])
                _run_cmd(
                    _ssh_base(ssh_host, ssh_key)
                    + [
                        f"{shlex.quote(remote_python)} -m moss_brain.brain.worker --mode init-t2i "
                        f"--prompt-file {shlex.quote(remote_dir + '/prompt.txt')} "
                        f"--shot-id {shlex.quote(shot_id)} --out-dir {shlex.quote(remote_dir + '/out')} --skip-encode"
                    ]
                )
                bundle_p = tdir / "init_t2i_bundle.json"
                _run_cmd(
                    _scp_base(ssh_host, ssh_key)
                    + [f"{ssh_host.strip()}:{remote_dir}/out/init_t2i_bundle.json", str(bundle_p)]
                )
                bundle = json.loads(bundle_p.read_text(encoding="utf-8-sig"))

        return (
            bundle["render_prompt"],
            json.dumps(bundle["scene_state_v1"], indent=2, ensure_ascii=False),
            json.dumps(bundle["scene_spec"], indent=2, ensure_ascii=False),
        )


class MOSSBrainEditPlanner:
    """Visual Brain Planner v3 (Stage 1 Constrained EditPlan + Stage 2 Grounding + CPU ISNet + Positive-Only Compiler).

    Supports `local` (single GPU with automatic VRAM handoff) and optional `remote_ssh` offload.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_image": ("IMAGE",),
                "scene_state_json": ("STRING", {"multiline": True}),
                "user_request": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "换个全新镜头：让少女坐在午后阳光木质咖啡馆窗边，穿米白粗针织毛衣，双手捧热茶杯，保持她的脸型、发色和瞳色不变。",
                    },
                ),
                "authorize_identity": (
                    "STRING",
                    {"default": "", "tooltip": "Comma-separated authorized identity writes, e.g. girl_main.eye_color"},
                ),
                "bg_dilate": ("INT", {"default": 1, "min": 0, "max": 3}),
                "backend": (["local", "remote_ssh"], {"default": "local"}),
            },
            "optional": {
                "identity_anchor_image": ("IMAGE",),
                "qwen_model_dir": ("STRING", {"default": _env("MOSS_BRAIN_QWEN_DIR", "Qwen/Qwen3.5-9B")}),
                "isnet_onnx_path": ("STRING", {"default": _env("MOSS_BRAIN_ISNET_ONNX", "")}),
                "brain_quant": (["none", "auto", "4bit", "8bit"], {"default": _env("MOSS_BRAIN_QUANT", "none") or "none"}),
                "ssh_host": ("STRING", {"default": _env("MOSS_BRAIN_SSH_HOST", "")}),
                "ssh_key": ("STRING", {"default": _env("MOSS_BRAIN_SSH_KEY", "")}),
                "remote_python": ("STRING", {"default": _env("MOSS_BRAIN_REMOTE_PYTHON", "python3")}),
                "remote_work_dir": ("STRING", {"default": _env("MOSS_BRAIN_REMOTE_WORK_DIR", "~/moss-brain-studio-runs")}),
                "vram_limit_gib": (
                    "FLOAT",
                    {
                        "default": float(_env("MOSS_BRAIN_VRAM_LIMIT_GIB", "0") or 0.0),
                        "min": 0.0,
                        "max": 128.0,
                        "step": 0.5,
                        "tooltip": "0 = auto-detect GPU VRAM; set 8.0 to enforce strict 8 GiB low-VRAM budgeting.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "MASK", "MASK", "IMAGE", "STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = (
        "compiled_prompt_en",
        "edit_mask",
        "ref_drop_mask",
        "grounding_overlay",
        "new_scene_state_json",
        "decision_summary",
        "use_identity_anchor",
    )
    FUNCTION = "plan_edit"
    CATEGORY = "MOSS Brain Studio"

    def plan_edit(
        self,
        source_image: torch.Tensor,
        scene_state_json: str,
        user_request: str,
        authorize_identity: str,
        bg_dilate: int,
        backend: str,
        identity_anchor_image: torch.Tensor | None = None,
        qwen_model_dir: str = "Qwen/Qwen3.5-9B",
        isnet_onnx_path: str = "",
        brain_quant: str = "none",
        ssh_host: str = "",
        ssh_key: str = "",
        remote_python: str = "python3",
        remote_work_dir: str = "~/moss-brain-studio-runs",
        vram_limit_gib: float = 0.0,
    ):
        src_pil = _comfy_image_to_pil(source_image)
        w_px, h_px = src_pil.size
        state_obj = json.loads(scene_state_json)
        auth_pairs = []
        for item in authorize_identity.split(","):
            s = item.strip()
            if s and "." in s:
                e, k = s.split(".", 1)
                auth_pairs.append([e.strip(), k.strip()])

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            src_local = tdir / "source.png"
            src_pil.save(src_local)
            if identity_anchor_image is not None:
                anc_local = tdir / "anchor.png"
                _comfy_image_to_pil(identity_anchor_image).save(anc_local)
            else:
                anc_local = src_local

            isnet_alpha = None
            ov_img = source_image

            if backend == "local":
                from moss_brain.brain.worker import run_plan_turn
                from moss_brain.config import StudioConfig

                comfy.model_management.unload_all_models()
                comfy.model_management.soft_empty_cache()

                cfg = StudioConfig.load()
                if qwen_model_dir.strip():
                    cfg.qwen_model_dir = qwen_model_dir.strip()
                if isnet_onnx_path.strip():
                    cfg.isnet_onnx_path = isnet_onnx_path.strip()
                if brain_quant in ("auto", "none", "4bit", "8bit"):
                    cfg.brain_quant = brain_quant  # type: ignore[assignment]
                if float(vram_limit_gib) > 0.0:
                    cfg.vram_limit_gib = float(vram_limit_gib)

                req_obj = {
                    "turn_index": 1,
                    "source_image": str(src_local),
                    "identity_anchor_image": str(anc_local),
                    "scene_state": state_obj,
                    "user_request_zh": user_request.strip(),
                    "authorized_identity_writes": auth_pairs,
                }
                out_dir = tdir / "out"
                try:
                    bundle = run_plan_turn(req_obj, out_dir, cfg, skip_encode=True)
                finally:
                    gc.collect()
                    comfy.model_management.soft_empty_cache()
                if (out_dir / "isnet_alpha.npy").is_file():
                    isnet_alpha = np.load(out_dir / "isnet_alpha.npy")
                if (out_dir / "grounding_overlay.png").is_file():
                    ov_img = _pil_to_comfy_image(Image.open(out_dir / "grounding_overlay.png"))
            else:
                tag = f"comfy_plan_{int(time.time())}"
                remote_dir = f"{remote_work_dir.rstrip('/')}/{tag}"
                _run_cmd(_ssh_base(ssh_host, ssh_key) + [f"mkdir -p {shlex.quote(remote_dir)}"])
                _run_cmd(_scp_base(ssh_host, ssh_key) + [str(src_local), f"{ssh_host.strip()}:{remote_dir}/source.png"])
                if anc_local != src_local:
                    _run_cmd(_scp_base(ssh_host, ssh_key) + [str(anc_local), f"{ssh_host.strip()}:{remote_dir}/anchor.png"])
                    remote_anc = f"{remote_dir}/anchor.png"
                else:
                    remote_anc = f"{remote_dir}/source.png"

                req_obj = {
                    "turn_index": 1,
                    "source_image": f"{remote_dir}/source.png",
                    "identity_anchor_image": remote_anc,
                    "scene_state": state_obj,
                    "user_request_zh": user_request.strip(),
                    "authorized_identity_writes": auth_pairs,
                }
                req_local = tdir / "turn_request.json"
                req_local.write_text(json.dumps(req_obj, indent=2, ensure_ascii=False), encoding="utf-8")
                _run_cmd(_scp_base(ssh_host, ssh_key) + [str(req_local), f"{ssh_host.strip()}:{remote_dir}/turn_request.json"])
                _run_cmd(
                    _ssh_base(ssh_host, ssh_key)
                    + [
                        f"{shlex.quote(remote_python)} -m moss_brain.brain.worker --mode plan-turn "
                        f"--request {shlex.quote(remote_dir + '/turn_request.json')} "
                        f"--out-dir {shlex.quote(remote_dir + '/out')} --skip-encode"
                    ]
                )
                bundle_local = tdir / "plan_bundle.json"
                _run_cmd(
                    _scp_base(ssh_host, ssh_key)
                    + [f"{ssh_host.strip()}:{remote_dir}/out/plan_bundle.json", str(bundle_local)]
                )
                bundle = json.loads(bundle_local.read_text(encoding="utf-8-sig"))
                if bundle.get("isnet_report"):
                    npy_local = tdir / "isnet_alpha.npy"
                    _run_cmd(
                        _scp_base(ssh_host, ssh_key)
                        + [f"{ssh_host.strip()}:{remote_dir}/out/isnet_alpha.npy", str(npy_local)]
                    )
                    isnet_alpha = np.load(npy_local)
                if bundle.get("stage2_regions_norm"):
                    ov_local = tdir / "grounding_overlay.png"
                    _run_cmd(
                        _scp_base(ssh_host, ssh_key)
                        + [f"{ssh_host.strip()}:{remote_dir}/out/grounding_overlay.png", str(ov_local)]
                    )
                    ov_img = _pil_to_comfy_image(Image.open(ov_local))

        edit_mask, ref_drop_mask = _compile_comfy_masks_for_bundle(bundle, h_px, w_px, isnet_alpha, bg_dilate=bg_dilate)
        plan = bundle["plan"]
        audit = bundle["audit"]
        summary = (
            f"decision={plan['decision']} | op={plan['op_kind']} | route={plan['route_hint']} | "
            f"{audit['old_version']}->{audit['new_version']} | boxes={bundle.get('stage2_regions_1000', [])}"
        )
        use_anchor = bundle.get("ref_image_role") == "identity_anchor"
        return (
            bundle.get("compiled_instruction_en") or "",
            edit_mask,
            ref_drop_mask,
            ov_img,
            json.dumps(bundle["candidate_state"], indent=2, ensure_ascii=False),
            summary,
            use_anchor,
        )


class MOSSBrainISNetMask:
    """Standalone Apache-2.0 `skytnt/anime-seg` ISNet foreground/background mask node (~0.21s CPU, 0 VRAM)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "backend": (["local_cpu", "remote_ssh"], {"default": "local_cpu"}),
            },
            "optional": {
                "isnet_onnx_path": ("STRING", {"default": _env("MOSS_BRAIN_ISNET_ONNX", "")}),
                "ssh_host": ("STRING", {"default": _env("MOSS_BRAIN_SSH_HOST", "")}),
                "ssh_key": ("STRING", {"default": _env("MOSS_BRAIN_SSH_KEY", "")}),
                "remote_python": ("STRING", {"default": _env("MOSS_BRAIN_REMOTE_PYTHON", "python3")}),
                "remote_work_dir": ("STRING", {"default": _env("MOSS_BRAIN_REMOTE_WORK_DIR", "~/moss-brain-studio-runs")}),
            },
        }

    RETURN_TYPES = ("MASK", "MASK")
    RETURN_NAMES = ("fg_mask", "bg_mask")
    FUNCTION = "segment"
    CATEGORY = "MOSS Brain Studio"

    def segment(
        self,
        image: torch.Tensor,
        backend: str,
        isnet_onnx_path: str = "",
        ssh_host: str = "",
        ssh_key: str = "",
        remote_python: str = "python3",
        remote_work_dir: str = "~/moss-brain-studio-runs",
    ):
        pil = _comfy_image_to_pil(image)
        if backend == "local_cpu":
            from moss_brain.brain.isnet import run_isnet_cpu

            alpha, _ = run_isnet_cpu(pil, onnx_path=isnet_onnx_path.strip() or None)
        else:
            tag = f"comfy_isnet_{int(time.time())}"
            remote_dir = f"{remote_work_dir.rstrip('/')}/{tag}"
            with tempfile.TemporaryDirectory() as td:
                tdir = Path(td)
                src = tdir / "img.png"
                pil.save(src)
                _run_cmd(_ssh_base(ssh_host, ssh_key) + [f"mkdir -p {shlex.quote(remote_dir)}"])
                _run_cmd(_scp_base(ssh_host, ssh_key) + [str(src), f"{ssh_host.strip()}:{remote_dir}/img.png"])
                _run_cmd(
                    _ssh_base(ssh_host, ssh_key)
                    + [
                        f"{shlex.quote(remote_python)} -m moss_brain.brain.worker --mode isnet-only "
                        f"--image {shlex.quote(remote_dir + '/img.png')} --out-dir {shlex.quote(remote_dir + '/out')}"
                    ]
                )
                npy_local = tdir / "isnet_alpha.npy"
                _run_cmd(
                    _scp_base(ssh_host, ssh_key)
                    + [f"{ssh_host.strip()}:{remote_dir}/out/isnet_alpha.npy", str(npy_local)]
                )
                alpha = np.load(npy_local).astype(np.float32)

        fg = torch.from_numpy(alpha).unsqueeze(0).clamp(0.0, 1.0)
        bg = (1.0 - fg).clamp(0.0, 1.0)
        return (fg, bg)


class MOSSBrainStudioBridge:
    """Bridge to `python -m moss_brain.cli` (`init-t2i` or `run`) with automatic ComfyUI VRAM handoff."""

    @classmethod
    def INPUT_TYPES(cls):
        try:
            loras = ["None"] + sorted(folder_paths.get_filename_list("loras"))
        except Exception:
            loras = ["None"]
        return {
            "required": {
                "mode": (["init-t2i", "run"],),
                "session_dir": ("STRING", {"default": "./sessions/studio_demo"}),
                "prompt_or_request": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "雪夜古风庭院，一名银发红瞳少女身穿深蓝绣金汉服提灯笼回眸微笑。",
                    },
                ),
                "seed": ("INT", {"default": 1234, "min": 0, "max": 2**31 - 1}),
                "steps": ("INT", {"default": 32, "min": 10, "max": 60}),
                "cfg": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 10.0, "step": 0.5}),
                "extra_lora": (loras,),
                "extra_lora_strength": ("FLOAT", {"default": 0.75, "min": -2.0, "max": 2.0, "step": 0.05}),
                "authorize_identity": ("STRING", {"default": ""}),
            },
            "optional": {
                "config_yaml": ("STRING", {"default": _env("MOSS_BRAIN_CONFIG", "")}),
                "python_executable": (
                    "STRING",
                    {"default": _env("MOSS_BRAIN_PYTHON", ""), "tooltip": "Leave empty to use ComfyUI's current Python executable."},
                ),
                "vram_limit_gib": (
                    "FLOAT",
                    {
                        "default": float(_env("MOSS_BRAIN_VRAM_LIMIT_GIB", "0") or 0.0),
                        "min": 0.0,
                        "max": 128.0,
                        "step": 0.5,
                        "tooltip": "0 = auto-detect GPU VRAM; set 8.0 to enforce strict 8 GiB low-VRAM mode.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "scene_state_json", "ledger_path")
    FUNCTION = "execute_studio"
    CATEGORY = "MOSS Brain Studio"

    def execute_studio(
        self,
        mode: str,
        session_dir: str,
        prompt_or_request: str,
        seed: int,
        steps: int,
        cfg: float,
        extra_lora: str,
        extra_lora_strength: float,
        authorize_identity: str,
        config_yaml: str = "",
        python_executable: str = "",
        vram_limit_gib: float = 0.0,
    ):
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()

        py_exe = python_executable.strip() or sys.executable
        cmd = [py_exe, "-m", "moss_brain.cli"]
        if config_yaml.strip():
            cmd += ["--config", config_yaml.strip()]
        if float(vram_limit_gib) > 0.0:
            cmd += ["--vram-limit-gib", str(float(vram_limit_gib))]
        cmd += [mode, "--session", session_dir, "--seed", str(seed), "--steps", str(steps), "--cfg", str(cfg)]
        if mode == "init-t2i":
            cmd += ["--prompt", prompt_or_request]
        else:
            cmd += ["--request", prompt_or_request]
            for item in authorize_identity.split(","):
                s = item.strip()
                if s:
                    cmd += ["--authorize-identity", s]
        if extra_lora and extra_lora != "None":
            lp = folder_paths.get_full_path("loras", extra_lora)
            if lp:
                cmd += ["--lora", f"{lp}:{extra_lora_strength}"]

        _run_cmd(cmd, timeout=900)
        ledger_p = Path(session_dir) / "ledger.json"
        ledger = json.loads(ledger_p.read_text(encoding="utf-8-sig"))
        cur = ledger["history"][-1]
        img = _pil_to_comfy_image(Image.open(cur["image_path"]))
        return (img, json.dumps(cur["state"], indent=2, ensure_ascii=False), str(ledger_p))


NODE_CLASS_MAPPINGS = {
    "MOSSBrainRefTokenDropPatch": MOSSBrainRefTokenDropPatch,
    "MOSSBrainDirector": MOSSBrainDirector,
    "MOSSBrainEditPlanner": MOSSBrainEditPlanner,
    "MOSSBrainISNetMask": MOSSBrainISNetMask,
    "MOSSBrainStudioBridge": MOSSBrainStudioBridge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MOSSBrainRefTokenDropPatch": "MOSS Brain · Native Ref Token Drop / Keep-Head",
    "MOSSBrainDirector": "MOSS Brain · T2I Director (init-t2i)",
    "MOSSBrainEditPlanner": "MOSS Brain · Edit & Grounding Planner",
    "MOSSBrainISNetMask": "MOSS Brain · Anime ISNet Mask",
    "MOSSBrainStudioBridge": "MOSS Brain · Studio CLI Bridge",
}
