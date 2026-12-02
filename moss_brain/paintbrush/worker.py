"""Unified MOSS Paintbrush Worker (T2I + all 4 canonical edit routes + universal community LoRA stack)."""
from __future__ import annotations

import gc
import hashlib
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from moss_brain.config import StudioConfig
from moss_brain.contracts.scene_schema import RegionRef, RenderRequest
from moss_brain.paintbrush.moss_edit_core import (
    MOSSCanonicalEditRenderer,
    compile_bg_swap_masks,
    dilate_grid_mask,
    rasterize_boxes,
)


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save_stripped_png(img: Image.Image, out_path: Path) -> None:
    """Save clean RGB PNG without any EXIF/tEXt/iTXt metadata chunks."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = Image.fromarray(np.array(img.convert("RGB"), copy=True))
    clean.save(out_path, format="PNG")


def load_cond(path: Path):
    b = load_file(str(path), device="cpu")
    return {"embeds": b["positive"], "mask": b["positive_mask"]}, {"embeds": b["negative"], "mask": b["negative_mask"]}


def compile_masks_v3(
    route: str,
    op_kind: str,
    boxes_norm,
    isnet_alpha=None,
    bg_dilate: int = 1,
    grid_h: int = 76,
    grid_w: int = 52,
):
    """Canonical [grid_h, grid_w] mask compiler for all 4 production routes."""
    if route == "global_preserve":
        return None, None, 0
    if route == "in_place_local":
        m = rasterize_boxes(boxes_norm, grid_h, grid_w, device="cpu")
        if float(m.sum().item()) < 0.03 * (grid_h * grid_w):
            m = dilate_grid_mask(m, radius=2)
        return m, None, 3
    if route == "erase_or_replace":
        if op_kind == "bg_replace":
            assert isnet_alpha is not None, "bg_replace requires live ISNet alpha mask"
            edit_grid, _ = compile_bg_swap_masks(
                isnet_alpha,
                boxes_norm,
                h=grid_h,
                w=grid_w,
                dilate_edit_tokens=bg_dilate,
                preserve_box_dilate_tokens=1,
                device="cpu",
            )
            return edit_grid, edit_grid, 2
        m = rasterize_boxes(boxes_norm, grid_h, grid_w, device="cpu")
        m = dilate_grid_mask(m, radius=1)
        return m, m, 3
    if route == "cross_shot_keep_head":
        # Keep ONLY the largest primary head box (avoids copying background figures) and cap tall body boxes.
        primary = max(boxes_norm, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        x0, y0, x1, y1 = primary
        if (y1 - y0) > 0.42:
            y1 = min(1.0, y0 + 0.30)
        keep_head = rasterize_boxes([(x0, y0, x1, y1)], grid_h, grid_w, device="cpu")
        keep_head = dilate_grid_mask(keep_head, radius=1)
        drop_mask = 1.0 - keep_head
        return None, drop_mask, 0
    raise ValueError(f"Unsupported route {route!r}")


def compute_non_edit_stability(
    src_path: Path,
    out_path: Path,
    route: str,
    op_kind: str,
    boxes_norm,
    isnet_alpha=None,
    margin_px: int = 24,
):
    if route in ("cross_shot_keep_head", "global_preserve"):
        return None
    src = np.array(Image.open(src_path).convert("RGB"), dtype=np.float32)
    out = np.array(Image.open(out_path).convert("RGB"), dtype=np.float32)
    h, w, _ = src.shape
    if op_kind == "bg_replace" and isnet_alpha is not None:
        eval_mask = isnet_alpha > 0.95
        mode = "isnet_fg_core"
    else:
        excl = np.zeros((h, w), dtype=bool)
        for x0, y0, x1, y1 in boxes_norm:
            xa = max(0, math.floor(x0 * w) - margin_px)
            ya = max(0, math.floor(y0 * h) - margin_px)
            xb = min(w, math.ceil(x1 * w) + margin_px)
            yb = min(h, math.ceil(y1 * h) + margin_px)
            excl[ya:yb, xa:xb] = True
        eval_mask = ~excl
        mode = "outside_edit_boxes"
    if not eval_mask.any():
        return None
    diff = np.abs(out[eval_mask] - src[eval_mask])
    mse = float(np.mean(diff**2))
    l1 = float(np.mean(diff))
    psnr = float(10.0 * math.log10((255.0**2) / max(mse, 1e-9)))
    return {
        "mode": mode,
        "evaluated_pixels": int(eval_mask.sum()),
        "psnr_db": round(psnr, 3),
        "l1_0_255": round(l1, 3),
    }


def _build_renderer(cfg: StudioConfig) -> MOSSCanonicalEditRenderer:
    if not cfg.moss_image_dir:
        raise ValueError("`moss_image_dir` (MOSS_BRAIN_MOSS_DIR) must be configured before rendering.")
    return MOSSCanonicalEditRenderer(
        moss_dir=cfg.moss_image_dir,
        e1_lora_path=cfg.e1_edit_lora_path or None,
        device=cfg.device,
        local_files_only=cfg.local_files_only,
        offload_mode=cfg.paintbrush_offload,
        vram_limit_gib=cfg.vram_limit_gib,
    )


def render_t2i(
    cond_path: Path,
    out_png: Path,
    cfg: StudioConfig,
    seed: int = 1234,
    steps: int = 32,
    cfg_scale: float = 4.0,
    width: int = 832,
    height: int = 1216,
    extra_loras: list[tuple[Path, float]] | None = None,
    renderer: MOSSCanonicalEditRenderer | None = None,
) -> dict:
    """Pure T2I renderer (`MOSS-Image-SFT` + optional community LoRA stack) for `init-t2i`."""
    if width % 16 or height % 16:
        raise ValueError(f"Width and height must be divisible by 16, got {width}x{height}")

    own_renderer = renderer is None
    if own_renderer:
        renderer = _build_renderer(cfg)

    lora_receipt = renderer.apply_lora_stack(list(extra_loras or []), tag="T2I_CUSTOM" if extra_loras else "B0")

    pos_c, neg_c = load_cond(cond_path)
    pos = renderer._context(pos_c)
    neg = renderer._context(neg_c)

    gh, gw = height // 16, width // 16
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    latent = torch.randn((1, 128, gh, gw), generator=gen, dtype=torch.float32).to(renderer.device)

    renderer.scheduler.set_timesteps(steps, device=renderer.device)
    renderer.scheduler.set_begin_index(0)

    if renderer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(renderer.device)

    t0 = time.monotonic()
    print(
        f"[PAINT-T2I] START {width}x{height} steps={steps} cfg={cfg_scale} seed={seed} "
        f"offload={renderer.offload_plan.resolved_mode}({renderer._n_gpu_layers}/42gpu) "
        f"loras={[p.name for p, _ in (extra_loras or [])]} at {datetime.now().strftime('%H:%M:%S')}",
        flush=True,
    )
    with torch.inference_mode():
        prep_p = renderer.prepare_text(latent, pos, fmt="t2i")
        prep_n = renderer.prepare_text(latent, neg, fmt="t2i") if cfg_scale != 1.0 else None
        for t in renderer.scheduler.timesteps:
            ts = t.expand(1)
            v_pos = renderer.predict(latent.to(torch.bfloat16), ts, pos, cache=None, prepared=prep_p).float()
            if cfg_scale != 1.0:
                v_neg = renderer.predict(latent.to(torch.bfloat16), ts, neg, cache=None, prepared=prep_n).float()
                v = v_neg + cfg_scale * (v_pos - v_neg)
            else:
                v = v_pos
            latent = renderer.scheduler.step(v, t, latent, return_dict=False)[0]
        del prep_p, prep_n
        img = renderer.decode_image(latent)

    save_stripped_png(img, out_png)
    dt = round(time.monotonic() - t0, 2)
    peak_alloc = (
        round(torch.cuda.max_memory_allocated(renderer.device) / (1 << 30), 3)
        if renderer.device.type == "cuda"
        else 0.0
    )
    peak_res = (
        round(torch.cuda.max_memory_reserved(renderer.device) / (1 << 30), 3)
        if renderer.device.type == "cuda"
        else 0.0
    )
    offload_info = renderer._offload_receipt()
    print(f"[PAINT-T2I] DONE ({dt}s, peak={peak_alloc:.2f}GiB alloc/{peak_res:.2f}GiB res) -> {out_png}", flush=True)
    if own_renderer:
        del renderer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {
        "elapsed_seconds": dt,
        "width": width,
        "height": height,
        "steps": steps,
        "cfg": cfg_scale,
        "seed": seed,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "offload": offload_info,
        "image_sha256": sha256_file(out_png),
        "lora_stack": lora_receipt,
    }


def render_edit_turn(
    turn_dir: Path,
    ref_image_path: Path,
    plan_bundle: dict,
    out_png: Path,
    cfg: StudioConfig,
    seed: int = 1234,
    steps: int = 40,
    cfg_scale: float = 4.0,
    bg_dilate: int = 1,
    extra_loras: list[tuple[Path, float]] | None = None,
    renderer: MOSSCanonicalEditRenderer | None = None,
) -> dict:
    plan = plan_bundle["plan"]
    route = plan["route_hint"]
    op_kind = plan["op_kind"]
    boxes = plan_bundle.get("stage2_regions_norm") or []
    isnet_path = turn_dir / "isnet_alpha.npy"
    isnet_alpha = np.load(isnet_path) if isnet_path.is_file() else None
    pos_c, neg_c = load_cond(turn_dir / "condition.safetensors")

    with Image.open(ref_image_path) as im:
        rw, rh = im.size
    out_mask, drop_mask, feather = compile_masks_v3(
        route,
        op_kind,
        boxes,
        isnet_alpha=isnet_alpha,
        bg_dilate=bg_dilate,
        grid_h=rh // 16,
        grid_w=rw // 16,
    )
    region = RegionRef("edit", tuple(boxes[0])) if boxes else None
    req = RenderRequest(turn_dir.name, route, str(ref_image_path), (), region, None)

    own_renderer = renderer is None
    if own_renderer:
        renderer = _build_renderer(cfg)

    t0 = time.monotonic()
    print(
        f"[PAINT-EDIT] START {turn_dir.name} route={route} op={op_kind} seed={seed} "
        f"extra_loras={[p.name for p, _ in (extra_loras or [])]} at {datetime.now().strftime('%H:%M:%S')}",
        flush=True,
    )
    img, lora_receipt = renderer.render_canonical(
        req,
        pos_c,
        neg_c,
        output_edit_mask_hw=out_mask,
        ref_drop_mask_hw=drop_mask,
        feather_radius=feather,
        seed=seed,
        steps=steps,
        cfg=cfg_scale,
        extra_loras=extra_loras,
    )
    save_stripped_png(img, out_png)
    dt = round(time.monotonic() - t0, 2)
    backend = dict(renderer.last_run)
    if own_renderer:
        del renderer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    stab = compute_non_edit_stability(ref_image_path, out_png, route, op_kind, boxes, isnet_alpha=isnet_alpha)
    print(
        f"[PAINT-EDIT] DONE {turn_dir.name} ({dt}s) ref_kept={backend['ref_kept']}/{backend['ref_full']} stab={stab}",
        flush=True,
    )
    return {
        "elapsed_seconds": dt,
        "image_sha256": sha256_file(out_png),
        "backend": backend,
        "stability": stab,
        "lora_stack": lora_receipt,
    }
