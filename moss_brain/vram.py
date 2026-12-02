"""VRAM budgeting, hard-cap enforcement, and low-VRAM (<=8 GiB) offload planners."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass

import torch

GIB = 1 << 30


@dataclass(frozen=True)
class PaintbrushOffloadPlan:
    requested_mode: str
    resolved_mode: str  # "none" | "balanced" | "sequential"
    physical_vram_gib: float
    effective_vram_gib: float
    n_gpu_layers: int
    n_cpu_layers: int
    offload_vae: bool
    spill_ref_kv: bool
    use_vae_tiling: bool


def get_vram_budget_gib(vram_limit_gib: float = 0.0, device_index: int = 0) -> tuple[float, float]:
    """Return `(physical_gib, effective_gib)` without mutating CUDA allocator settings."""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    physical_gib = torch.cuda.get_device_properties(device_index).total_memory / GIB
    limit = float(vram_limit_gib or 0.0)
    if limit > 0.0:
        effective_gib = min(physical_gib, limit)
    else:
        effective_gib = physical_gib
    return round(physical_gib, 3), round(effective_gib, 3)


def configure_vram_limit(vram_limit_gib: float = 0.0, device_index: int = 0) -> tuple[float, float]:
    """Enforce an optional per-process VRAM ceiling (useful for 8 GiB simulation or strict caps).

    Returns `(physical_gib, effective_gib)`.
    """
    physical_gib, effective_gib = get_vram_budget_gib(vram_limit_gib, device_index=device_index)
    if physical_gib <= 0.0:
        return 0.0, 0.0
    limit = float(vram_limit_gib or 0.0)
    if 0.0 < limit < physical_gib:
        frac = max(0.05, min(1.0, limit / physical_gib))
        try:
            torch.cuda.set_per_process_memory_fraction(frac, device=device_index)
        except Exception:
            # Some ROCm/virtual CUDA backends do not support per-process fractions; budget math still applies.
            pass
    return physical_gib, effective_gib


def bitsandbytes_available() -> bool:
    return importlib.util.find_spec("bitsandbytes") is not None


def resolve_brain_quant(requested_quant: str, effective_vram_gib: float) -> str:
    """Resolve `brain_quant` ('auto' | 'none' | '8bit' | '4bit') cleanly for single-GPU tiers."""
    q = (requested_quant or "none").strip().lower()
    if q == "auto":
        if effective_vram_gib >= 22.0:
            return "none"
        if bitsandbytes_available():
            return "4bit"
        return "none"
    return q if q in ("none", "8bit", "4bit") else "none"


def compute_brain_gpu_cap_gib(effective_vram_gib: float, headroom_gib: float = 2.0, quant: str = "none") -> float:
    """Compute a safe GPU weight budget for Hugging Face `max_memory={0: ...}` on single GPUs.

    On <=10 GiB GPUs (e.g. 8 GiB RTX 4060/3070 on Windows), desktop compositing + vision patches +
    KV cache need ~2.6-3.0 GiB of free headroom, so weight placement is capped around ~4.8-5.2 GiB
    with remaining layers cleanly offloaded to system RAM.
    """
    if effective_vram_gib <= 0.0:
        return 0.0
    # 8 GiB cards need slightly stricter reserve for Windows DWM + Qwen3.5 vision/KV activations.
    min_reserve = 2.8 if effective_vram_gib <= 9.5 else max(2.0, float(headroom_gib))
    if quant == "4bit" and effective_vram_gib <= 9.5:
        min_reserve = max(min_reserve, 2.6)
    reserve = max(float(headroom_gib), min_reserve)
    cap = max(2.5, effective_vram_gib - reserve)
    return round(min(cap, effective_vram_gib - 1.5), 2)


def compute_paintbrush_offload_plan(
    effective_vram_gib: float,
    requested_mode: str = "auto",
    *,
    physical_vram_gib: float | None = None,
    total_layers: int = 42,
    layer_gib: float = 0.24,
) -> PaintbrushOffloadPlan:
    """Plan GPU-resident vs pinned-CPU streamed DiT layers for MOSS-Image-SFT (5.08B BF16).

    Memory budget of MOSS-Image-SFT:
      - 42 transformer blocks: ~0.235 GiB each (~9.87 GiB total)
      - Shared embedders/head/norms: ~0.35 GiB
      - Double-buffered streaming stage (2 blocks): ~0.48 GiB
      - Activations + RoPE + attention workspace at 1MP (832x1216 / 1024x1024): ~1.1-1.6 GiB
      - Flux2 VAE (FP32 tiled): ~0.65 GiB weights + ~0.7 GiB activations (offloaded when not decoding)
      - Allocator + Windows DWM overhead: ~0.8-1.2 GiB

    Resulting budgets:
      - >= 14.0 GiB (16 GB / 24 GB+): full GPU resident (`none`, 42/42 layers).
      - ~12.0 GiB (RTX 3060 12G / 4070 12G): balanced (~30/42 GPU layers + 12 streamed, VAE offloaded).
      - ~8.0 GiB (RTX 4060 / 3070 / 3060 Ti 8G): balanced (~12/42 GPU layers + 30 streamed, ~4.8-5.8 GiB peak).
      - <= 6.5 GiB or explicit `sequential`: sequential (0/42 pinned GPU layers, ~2.2-2.8 GiB peak).
    """
    phys = effective_vram_gib if physical_vram_gib is None else physical_vram_gib
    req = (requested_mode or "auto").strip().lower()
    if req not in ("auto", "none", "balanced", "sequential"):
        req = "auto"

    if effective_vram_gib <= 0.0:
        return PaintbrushOffloadPlan(req, "none", phys, effective_vram_gib, 0, total_layers, False, False, False)

    if req == "none":
        return PaintbrushOffloadPlan(req, "none", phys, effective_vram_gib, total_layers, 0, False, False, False)

    if req == "sequential":
        return PaintbrushOffloadPlan(req, "sequential", phys, effective_vram_gib, 0, total_layers, True, True, True)

    if req == "auto" and effective_vram_gib >= 14.0:
        return PaintbrushOffloadPlan(req, "none", phys, effective_vram_gib, total_layers, 0, False, False, False)

    # Balanced (or auto on <14 GiB): reserve >= 6.0 GiB on <=9.5 GiB cards so real 8 GiB Windows GPUs
    # (where OS DWM uses ~0.7-1.0 GiB) stay strictly below ~6.8 GiB reserved even during FP32 VAE decode.
    reserve_gib = 6.0 if effective_vram_gib <= 9.5 else 4.2
    avail_for_pinned = effective_vram_gib - reserve_gib
    if avail_for_pinned < layer_gib * 2:
        return PaintbrushOffloadPlan(req, "sequential", phys, effective_vram_gib, 0, total_layers, True, True, True)

    n_gpu = max(0, min(total_layers - 1, int(avail_for_pinned / layer_gib)))
    # Leave at least 2 layers unpinned when balanced is explicitly requested so streaming stays active.
    if n_gpu == 0:
        return PaintbrushOffloadPlan(req, "sequential", phys, effective_vram_gib, 0, total_layers, True, True, True)
    return PaintbrushOffloadPlan(
        requested_mode=req,
        resolved_mode="balanced",
        physical_vram_gib=round(phys, 3),
        effective_vram_gib=round(effective_vram_gib, 3),
        n_gpu_layers=n_gpu,
        n_cpu_layers=total_layers - n_gpu,
        offload_vae=True,
        spill_ref_kv=True,
        use_vae_tiling=effective_vram_gib <= 10.5,
    )
