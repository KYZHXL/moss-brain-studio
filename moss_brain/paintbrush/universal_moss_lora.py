"""Universal MOSS-Image-SFT LoRA Inspector, Fused-QKV Splitter, and Multi-LoRA FP32 Stacker.

Supports ALL known MOSS-Image community & official LoRA formats on unfused 42-layer MOSS-Image-SFT:
  1. Official/PEFT unfused (`layers.{i}.proj.{p}.lora_{A,B}[.weight]`, e.g. E1_chinoll)
  2. ai-toolkit unfused (`diffusion_model.layers.{i}.proj.{p}.lora_{A,B}.weight`)
  3. ai-toolkit fused-QKV (`diffusion_model.layers.{i}.proj.qkv.lora_{A,B}.weight`)
  4. kohakumoss / sd-scripts unfused (`lora_unet_layers_{i}_proj_{p}.{lora_down,lora_up}.weight` + `.alpha`)
  5. kohakumoss fused-QKV (`lora_unet_layers_{i}_proj_qkv.{lora_down,lora_up}.weight` + `.alpha`)
  6. Converted ComfyUI-style (`diffusion_model.layers.{i}.proj.{p}.{lora_down,lora_up}.weight` + metadata alpha)

Guarantees:
  - Exact mathematical fused-QKV split along output dim (`B.chunk(3, dim=0)` -> `[q, k, v]` per ComfyUI `model.py:144`).
  - Partial-layer coverage support (e.g. 41/42 layers skipping layer 22 in ai-toolkit / kohakumoss).
  - Arbitrary multi-LoRA stacking (including Edit LoRA + Style/Slider LoRAs & negative slider strengths).
  - Exact 0.0 bit-identical weight restoration from mmap-backed base shards (zero BF16 subtraction drift).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any, Iterable

import torch
from safetensors import safe_open

PROJS_UNFUSED = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
PROJS_ALL = PROJS_UNFUSED + ("qkv",)

_KEY_RE = re.compile(
    r"^(?:(?:diffusion_model|transformer|base_model\.model|model)\.)?"
    r"(?:(?:lora_unet|lycoris)_)?layers[._](\d+)[._]proj[._](ffn_up_gate|ffn_down|qkv|[qkvo])\."
    r"(lora_A|lora_B|lora_down|lora_up|alpha|dora_scale)(?:\.weight)?$"
)


@dataclass(frozen=True)
class LoRAModuleEntry:
    layer: int
    proj: str  # one of q, k, v, o, ffn_up_gate, ffn_down, qkv
    down_key: str
    up_key: str
    alpha_key: str | None
    rank: int
    alpha: float
    in_dim: int
    out_dim: int


@dataclass(frozen=True)
class LoRAInspection:
    path: str
    name: str
    size_mb: float
    format_family: str
    has_fused_qkv: bool
    has_alpha_tensors: bool
    layer_count: int
    missing_layers: tuple[int, ...]
    module_entries: int
    effective_target_modules: int
    ranks: dict[int, int]
    alphas: tuple[float, ...]
    unmatched_keys: tuple[str, ...]
    unsupported_features: tuple[str, ...]
    trigger_hint: str | None
    compatible: bool
    metadata: dict[str, str]


def _extract_trigger_hint(meta: dict[str, str]) -> str | None:
    raw = meta.get("ss_tag_frequency")
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            for sub in obj.values():
                if isinstance(sub, dict) and sub:
                    top_tag = max(sub.items(), key=lambda kv: kv[1])[0]
                    return str(top_tag)[:64]
    except Exception:
        return None
    return None


def parse_moss_lora(path: Path, num_base_layers: int = 42) -> tuple[LoRAInspection, list[LoRAModuleEntry]]:
    """Inspect and parse ANY MOSS LoRA file on CPU (0 VRAM)."""
    path = Path(path).resolve(strict=True)
    grouped: dict[tuple[int, str], dict[str, str]] = defaultdict(dict)
    unmatched: list[str] = []
    unsupported: list[str] = []
    prefixes_seen = set()
    sides_seen = set()

    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = list(f.keys())
        for k in keys:
            m = _KEY_RE.match(k)
            if not m:
                unmatched.append(k)
                continue
            layer = int(m.group(1))
            proj = m.group(2)
            part = m.group(3)
            if k.startswith("lora_unet_"):
                prefixes_seen.add("lora_unet")
            elif k.startswith("diffusion_model."):
                prefixes_seen.add("diffusion_model")
            elif k.startswith("layers."):
                prefixes_seen.add("bare_layers")
            else:
                prefixes_seen.add(k.split(".")[0])

            if part == "dora_scale":
                unsupported.append(f"dora:{k}")
                continue
            if part in ("lora_A", "lora_down"):
                grouped[(layer, proj)]["down"] = k
                sides_seen.add(part)
            elif part in ("lora_B", "lora_up"):
                grouped[(layer, proj)]["up"] = k
                sides_seen.add(part)
            elif part == "alpha":
                grouped[(layer, proj)]["alpha"] = k

        # Check metadata for DoRA / unsupported LyCORIS algos
        if "kohakumoss_spec" in meta:
            try:
                spec = json.loads(meta["kohakumoss_spec"])
                if spec.get("dora"):
                    unsupported.append("metadata:dora=True")
                if spec.get("algo", "lora") != "lora":
                    unsupported.append(f"metadata:algo={spec.get('algo')}")
            except Exception:
                pass

        # Metadata-level fallback alpha/dim ratio (used by converted anima/sd-scripts files without .alpha tensors)
        meta_alpha_ratio: float | None = None
        if "ss_network_alpha" in meta and "ss_network_dim" in meta:
            try:
                meta_alpha_ratio = float(meta["ss_network_alpha"]) / float(meta["ss_network_dim"])
            except Exception:
                meta_alpha_ratio = None

        entries: list[LoRAModuleEntry] = []
        ranks_hist: dict[int, int] = defaultdict(int)
        alphas_set: set[float] = set()
        layers_seen: set[int] = set()
        has_fused_qkv = False
        has_alpha_tensors = False

        for (layer, proj), parts in sorted(grouped.items()):
            if "down" not in parts or "up" not in parts:
                unmatched.append(f"incomplete_pair:layers.{layer}.proj.{proj}")
                continue
            if layer < 0 or layer >= num_base_layers:
                unmatched.append(f"layer_out_of_range:{layer}")
                continue
            d_shape = f.get_slice(parts["down"]).get_shape()
            u_shape = f.get_slice(parts["up"]).get_shape()
            if len(d_shape) != 2 or len(u_shape) != 2 or d_shape[0] != u_shape[1]:
                unsupported.append(f"malformed_shape:layers.{layer}.proj.{proj}:{d_shape}x{u_shape}")
                continue
            rank = int(d_shape[0])
            in_dim = int(d_shape[1])
            out_dim = int(u_shape[0])

            # Validate exact MOSS-Image-SFT dimensions (dim=3072, ffn_dim=8192)
            expected_dims = {
                "q": (3072, 3072),
                "k": (3072, 3072),
                "v": (3072, 3072),
                "o": (3072, 3072),
                "qkv": (3072, 9216),
                "ffn_up_gate": (3072, 16384),
                "ffn_down": (8192, 3072),
            }
            if (in_dim, out_dim) != expected_dims[proj]:
                unsupported.append(f"dim_mismatch:layers.{layer}.proj.{proj}:got({in_dim},{out_dim})!=exp{expected_dims[proj]}")
                continue

            if proj == "qkv":
                has_fused_qkv = True
            alpha_key = parts.get("alpha")
            if alpha_key is not None:
                has_alpha_tensors = True
                alpha_val = float(f.get_tensor(alpha_key).item())
            elif meta_alpha_ratio is not None:
                alpha_val = float(rank * meta_alpha_ratio)
            else:
                alpha_val = float(rank)  # ai-toolkit / PEFT default: alpha/rank = 1.0

            ranks_hist[rank] += 1
            alphas_set.add(round(alpha_val, 4))
            layers_seen.add(layer)
            entries.append(
                LoRAModuleEntry(
                    layer=layer,
                    proj=proj,
                    down_key=parts["down"],
                    up_key=parts["up"],
                    alpha_key=alpha_key,
                    rank=rank,
                    alpha=alpha_val,
                    in_dim=in_dim,
                    out_dim=out_dim,
                )
            )

    missing_layers = tuple(sorted(set(range(num_base_layers)) - layers_seen))
    effective_targets = sum(3 if e.proj == "qkv" else 1 for e in entries)

    # Human-readable format family tag
    pref = "+".join(sorted(prefixes_seen)) or "unknown"
    side = "+".join(sorted(sides_seen)) or "unknown"
    qkv_tag = "fused_qkv" if has_fused_qkv else "unfused_qkv"
    fmt = f"{pref}|{side}|{qkv_tag}"
    compatible = bool(entries) and not unmatched and not unsupported

    insp = LoRAInspection(
        path=str(path),
        name=path.name,
        size_mb=round(path.stat().st_size / 1e6, 2),
        format_family=fmt,
        has_fused_qkv=has_fused_qkv,
        has_alpha_tensors=has_alpha_tensors,
        layer_count=len(layers_seen),
        missing_layers=missing_layers,
        module_entries=len(entries),
        effective_target_modules=effective_targets,
        ranks=dict(sorted(ranks_hist.items())),
        alphas=tuple(sorted(alphas_set)),
        unmatched_keys=tuple(unmatched[:20]),
        unsupported_features=tuple(unsupported[:20]),
        trigger_hint=_extract_trigger_hint(meta),
        compatible=compatible,
        metadata={k: meta[k] for k in sorted(meta) if k in ("name", "ss_base_model_version", "software", "converted_from", "kohakumoss_fused_qkv", "ss_network_module", "ss_network_dim", "ss_network_alpha")},
    )
    return insp, entries


def parse_lora_spec(spec: str) -> tuple[Path, float]:
    """Parse '<path>' or '<path>:<strength>' safely on Windows (preserving drive letter 'C:\\...')."""
    s = spec.strip()
    # Check if trailing ':float' is present (ignore drive letter colon at index 1)
    idx = s.rfind(":")
    if idx > 1:
        tail = s[idx + 1 :].strip()
        try:
            strength = float(tail)
            return Path(s[:idx].strip()), strength
        except ValueError:
            pass
    return Path(s), 1.0


@torch.inference_mode()
def restore_frozen_base_weights(model, weight_index: dict[str, str], transformer_dir: Path, target_names: Iterable[str]) -> None:
    """Restore exact bit-identical frozen BF16 base weights from mmap-backed shards."""
    names = sorted(target_names, key=lambda n: weight_index[n + ".weight"])
    for shard, targets in groupby(names, key=lambda n: weight_index[n + ".weight"]):
        with safe_open(str(transformer_dir / shard), framework="pt", device="cpu") as f:
            for target in targets:
                model.get_submodule(target).weight.copy_(f.get_tensor(target + ".weight"))


@torch.inference_mode()
def apply_moss_lora_stack(
    model,
    weight_index: dict[str, str],
    transformer_dir: Path,
    lora_specs: list[tuple[Path, float]],
    device: torch.device,
    tile_rows: int = 1024,
) -> list[dict[str, Any]]:
    """Restore exact base weights, then apply 0..N MOSS LoRAs via FP32 tiled fusion.

    Supports arbitrary stacking (e.g. Edit LoRA E1 + Style/Slider/Fused-QKV LoRAs) and negative weights.
    """
    all_targets = [f"layers.{i}.proj.{p}" for i, b in enumerate(model.layers) for p in b.proj.keys()]
    restore_frozen_base_weights(model, weight_index, transformer_dir, all_targets)
    if not lora_specs:
        torch.cuda.empty_cache()
        return []

    # First parse & validate ALL LoRAs before touching any weight
    parsed_stack: list[tuple[Path, float, LoRAInspection, list[LoRAModuleEntry]]] = []
    for lp, strength in lora_specs:
        insp, entries = parse_moss_lora(lp, num_base_layers=len(model.layers))
        if not insp.compatible:
            raise ValueError(
                f"Incompatible MOSS LoRA {lp.name}: unmatched={insp.unmatched_keys}, unsupported={insp.unsupported_features}"
            )
        parsed_stack.append((Path(lp).resolve(), float(strength), insp, entries))

    # Build per-target-module delta accumulation list so multiple stacked LoRAs accumulate cleanly in FP32
    # before writing back to BF16 ONCE per target module (avoids double BF16 rounding drift!).
    plan_by_target: dict[str, list[tuple[int, LoRAModuleEntry, int | None]]] = defaultdict(list)
    for stack_idx, (_, _, _, entries) in enumerate(parsed_stack):
        for e in entries:
            if e.proj == "qkv":
                for qkv_i, sub_p in enumerate(("q", "k", "v")):
                    plan_by_target[f"layers.{e.layer}.proj.{sub_p}"].append((stack_idx, e, qkv_i))
            else:
                plan_by_target[f"layers.{e.layer}.proj.{e.proj}"].append((stack_idx, e, None))

    # Open all safetensors files once (mmap zero-copy)
    handles = [safe_open(str(lp), framework="pt", device="cpu") for lp, _, _, _ in parsed_stack]
    try:
        for target_name, items in plan_by_target.items():
            weight = model.get_submodule(target_name).weight
            out_rows = weight.shape[0]
            # Load low-rank factors for this target module across stacked LoRAs
            factors = []
            for stack_idx, e, qkv_i in items:
                strength = parsed_stack[stack_idx][1]
                if strength == 0.0:
                    continue
                scale = strength * (e.alpha / float(e.rank))
                f = handles[stack_idx]
                a = f.get_tensor(e.down_key).to(device=device, dtype=torch.float32)
                b_full = f.get_tensor(e.up_key)
                if qkv_i is not None:
                    third = b_full.shape[0] // 3
                    b = b_full[qkv_i * third : (qkv_i + 1) * third].to(device=device, dtype=torch.float32)
                else:
                    b = b_full.to(device=device, dtype=torch.float32)
                if a.shape != (e.rank, weight.shape[1]) or b.shape != (out_rows, e.rank):
                    raise ValueError(f"Shape mismatch on {target_name} from {parsed_stack[stack_idx][0].name}")
                factors.append((scale, a, b))

            if not factors:
                continue
            for start in range(0, out_rows, tile_rows):
                end = min(out_rows, start + tile_rows)
                part = weight[start:end]
                acc = part.to(device=device, dtype=torch.float32)
                for scale, a, b in factors:
                    acc.addmm_(b[start:end], a, alpha=scale)
                part.copy_(acc.to(device=part.device, dtype=part.dtype))
    finally:
        handles.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    receipt = []
    for lp, strength, insp, _ in parsed_stack:
        receipt.append({
            "name": insp.name,
            "path": str(lp),
            "strength": strength,
            "format_family": insp.format_family,
            "layers": insp.layer_count,
            "missing_layers": list(insp.missing_layers),
            "effective_target_modules": insp.effective_target_modules,
            "ranks": insp.ranks,
            "alphas": list(insp.alphas),
            "trigger_hint": insp.trigger_hint,
        })
    return receipt
