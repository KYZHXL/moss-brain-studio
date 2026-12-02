"""Self-contained MOSS-Image-SFT Paintbrush Core.

Implements:
  - Canonical 1:1 RoPE invariant rendering (default 832x1216 -> 76x52 packed latent grid)
  - Pre-Layer-0 Reference Token Drop (pruning masked ref tokens before Layer 0 while preserving 4D-RoPE coordinates)
  - 80%-step feathered latent mask locking for in-place / erase / bg_replace edits
  - VRAM-safe reference KV spilling for consumer GPUs
  - Exact FP32-tiled LoRA stacking via `universal_moss_lora.py`
"""
from __future__ import annotations

import importlib.util
import json
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from moss_brain.contracts.scene_schema import Capabilities, RenderRequest
from moss_brain.paintbrush.universal_moss_lora import apply_moss_lora_stack

GIB = 1 << 30
E1_FORMAT = "index_timestep_zero_text_start"


def _load_official_moss_module(moss_dir: Path):
    pipe_file = (moss_dir / "pipeline_moss_image.py").resolve()
    if not pipe_file.is_file():
        raise FileNotFoundError(
            f"Expected official `pipeline_moss_image.py` inside MOSS-Image-SFT directory: {pipe_file}"
        )
    if str(moss_dir) not in sys.path:
        sys.path.insert(0, str(moss_dir))
    spec = importlib.util.spec_from_file_location("moss_brain_official_pipeline", str(pipe_file))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load MOSS pipeline module from {pipe_file}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rope_ids(h: int, w: int, text_length: int, device, refs=(), f_offset: int = 0) -> torch.Tensor:
    def _grid(rows: int, cols: int, ref_idx: int, frame: int):
        y, x = torch.meshgrid(
            torch.arange(rows, device=device, dtype=torch.float32),
            torch.arange(cols, device=device, dtype=torch.float32),
            indexing="ij",
        )
        return torch.stack(
            (
                torch.full_like(y, ref_idx),
                torch.full_like(y, frame),
                y - (rows - 1) / 2,
                x - (cols - 1) / 2,
            ),
            dim=-1,
        ).reshape(-1, 4)

    txt = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
    txt[:, 1] = torch.arange(text_length, device=device) + f_offset
    parts = [_grid(h, w, 0, text_length + f_offset), txt]
    parts.extend(_grid(rh, rw, i, 0) for i, (rh, rw) in enumerate(refs, 1))
    return torch.cat(parts, dim=0)


def box_union(bboxes, h: int, w: int, device="cpu") -> torch.Tensor:
    """Fractional pixel-cell coverage [h, w] in [0, 1] for normalized xyxy boxes."""
    grid = torch.zeros((h, w), device=device, dtype=torch.float32)
    xs = torch.arange(w, device=device, dtype=torch.float32)
    ys = torch.arange(h, device=device, dtype=torch.float32)
    for box in bboxes:
        x0, y0, x1, y1 = map(float, box)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"Invalid normalized bbox_xyxy: {box}")
        dx = (torch.clamp(xs + 1, max=x1 * w) - torch.clamp(xs, min=x0 * w)).clamp(0, 1)
        dy = (torch.clamp(ys + 1, max=y1 * h) - torch.clamp(ys, min=y0 * h)).clamp(0, 1)
        grid = torch.maximum(grid, dy[:, None] * dx[None, :])
    return grid


def rasterize_boxes(bboxes_xyxy, h: int = 76, w: int = 52, device="cpu") -> torch.Tensor:
    if not bboxes_xyxy:
        return torch.zeros((h, w), device=device, dtype=torch.float32)
    return box_union(bboxes_xyxy, h, w, device=device)


def dilate_grid_mask(mask_hw: torch.Tensor, radius: int = 1) -> torch.Tensor:
    if radius <= 0:
        return mask_hw
    k = 2 * radius + 1
    return F.max_pool2d(mask_hw[None, None], kernel_size=k, stride=1, padding=radius)[0, 0]


def erode_grid_mask(mask_hw: torch.Tensor, radius: int = 1) -> torch.Tensor:
    if radius <= 0:
        return mask_hw
    return 1.0 - dilate_grid_mask(1.0 - mask_hw, radius=radius)


def feather_edit_mask(mask_hw: torch.Tensor, radius: int = 3, sigma: float = 1.5) -> torch.Tensor:
    field = mask_hw.float().clamp(0.0, 1.0)[None, None]
    if radius <= 0:
        return field
    offsets = torch.arange(-radius, radius + 1, device=field.device, dtype=torch.float32)
    weights = torch.softmax(-0.5 * (offsets / sigma).square(), 0)
    horiz = F.conv2d(F.pad(field, (radius, radius, 0, 0), mode="replicate"), weights.view(1, 1, 1, -1))
    return F.conv2d(F.pad(horiz, (0, 0, radius, radius), mode="replicate"), weights.view(1, 1, -1, 1)).clamp(0.0, 1.0)


def compile_bg_swap_masks(
    fg_alpha_hw: np.ndarray,
    preserve_bboxes_xyxy=(),
    *,
    h: int = 76,
    w: int = 52,
    dilate_edit_tokens: int = 1,
    preserve_box_dilate_tokens: int = 1,
    device="cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compile canonical edit_mask (1=editable background, 0=protected foreground) from ISNet alpha."""
    alpha = torch.from_numpy(np.asarray(fg_alpha_hw, dtype=np.float32)).to(device).clamp(0.0, 1.0)
    fg_grid = F.interpolate(alpha[None, None], size=(h, w), mode="area")[0, 0]
    if preserve_bboxes_xyxy:
        box_grid = rasterize_boxes(preserve_bboxes_xyxy, h=h, w=w, device=device)
        if preserve_box_dilate_tokens > 0:
            box_grid = dilate_grid_mask(box_grid, radius=preserve_box_dilate_tokens)
        keep_grid = torch.minimum(fg_grid, box_grid)
    else:
        keep_grid = fg_grid
    edit_grid = (1.0 - keep_grid).clamp(0.0, 1.0)
    if dilate_edit_tokens > 0:
        edit_grid = dilate_grid_mask(edit_grid, radius=dilate_edit_tokens)
    return edit_grid, keep_grid


def _phases(ids: torch.Tensor, model, dtype) -> torch.Tensor:
    bands = model.rope._default_bands(ids.device) if model.rope.bands.dtype != torch.float32 else model.rope.bands
    phase = ids.unsqueeze(-1) * bands
    return torch.cat((phase.sin(), phase.cos()), dim=-2).flatten(-2).unsqueeze(0).to(dtype)


def _time(model, t):
    t_tensor = torch.as_tensor(t, device=model.device, dtype=torch.float64).reshape(-1)
    half = model.config.freq_dim // 2
    freq = 10000 ** (-torch.arange(half, device=t_tensor.device, dtype=torch.float64) / half)
    angles = t_tensor[:, None] * freq
    embedding = torch.cat((angles.cos(), angles.sin()), dim=-1).float().to(model.time_embedding[0].weight.dtype)
    time_vec = model.time_embedding(embedding)
    return (
        model.shared_block_modulation(time_vec).view(-1, 6, model.config.dim),
        model.video_head_modulation(time_vec).view(-1, 2, model.config.dim),
    )


def _qkv(official, block, x, rope, shift, scale):
    y = (block.norm1(x) * (1 + scale) + shift).to(block.proj["q"].weight.dtype)
    q = block.q_norm(block.proj["q"](y).unflatten(-1, (block.heads, -1)))
    k = block.k_norm(block.proj["k"](y).unflatten(-1, (block.heads, -1)))
    v = block.proj["v"](y).unflatten(-1, (block.heads, -1)).transpose(1, 2)
    return official._rotate(q, rope).transpose(1, 2), official._rotate(k, rope).transpose(1, 2), v


def _block_tail(official, block, x, attention, gate_a, shift_f, scale_f, gate_f):
    x = x + block.proj["o"](attention.transpose(1, 2).flatten(2)) * gate_a
    for start in range(0, x.shape[1], 2048):
        seg = x[:, start : start + 2048]
        select = slice(start, start + 2048) if shift_f.shape[1] > 1 else slice(None)
        y = block.norm2(seg) * (1 + scale_f[:, select]) + shift_f[:, select]
        hidden, gate = block.proj["ffn_up_gate"](y.to(block.proj["q"].weight.dtype)).chunk(2, -1)
        x[:, start : start + 2048] = seg + block.proj["ffn_down"](official._situ(hidden, gate)) * gate_f[:, select]
    return x


def _block(official, block, x, rope, mod, ref=None, emit_ref: bool = False):
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.unbind(1)
    q, k, v = _qkv(official, block, x, rope, shift_a[:, None], scale_a[:, None])
    cache = (k, v) if emit_ref else None
    if ref is not None:
        k = torch.cat((k, ref[0].to(x.device)), dim=2)
        v = torch.cat((v, ref[1].to(x.device)), dim=2)
    att = F.scaled_dot_product_attention(q, k, v)
    return (
        _block_tail(official, block, x, att, gate_a[:, None], shift_f[:, None], scale_f[:, None], gate_f[:, None]),
        cache,
    )


def _video(model, latent: torch.Tensor) -> torch.Tensor:
    return model.video_embedder(latent.flatten(2).transpose(1, 2).contiguous().to(model.video_embedder.weight.dtype))


def _head(model, x: torch.Tensor, head, h: int, w: int) -> torch.Tensor:
    x = model.final_norm_video(x[:, : h * w]) * (1 + head[:, 1, None]) + head[:, 0, None]
    return model.final_linear_video(x).transpose(1, 2).reshape(1, -1, h, w)


def select_reference_tokens_by_mask(
    model,
    ref: torch.Tensor,
    ref_drop_mask_hw: torch.Tensor | None = None,
    rope_shift_hw: tuple[float, float] = (0.0, 0.0),
):
    """Drop reference patch tokens where `ref_drop_mask_hw > 0.5` BEFORE Layer 0 while keeping exact 4D-RoPE."""
    h, w = ref.shape[-2:]
    if ref_drop_mask_hw is None:
        idx = torch.arange(h * w, device=ref.device, dtype=torch.long)
    else:
        if tuple(ref_drop_mask_hw.shape) != (h, w):
            raise ValueError(f"ref_drop_mask_hw shape {tuple(ref_drop_mask_hw.shape)} != {(h, w)}")
        keep_bool = ref_drop_mask_hw.to(ref.device).flatten() <= 0.5
        idx = torch.nonzero(keep_bool).flatten()
    if not idx.numel():
        raise ValueError("All reference patches were removed by ref_drop_mask_hw")
    ids = rope_ids(0, 0, 0, ref.device, [(h, w)]).index_select(0, idx)
    dh, dw = float(rope_shift_hw[0]), float(rope_shift_hw[1])
    if dh != 0.0 or dw != 0.0:
        ids = ids.clone()
        ids[:, 2] = ids[:, 2] + dh
        ids[:, 3] = ids[:, 3] + dw
    tokens = ref.flatten(2).transpose(1, 2).index_select(1, idx)
    x = model.video_embedder(tokens.contiguous().to(model.video_embedder.weight.dtype))
    return x, ids, idx


class MOSSCanonicalEditRenderer:
    """Self-contained MOSS-Image-SFT renderer supporting T2I + E1 editing + Pre-Layer-0 Ref Drop + LoRA stacking."""

    capabilities = Capabilities(source_image=True, reference_images=True, local_edit=True)

    def __init__(
        self,
        moss_dir: str | Path,
        e1_lora_path: str | Path | None = None,
        device: str = "cuda",
        local_files_only: bool = True,
    ):
        from diffusers import AutoencoderKLFlux2

        self.moss_dir = Path(moss_dir).expanduser().resolve()
        self.e1_lora_path = Path(e1_lora_path).expanduser().resolve() if e1_lora_path else None
        self.device = torch.device(device)
        self.official = _load_official_moss_module(self.moss_dir)

        dev_map = {"": 0} if self.device.type == "cuda" else None
        self.model = (
            self.official.MOSSImageTransformer.from_pretrained(
                self.moss_dir / "transformer",
                torch_dtype=torch.bfloat16,
                local_files_only=local_files_only,
                device_map=dev_map,
            )
            .eval()
            .requires_grad_(False)
        )
        self.vae = (
            AutoencoderKLFlux2.from_pretrained(
                self.moss_dir / "vae",
                torch_dtype=torch.float32,
                local_files_only=local_files_only,
                device_map=dev_map,
            )
            .eval()
            .requires_grad_(False)
        )
        self.scheduler = self.official.MOSSImageScheduler.from_pretrained(
            self.moss_dir / "scheduler", local_files_only=local_files_only
        )
        self._weight_index = json.loads(
            (self.moss_dir / "transformer" / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8")
        )["weight_map"]
        self._latent_bank: dict[Path, torch.Tensor] = {}
        self.adapter = "B0"
        self.last_reference: dict = {}
        self.last_run: dict = {}

    def _target_names(self) -> list[str]:
        return [f"layers.{i}.proj.{p}" for i, b in enumerate(self.model.layers) for p in b.proj.keys()]

    @torch.inference_mode()
    def restore_base_weights(self) -> None:
        names = sorted(self._target_names(), key=lambda n: self._weight_index[n + ".weight"])
        for shard, targets in groupby(names, key=lambda n: self._weight_index[n + ".weight"]):
            with safe_open(self.moss_dir / "transformer" / shard, framework="pt", device="cpu") as f:
                for target in targets:
                    self.model.get_submodule(target).weight.copy_(f.get_tensor(target + ".weight"))
        self.adapter = "B0"

    @torch.inference_mode()
    def apply_lora_stack(self, loras: list[tuple[Path, float]], tag: str) -> list[dict]:
        receipt = apply_moss_lora_stack(
            self.model,
            self._weight_index,
            self.moss_dir / "transformer",
            loras,
            self.device,
        )
        self.adapter = tag
        return receipt

    @torch.inference_mode()
    def encode_image(self, path: str | Path) -> torch.Tensor:
        p = Path(path).resolve()
        if p not in self._latent_bank:
            with Image.open(p) as im:
                rgb = np.array(im.convert("RGB"), copy=True)
            if rgb.shape[0] % 16 or rgb.shape[1] % 16:
                raise ValueError(f"Reference image dimensions must be multiples of 16: {p} ({rgb.shape[1]}x{rgb.shape[0]})")
            x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device, torch.float32) / 127.5 - 1.0
            z = self.vae.encode(x, return_dict=False)[0].mode()
            b, c, h, w = z.shape
            packed = z.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, 4 * c, h // 2, w // 2)
            bn = self.vae.bn
            z = (packed - bn.running_mean.view(1, -1, 1, 1)) / (
                bn.running_var + self.vae.config.batch_norm_eps
            ).sqrt().view(1, -1, 1, 1)
            self._latent_bank[p] = z.cpu()
        return self._latent_bank[p].to(self.device)

    @torch.inference_mode()
    def decode_image(self, latent: torch.Tensor) -> Image.Image:
        bn = self.vae.bn
        z = (
            latent.float() * (bn.running_var + self.vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
            + bn.running_mean.view(1, -1, 1, 1)
        )
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)
        rgb = self.vae.decode(z, return_dict=False)[0].clamp(-1, 1)
        return Image.fromarray(((rgb[0].permute(1, 2, 0) / 2 + 0.5) * 255).round().byte().cpu().numpy())

    def _context(self, condition) -> torch.Tensor:
        if isinstance(condition, dict):
            embeds = condition["embeds"]
            mask = condition.get("mask")
            if mask is not None:
                if mask.shape != embeds.shape[:2] or embeds.shape[0] != 1:
                    raise ValueError("Invalid condition mask")
                embeds = embeds[:, mask[0].bool()]
        else:
            embeds = condition
        if embeds.ndim != 3 or embeds.shape[0] != 1 or not embeds.shape[1] or embeds.shape[2] != self.model.config.text_dim:
            raise ValueError("Expected one nonempty unpadded Qwen condition")
        return embeds.to(self.device, torch.bfloat16)

    def prepare_text(self, latent: torch.Tensor, context: torch.Tensor, fmt: str = E1_FORMAT):
        h, w = latent.shape[-2:]
        n = context.shape[1]
        offset = -n if fmt == "index_timestep_zero_isolated" else 0
        rope = _phases(rope_ids(h, w, n, self.device, f_offset=offset), self.model, self.model.video_embedder.weight.dtype)
        return self.model.text_embedder(context, rope[:, h * w :]), rope

    def predict(self, latent: torch.Tensor, t, context: torch.Tensor, cache=None, prepared=None, skip=()):
        if cache is None:
            return self.model(latent, t, context, skip_layers=skip).sample
        txt, rope = prepared
        h, w = latent.shape[-2:]
        mod, head = _time(self.model, t)
        x = torch.cat((_video(self.model, latent), txt), dim=1)
        for i, blk in enumerate(self.model.layers):
            if i not in skip:
                x, _ = _block(self.official, blk, x, rope, mod, ref=cache[i])
        return _head(self.model, x, head, h, w)

    @torch.inference_mode()
    def preprocess_refs_masked(
        self,
        refs: list[torch.Tensor],
        ref_drop_mask_hw: torch.Tensor | None = None,
        rope_shift_hw: tuple[float, float] = (0.0, 0.0),
    ):
        if len(refs) != 1:
            raise ValueError("E1 editing requires exactly one reference image")
        ref = refs[0]
        x, ids, keep = select_reference_tokens_by_mask(
            self.model, ref, ref_drop_mask_hw=ref_drop_mask_hw, rope_shift_hw=rope_shift_hw
        )
        rope = _phases(ids, self.model, x.dtype)
        mod, _ = _time(self.model, 0)
        cache = []
        spilled = 0
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            free = torch.cuda.mem_get_info()[0]
            budget = max(0, free - int(2.0 * GIB) - x.numel() * x.element_size() * 7)
        else:
            budget = 1 << 60
        for layer in self.model.layers:
            x, (k, v) = _block(self.official, layer, x, rope, mod, emit_ref=True)
            size = 2 * k.numel() * k.element_size()
            if budget < size:
                k, v = k.cpu(), v.cpu()
                spilled += 1
            else:
                budget -= size
            cache.append((k, v))
        self.last_reference = {
            "ref_full": int(ref.shape[-2] * ref.shape[-1]),
            "ref_kept": int(keep.numel()),
            "ref_grid_hw": list(ref.shape[-2:]),
            "ids_length": int(ids.shape[0]),
            "rope_shift_hw": [float(rope_shift_hw[0]), float(rope_shift_hw[1])],
            "spilled_layers": spilled,
        }
        return cache

    @torch.inference_mode()
    def render_canonical(
        self,
        request: RenderRequest,
        positive,
        negative,
        *,
        output_edit_mask_hw: torch.Tensor | None = None,
        ref_drop_mask_hw: torch.Tensor | None = None,
        feather_radius: int = 3,
        rope_shift_hw: tuple[float, float] = (0.0, 0.0),
        seed: int = 1234,
        steps: int = 40,
        cfg: float = 4.0,
        lock_fraction: float = 0.8,
        negative_skip=(),
        extra_loras: list[tuple[Path, float]] | None = None,
    ) -> tuple[Image.Image, list[dict]]:
        request.require_supported(self.capabilities)
        if not request.source:
            raise ValueError("E1 editing requires `request.source`")
        if self.e1_lora_path is None or not self.e1_lora_path.is_file():
            raise FileNotFoundError(
                f"E1 edit LoRA (`e1_edit_lora_path` / MOSS_BRAIN_E1_LORA) not found: {self.e1_lora_path}"
            )

        stack: list[tuple[Path, float]] = [(self.e1_lora_path, 1.0), *(extra_loras or [])]
        stack_tag = "E1|" + "|".join(f"{p}:{s}" for p, s in stack)
        lora_receipt: list[dict] = []
        if self.adapter != stack_tag:
            lora_receipt = self.apply_lora_stack(stack, tag=stack_tag)

        source_full = self.encode_image(request.source)
        gh, gw = source_full.shape[-2], source_full.shape[-1]
        noise = torch.randn(
            (1, 128, gh, gw),
            generator=torch.Generator("cpu").manual_seed(int(seed)),
            dtype=torch.float32,
        ).to(self.device)

        mask = None
        if output_edit_mask_hw is not None:
            if tuple(output_edit_mask_hw.shape) != (gh, gw):
                output_edit_mask_hw = F.interpolate(
                    output_edit_mask_hw[None, None].float(), size=(gh, gw), mode="area"
                )[0, 0]
            mask = feather_edit_mask(output_edit_mask_hw.to(self.device), radius=feather_radius)

        if ref_drop_mask_hw is not None and tuple(ref_drop_mask_hw.shape) != (gh, gw):
            ref_drop_mask_hw = F.interpolate(
                ref_drop_mask_hw[None, None].float(), size=(gh, gw), mode="area"
            )[0, 0]

        pos, neg = self._context(positive), self._context(negative)
        kv = self.preprocess_refs_masked([source_full], ref_drop_mask_hw=ref_drop_mask_hw, rope_shift_hw=rope_shift_hw)
        prep_p = self.prepare_text(noise, pos, E1_FORMAT)
        prep_n = self.prepare_text(noise, neg, E1_FORMAT)

        self.scheduler.set_timesteps(steps, device=self.device)
        self.scheduler.set_begin_index(0)
        sigmas = self.scheduler.sigmas.to(self.device)

        z = noise.clone()
        locked_steps = int(round(steps * lock_fraction)) if mask is not None else 0
        skip_tuple = tuple(negative_skip)
        for i, t in enumerate(self.scheduler.timesteps):
            if mask is not None and i < locked_steps:
                z = torch.lerp(torch.lerp(source_full, noise, sigmas[i]), z, mask)
            p = self.predict(z, t, pos, kv, prep_p, skip=()).float()
            n = self.predict(z, t, neg, kv, prep_n, skip=skip_tuple).float()
            z = self.scheduler.step(n + cfg * (p - n), t, z, return_dict=False)[0]

        peak_gib = (
            round(torch.cuda.max_memory_allocated(self.device) / GIB, 3) if self.device.type == "cuda" else 0.0
        )
        self.last_run = {
            **self.last_reference,
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "skip": list(skip_tuple),
            "feather_radius": int(feather_radius) if mask is not None else 0,
            "locked_steps": int(locked_steps),
            "peak_allocated_gib": peak_gib,
        }
        del kv
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self.decode_image(z), lora_receipt
