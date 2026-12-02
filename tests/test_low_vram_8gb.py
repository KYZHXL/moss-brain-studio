"""Offline unit tests for 8 GiB / low-VRAM budgeting, offload planning, and hybrid CPU/GPU LoRA fusion."""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file

from moss_brain.brain.worker import _build_hf_load_kwargs
from moss_brain.config import StudioConfig
from moss_brain.paintbrush.universal_moss_lora import apply_moss_lora_stack
from moss_brain.vram import (
    compute_brain_gpu_cap_gib,
    compute_paintbrush_offload_plan,
    resolve_brain_quant,
)


def test_paintbrush_offload_plan_tiers():
    # 24 GB / 16 GB: stays full GPU resident
    p24 = compute_paintbrush_offload_plan(24.0, "auto")
    assert p24.resolved_mode == "none"
    assert p24.n_gpu_layers == 42 and p24.n_cpu_layers == 0
    assert not p24.offload_vae

    p16 = compute_paintbrush_offload_plan(16.0, "auto")
    assert p16.resolved_mode == "none"
    assert p16.n_gpu_layers == 42

    # 12 GB: balanced hybrid offload
    p12 = compute_paintbrush_offload_plan(12.0, "auto")
    assert p12.resolved_mode == "balanced"
    assert 20 <= p12.n_gpu_layers <= 36
    assert p12.n_gpu_layers + p12.n_cpu_layers == 42
    assert p12.offload_vae and p12.spill_ref_kv

    # 8 GB (RTX 4060 / 3070 / 3060 Ti): strict low-VRAM balanced offload + VAE tiling
    p8 = compute_paintbrush_offload_plan(8.0, "auto")
    assert p8.resolved_mode == "balanced"
    assert 6 <= p8.n_gpu_layers <= 14
    assert p8.n_gpu_layers + p8.n_cpu_layers == 42
    assert p8.offload_vae and p8.spill_ref_kv and p8.use_vae_tiling

    # 6 GB or explicit sequential: 0 GPU-pinned layers
    p6 = compute_paintbrush_offload_plan(5.0, "auto")
    assert p6.resolved_mode == "sequential"
    assert p6.n_gpu_layers == 0 and p6.n_cpu_layers == 42
    assert p6.use_vae_tiling

    p_seq = compute_paintbrush_offload_plan(16.0, "sequential")
    assert p_seq.resolved_mode == "sequential"
    assert p_seq.n_gpu_layers == 0


def test_brain_gpu_cap_8gb_leaves_headroom():
    cap_8g_bf16 = compute_brain_gpu_cap_gib(8.0, headroom_gib=2.0, quant="none")
    assert 4.0 <= cap_8g_bf16 <= 5.5

    cap_8g_4bit = compute_brain_gpu_cap_gib(8.0, headroom_gib=2.0, quant="4bit")
    assert 4.5 <= cap_8g_4bit <= 5.5

    cap_16g = compute_brain_gpu_cap_gib(16.0, headroom_gib=2.0, quant="none")
    assert 13.0 <= cap_16g <= 14.5


def test_brain_hf_kwargs_never_forces_full_gpu_on_8gb():
    cfg = StudioConfig(device="cuda", brain_quant="none", vram_limit_gib=8.0, local_files_only=True)
    with mock.patch("moss_brain.brain.worker.torch.cuda.is_available", return_value=True), mock.patch(
        "moss_brain.brain.worker.configure_vram_limit", return_value=(16.0, 8.0)
    ):
        kw = _build_hf_load_kwargs(cfg, allow_quant=True)
    assert kw["device_map"] == "auto"
    assert "max_memory" in kw
    gpu_val = float(kw["max_memory"][0].replace("GiB", ""))
    assert gpu_val <= 5.5


def test_resolve_brain_quant_auto():
    assert resolve_brain_quant("auto", 24.0) == "none"
    with mock.patch("moss_brain.vram.bitsandbytes_available", return_value=True):
        assert resolve_brain_quant("auto", 8.0) == "4bit"
    with mock.patch("moss_brain.vram.bitsandbytes_available", return_value=False):
        assert resolve_brain_quant("auto", 8.0) == "none"


def test_config_loads_8gb_env_and_yaml(tmp_path: Path):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        "mode: local\nvram_limit_gib: 8.0\npaintbrush_offload: balanced\nbrain_quant: auto\n",
        encoding="utf-8",
    )
    with mock.patch.dict(os.environ, {}, clear=False):
        for k in ("MOSS_BRAIN_VRAM_LIMIT_GIB", "MOSS_BRAIN_PAINTBRUSH_OFFLOAD", "MOSS_BRAIN_QUANT"):
            os.environ.pop(k, None)
        cfg = StudioConfig.load(yml)
    assert cfg.vram_limit_gib == 8.0
    assert cfg.paintbrush_offload == "balanced"
    assert cfg.brain_quant == "auto"


def test_apply_lora_stack_works_on_cpu_resident_layers(tmp_path: Path):
    """Verify universal_moss_lora works when transformer blocks live in CPU RAM (8 GiB offload layout)."""
    class DummyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.ModuleDict(
                {
                    "q": torch.nn.Linear(3072, 3072, bias=False),
                }
            )

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([DummyBlock()])

    torch.manual_seed(0)
    m = DummyModel().to(dtype=torch.bfloat16)
    base_w = m.layers[0].proj["q"].weight.detach().clone()

    # Save base shard and dummy rank-4 LoRA
    tf_dir = tmp_path / "transformer"
    tf_dir.mkdir()
    save_file({"layers.0.proj.q.weight": base_w}, str(tf_dir / "shard.safetensors"))
    w_index = {"layers.0.proj.q.weight": "shard.safetensors"}

    lora_p = tmp_path / "test_lora.safetensors"
    a = torch.randn((4, 3072), dtype=torch.float32) * 0.01
    b = torch.randn((3072, 4), dtype=torch.float32) * 0.01
    save_file(
        {
            "layers.0.proj.q.lora_A.weight": a.to(torch.bfloat16),
            "layers.0.proj.q.lora_B.weight": b.to(torch.bfloat16),
        },
        str(lora_p),
    )

    compute_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    receipt = apply_moss_lora_stack(m, w_index, tf_dir, [(lora_p, 1.0)], device=compute_dev)
    assert len(receipt) == 1
    assert m.layers[0].proj["q"].weight.device.type == "cpu"
    expected = (base_w.float() + b.to(torch.bfloat16).float() @ a.to(torch.bfloat16).float()).to(torch.bfloat16)
    assert torch.allclose(m.layers[0].proj["q"].weight.float(), expected.float(), atol=2e-2)

    # Restore exact bit-identical base weights
    apply_moss_lora_stack(m, w_index, tf_dir, [], device=compute_dev)
    assert torch.equal(m.layers[0].proj["q"].weight, base_w)
