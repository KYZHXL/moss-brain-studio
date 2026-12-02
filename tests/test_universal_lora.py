"""Offline mathematical verification of 5-family Universal MOSS LoRA loader (including 3-way fused-QKV split
and exact 0.0-drift base weight restoration).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file

from moss_brain.paintbrush.universal_moss_lora import (
    apply_moss_lora_stack,
    parse_lora_spec,
    parse_moss_lora,
)


class _DummyBlock(nn.Module):
    def __init__(self, d: int = 3072, ffn_dim: int = 8192):
        super().__init__()
        self.proj = nn.ModuleDict(
            {
                "q": nn.Linear(d, d, bias=False),
                "k": nn.Linear(d, d, bias=False),
                "v": nn.Linear(d, d, bias=False),
                "o": nn.Linear(d, d, bias=False),
                "ffn_up_gate": nn.Linear(d, 2 * ffn_dim, bias=False),
                "ffn_down": nn.Linear(ffn_dim, d, bias=False),
            }
        )


class _DummyMOSS(nn.Module):
    def __init__(self, n_layers: int = 1, d: int = 3072, ffn_dim: int = 8192):
        super().__init__()
        self.layers = nn.ModuleList([_DummyBlock(d, ffn_dim) for _ in range(n_layers)])


def _save_base_shard(model: nn.Module, shard_dir: Path):
    tensors = {}
    weight_index = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            k = f"{name}.weight"
            tensors[k] = mod.weight.detach().cpu().clone()
            weight_index[k] = "base.safetensors"
    save_file(tensors, str(shard_dir / "base.safetensors"))
    return weight_index


def test_parse_lora_spec():
    p, s = parse_lora_spec("/tmp/demo.safetensors:0.65")
    assert p == Path("/tmp/demo.safetensors") and abs(s - 0.65) < 1e-6
    p2, s2 = parse_lora_spec("C:\\loras\\demo.safetensors")
    assert s2 == 1.0


def test_fused_qkv_split_and_zero_drift_restore():
    torch.manual_seed(42)
    d, r = 3072, 4
    model = _DummyMOSS(n_layers=1, d=d, ffn_dim=8192).to(torch.bfloat16)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        widx = _save_base_shard(model, tdir)
        orig_q0 = model.layers[0].proj["q"].weight.clone()
        orig_k0 = model.layers[0].proj["k"].weight.clone()
        orig_v0 = model.layers[0].proj["v"].weight.clone()

        # Synthetic fused-QKV LoRA (family: diffusion_model.layers.i.proj.qkv.lora_A/B)
        A = torch.randn(r, d, dtype=torch.float32) * 0.05
        B_fused = torch.randn(3 * d, r, dtype=torch.float32) * 0.05
        lora_path = tdir / "fused_qkv_test.safetensors"
        save_file(
            {
                "diffusion_model.layers.0.proj.qkv.lora_A.weight": A,
                "diffusion_model.layers.0.proj.qkv.lora_B.weight": B_fused,
                "diffusion_model.layers.0.proj.qkv.alpha": torch.tensor(float(r)),
            },
            str(lora_path),
        )

        insp, entries = parse_moss_lora(lora_path, num_base_layers=1)
        assert insp.compatible and insp.has_fused_qkv and len(entries) == 1

        receipt = apply_moss_lora_stack(model, widx, tdir, [(lora_path, 0.5)], device=torch.device("cpu"))
        assert len(receipt) == 1 and receipt[0]["effective_target_modules"] == 3

        bq, bk, bv = B_fused.chunk(3, dim=0)
        exp_q = torch.addmm(orig_q0.float(), bq, A, alpha=0.5).to(torch.bfloat16)
        exp_k = torch.addmm(orig_k0.float(), bk, A, alpha=0.5).to(torch.bfloat16)
        exp_v = torch.addmm(orig_v0.float(), bv, A, alpha=0.5).to(torch.bfloat16)
        assert torch.allclose(model.layers[0].proj["q"].weight.float(), exp_q.float(), atol=1e-2)
        assert torch.allclose(model.layers[0].proj["k"].weight.float(), exp_k.float(), atol=1e-2)
        assert torch.allclose(model.layers[0].proj["v"].weight.float(), exp_v.float(), atol=1e-2)

        # Unload stack ([]) must restore exact bit-identical base weights (0.0 max diff)
        apply_moss_lora_stack(model, widx, tdir, [], device=torch.device("cpu"))
        assert torch.equal(model.layers[0].proj["q"].weight, orig_q0)
        assert torch.equal(model.layers[0].proj["k"].weight, orig_k0)
        assert torch.equal(model.layers[0].proj["v"].weight, orig_v0)
