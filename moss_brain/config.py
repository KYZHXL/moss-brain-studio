"""Configuration loader for MOSS Brain Studio (local single-machine default + optional remote SSH offload)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


BackendMode = Literal["local", "remote_ssh"]
QuantMode = Literal["auto", "none", "8bit", "4bit"]
OffloadMode = Literal["auto", "none", "balanced", "sequential"]


@dataclass
class StudioConfig:
    """Runtime paths and backend mode loaded from environment variables or optional YAML config.

    Defaults to `mode="local"` so single-GPU users can run end-to-end without SSH configuration.
    """

    mode: BackendMode = "local"

    # Model paths (local paths or Hugging Face repo IDs where supported)
    qwen_model_dir: str = "Qwen/Qwen3.5-9B"
    director_lora_dir: str = ""
    moss_image_dir: str = ""
    e1_edit_lora_path: str = ""
    isnet_onnx_path: str = ""

    # Runtime toggles (single-GPU & 8 GiB VRAM friendly)
    local_files_only: bool = False
    device: str = "cuda"
    brain_quant: QuantMode = "none"
    vram_headroom_gib: float = 2.0
    vram_limit_gib: float = 0.0
    paintbrush_offload: OffloadMode = "auto"

    # Optional remote SSH Brain offload (used ONLY when mode == "remote_ssh")
    ssh_host: str = ""
    ssh_key: str = ""
    remote_python: str = "python3"
    remote_work_dir: str = "~/moss-brain-studio-runs"
    remote_qwen_model_dir: str = ""
    remote_director_lora_dir: str = ""
    remote_moss_image_dir: str = ""
    remote_isnet_onnx_path: str = ""

    # Extra env passed to remote brain worker
    remote_env: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(cls, config_path: Path | str | None = None) -> "StudioConfig":
        data: dict = {}
        cfg_file = Path(config_path) if config_path else None
        if cfg_file is None:
            env_cfg = os.environ.get("MOSS_BRAIN_CONFIG", "").strip()
            if env_cfg:
                cfg_file = Path(env_cfg)
        if cfg_file is not None and cfg_file.is_file():
            try:
                import yaml  # type: ignore

                loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
                if isinstance(loaded, dict):
                    data.update(loaded)
            except ImportError as exc:
                raise RuntimeError("PyYAML is required to read YAML config files (`pip install pyyaml`).") from exc

        def _get(field_name: str, env_key: str, default):
            val = os.environ.get(env_key)
            if val is not None and val != "":
                return val
            return data.get(field_name, default)

        raw_mode = str(_get("mode", "MOSS_BRAIN_MODE", "local")).strip().lower()
        mode: BackendMode = "remote_ssh" if raw_mode == "remote_ssh" else "local"
        local_only_raw = _get("local_files_only", "MOSS_BRAIN_LOCAL_FILES_ONLY", False)
        local_only = str(local_only_raw).strip().lower() in ("1", "true", "yes", "on")
        raw_quant = str(_get("brain_quant", "MOSS_BRAIN_QUANT", "none")).strip().lower()
        brain_quant: QuantMode = raw_quant if raw_quant in ("auto", "none", "8bit", "4bit") else "none"  # type: ignore[assignment]
        headroom = float(_get("vram_headroom_gib", "MOSS_BRAIN_VRAM_HEADROOM_GIB", 2.0))
        vram_limit = float(_get("vram_limit_gib", "MOSS_BRAIN_VRAM_LIMIT_GIB", 0.0))
        raw_offload = str(_get("paintbrush_offload", "MOSS_BRAIN_PAINTBRUSH_OFFLOAD", "auto")).strip().lower()
        paintbrush_offload: OffloadMode = (
            raw_offload if raw_offload in ("auto", "none", "balanced", "sequential") else "auto"
        )  # type: ignore[assignment]

        return cls(
            mode=mode,
            qwen_model_dir=str(_get("qwen_model_dir", "MOSS_BRAIN_QWEN_DIR", "Qwen/Qwen3.5-9B")),
            director_lora_dir=str(_get("director_lora_dir", "MOSS_BRAIN_DIRECTOR_LORA", "")),
            moss_image_dir=str(_get("moss_image_dir", "MOSS_BRAIN_MOSS_DIR", "")),
            e1_edit_lora_path=str(_get("e1_edit_lora_path", "MOSS_BRAIN_E1_LORA", "")),
            isnet_onnx_path=str(_get("isnet_onnx_path", "MOSS_BRAIN_ISNET_ONNX", "")),
            local_files_only=local_only,
            device=str(_get("device", "MOSS_BRAIN_DEVICE", "cuda")),
            brain_quant=brain_quant,
            vram_headroom_gib=headroom,
            vram_limit_gib=vram_limit,
            paintbrush_offload=paintbrush_offload,
            ssh_host=str(_get("ssh_host", "MOSS_BRAIN_SSH_HOST", "")),
            ssh_key=str(_get("ssh_key", "MOSS_BRAIN_SSH_KEY", "")),
            remote_python=str(_get("remote_python", "MOSS_BRAIN_REMOTE_PYTHON", "python3")),
            remote_work_dir=str(_get("remote_work_dir", "MOSS_BRAIN_REMOTE_WORK_DIR", "~/moss-brain-studio-runs")),
            remote_qwen_model_dir=str(_get("remote_qwen_model_dir", "MOSS_BRAIN_REMOTE_QWEN_DIR", "")),
            remote_director_lora_dir=str(_get("remote_director_lora_dir", "MOSS_BRAIN_REMOTE_DIRECTOR_LORA", "")),
            remote_moss_image_dir=str(_get("remote_moss_image_dir", "MOSS_BRAIN_REMOTE_MOSS_DIR", "")),
            remote_isnet_onnx_path=str(_get("remote_isnet_onnx_path", "MOSS_BRAIN_REMOTE_ISNET_ONNX", "")),
            remote_env=dict(data.get("remote_env") or {}),
        )
