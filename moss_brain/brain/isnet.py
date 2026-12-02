"""Standalone CPU ONNX anime segmentation via skytnt/anime-seg (`isnetis.onnx`, Apache-2.0).

Runs entirely on CPU (~0.21s per 832x1216 image, 0 GPU VRAM). Optionally auto-downloads `isnetis.onnx`
from Hugging Face (`skytnt/anime-seg`) if no local path is provided.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
from PIL import Image

_SESSION_CACHE: dict[str, object] = {}


def resolve_isnet_onnx(onnx_path: str | Path | None = None, local_files_only: bool = False) -> Path:
    if onnx_path:
        p = Path(onnx_path).expanduser()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Configured ISNet ONNX model not found: {p}")
    # Auto-detect existing ComfyUI rembg anime ISNet models before hitting network
    try:
        import folder_paths  # type: ignore

        models_root = Path(folder_paths.models_dir)
        for rel in ("rembg/isnetis.onnx", "rembg/isnet-anime.onnx", "anime-seg/isnetis.onnx"):
            cand = models_root / rel
            if cand.is_file():
                return cand
    except Exception:
        pass
    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id="skytnt/anime-seg",
            filename="isnetis.onnx",
            local_files_only=local_files_only,
        )
        return Path(downloaded)
    except Exception as exc:
        raise FileNotFoundError(
            "ISNet ONNX model (`isnetis.onnx`) was not provided and could not be auto-downloaded from "
            "`skytnt/anime-seg`. Set MOSS_BRAIN_ISNET_ONNX or pass isnet_onnx_path."
        ) from exc


def run_isnet_cpu(
    im: Image.Image,
    onnx_path: str | Path | None = None,
    out_npy: Path | None = None,
    out_preview: Path | None = None,
    local_files_only: bool = False,
) -> tuple[np.ndarray, dict]:
    """Run CPU ONNX ISNet foreground matting -> returns (alpha_hw float32 in [0,1], metadata dict)."""
    import onnxruntime as ort

    model_path = resolve_isnet_onnx(onnx_path, local_files_only=local_files_only)
    key = str(model_path.resolve())
    sess = _SESSION_CACHE.get(key)
    if sess is None:
        sess = ort.InferenceSession(key, providers=["CPUExecutionProvider"])
        _SESSION_CACHE[key] = sess

    w, h = im.size
    s = 1024
    scale = s / max(w, h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = im.convert("RGB").resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (s, s), (0, 0, 0))
    px, py = (s - nw) // 2, (s - nh) // 2
    canvas.paste(resized, (px, py))
    arr = np.array(canvas, dtype=np.float32) / 255.0
    inp = arr.transpose(2, 0, 1)[None, ...]
    inp_name = sess.get_inputs()[0].name  # type: ignore[attr-defined]

    t0 = time.monotonic()
    pred = sess.run(None, {inp_name: inp})[0][0, 0]  # type: ignore[attr-defined]
    dt = round(time.monotonic() - t0, 3)

    crop = pred[py : py + nh, px : px + nw]
    alpha_pil = Image.fromarray(np.clip(crop * 255.0, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
    alpha = np.array(alpha_pil, dtype=np.float32) / 255.0

    alpha_sha = hashlib.sha256(alpha.tobytes()).hexdigest()
    if out_npy is not None:
        out_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_npy, alpha)
        alpha_sha = hashlib.sha256(out_npy.read_bytes()).hexdigest()
    if out_preview is not None:
        out_preview.parent.mkdir(parents=True, exist_ok=True)
        alpha_pil.save(out_preview)

    return alpha, {
        "ok": True,
        "upstream_model": "skytnt/anime-seg (isnetis.onnx)",
        "upstream_license": "Apache-2.0",
        "seconds": dt,
        "fg_frac": round(float((alpha > 0.5).mean()), 4),
        "alpha_sha256": alpha_sha,
    }
