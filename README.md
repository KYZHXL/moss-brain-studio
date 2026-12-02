# MOSS Brain Studio (v0.1.1)

**Visual Brain + MOSS-Image Paintbrush & Native ComfyUI Integration** — a closed-loop anime image generation, local editing, and multi-shot character continuity workstation built around **Qwen3.5-9B** (constrained grammar decoding + decoupled visual grounding), **CPU ISNet anime matting**, and **MOSS-Image-SFT** with **Pre-Layer-0 4D-RoPE Reference Token Drop (`Keep-Head`)**.

- **License**: Our code and self-trained `director_dpo_v2_2` LoRA adapter are released under the **[MIT License](./LICENSE)**.
- **Upstream Models**: All third-party models (`Qwen3.5-9B`, `MOSS-Image-SFT`, `AutoencoderKLFlux2`, `E1_chinoll`, `skytnt/anime-seg`, community LoRAs) are **not** bundled here and remain under their respective original licenses — see [`THIRD_PARTY_LICENSES.md`](./THIRD_PARTY_LICENSES.md).

---

## Visual Highlights

### 1. Zero-to-Hero `init-t2i` → Cross-Shot `Keep-Head` Storyboard
One natural Chinese prompt (`init-t2i` via `director_dpo_v2_2` + `SceneSpecLogitsProcessor`) generates the opening frame and auto-compiles canonical `SceneState v1`, then chains directly into a brand-new pose/outfit/scene while preserving the character's face and hair:

![init-t2i to Keep-Head chain](./assets/demo_init_t2i_chain.png)

### 2. Native ComfyUI `MOSSBrainRefTokenDropPatch` (`Keep-Head`)
Pre-Layer-0 4D-RoPE reference token pruning running directly inside ComfyUI's built-in `MOSSImage` model (`0` extra VRAM, ~85% smaller `ref_kv` cache, compatible with `MOSS-Image-SFT`, community fine-tunes, `E1_chinoll`, and stacked `LoraLoader`s):

![Native ComfyUI Keep-Head](./assets/demo_comfy_native_keephead.png)

### 3. 5-Turn Closed-Loop Storyboard Chain (0 Retries)
`Keep-Head Cafe` → `Authorized Eye Color Edit (Anchor Promoted)` → `Live 0.21s CPU ISNet Rainy Neon BG Swap` → `Chained Keep-Head Seaside (Carrying New Eye Color)` → `0-GPU NO-OP Guard`:

![5-Turn Storyboard Chain](./assets/demo_storyboard_5turn.png)

---

## Key Capabilities

1. **Pre-Layer-0 4D-RoPE Reference Token Drop (`Keep-Head` & Clean Erase / BG Swap)**
   - Hooks `diffusion_model.preprocess_refs` non-invasively in ComfyUI (`model.add_object_patch`) and in standalone Python (`moss_edit_core.py`).
   - Prunes masked reference patch tokens **before Layer 0** while keeping exact original centered 4D-RoPE `(r, f, h, w)` coordinates — preventing old outfits/poses/objects from leaking into new shots or erased regions.
2. **Op-Conditioned Token-Time Constrained Decoding**
   - `SceneSpecLogitsProcessor` (for T2I Director) and `EditPlanLogitsProcessorV3` (for Edit Planner) enforce strict JSON schema, closed-set dynamic entity IDs, `[0, 1000]` integer bounding boxes, and op-conditioned `AllowedPaths` directly during greedy decoding with zero external grammar engine dependencies.
3. **Two-Stage Decoupled Grounding + Unified Drop-Ref Positive-Only Prompting**
   - Separates Stage 1 semantic planning (`SceneState v3` state machine) from Stage 2 dedicated visual bounding-box grounding (`Qwen3.5-9B` native `[0, 1000]` grounding), plus on-demand `0.21s` CPU `skytnt/anime-seg` ISNet matting for `bg_replace`.
4. **Universal 5-Family Community MOSS LoRA Loader (`universal_moss_lora.py`)**
   - Supports standard PEFT, diffusion-prefixed, `lora_down/lora_up`, exact 3-way fused-QKV splitting (`B.chunk(3, dim=0) -> [q, k, v]`), and partial-layer LoRAs with FP32 tiled fusion and exact zero-drift weight restore.
5. **Single-GPU Local Mode (Default) + Optional Dual-Machine SSH Offload**
   - Works out of the box on a single GPU (`backend: local`, automatically unloading ComfyUI/Brain VRAM between stages), and optionally offloads the Visual Brain to a second Linux/ROCm/CUDA machine via `backend: remote_ssh`.

---

## Quickstart 1 — ComfyUI Native Keep-Head in 60 Seconds (Zero LLM Needed!)

If you already run MOSS-Image in ComfyUI, you can use **Pre-Layer-0 `Keep-Head` / Ref Token Drop** immediately without downloading Qwen3.5-9B or our Director LoRA:

1. Copy `comfyui_custom_nodes/moss_brain_studio` into your `ComfyUI/custom_nodes/` folder and restart ComfyUI.
2. Ensure you have a MOSS-Image model (`MOSS-Image-SFT` or compatible fine-tune), MOSS CLIP (`Qwen3.5-9B`), `flux2-vae`, and `E1_chinoll_Moss_Image_Edit.safetensors` in your ComfyUI `models/` directories.
3. Load [`workflows/MOSS_Brain_Studio_Manual_KeepHead.json`](./workflows/MOSS_Brain_Studio_Manual_KeepHead.json).
4. In `LoadImage`, open **MaskEditor** and paint over the character's **head & hair** (`invert_mask = true` on `MOSSBrainRefTokenDropPatch` keeps the painted head tokens and drops everything else before Layer 0).
5. Write your new pose/outfit/scene prompt in `TextEncodeMOSSImageEdit` and queue!

---

## Quickstart 2 — Full Closed-Loop Setup (ComfyUI + Python CLI)

### 1. Install Package
```bash
git clone https://github.com/KYZHXL/moss-brain-studio.git
cd moss-brain-studio
pip install -e .
```
If using the ComfyUI Brain nodes (`MOSSBrainDirector`, `MOSSBrainEditPlanner`, `MOSSBrainISNetMask`), install into your ComfyUI Python environment as well:
```bash
<path-to-comfyui-python> -m pip install -e .
```

### 2. Download Required Models (Retaining Original Upstream Licenses)

| Model | Role | Source | License |
| :--- | :--- | :--- | :--- |
| **`director_dpo_v2_2`** *(ours, optional for `init-t2i`)* | 141 MB `Qwen3.5-9B` LoRA for structured T2I directing | [GitHub Release v0.1.0](https://github.com/KYZHXL/moss-brain-studio/releases/tag/v0.1.0) (`moss-brain-director-lora-v2.2.zip`) | **MIT** |
| **`Qwen/Qwen3.5-9B`** | Visual Brain VLM + Director base | [Hugging Face](https://huggingface.co/Qwen/Qwen3.5-9B) | Original upstream license |
| **`OpenMOSS/MOSS-Image-SFT`** | Base 5.1B DiT + frozen text encoder + Flux2 VAE | [GitHub / HF](https://github.com/OpenMOSS/MOSS-Image) | Original upstream license |
| **`E1_chinoll`** (`Moss-Image-Edit`) | Reference-conditioned Edit LoRA | [Chenkin-x/Moss-Image-Edit](https://github.com/Chenkin-x/Moss-Image-Edit) | Original upstream license |
| **`skytnt/anime-seg`** (`isnetis.onnx`) | CPU anime foreground matting (auto-downloads on first use) | [Hugging Face](https://huggingface.co/skytnt/anime-seg) | Apache-2.0 |

### 3. Configure (`local` Single-GPU Default)
Copy [`config.example.yaml`](./config.example.yaml) to `config.local.yaml` (gitignored) or copy [`.env.example`](./.env.example) to `.env`, and set your local model paths:
```yaml
mode: local
qwen_model_dir: "Qwen/Qwen3.5-9B"
director_lora_dir: "./models/director_dpo_v2_2"
moss_image_dir: "./models/MOSS-Image-SFT"
e1_edit_lora_path: "./models/E1_chinoll_Moss_Image_Edit.safetensors"
```

### 4. Run CLI Closed-Loop Storyboard
```bash
# 1. Start from a single prompt (Director -> Auto SceneState v1 -> Opening Shot)
moss-brain --config config.local.yaml init-t2i \
  --session ./sessions/demo_story \
  --prompt "雪夜古风庭院，一名银发红瞳少女身穿深蓝绣金汉服，手持暖黄纸灯笼站在绽放的红梅树下回眸微笑。"

# 2. Chain into a brand-new shot while preserving identity (Keep-Head)
moss-brain --config config.local.yaml run \
  --session ./sessions/demo_story \
  --request "换个全新镜头：让少女坐在午后阳光木质书房窗边，穿米白针织毛衣，双手捧热茶杯看书，保持她的脸型、银发和红瞳不变。"

# 3. Inspect history or roll back
moss-brain status --session ./sessions/demo_story
moss-brain rollback --session ./sessions/demo_story
```

You can also stack community MOSS LoRAs on both `init-t2i` and `run`:
```bash
moss-brain --config config.local.yaml init-t2i \
  --session ./sessions/demo_story \
  --prompt "..." \
  --lora /path/to/style_lora.safetensors:0.65
```

### 5. Full ComfyUI Workflows
Restart ComfyUI after copying `comfyui_custom_nodes/moss_brain_studio`, then open:
- [`workflows/MOSS_Brain_Studio_Manual_KeepHead.json`](./workflows/MOSS_Brain_Studio_Manual_KeepHead.json) — Manual mask Keep-Head (no LLM needed).
- [`workflows/MOSS_Brain_Studio_Native_Director_T2I.json`](./workflows/MOSS_Brain_Studio_Native_Director_T2I.json) — Autonomous Chinese Director → MOSS T2I.
- [`workflows/MOSS_Brain_Studio_Native_KeepHead.json`](./workflows/MOSS_Brain_Studio_Native_KeepHead.json) — Autonomous Visual Brain Planner + Grounding + Pre-Layer-0 Keep-Head.

---

## Single-GPU Hardware & VRAM Compatibility

MOSS Brain Studio runs out of the box on a **single GPU** (`mode: local`, zero SSH required). Each pipeline stage (Visual Brain → MOSS text encoder → MOSS Paintbrush) automatically releases GPU VRAM before loading the next stage, so peak VRAM equals `max(Brain, Paintbrush)` rather than their sum:

| Hardware Tier | Recommended Mode | Visual Brain (`Qwen3.5-9B`) | MOSS Paintbrush (`5.1B` DiT + Flux2 VAE) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **8 GB Single GPU** *(New in v0.1.1 — RTX 4060 / 3070 / 3060 Ti / 4060 Laptop)* | `mode: local` + `paintbrush_offload: auto` (`brain_quant: auto` or `4bit`) | Hybrid GPU+CPU spill (`<=5.2 GiB` GPU cap + CPU RAM; never forces full-GPU 4bit load) | **Double-buffered layer streaming** (`8 GPU + 34 CPU` layers + VAE offload/tiling + CPU ref-KV spill; **`5.26 GiB` alloc / `7.24 GiB` reserved** at `832×1216`, or `sequential` mode at **`3.58 GiB` alloc / `5.55 GiB` reserved**) | Auto-activates on `<=10 GiB` GPUs (or set `--vram-limit-gib 8.0` / `MOSS_BRAIN_VRAM_LIMIT_GIB=8`). Recommend `>=24–32 GB` system RAM |
| **12–16 GB Single GPU** (e.g. RTX 4060 Ti 16G / 4070 Ti Super / 4080 / 4090 Laptop 16G) | `mode: local` + `brain_quant: 4bit` | ~6.5 GiB VRAM (`bitsandbytes` NF4) or auto GPU+CPU offload (`none`) | Full GPU on 16 GB (`12.4 GiB` alloc) / balanced streaming on 12 GB; ComfyUI Native `Keep-Head` uses 0 extra VRAM | Works out of the box; ComfyUI Manual Keep-Head needs no LLM at all |
| **24 GB+ Single GPU** (e.g. RTX 3090 / 4090 / 5090 / Strix Halo Unified GPU) | `mode: local` + `brain_quant: none` | Full BF16 on GPU (`~18.5 GiB` peak) | Full BF16 resident (`~12.5 GiB` alloc, `~18.1 GiB` ComfyUI peak) | Verified end-to-end 3-turn closed loop (`init-t2i` → `Keep-Head` → `bg_replace`) on a single GPU |
| **Dual-Machine LAN** *(optional)* | `mode: remote_ssh` | Offloaded to second Linux/CUDA/ROCm host (0 local VRAM) | Runs locally on primary ComfyUI GPU | Optional advanced setup for zero local VRAM switching |

> **8 GB GPU Quick Tips**:
> - Standalone CLI auto-detects 8 GB GPUs (`paintbrush_offload: auto`), or you can enforce/test the 8 GB ceiling explicitly with `--vram-limit-gib 8.0` (and `--paintbrush-offload sequential` for `~3.6 GiB` ultra-low VRAM).
> - In ComfyUI, start ComfyUI with `--lowvram` and use the new optional `vram_limit_gib` widget (e.g. `8.0`) on `MOSSBrainDirector`, `MOSSBrainEditPlanner`, and `MOSSBrainStudioBridge` (plus FP8/GGUF MOSS weights if desired); `MOSSBrainRefTokenDropPatch` (`Keep-Head`) already shrinks reference KV cache by ~85% with zero extra VRAM.

---

## Resolution & Sampling Best Practices (MOSS-Image)

- **Official Native Resolution Targets**: Per OpenMOSS `USERGUIDE.md`, MOSS-Image natively supports **1M / 1.5M / 2M** target pixel budgets (multiples of 16, with extrapolation from 0.25M up to 4M / 2K):
  - `16:9` landscape: `1360×768` (~1M), `1680×944` (~1.5M), `1936×1088` / `1920×1088` (~2M)
  - `2:3` portrait: `832×1216` / `832×1248` (~1M), `1024×1536` (~1.5M), `1184×1776` (~2M)
  - `1:1` square: `1024×1024` (~1M), `1248×1248` (~1.5M), `1456×1456` (~2M)
- **Preventing Hand / Anatomy Distortion**:
  1. **Use deterministic ODE samplers (`euler`) — avoid `euler_ancestral`**: MOSS-Image is a Rectified Flow model (`shift=5.0` is already built into ComfyUI's `MOSSImage` loader). Re-injecting noise every step with `euler_a` degrades fine finger geometry.
  2. **Scale steps with resolution (`simple` scheduler)**: Use **30–36 steps** at ~1M and **36–50 steps** at ~2M (`1920×1088`); `steps=20` at 2M under-converges high-frequency hand anatomy.
  3. **Style LoRA CLIP strength**: Set `strength_clip = 0.0` and keep `strength_model` around `0.55–0.65` for community MOSS DiT style LoRAs.
  4. **Built-in Director Guardrails**: `compiler_v2.py` automatically strips hallucinated gesture/interaction boilerplate (`with room for the visible gesture`, `point where they interact`) and blocks scenic elements (`sunset`, `falling leaves`, `晚霞`, `枫叶`) from folding into `with ...` / `wears ...` when your prompt did not ask for a hand action.

---

## Optional Dual-Machine Offload (`remote_ssh`)

If you have a second high-RAM/GPU host (e.g., an AMD Strix Halo / ROCm or Linux CUDA server) and want zero LLM VRAM usage on your primary ComfyUI/render machine:
1. Install `moss-brain-studio` (`pip install -e .`) on the remote host and set `MOSS_BRAIN_QWEN_DIR`, `MOSS_BRAIN_DIRECTOR_LORA`, `MOSS_BRAIN_MOSS_DIR` there.
2. On your primary machine, set `mode: remote_ssh`, `ssh_host: user@host`, and `ssh_key: ~/.ssh/id_ed25519` in `config.local.yaml` (or switch `backend` to `remote_ssh` on the ComfyUI nodes).

---

## Offline Verification & Tests

Run the unit test suite (CPU only, no model weights required):
```bash
pytest -v
```
This verifies:
- `SceneSpec` & `EditPlanV3` schema contracts, identity-write guards, and atomic `SessionLedger` rollback;
- `EditPlanStateV3` op-conditioned token-time `AllowedPaths` grammar constraints;
- `universal_moss_lora.py` 5-family format parsing, exact 3-way fused-QKV splitting, and `0.0` drift unload;
- Automated PII / hardcoded local-path zero-leak audit.

---

## Repository Layout

```text
moss-brain-studio/
├── LICENSE                         # MIT License
├── THIRD_PARTY_LICENSES.md         # Original upstream model licenses notice
├── config.example.yaml             # Local (default) & optional remote_ssh config template
├── moss_brain/
│   ├── contracts/                  # SceneSpec, validators, compiler_v2, EditPlan v3, SessionLedger
│   ├── decoders/                   # Zero-dependency ByteLevel BPE constrained LogitsProcessors
│   ├── brain/                      # Director, EditPlanner, Qwen3.5 grounding, CPU ISNet worker
│   ├── paintbrush/                 # R1216 Pre-Layer-0 ref_drop renderer + universal 5-family LoRA loader
│   └── cli.py                      # `moss-brain` unified CLI
├── comfyui_custom_nodes/
│   └── moss_brain_studio/          # 5 native ComfyUI nodes
├── workflows/                      # 3 ready-to-open ComfyUI workflows
├── tests/                          # Offline unit tests & PII zero-leak audit
└── assets/                         # Metadata-stripped demo images
```
