# Third-Party Models & Licenses Notice

**MOSS Brain Studio** source code and our self-trained `director_dpo_v2_2` LoRA adapter weights are released under the **MIT License** (see [`LICENSE`](./LICENSE)).

This repository does **not** bundle or redistribute any third-party model weights. Every external model referenced or loaded by this software remains strictly governed by its own original license and terms of use:

| Component | Upstream Project / Model | Original License | Usage in MOSS Brain Studio |
| :--- | :--- | :--- | :--- |
| Visual Brain & Text Encoder Base | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Original upstream Qwen license (Apache-2.0 / see model card) | Stage 1/2 VLM planning & grounding; base model for `director_dpo_v2_2` LoRA |
| Diffusion Paintbrush Base | [OpenMOSS/MOSS-Image-SFT](https://github.com/OpenMOSS/MOSS-Image) | Original upstream OpenMOSS license (see upstream repository) | Base DiT transformer, frozen text encoder, and scheduler |
| Image VAE | Flux.2 VAE (`AutoencoderKLFlux2`) | Original upstream VAE license | Image latent encoding / decoding |
| Reference-Conditioned Edit LoRA | [Chenkin-x/Moss-Image-Edit](https://github.com/Chenkin-x/Moss-Image-Edit) (`E1_chinoll`) | Original upstream author license | Reference-conditioned editing LoRA used with Pre-Layer-0 Ref Token Drop |
| Anime Foreground Segmentation | [skytnt/anime-seg](https://huggingface.co/skytnt/anime-seg) (`isnetis.onnx`) | Apache-2.0 | On-demand CPU foreground/background matting for `bg_replace` |
| Community MOSS Style/Character LoRAs | User-supplied third-party LoRAs | Each respective author's original license | Dynamically loaded at runtime via `universal_moss_lora.py` or ComfyUI `LoraLoader` |

Users are responsible for reviewing and complying with the respective licenses of any third-party models they download and use with this software.
