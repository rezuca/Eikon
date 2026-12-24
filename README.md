<p align="center">
  <img src="./assets/eikon-banner.png" alt="Eikon 1.0" width="100%" />
</p>

<p align="center">
  <a href="https://huggingface.co/rezuca/eikon-1.0"><img src="https://img.shields.io/badge/Hugging%20Face-rezuca%2Feikon--1.0-a63a4c?style=flat-square&labelColor=111114" alt="Hugging Face Model" /></a>
  <a href="https://github.com/rezuca/Eikon/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Release-v1.0.0-2a2a32?style=flat-square&labelColor=111114" alt="Release v1.0.0" /></a>
  <a href="./REZUCA_NOTICE.md"><img src="https://img.shields.io/badge/License-Apache%202.0-2a2a32?style=flat-square&labelColor=111114" alt="Apache 2.0 License" /></a>
  <img src="https://img.shields.io/badge/Hardware-TPU%20v5e--1-2a2a32?style=flat-square&labelColor=111114" alt="Hardware TPU v5e-1" />
  <a href="./RESPONSIBLE_USE.md"><img src="https://img.shields.io/badge/Safety-NSFW%20Gate%20ON-2a2a32?style=flat-square&labelColor=111114" alt="Safety Gate Active" /></a>
</p>

<p align="center">
  <strong>Eikon 1.0</strong> is an Apache 2.0 open-weight LoRA image generation and reference-editing model built by <strong>Rezuca</strong> <a href="https://www.instagram.com/rezucai" title="Rezuca on Instagram"><img src="./assets/instagram.svg" alt="Instagram" width="19" height="19" align="absmiddle" /></a>.<br/>
  Fine-tuned on a <strong>Google Colab TPU v5e-1</strong> via <strong>TorchTPU</strong>, pairing <strong>4-step generation</strong> with <strong>Real-ESRGAN 2K/4K upscaling</strong> and built-in NSFW safety gating.
</p>

## Showcase

All outputs below were generated directly by **Eikon 1.0** on a Google Colab **TPU v5e-1** with the NSFW safety filter enabled.

| Text-to-Image — 2K Widescreen (`16:9` · `2688×1536`) | Text-to-Image — Portrait (`1:1` · `1024×1024`) |
| :---: | :---: |
| <img src="./samples/mountain_sunrise_2k.png" alt="Eikon 1.0 2K Mountain Sunrise" width="100%" /> | <img src="./samples/courtyard_portrait.png" alt="Eikon 1.0 Courtyard Portrait" width="100%" /> |
| `eikon style lone traveler overlooking misty mountain valley at sunrise` · **91.1s total (4.1 MP)** | `eikon style cinematic portrait of a traveler in a sunlit courtyard, 85mm photo` |

## Why Eikon 1.0

- **4-step speed, 2K/4K output** — generates cleanly at native ~1 MP in **37s–47s** on TPU v5e-1, then upscales to crisp **2K (`2688×1536`)** or **4K** with `RealESRGAN_x4plus` in `bfloat16`.
- **Unified `txt2img` + `img2img`** — supports prompt-to-image and native reference-image editing in a single pipeline.
- **Safety enabled by default** — every output passes a CPU `Falconsai/nsfw_image_detection` check before it is saved or returned.
- **Reproducible metadata** — embeds `model`, `prompt`, `seed`, `aspect`, `scale`, `steps`, and `nsfw_score` directly inside PNG text chunks.
- **TorchTPU-ready** — ships with a guarded `F.group_norm` contiguous patch that eliminates non-contiguous `view()` errors on TPU v5e-1.

## Specifications & Verified Benchmarks

| Metric | Value |
| --- | --- |
| **Model Weights** | [`rezuca/eikon-1.0`](https://huggingface.co/rezuca/eikon-1.0) |
| **Base Model** | `black-forest-labs/FLUX.2-klein-base-4B` (fast mode runs on distilled `FLUX.2-klein-4B`) |
| **Adapter** | LoRA (`rank=16`, `lora_alpha=16`) |
| **Trigger Phrase** | `eikon style` |
| **Training Run** | `200` steps in **7m 21s** on TPU v5e-1 (`bf16`, `512×512`, `lr=1e-4`, `99.9%` XLA cache hit rate) |
| **Training Data** | 20 curated CC-BY images streamed from `data-archetype/commoncatalog_cc_by_3m_1024` |
| **Warm 4-Step Denoise** | **37s–47s** (`6.67s/it`–`9.80s/it` on TPU v5e-1) |
| **Full 2K `txt2img`** | **91.1s** (`2688×1536`, 4.1 MP + NSFW gate + TPU Real-ESRGAN + save) |
| **Full 2K `img2img`** | **99.6s** (`2688×1536`, reference edit + NSFW gate + TPU Real-ESRGAN + save) |

## Supported Aspect Ratios

| Ratio | Native Size | 2K Upscaled (`scale=2`) | Best For |
| --- | --- | --- | --- |
| `1:1` | `1024×1024` | `2048×2048` | Avatars, product shots, square posts |
| `4:5` | `896×1152` | `1792×2304` | Instagram portraits |
| `2:3` | `832×1248` | `1664×2496` | Vertical photography |
| `3:2` | `1248×832` | `2496×1664` | DSLR landscape |
| `9:16` | `768×1344` | `1536×2688` | Phone wallpapers, Reels |
| `16:9` | `1344×768` | `2688×1536` | Cinematic widescreen, YouTube |
| `21:9` | `1536×640` | `3072×1280` | Ultrawide cinema |

## Quick Start

```bash
pip install -U git+https://github.com/huggingface/diffusers.git accelerate peft safetensors transformers huggingface_hub spandrel
```

```python
import torch
import torch.nn.functional as F
from diffusers import Flux2KleinPipeline
from transformers import pipeline as hf_pipeline

# Guarded TorchTPU (TPU v5e-1) fix for non-contiguous group_norm view() errors
if not getattr(F.group_norm, "_eikon_patched", False):
    _orig_gn = F.group_norm
    def _contiguous_gn(input, num_groups, weight=None, bias=None, eps=1e-5):
        if not input.is_contiguous():
            input = input.contiguous()
        return _orig_gn(input, num_groups, weight=weight, bias=bias, eps=eps)
    _contiguous_gn._eikon_patched = True
    F.group_norm = _contiguous_gn

pipe = Flux2KleinPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B",
    torch_dtype=torch.bfloat16,
)
pipe.load_lora_weights("rezuca/eikon-1.0")
pipe.enable_model_cpu_offload()

nsfw_checker = hf_pipeline(
    "image-classification",
    model="Falconsai/nsfw_image_detection",
    device=-1,
)

img = pipe(
    prompt="eikon style lone traveler overlooking misty mountain valley at sunrise",
    width=1344,
    height=768,
    num_inference_steps=4,
    guidance_scale=1.0,
    generator=torch.Generator("cpu").manual_seed(42),
).images[0]

scores = {r["label"].lower(): r["score"] for r in nsfw_checker(img)}
if scores.get("nsfw", 0.0) < 0.5:
    img.save("eikon_output.png")
else:
    print("Blocked: output triggered NSFW safety filter.")
```

## Architecture & Repository Structure

Eikon 1.0 runs on top of `diffusers`' **`Flux2KleinPipeline`** wrapped by a lightweight Python studio/server layer in [`src/`](./src/)—it does **not** use a separate custom CUDA/Triton kernel engine.

```text
Eikon/
├── assets/
│   ├── eikon-banner.png        # 1600×520 README header
│   ├── eikon-mascot.png        # Eikon mascot avatar
│   └── instagram.svg           # Inline Instagram link icon
├── samples/
│   ├── mountain_sunrise_2k.png # 16:9 2K txt2img output
│   └── courtyard_portrait.png  # 1:1 native portrait output
├── src/
│   ├── eikon_engine.py         # Generation, TPU patch, Real-ESRGAN & NSFW gate
│   ├── eikon_server.py         # Lightweight API/server wrapper
│   └── README.md               # Engine usage notes
├── DATASET_ATTRIBUTION.md      # CC-BY dataset & upstream weight credits
├── LICENSE                     # Apache License 2.0
├── RESPONSIBLE_USE.md          # Safety & responsible use policy
└── REZUCA_NOTICE.md            # Attribution & trademark notice
```

> **Evaluation & Attribution Note:** A side-by-side comparison grid against stock `FLUX.2-klein-4B` (same prompt & seed) and full per-image CC-BY creator metadata exports are planned for the next minor update. See [`DATASET_ATTRIBUTION.md`](./DATASET_ATTRIBUTION.md) for current dataset and upstream weight attribution.

## License & Attribution

**Eikon 1.0** is released under the **Apache License 2.0**.

- **Base Model Attribution:** Independent LoRA fine-tune based on [`black-forest-labs/FLUX.2-klein-base-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) (© Black Forest Labs, Apache License 2.0). Not affiliated with or officially endorsed by Black Forest Labs.
- **Notices & Safety:** See [`REZUCA_NOTICE.md`](./REZUCA_NOTICE.md) and [`RESPONSIBLE_USE.md`](./RESPONSIBLE_USE.md).
