# Eikon 1.0

**Eikon 1.0** is an Apache 2.0 open-weight LoRA image generation and editing model by **Rezuca (Rishad Alam)**, fine-tuned on a **Google Colab TPU v5e-1** (16 GiB HBM, native `bfloat16`) via **TorchTPU**.

> **Weights:** Download from [`rezuca/eikon-1.0`](https://huggingface.co/rezuca/eikon-1.0) on Hugging Face.
> **Attribution:** Independent LoRA fine-tune based on [`black-forest-labs/FLUX.2-klein-base-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) (© Black Forest Labs, Apache License 2.0). Not affiliated with or endorsed by Black Forest Labs.

## Model Details
- **Version:** Eikon 1.0 (`v1.0.0`)
- **Base Model:** `black-forest-labs/FLUX.2-klein-base-4B` (also runs on distilled `FLUX.2-klein-4B` for 4-step mode)
- **Adapter:** LoRA (`rank=16`, `lora_alpha=16`)
- **Trigger Phrase:** `eikon style`
- **Training:** 200 steps in **7m 21s** on TPU v5e-1 (`bf16`, `512×512`, `lr=1e-4`, 99.9% XLA cache hit rate)
- **Verified 2K Output:** `2688×1536` (4.1 MP) in **91.1s** (`txt2img`) / **99.6s** (`img2img`) with TPU Real-ESRGAN upscaling + NSFW check + PNG metadata
- **License:** Apache 2.0 — see `REZUCA_NOTICE.md` and `RESPONSIBLE_USE.md`

## Quick Start
```python
import torch, torch.nn.functional as F
from diffusers import Flux2KleinPipeline
from transformers import pipeline as hf_pipeline

if not getattr(F.group_norm, "_eikon_patched", False):
    _orig_gn = F.group_norm
    def _contiguous_gn(input, num_groups, weight=None, bias=None, eps=1e-5):
        if not input.is_contiguous():
            input = input.contiguous()
        return _orig_gn(input, num_groups, weight=weight, bias=bias, eps=eps)
    _contiguous_gn._eikon_patched = True
    F.group_norm = _contiguous_gn

pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-4B", torch_dtype=torch.bfloat16)
pipe.load_lora_weights("rezuca/eikon-1.0")
pipe.enable_model_cpu_offload()

nsfw_checker = hf_pipeline("image-classification", model="Falconsai/nsfw_image_detection", device=-1)
img = pipe(
    prompt="eikon style lone traveler overlooking misty mountain valley at sunrise",
    width=1344, height=768, num_inference_steps=4, guidance_scale=1.0,
    generator=torch.Generator("cpu").manual_seed(42),
).images[0]

scores = {r["label"].lower(): r["score"] for r in nsfw_checker(img)}
if scores.get("nsfw", 0.0) < 0.5:
    img.save("eikon_output.png")

