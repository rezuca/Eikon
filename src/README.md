# Eikon Engine — Fast Runner for Eikon 1.0

Lightweight inference suite for **Eikon 1.0** (`FLUX.2 [klein] 4B` + your LoRA), built to run fast on **Google Colab TPU v5e-1 (TorchTPU)**, **NVIDIA GPUs (T4/L4/A100)**, **Apple Silicon (MPS)**, and **CPU**.

## What's Inside

- `eikon_engine.py` — Core engine & CLI:
  - Auto-selects `tpu` (`bfloat16`), `cuda` (`bf16`/`fp16`), `mps`, or `cpu`
  - Baked-in TorchTPU Tier-3 disk cache + `F.group_norm` contiguous patch
  - **Fast mode** (`FLUX.2-klein-4B`, 4 steps, CFG `1.0`) and **Quality mode** (`FLUX.2-klein-base-4B`, 28 steps, CFG `3.5`)
  - Permanent LoRA fusion (`fuse_lora()` + `unload_lora_weights()`) to drop per-step adapter math
  - Optional static-shape `torch.compile` hot path (`--compile`)
  - Built-in CPU NSFW safety gate (`Falconsai/nsfw_image_detection`) before saving or returning images
- `eikon_server.py` — FastAPI backend + mobile-first dark UI (`GET /`, `GET /health`, `POST /generate`)

## Quick Start in Google Colab

```bash
!pip -q install fastapi uvicorn pydantic
!python3 eikon_engine.py \
  --prompt "eikon style cinematic portrait in soft rain, 85mm photo" \
  --mode fast \
  --lora "/content/drive/MyDrive/eikon_1_0/lora_out" \
  --out "/content/drive/MyDrive/eikon_1_0/fast_out.png"
```

### Run the Web UI / API Server

```bash
EIKON_MODE=fast EIKON_LORA_PATH=/content/drive/MyDrive/eikon_1_0/lora_out python3 eikon_server.py
```

Environment variables:
- `EIKON_MODE`: `fast` (4 steps, default) or `quality` (28 steps)
- `EIKON_LORA_PATH`: path to your saved LoRA directory
- `EIKON_FUSE_LORA`: `1` (default) or `0`
- `EIKON_COMPILE`: `1` to enable static-shape `torch.compile`, `0` (default)
- `EIKON_CPU_OFFLOAD`: `1` (default) for 16 GB cards, `0` to keep resident on larger GPUs
- `EIKON_NSFW_THRESHOLD`: `0.5` (lower to `0.3` for stricter filtering)

## License

Apache License 2.0. Built on `black-forest-labs/FLUX.2-klein-4B` / `FLUX.2-klein-base-4B` (© Black Forest Labs, Apache 2.0). Not affiliated with or endorsed by Black Forest Labs.
