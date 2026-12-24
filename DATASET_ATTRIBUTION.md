# Dataset Attribution

**Eikon 1.0** (`rezuca/eikon-1.0`) was fine-tuned as a LoRA adapter (`rank=16`, `lora_alpha=16`, `200` steps at `512×512`) on **20 images** streamed from the public Creative Commons Attribution dataset below:

- **Source Dataset:** [`data-archetype/commoncatalog_cc_by_3m_1024`](https://huggingface.co/datasets/data-archetype/commoncatalog_cc_by_3m_1024)
- **License Family:** Creative Commons Attribution (CC-BY)
- **Preprocessing:** Streamed directly into `/content/drive/MyDrive/eikon_1_0/dataset_512` and resized to `512×512` for LoRA DreamBooth-style fine-tuning on Google Colab TPU v5e-1 (`bf16`).
- **Modifications:** Standard image resizing/cropping and LoRA weight adaptation; no personal user photos or private datasets were used.

## Per-Image Creator Credits

Individual photo creator names, original source URLs, and specific CC-BY license versions (`CC BY 2.0` / `3.0` / `4.0`) from the streamed 20-image subset were not exported into this repository during the initial `v1.0.0` training run.

Before redistributing the training subset itself (or citing specific sample images for commercial audits), record the exact `author`, `url`, and `license` fields from the dataset metadata into a table below.

| # | Local File | Creator / Author | Source URL | License |
| --- | --- | --- | --- | --- |
| 1–20 | `dataset_512/*` | *Pending export from `commoncatalog_cc_by_3m_1024` metadata* | [`data-archetype/commoncatalog_cc_by_3m_1024`](https://huggingface.co/datasets/data-archetype/commoncatalog_cc_by_3m_1024) | CC-BY |

## Upstream Model & Auxiliary Weights

- **Base Model (Training):** [`black-forest-labs/FLUX.2-klein-base-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) — Apache License 2.0 (© Black Forest Labs)
- **Distilled Inference Model:** [`black-forest-labs/FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) — Apache License 2.0 (© Black Forest Labs)
- **Upscaler:** [`amd/realesrgan-x4plus`](https://huggingface.co/amd/realesrgan-x4plus) (`RealESRGAN_x4plus.pth`) — BSD 3-Clause
- **Safety Classifier:** [`Falconsai/nsfw_image_detection`](https://huggingface.co/Falconsai/nsfw_image_detection) — run locally on CPU prior to saving/returning outputs
