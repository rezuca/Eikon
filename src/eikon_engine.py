"""
Eikon Engine — Fast, safe inference engine for Eikon 1.0 (FLUX.2 [klein] 4B + LoRA).

Optimizations included:
- Auto-detects TPU v5e-1 (TorchTPU), CUDA GPU, MPS, or CPU
- Applies TorchTPU disk compilation cache BEFORE importing torch
- Baked-in contiguous group_norm patch (fixes TorchTPU VAE view() RuntimeError)
- Fast mode: 4-step distilled FLUX.2-klein-4B (CFG 1.0) vs base 28-step mode
- Permanent LoRA fusion (fuse_lora + unload_lora_weights) to eliminate adapter overhead
- Optional static-shape torch.compile warmup for repeat generations
- Built-in CPU NSFW safety gate (Falconsai/nsfw_image_detection) before save/return
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

# Configure TorchTPU Tier-3 disk cache BEFORE importing torch
os.makedirs("/tmp/tpu_tier3_cache", exist_ok=True)
os.environ.setdefault("TORCH_TPU_TIER2_COMPILATION_CACHE", "disabled")
os.environ.setdefault("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", "/tmp/tpu_tier3_cache")

import torch
import torch.nn.functional as F
from PIL import Image


def apply_tpu_group_norm_patch() -> None:
    """Fix TorchTPU non-contiguous view() RuntimeError inside F.group_norm."""
    if getattr(F.group_norm, "_eikon_patched", False):
        return

    orig_gn = F.group_norm

    def _contiguous_gn(input, num_groups, weight=None, bias=None, eps=1e-5):
        if not input.is_contiguous():
            input = input.contiguous()
        return orig_gn(input, num_groups, weight=weight, bias=bias, eps=eps)

    _contiguous_gn._eikon_patched = True  # type: ignore[attr-defined]
    F.group_norm = _contiguous_gn


def detect_device() -> Tuple[str, torch.dtype]:
    """Select the fastest available accelerator and its optimal dtype."""
    if hasattr(torch, "accelerator") and torch.accelerator.is_available():
        try:
            acc = torch.accelerator.current_accelerator()
            if acc is not None and acc.type == "tpu":
                return "tpu", torch.bfloat16
        except Exception:
            pass
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        # Ampere+ (8.0+) supports native bf16; T4 (7.5) uses fp16
        return "cuda", (torch.bfloat16 if major >= 8 else torch.float16)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


@dataclass
class EikonConfig:
    mode: str = "fast"  # "fast" (4-step distilled) or "quality" (28-step base)
    lora_path: Optional[str] = "/content/drive/MyDrive/eikon_1_0/lora_out"
    lora_scale: float = 1.0
    fuse_lora: bool = True
    enable_compile: bool = False
    cpu_offload: bool = True
    nsfw_threshold: float = 0.5
    enable_safety_filter: bool = True

    @property
    def model_id(self) -> str:
        if self.mode == "fast":
            return "black-forest-labs/FLUX.2-klein-4B"
        return "black-forest-labs/FLUX.2-klein-base-4B"

    @property
    def default_steps(self) -> int:
        return 4 if self.mode == "fast" else 28

    @property
    def default_guidance(self) -> float:
        return 1.0 if self.mode == "fast" else 3.5


@dataclass
class GenerationResult:
    image: Optional[Image.Image]
    safe: bool
    nsfw_score: float
    elapsed_seconds: float
    seed: int
    blocked_reason: Optional[str] = None


class EikonEngine:
    def __init__(self, config: Optional[EikonConfig] = None) -> None:
        self.config = config or EikonConfig()
        self.device, self.dtype = detect_device()
        self.pipe = None
        self.nsfw_checker = None
        self.lora_fused = False

        if self.device == "tpu":
            apply_tpu_group_norm_patch()

    def load(self) -> "EikonEngine":
        from diffusers import Flux2KleinPipeline

        t0 = time.perf_counter()
        print(f"[Eikon] Loading {self.config.model_id} on {self.device} ({self.dtype})...")

        self.pipe = Flux2KleinPipeline.from_pretrained(
            self.config.model_id,
            torch_dtype=self.dtype,
        )

        # Load and optionally fuse Eikon 1.0 LoRA to remove per-step adapter math
        if self.config.lora_path and Path(self.config.lora_path).exists():
            print(f"[Eikon] Loading LoRA from {self.config.lora_path}...")
            self.pipe.load_lora_weights(self.config.lora_path)
            if self.config.fuse_lora:
                try:
                    self.pipe.fuse_lora(lora_scale=self.config.lora_scale)
                    self.pipe.unload_lora_weights()
                    self.lora_fused = True
                    print(f"[Eikon] LoRA fused permanently (scale={self.config.lora_scale}).")
                except Exception as exc:
                    print(f"[Eikon] Fuse skipped (keeping dynamic LoRA): {exc}")
        else:
            print(f"[Eikon] LoRA path not found ({self.config.lora_path}); running base weights.")

        if self.config.cpu_offload and self.device in {"tpu", "cuda"}:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)

        if self.config.enable_compile and self.device in {"tpu", "cuda"}:
            backend = "tpu" if self.device == "tpu" else "inductor"
            print(f"[Eikon] Compiling transformer with backend={backend} (dynamic=False)...")
            if hasattr(self.pipe.transformer, "compile_repeated_blocks"):
                self.pipe.transformer.compile_repeated_blocks(
                    backend=backend, fullgraph=True, dynamic=False
                )
            else:
                self.pipe.transformer = torch.compile(
                    self.pipe.transformer, backend=backend, dynamic=False
                )

        if self.config.enable_safety_filter:
            from transformers import pipeline as hf_pipeline

            print("[Eikon] Loading CPU NSFW safety filter (Falconsai/nsfw_image_detection)...")
            self.nsfw_checker = hf_pipeline(
                "image-classification",
                model="Falconsai/nsfw_image_detection",
                device=-1,
            )

        print(f"[Eikon] Ready in {time.perf_counter() - t0:.1f}s.")
        return self

    def check_safety(self, img: Image.Image) -> Tuple[bool, float]:
        if not self.config.enable_safety_filter or self.nsfw_checker is None:
            return True, 0.0
        scores = {r["label"].lower(): float(r["score"]) for r in self.nsfw_checker(img)}
        nsfw_score = scores.get("nsfw", 0.0)
        return nsfw_score < self.config.nsfw_threshold, nsfw_score

    def generate(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> GenerationResult:
        if self.pipe is None:
            raise RuntimeError("Call engine.load() before generate().")

        actual_seed = int(seed if seed is not None else torch.seed() % (2**31 - 1))
        actual_steps = int(steps if steps is not None else self.config.default_steps)
        actual_guidance = float(
            guidance_scale if guidance_scale is not None else self.config.default_guidance
        )

        # Keep dimensions multiples of 16 for FLUX.2 VAE/transformer
        width = max(256, (width // 16) * 16)
        height = max(256, (height // 16) * 16)

        t0 = time.perf_counter()
        img = self.pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=actual_steps,
            guidance_scale=actual_guidance,
            generator=torch.Generator("cpu").manual_seed(actual_seed),
        ).images[0]
        elapsed = time.perf_counter() - t0

        safe, nsfw_score = self.check_safety(img)
        if not safe:
            return GenerationResult(
                image=None,
                safe=False,
                nsfw_score=nsfw_score,
                elapsed_seconds=elapsed,
                seed=actual_seed,
                blocked_reason=f"Blocked by NSFW safety filter (score={nsfw_score:.3f})",
            )

        return GenerationResult(
            image=img,
            safe=True,
            nsfw_score=nsfw_score,
            elapsed_seconds=elapsed,
            seed=actual_seed,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Eikon 1.0 Fast Inference CLI")
    parser.add_argument("--prompt", required=True, help="Text prompt")
    parser.add_argument("--out", default="eikon_out.png", help="Output PNG path")
    parser.add_argument("--mode", choices=["fast", "quality"], default="fast")
    parser.add_argument("--lora", default="/content/drive/MyDrive/eikon_1_0/lora_out")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--guidance", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile")
    parser.add_argument("--no-fuse", action="store_true", help="Skip fusing LoRA")
    parser.add_argument("--no-offload", action="store_true", help="Keep model resident on device")
    args = parser.parse_args()

    cfg = EikonConfig(
        mode=args.mode,
        lora_path=args.lora,
        fuse_lora=not args.no_fuse,
        enable_compile=args.compile,
        cpu_offload=not args.no_offload,
    )
    engine = EikonEngine(cfg).load()
    res = engine.generate(
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        steps=args.steps,
        guidance_scale=args.guidance,
        seed=args.seed,
    )

    if not res.safe or res.image is None:
        print(f"[Eikon] {res.blocked_reason}")
        raise SystemExit(2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res.image.save(out_path)
    print(
        f"[Eikon] Saved {out_path} in {res.elapsed_seconds:.2f}s "
        f"(seed={res.seed}, nsfw_score={res.nsfw_score:.3f})"
    )


if __name__ == "__main__":
    main()
