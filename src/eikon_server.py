"""
Eikon Server — FastAPI + Mobile-First Web UI for Eikon 1.0.

Run:
    pip install fastapi uvicorn python-multipart
    python3 eikon_server.py
"""

from __future__ import annotations

import base64
import io
import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from eikon_engine import EikonConfig, EikonEngine

cfg = EikonConfig(
    mode=os.getenv("EIKON_MODE", "fast"),
    lora_path=os.getenv("EIKON_LORA_PATH", "/content/drive/MyDrive/eikon_1_0/lora_out"),
    fuse_lora=os.getenv("EIKON_FUSE_LORA", "1") == "1",
    enable_compile=os.getenv("EIKON_COMPILE", "0") == "1",
    cpu_offload=os.getenv("EIKON_CPU_OFFLOAD", "1") == "1",
    nsfw_threshold=float(os.getenv("EIKON_NSFW_THRESHOLD", "0.5")),
)

engine = EikonEngine(cfg)
app = FastAPI(title="Eikon 1.0 Engine", version="1.0.0")


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000)
    width: int = Field(default=1024, ge=256, le=1536)
    height: int = Field(default=1024, ge=256, le=1536)
    steps: Optional[int] = Field(default=None, ge=1, le=50)
    guidance_scale: Optional[float] = Field(default=None, ge=0.0, le=15.0)
    seed: Optional[int] = None
    response_format: str = Field(default="json")  # "json" or "png"


@app.on_event("startup")
def _startup() -> None:
    engine.load()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "Eikon 1.0",
        "base_model": cfg.model_id,
        "mode": cfg.mode,
        "device": engine.device,
        "dtype": str(engine.dtype),
        "lora_fused": engine.lora_fused,
        "safety_filter": cfg.enable_safety_filter,
        "default_steps": cfg.default_steps,
    }


@app.post("/generate")
def generate(req: GenerateRequest):
    res = engine.generate(
        prompt=req.prompt,
        width=req.width,
        height=req.height,
        steps=req.steps,
        guidance_scale=req.guidance_scale,
        seed=req.seed,
    )
    if not res.safe or res.image is None:
        raise HTTPException(
            status_code=422,
            detail=res.blocked_reason or "Image blocked by NSFW safety filter.",
        )

    buf = io.BytesIO()
    res.image.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    if req.response_format == "png":
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Eikon-Time": f"{res.elapsed_seconds:.3f}",
                "X-Eikon-Seed": str(res.seed),
            },
        )

    b64 = base64.b64encode(png_bytes).decode("ascii")
    return JSONResponse(
        {
            "image_base64": b64,
            "elapsed_seconds": round(res.elapsed_seconds, 3),
            "seed": res.seed,
            "nsfw_score": round(res.nsfw_score, 4),
            "mode": cfg.mode,
            "device": engine.device,
        }
    )


UI_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Eikon 1.0 Engine</title>
<style>
  :root {
    --bg: #0b0b0e;
    --card: rgba(20, 20, 26, 0.88);
    --line: rgba(255, 255, 255, 0.09);
    --text: #f4f4f6;
    --muted: #9a9aa6;
    --accent: #e62243;
    --accent-soft: rgba(230, 34, 67, 0.16);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, system-ui, -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    background-image:
      linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px);
    background-size: 28px 28px;
    min-height: 100vh;
    padding: 18px 14px 40px;
  }
  .wrap { max-width: 680px; margin: 0 auto; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 16px;
  }
  h1 { font-size: 1.25rem; margin: 0; letter-spacing: 0.02em; }
  h1 span { color: var(--accent); }
  .pill {
    font-size: 0.72rem; padding: 4px 10px; border-radius: 999px;
    background: var(--accent-soft); border: 1px solid rgba(230,34,67,0.35);
    color: #ff94a5;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 14px;
    backdrop-filter: blur(12px);
    margin-bottom: 14px;
  }
  textarea {
    width: 100%; min-height: 86px; resize: vertical;
    background: #101016; color: var(--text);
    border: 1px solid var(--line); border-radius: 12px;
    padding: 12px; font: inherit; font-size: 0.95rem;
    outline: none;
  }
  textarea:focus { border-color: var(--accent); }
  .row {
    display: grid; grid-template-columns: repeat(3, 1fr);
    gap: 8px; margin-top: 10px;
  }
  label { display: block; font-size: 0.72rem; color: var(--muted); margin-bottom: 4px; }
  select, input {
    width: 100%; background: #101016; color: var(--text);
    border: 1px solid var(--line); border-radius: 10px;
    padding: 9px 10px; font: inherit; font-size: 0.85rem;
  }
  button {
    width: 100%; margin-top: 12px; padding: 12px;
    border: 0; border-radius: 12px;
    background: var(--accent); color: #fff;
    font: inherit; font-weight: 600; font-size: 0.95rem;
    cursor: pointer;
  }
  button:disabled { opacity: 0.55; cursor: wait; }
  .meta {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 0.78rem; color: var(--muted); margin-bottom: 8px;
  }
  .output img {
    width: 100%; display: block; border-radius: 12px;
    border: 1px solid var(--line);
  }
  .dl {
    display: inline-block; margin-top: 10px; color: #ff8ea0;
    text-decoration: none; font-size: 0.85rem;
  }
  .err { color: #ff6b81; font-size: 0.85rem; margin-top: 8px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>EIKON <span>1.0</span></h1>
    <span class="pill" id="statusPill">Loading…</span>
  </header>

  <div class="card">
    <textarea id="prompt" placeholder="eikon style cinematic portrait of a traveler in a sunlit courtyard, 85mm photo"></textarea>
    <div class="row">
      <div>
        <label for="size">Size</label>
        <select id="size">
          <option value="512x512">512×512 (fastest)</option>
          <option value="768x768">768×768</option>
          <option value="1024x1024" selected>1024×1024</option>
        </select>
      </div>
      <div>
        <label for="steps">Steps</label>
        <input id="steps" type="number" min="1" max="50" placeholder="auto" />
      </div>
      <div>
        <label for="seed">Seed</label>
        <input id="seed" type="number" placeholder="random" />
      </div>
    </div>
    <button id="genBtn">Generate Image</button>
    <div class="err" id="err"></div>
  </div>

  <div class="card output" id="outCard" style="display:none;">
    <div class="meta">
      <span id="metaInfo">Ready</span>
      <span>NSFW filter active</span>
    </div>
    <img id="preview" alt="Generated output" />
    <a class="dl" id="dlLink" download="eikon_1_0.png">Download PNG</a>
  </div>
</div>

<script>
const statusPill = document.getElementById("statusPill");
const genBtn = document.getElementById("genBtn");
const errEl = document.getElementById("err");
const outCard = document.getElementById("outCard");
const preview = document.getElementById("preview");
const metaInfo = document.getElementById("metaInfo");
const dlLink = document.getElementById("dlLink");

fetch("/health").then(r => r.json()).then(d => {
  statusPill.textContent = `${d.device.toUpperCase()} · ${d.mode} · ${d.default_steps} steps`;
}).catch(() => { statusPill.textContent = "offline"; });

genBtn.addEventListener("click", async () => {
  const prompt = document.getElementById("prompt").value.trim();
  if (!prompt) { errEl.textContent = "Enter a prompt first."; return; }
  const [width, height] = document.getElementById("size").value.split("x").map(Number);
  const stepsRaw = document.getElementById("steps").value.trim();
  const seedRaw = document.getElementById("seed").value.trim();

  errEl.textContent = "";
  genBtn.disabled = true;
  genBtn.textContent = "Generating…";

  try {
    const res = await fetch("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt,
        width,
        height,
        steps: stepsRaw ? Number(stepsRaw) : null,
        seed: seedRaw ? Number(seedRaw) : null,
        response_format: "json",
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Generation failed");
    const src = `data:image/png;base64,${data.image_base64}`;
    preview.src = src;
    dlLink.href = src;
    metaInfo.textContent = `${data.elapsed_seconds}s · seed ${data.seed}`;
    outCard.style.display = "block";
  } catch (e) {
    errEl.textContent = e.message;
  } finally {
    genBtn.disabled = false;
    genBtn.textContent = "Generate Image";
  }
});
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return UI_HTML


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "eikon_server:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
