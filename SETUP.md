# vLLM OCR Service — Setup Instructions

Standalone FastAPI microservice exposing `POST /extract` (schema-agnostic
document extraction) and `GET /health`. Forked from the `ocr-poc` comparison
harness; only the vLLM/Gemma 4 path is kept.

Target hardware: 6 GB NVIDIA GPU (RTX 4050) — the defaults below use vLLM's
on-the-fly 4-bit `bitsandbytes` quantization to fit Gemma 4 E4B-it.

---


Final layout after the next steps:

```
vllm-ocr-service/
├── SETUP.md                  ← this file
├── plan.md                   ← reference (already copied)
├── .env.example              ← already copied
├── .env                      ← Step 5 (cp from .env.example)
├── requirements.txt          ← Step 2
├── app.py                    ← Step 2
├── run.py                    ← Step 2
└── vllm_pipeline/            ← already copied
    ├── __init__.py
    ├── config.py
    ├── engine.py             ← Step 3 edit
    ├── api.py                ← Step 4 edit
    └── image_utils.py        ← Step 4 add
```

---

## Step 2 — Create three new files

### `requirements.txt`

```
fastapi==0.136.1
uvicorn[standard]>=0.46
python-multipart>=0.0.26
vllm==0.19.1
bitsandbytes>=0.49
Pillow>=12.2.0
opencv-python-headless>=4.13
numpy>=2.2,<2.3
python-dotenv>=1.2
pydantic>=2.7
pydantic-settings==2.14.0
```

> Do not pin `torch` — vLLM ships its own CUDA-matched torch wheel.

### `app.py`

```python
"""Standalone vLLM OCR microservice.

Exposes POST /extract (multipart file + schema_str) and GET /health.
The vLLM engine is loaded once at startup via the FastAPI lifespan and
shared across requests, serialised by an asyncio semaphore.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from vllm_pipeline import init_engine, router as vllm_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Blocks until model weights are downloaded + bnb quantised.
    # First run pulls several GB; subsequent starts load from
    # ~/.cache/huggingface/ in 15-30s.
    await init_engine()
    yield


app = FastAPI(title="vLLM OCR Extraction Service", lifespan=lifespan)
app.include_router(vllm_router)
```

### `run.py`

```python
import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8100")),
        reload=False,  # vLLM engine cannot survive a uvicorn module reload
    )
```

---

## Step 3 — Edit `vllm_pipeline/engine.py`

Remove the cross-import to `ollama_engine` (which doesn't exist in this
service) and inline a generic, schema-agnostic system prompt.

**Find** (around lines 44–48):

```python
# Reused verbatim from ollama_engine so the comparison stays apples-to-apples
# (same instructions, different model/runtime). Lazily imported to avoid
# coupling module load order.
def _system_prompt() -> str:
    from ollama_engine import _OLLAMA_SYSTEM_PROMPT
    return _OLLAMA_SYSTEM_PROMPT
```

**Replace with:**

```python
_SYSTEM_PROMPT = (
    "You are a precise document data extraction engine. "
    "Extract information from the document image above. "
    "Copy every value EXACTLY as printed on the document, character for "
    "character. Do NOT translate, transliterate, romanize, or convert "
    "between scripts. If a value is printed in a non-Latin script (e.g. "
    "Bengali, Arabic, Devanagari), the output MUST remain in that script. "
    "If a field is not clearly visible in the document, use an empty string. "
    "Return only the JSON object — no commentary, markdown, or code fences."
)


def _system_prompt() -> str:
    return _SYSTEM_PROMPT
```

You can also delete the `NID_SCHEMA` constant and the `run_vllm` convenience
wrapper at the bottom of the file — neither is needed in the standalone
service. Optional: leaving them in is harmless (they just go unused).

---

## Step 4 — Replace preprocessing in `vllm_pipeline/api.py`

The copied `api.py` imports `preprocessing.preprocess_image` from
`ocr-poc` (NID-tuned, 1600×1008 quad-warp). That module is **not** in this
folder, so the import will fail. Replace it with a generic preprocessing
pipeline per [plan.md](plan.md) Task 5.

### 4a — Add `vllm_pipeline/image_utils.py`

```python
"""Generic OCR preprocessing for arbitrary document images.

Pipeline (in order): upscale-if-small, grayscale, CLAHE contrast, denoise,
Hough-line deskew, back to RGB. No card-specific assumptions.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def preprocess_for_ocr(image: Image.Image) -> Image.Image:
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    h, w = img.shape[:2]
    if min(h, w) < 1000:
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gray = cv2.fastNlMeansDenoising(gray, h=10)
    gray = _deskew(gray)

    return Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))


def _deskew(gray: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=100,
        minLineLength=100, maxLineGap=10,
    )
    if lines is None:
        return gray

    angles: list[float] = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 != x1:
            angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if abs(angle) < 15:
                angles.append(angle)
    if not angles:
        return gray

    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.5:
        return gray

    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), median_angle, 1.0)
    return cv2.warpAffine(
        gray, M, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
    )
```

### 4b — Edit `vllm_pipeline/api.py`

In the `extract` route, **find this block** (it currently writes to a temp
dir, calls `preprocessing.preprocess_image` from ocr-poc, and reads the
result back):

```python
    # Reuse the existing NID-tuned preprocessor. It writes a *_preprocessed.png
    # next to the input — for the API path we don't want that side-effect, so
    # we feed the raw bytes through a simpler wrapper: write to a temp path,
    # preprocess, then load the result back.
    import os
    import tempfile
    from preprocessing import preprocess_image

    tmp_dir = tempfile.mkdtemp(prefix="vllm_extract_")
    try:
        in_path = os.path.join(tmp_dir, "in.png")
        raw_image.save(in_path, format="PNG")
        try:
            _, processed_path = preprocess_image(in_path)
            with Image.open(processed_path) as p:
                processed_image = p.convert("RGB")
        except Exception:
            # Preprocessor failure → fall back to the original RGB image
            processed_image = raw_image
    finally:
        # Best-effort cleanup; ignore if files are still open on Windows etc.
        try:
            for f in os.listdir(tmp_dir):
                os.remove(os.path.join(tmp_dir, f))
            os.rmdir(tmp_dir)
        except OSError:
            pass
```

**Replace with:**

```python
    from .image_utils import preprocess_for_ocr

    try:
        processed_image = preprocess_for_ocr(raw_image)
    except Exception:
        processed_image = raw_image
```

---

## Step 5 — Set up the venv and install

The project's parent folder already has a venv at `/home/dsi/lged/.venv`
with vLLM/torch/etc. installed. You can either:

**Option A — share the parent venv** (fastest, no re-download):

```bash
cd /home/dsi/lged/vllm-ocr-service
ln -s /home/dsi/lged/.venv .venv
```

**Option B — fresh venv** (clean isolation, ~5 GB download for torch+vllm):

```bash
cd /home/dsi/lged/vllm-ocr-service
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

Either way, copy the env template and adjust:

```bash
cp .env.example .env
# Verify MODEL_ID — if google/gemma-4-E4B-it 404s on HuggingFace,
# try google/gemma-3n-E4B-it (the E2B/E4B family is currently gemma-3n).
```

---

## Step 6 — Run and verify

```bash
.venv/bin/python run.py
```

First run downloads weights + runs bnb 4-bit quantization at load (60–180 s
on a 4050). Watch the log until you see vLLM's "Application startup complete".

In another terminal:

```bash
# Liveness — returns immediately
curl http://localhost:8100/health
# {"status":"ok","model_ready":true,"model_id":"google/gemma-4-E4B-it"}

# Extraction — sample NID schema
curl -X POST http://localhost:8100/extract \
  -F "file=@/path/to/nid.jpg" \
  -F 'schema_str={"type":"object","properties":{"name_en":{"type":"string"},"name_bn":{"type":"string"},"dob":{"type":"string"},"nid_number":{"type":"string"}}}'
```

Expected response:

```json
{
  "status": "success",
  "data": {
    "name_en": "Md. Karim Hossain",
    "name_bn": "মোঃ করিম হোসেন",
    "dob": "01/01/1990",
    "nid_number": "1234567890"
  },
  "confidence_score": 0.93,
  "metadata": {
    "processing_time_ms": 2840.0,
    "model_id": "google/gemma-4-E4B-it",
    "image_size": "600x380"
  }
}
```

---

## Step 7 — Smoke-test schema validation (optional)

The validator rejects malformed schemas with HTTP 400:

```bash
# Nested object → 400
curl -X POST http://localhost:8100/extract \
  -F "file=@nid.jpg" \
  -F 'schema_str={"type":"object","properties":{"a":{"type":"object","properties":{}}}}'

# Disallowed type → 400
curl -X POST http://localhost:8100/extract \
  -F "file=@nid.jpg" \
  -F 'schema_str={"type":"object","properties":{"a":{"type":"date"}}}'

# >15 properties → 400
# (build a 16-property schema and POST it)
```

---

## Troubleshooting

**OOM at engine init.** Lower `GPU_MEMORY_UTILIZATION` (e.g. 0.82) and/or
`MAX_MODEL_LEN` (e.g. 1536) in `.env`. As a last resort set
`KV_CACHE_DTYPE=fp8` (Ada/Hopper only).

**Model ID 404 on HuggingFace.** Swap `MODEL_ID` to
`google/gemma-3n-E4B-it` — same family, different repo namespace.

**`from preprocessing import preprocess_image` ImportError.** Step 4 wasn't
applied — the api.py still references the ocr-poc module.

**`from ollama_engine import _OLLAMA_SYSTEM_PROMPT` ImportError.** Step 3
wasn't applied.

**`reload=True` corrupts the engine.** Don't enable uvicorn reload; vLLM's
GPU state cannot survive a Python module re-execution.

**First-call latency is high.** vLLM compiles CUDA graphs on the first few
inferences (`enforce_eager=False`). Steady-state is 2–5 s per image on a
4050 with E4B-bnb4.

---

## What's intentionally NOT here

- Surya OCR, Ollama, the comparison harness, the preprocessing-lab — those
  stay in `ocr-poc` for benchmarking.
- The hardcoded NID schema and `run_vllm()` wrapper — the standalone
  service is schema-agnostic. Clients pass `schema_str` on every request.
- HTML templates / static UI — this is a JSON API.
