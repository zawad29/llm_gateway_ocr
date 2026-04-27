# OCR Extraction Microservice — Production Plan

## Overview

A standalone FastAPI microservice that accepts an image and a client-supplied JSON
schema, preprocesses the image, runs inference through Gemma 4 E4B-it via vLLM, and
returns strictly-typed structured JSON. Completely schema-agnostic — the client defines
what fields to extract on every request.

---

## Hardware Context (read before touching model config)

**Target GPU: NVIDIA 8–12 GB VRAM (RTX 3060 / 4070)**

Gemma 4 E4B-it at bfloat16 needs ~10–12 GB VRAM. This is the absolute ceiling on an
8 GB card and tight on a 12 GB card once CUDA context overhead (~0.5 GB) and KV cache
are included.

**Primary config (12 GB card):**
- `dtype = float16` (slightly less memory than bfloat16)
- `gpu_memory_utilization = 0.92`
- `max_model_len = 4096` (limits KV cache footprint)

**Fallback config (8 GB card or OOM on 12 GB):**
- Switch model to `google/gemma-4-E2B-it`
- Same everything else — E2B fits in ~5 GB with headroom

Both configs are controlled via environment variables (see `config.py`). No code changes
needed to switch — just change the env var.

---

## Technology Stack

| Layer | Choice |
|---|---|
| Framework | FastAPI + Uvicorn |
| Inference engine | vLLM ≥ 0.6.0 (AsyncLLMEngine) |
| Model | `google/gemma-4-E4B-it` (or E2B via env var) |
| Structured output | vLLM `GuidedDecodingParams(json=schema)` |
| Image processing | OpenCV (headless) + Pillow |
| Config | `python-dotenv` + environment variables |
| Response models | Pydantic v2 |

---

## Project Structure

```
ocr-microservice/
├── plan.md
├── requirements.txt
├── .env.example              ← document all env vars here
├── run.py                    ← entry point: python run.py
└── app/
    ├── __init__.py
    ├── main.py               ← FastAPI app, lifespan, /extract, /health
    ├── config.py             ← settings loaded from env vars
    ├── engine.py             ← vLLM engine singleton + semaphore
    ├── validators.py         ← schema validation logic
    ├── image_utils.py        ← upload handling + preprocessing pipeline
    ├── inference.py          ← prompt construction + vLLM call + logprobs
    └── models.py             ← Pydantic request/response models
```

---

## Detailed Task List for Claude Code

---

### Task 1 — `requirements.txt` and `.env.example`

**`requirements.txt`:**
```
fastapi==0.115.0
uvicorn[standard]==0.30.6
python-multipart==0.0.9
vllm>=0.6.0
opencv-python-headless==4.10.0.84
Pillow==10.4.0
numpy==1.26.4
python-dotenv==1.0.1
pydantic==2.7.0
```

> Note: vLLM pulls in torch automatically. Do NOT add torch manually —
> it will conflict with vLLM's pinned CUDA-specific torch wheel.

**`.env.example`:**
```
# Model — change to google/gemma-4-E2B-it if 8GB VRAM card
MODEL_ID=google/gemma-4-E4B-it

# GPU memory fraction for vLLM (lower if OOM)
GPU_MEMORY_UTILIZATION=0.92

# Max context length — limits KV cache size (keep at 4096 for 8-12GB)
MAX_MODEL_LEN=4096

# Max tokens the model can generate per request
MAX_NEW_TOKENS=512

# Server
HOST=127.0.0.1
PORT=8100
```

**`run.py`:**
```python
import uvicorn
from app.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=False   # Never reload in production — vLLM engine won't survive it
    )
```

---

### Task 2 — `app/config.py`

Use `pydantic-settings` pattern (or simple dotenv load) to read all env vars into a
typed `Settings` object. Expose a module-level `settings` singleton.

```python
from pydantic import Field
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    MODEL_ID: str = "google/gemma-4-E4B-it"
    GPU_MEMORY_UTILIZATION: float = 0.92
    MAX_MODEL_LEN: int = 4096
    MAX_NEW_TOKENS: int = 512
    HOST: str = "127.0.0.1"
    PORT: int = 8100

    class Config:
        env_file = ".env"

settings = Settings()
```

Add `pydantic-settings==2.2.1` to `requirements.txt`.

---

### Task 3 — `app/models.py`

Define all Pydantic models used across the service.

```python
from pydantic import BaseModel
from typing import Any

class ExtractionResponse(BaseModel):
    status: str                        # "success" | "error"
    data: dict[str, Any]              # dynamic — matches client schema
    confidence_score: float            # 0.0 – 1.0
    metadata: dict[str, Any]          # processing_time_ms, model_id, image_size

class ErrorResponse(BaseModel):
    status: str = "error"
    detail: str
    code: str                          # e.g. "SCHEMA_INVALID", "IMAGE_ERROR", "INFERENCE_ERROR"
```

---

### Task 4 — `app/validators.py`

Function signature:
```python
def validate_client_schema(schema_str: str) -> dict:
    """
    Parse and validate a client-supplied JSON schema string.
    Raises HTTPException 400 with descriptive message on any violation.
    Returns the parsed schema dict on success.
    """
```

Validation rules — implement in this order, fail fast:

1. **Parse:** `json.loads(schema_str)` — raise `400` with `code="SCHEMA_PARSE_ERROR"` on
   `json.JSONDecodeError`

2. **Root type:** Schema must be `{"type": "object", "properties": {...}}`. Raise `400`
   if `schema.get("type") != "object"` or `"properties"` key is missing.

3. **Breadth limit:** `len(schema["properties"]) > 15` → raise `400` with message
   `"Schema exceeds maximum of 15 properties (got N)"`

4. **Depth limit:** For each value in `schema["properties"].values()`, if
   `prop.get("type") == "object"` or `"properties" in prop` → raise `400` with message
   `"Nested objects are not allowed. Schema must be flat (max 1 level deep)."`

5. **Type required:** For each property, if `"type"` key is missing → raise `400` with
   message `"Property '{name}' is missing a 'type' declaration."`

6. **Allowed types:** Each property `type` must be one of:
   `["string", "number", "integer", "boolean", "null"]`. Raise `400` if not.

Return the validated dict.

---

### Task 5 — `app/image_utils.py`

#### `handle_upload(file: UploadFile) -> Image.Image`

```python
async def handle_upload(file: UploadFile) -> Image.Image:
```

- Read all bytes: `contents = await file.read()`
- Check `file.content_type` — accept `image/jpeg`, `image/png`, `image/webp`
- Reject anything else with `HTTPException(415, detail="Unsupported file type. Accepted: JPEG, PNG, WEBP", code="UNSUPPORTED_FILE_TYPE")`
- Decode: `Image.open(io.BytesIO(contents)).convert("RGB")`
- Raise `400` with `code="IMAGE_DECODE_ERROR"` if PIL fails

#### `preprocess_for_ocr(image: Image.Image) -> tuple[Image.Image, str]`

Returns `(preprocessed_pil_image, base64_string)`.

The preprocessed PIL image is passed directly to vLLM (not the base64).
The base64 string is stored in metadata for debugging only.

Pipeline (apply in this exact order):

```python
def preprocess_for_ocr(image: Image.Image) -> tuple[Image.Image, str]:
```

1. **Convert to numpy BGR** for OpenCV:
   `img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)`

2. **Upscale if small:** If `min(h, w) < 1000`:
   `img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)`

3. **Grayscale:**
   `gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`

4. **CLAHE contrast enhancement:**
   ```python
   clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
   gray = clahe.apply(gray)
   ```

5. **Denoise:**
   `gray = cv2.fastNlMeansDenoising(gray, h=10)`

6. **Deskew:**
   ```python
   def _deskew(gray: np.ndarray) -> np.ndarray:
       edges = cv2.Canny(gray, 50, 150, apertureSize=3)
       lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100,
                               minLineLength=100, maxLineGap=10)
       if lines is None:
           return gray
       angles = []
       for line in lines:
           x1, y1, x2, y2 = line[0]
           if x2 != x1:
               angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
               if abs(angle) < 15:
                   angles.append(angle)
       if not angles:
           return gray
       median_angle = float(np.median(angles))
       if abs(median_angle) < 0.5:
           return gray
       h, w = gray.shape
       M = cv2.getRotationMatrix2D((w // 2, h // 2), median_angle, 1.0)
       return cv2.warpAffine(gray, M, (w, h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
   gray = _deskew(gray)
   ```

7. **Convert back to RGB PIL** (vLLM expects PIL RGB, not grayscale):
   `result = Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))`

8. **Base64 encode for metadata:**
   ```python
   buf = io.BytesIO()
   result.save(buf, format="PNG")
   b64 = base64.b64encode(buf.getvalue()).decode()
   ```

9. Return `(result, b64)`

---

### Task 6 — `app/engine.py`

The vLLM engine is expensive to initialize (~30–120 seconds). It must be a singleton
loaded once at startup and reused across all requests.

A `asyncio.Semaphore(1)` serializes GPU inference — vLLM handles one generation at a
time on a single GPU. Without this, concurrent requests corrupt each other's output.

```python
import asyncio
from vllm import AsyncLLMEngine, AsyncEngineArgs
from app.config import settings

_engine: AsyncLLMEngine | None = None
_inference_semaphore = asyncio.Semaphore(1)

async def init_engine() -> None:
    """Call once at FastAPI startup. Blocks until model is loaded."""
    global _engine
    engine_args = AsyncEngineArgs(
        model=settings.MODEL_ID,
        dtype="float16",                                    # float16 saves ~5% vs bfloat16
        gpu_memory_utilization=settings.GPU_MEMORY_UTILIZATION,
        max_model_len=settings.MAX_MODEL_LEN,
        trust_remote_code=False,
        enforce_eager=False,                                # CUDA graph capture for speed
        disable_log_requests=True,                         # reduce log noise
    )
    _engine = AsyncLLMEngine.from_engine_args(engine_args)

def get_engine() -> AsyncLLMEngine:
    if _engine is None:
        raise RuntimeError("Engine not initialized. Call init_engine() at startup.")
    return _engine

def get_semaphore() -> asyncio.Semaphore:
    return _inference_semaphore
```

---

### Task 7 — `app/inference.py`

#### Prompt construction

Gemma 4 instruction-tuned models use the following chat template format. Use the
processor's `apply_chat_template` if available, otherwise construct manually:

```
<bos><start_of_turn>user
{image_token}

You are a precise document data extraction engine. Extract information from the document image above.

Return ONLY a valid JSON object matching this exact schema:
{schema_json}

Rules:
- Extract text EXACTLY as it appears. Do not correct spelling or transliterate.
- For Bengali text, preserve the original Unicode characters.
- If a field cannot be found in the document, use null.
- Return no explanation, no markdown, no code fences — only the raw JSON object.
<end_of_turn>
<start_of_turn>model
```

The image token for Gemma 4 is `<image>` (single token, not a placeholder string).
vLLM handles image injection when `multi_modal_data` is provided alongside the prompt.

#### `extract_document_data` function

```python
import uuid
from vllm import SamplingParams
from vllm.sampling_params import GuidedDecodingParams
from app.engine import get_engine, get_semaphore
from app.config import settings

async def extract_document_data(
    image: "Image.Image",
    target_schema: dict,
) -> tuple[dict, float]:
    """
    Run VLM inference with guided JSON decoding.
    Returns (parsed_data_dict, confidence_score_0_to_1).
    """
    engine = get_engine()
    semaphore = get_semaphore()

    # 1. Build prompt string
    schema_json = json.dumps(target_schema, ensure_ascii=False, indent=2)
    prompt = _build_prompt(schema_json)   # see prompt template above

    # 2. Configure guided decoding — forces output to match schema
    guided_params = GuidedDecodingParams(json=target_schema)

    # 3. Sampling params
    sampling_params = SamplingParams(
        temperature=0.0,               # greedy — no randomness for extraction
        max_tokens=settings.MAX_NEW_TOKENS,
        guided_decoding=guided_params,
        logprobs=1,                    # 1 logprob per token (top-1 is enough)
    )

    # 4. Build multimodal input
    inputs = {
        "prompt": prompt,
        "multi_modal_data": {"image": image},
    }

    # 5. Serialize GPU access
    request_id = str(uuid.uuid4())
    async with semaphore:
        output = None
        async for result in engine.generate(inputs, sampling_params, request_id):
            output = result   # stream until done, keep last

    if output is None or not output.outputs:
        raise RuntimeError("vLLM returned no output")

    generated = output.outputs[0]

    # 6. Compute confidence from logprobs
    #    logprobs is list[dict[token_id, Logprob]] — one dict per generated token
    #    Each Logprob has a .logprob (float, negative). Mean → exp → 0-1 range.
    confidence = _compute_confidence(generated.logprobs)

    # 7. Parse the JSON output — guided decoding guarantees valid JSON structure
    #    but parse anyway to get a dict
    try:
        data = json.loads(generated.text)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"vLLM output failed JSON parse despite guided decoding: {e}")

    return data, confidence


def _compute_confidence(logprobs) -> float:
    """
    Convert per-token logprobs to a single 0-1 confidence score.
    Formula: exp(mean(logprob values)) — geometric mean of per-token probabilities.
    Returns 0.0 if logprobs are unavailable.
    """
    if not logprobs:
        return 0.0
    scores = []
    for token_logprob_dict in logprobs:
        if token_logprob_dict:
            # Each dict maps token_id -> Logprob object
            top_logprob = next(iter(token_logprob_dict.values()))
            scores.append(top_logprob.logprob)
    if not scores:
        return 0.0
    import math
    return round(math.exp(sum(scores) / len(scores)), 4)
```

---

### Task 8 — `app/main.py`

#### Lifespan (startup / shutdown)

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup — blocks until vLLM engine and model weights are loaded
    await init_engine()
    yield
    # Shutdown — nothing needed; Python GC handles engine cleanup

app = FastAPI(title="OCR Extraction Microservice", lifespan=lifespan)
```

#### `GET /health`

Returns immediately — does NOT wait for model. Callers should poll this and check
`model_ready` before sending extraction requests.

```python
@app.get("/health")
async def health():
    from app.engine import _engine
    return {
        "status": "ok",
        "model_ready": _engine is not None,
        "model_id": settings.MODEL_ID,
    }
```

Spring Boot / .NET callers: poll `GET /health` at startup with a retry loop (max 3
minutes, 5-second intervals) until `model_ready == true` before routing any user
requests to this service.

#### `POST /extract`

```python
from fastapi import UploadFile, Form, HTTPException
import time

@app.post("/extract", response_model=ExtractionResponse)
async def extract(
    file: UploadFile,
    schema_str: str = Form(...),
):
    t_start = time.perf_counter()
    try:
        # Step 1 — validate schema
        target_schema = validate_client_schema(schema_str)

        # Step 2 — load and preprocess image
        raw_image = await handle_upload(file)
        processed_image, debug_b64 = preprocess_for_ocr(raw_image)

        # Step 3 — run inference
        data, confidence = await extract_document_data(processed_image, target_schema)

        processing_ms = round((time.perf_counter() - t_start) * 1000, 1)

        return ExtractionResponse(
            status="success",
            data=data,
            confidence_score=confidence,
            metadata={
                "processing_time_ms": processing_ms,
                "model_id": settings.MODEL_ID,
                "image_size": f"{raw_image.width}x{raw_image.height}",
            }
        )

    except HTTPException:
        raise   # re-raise 400/415 etc. as-is

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

---

### Task 9 — README.md

Write a README covering:

**System requirements:**
- Python 3.11+
- NVIDIA GPU: 8 GB VRAM minimum (E2B), 12 GB for E4B
- CUDA 12.1+ with cuDNN
- NVIDIA driver ≥ 525

**Setup:**
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Copy and edit env file
cp .env.example .env
# Edit MODEL_ID, GPU_MEMORY_UTILIZATION if needed

python run.py
# First run downloads model weights (~8–10 GB for E4B, ~4 GB for E2B)
# Startup takes 60–120 seconds — poll /health until model_ready: true
```

**Calling the service (from Spring Boot / .NET):**

The service accepts `multipart/form-data` with two fields:
- `file` — image bytes (JPEG / PNG / WEBP)
- `schema_str` — JSON string of the extraction schema

Example curl:
```bash
curl -X POST http://localhost:8100/extract \
  -F "file=@nid.jpg" \
  -F 'schema_str={"type":"object","properties":{"name_en":{"type":"string"},"name_bn":{"type":"string"},"dob":{"type":"string"},"nid_no":{"type":"string"},"fathers_name":{"type":"string"},"mothers_name":{"type":"string"}}}'
```

Example response:
```json
{
  "status": "success",
  "data": {
    "name_en": "Md. Karim Hossain",
    "name_bn": "মোঃ করিম হোসেন",
    "dob": "01/01/1990",
    "nid_no": "1234567890",
    "fathers_name": "Md. Rahim Hossain",
    "mothers_name": "Fatema Begum"
  },
  "confidence_score": 0.9312,
  "metadata": {
    "processing_time_ms": 2840,
    "model_id": "google/gemma-4-E4B-it",
    "image_size": "600x380"
  }
}
```

**If you get OOM errors:**
1. Lower `GPU_MEMORY_UTILIZATION` to `0.85` in `.env`
2. Lower `MAX_MODEL_LEN` to `2048`
3. If still OOM, switch `MODEL_ID` to `google/gemma-4-E2B-it`

---

## Implementation Order for Claude Code

Implement in this exact order — each file depends on the ones before it:

1. Task 1 — `requirements.txt`, `.env.example`, `run.py`
2. Task 2 — `app/config.py`
3. Task 3 — `app/models.py`
4. Task 4 — `app/validators.py`
5. Task 5 — `app/image_utils.py`
6. Task 6 — `app/engine.py`
7. Task 7 — `app/inference.py`
8. Task 8 — `app/main.py`
9. Task 9 — `README.md`

---

## Key Corrections from the Original Draft

These issues were fixed in this plan — Claude Code must NOT revert to the original:

| Original draft | Corrected in this plan |
|---|---|
| Model ID `Gemma 4:E4B` (Ollama format) | `google/gemma-4-E4B-it` (HuggingFace ID) |
| `AsyncLLMEngine` init pattern (old API) | `AsyncLLMEngine.from_engine_args(AsyncEngineArgs(...))` |
| No semaphore — concurrent requests | `asyncio.Semaphore(1)` serializes GPU access |
| `logprobs` → confidence (no formula) | `exp(mean(logprobs))` — explicit formula implemented |
| No `/health` endpoint | `GET /health` with `model_ready` flag |
| `@app.on_event("startup")` (deprecated) | FastAPI `lifespan` context manager |
| No VRAM guidance | Explicit float16 + gpu_memory_utilization config |
| `guided_json` as parameter name | `GuidedDecodingParams(json=schema)` correct vLLM 0.6+ API |
| `allowed types` not specified in validator | Explicit allowlist: string, number, integer, boolean, null |

---

## Notes for Claude Code

- The `vllm` package takes several minutes to install and compile CUDA kernels on first
  run. This is normal.
- `enforce_eager=False` enables CUDA graph capture which speeds up repeated inference
  significantly. Only set to `True` for debugging OOM issues.
- `temperature=0.0` (greedy decoding) is mandatory for extraction — any temperature
  above 0 introduces randomness that degrades field accuracy.
- The semaphore means this service handles ONE image at a time. At ~2–5 seconds per
  image on a mid-range GPU this is acceptable for occasional use. If throughput needs
  to scale, vLLM's continuous batching handles this automatically — remove the semaphore
  and let vLLM batch requests internally.
- Model weights are cached in `~/.cache/huggingface/` after first download. Subsequent
  startups load from disk (~15–30 seconds).
- Never set `reload=True` in uvicorn for this service. vLLM's engine cannot survive a
  Python module reload and will corrupt GPU state.
