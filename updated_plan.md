# LLM API Gateway — Plan

## Overview

A FastAPI application that acts as a **thin, extensible API gateway** between client
services and any OpenAI-compatible LLM inference backend (Ollama locally, vLLM in
production). The gateway handles image preprocessing, prompt construction, schema
validation, logging, and response shaping. It knows nothing about how the LLM is
served — it only speaks the OpenAI API protocol.

OCR is the first feature. New features are added by dropping in a new router file and
a new service class — nothing else changes.

---

## Core Design Principles

1. **Gateway, not engine** — the gateway never loads a model. It calls an external
   OpenAI-compatible HTTP endpoint. Swapping Ollama for vLLM is two env var changes.

2. **One router, one service per feature** — `routers/ocr.py` handles HTTP concerns.
   `services/ocr_service.py` holds all business logic. Routers are thin.

3. **Single LLM client** — one `AsyncOpenAI` instance, created at startup, shared
   across all routers via dependency injection. All features share the same client.

4. **Structured output via JSON mode** — the gateway instructs the LLM to return
   JSON matching the client-supplied schema using `response_format` or prompt-level
   JSON instructions. No guided decoding needed — that's the inference engine's concern.

5. **Consistent response envelope** — every endpoint returns the same outer shape.
   Features only differ in the `data` field.

---

## Backend Switching (the whole point)

```
Local dev  →  Ollama running on localhost
              LLM_BASE_URL=http://localhost:11434/v1
              LLM_MODEL=gemma4:e4b  (or whatever is pulled in Ollama)

Production →  vLLM running on localhost or another internal host
              LLM_BASE_URL=http://localhost:8100/v1
              LLM_MODEL=google/gemma-4-E4B-it

Any other  →  Any OpenAI-compatible server (LMStudio, llama.cpp server, etc.)
              Just change the two env vars — zero code changes
```

The `AsyncOpenAI(base_url=..., api_key="none")` call in `llm_client.py` is the only
place these values are used. The rest of the codebase is completely backend-agnostic.

---

## Project Structure

```
llm-gateway/
├── plan.md
├── requirements.txt
├── .env.example
├── .env                          ← local overrides (git-ignored)
├── run.py                        ← entry point: python run.py
└── app/
    ├── __init__.py
    ├── main.py                   ← FastAPI app, router registration, middleware mount
    ├── config.py                 ← all settings from env vars
    ├── dependencies.py           ← FastAPI dependency functions (get_llm_client, etc.)
    ├── llm_client.py             ← AsyncOpenAI singleton, initialized at startup
    ├── middleware/
    │   ├── __init__.py
    │   └── logging_middleware.py ← ASGI middleware: logs every request + LLM timing
    ├── routers/
    │   ├── __init__.py
    │   ├── health.py             ← GET /health
    │   └── ocr.py                ← POST /api/v1/ocr/extract
    ├── services/
    │   ├── __init__.py
    │   ├── image_utils.py        ← shared image preprocessing (OpenCV + Pillow)
    │   └── ocr_service.py        ← orchestrates preprocess → prompt → LLM → parse
    ├── validators/
    │   ├── __init__.py
    │   └── schema_validator.py   ← validates client-supplied JSON schema
    └── models/
        ├── __init__.py
        ├── common.py             ← shared response envelope + error models
        └── ocr_models.py         ← OCR-specific request/response Pydantic models
```

### How to add a new feature (the pattern)

1. Create `app/routers/myfeature.py` — define the endpoint, accept inputs, call service
2. Create `app/services/myfeature_service.py` — business logic, LLM call
3. Create `app/models/myfeature_models.py` — request/response Pydantic models
4. Register in `app/main.py`: `app.include_router(myfeature.router)`
5. Done. No changes to llm_client, middleware, config, or any other file.

---

## Detailed Task List for Claude Code

---

### Task 1 — `requirements.txt`, `.env.example`, `run.py`

**`requirements.txt`:**
```
fastapi==0.136.1
uvicorn[standard]>=0.46
python-multipart>=0.0.26
openai>=1.78.0
opencv-python-headless==4.13.0.92
Pillow==12.2.0
numpy>=2.2,<2.3
python-dotenv>=1.2
pydantic>=2.7
pydantic-settings==2.14.0
```

**`.env.example`:**
```bash
# ── LLM Backend ─────────────────────────────────────────────────
# Local Ollama:
#   LLM_BASE_URL=http://localhost:11434/v1
#   LLM_MODEL=gemma4:e4b
#
# Production vLLM:
#   LLM_BASE_URL=http://localhost:8100/v1
#   LLM_MODEL=google/gemma-4-E4B-it

LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=gemma4:e4b

# The OpenAI SDK requires an api_key field even for local backends.
# Set to any non-empty string for Ollama/vLLM (they ignore it).
LLM_API_KEY=none

# LLM generation settings
LLM_TEMPERATURE=0.0
LLM_MAX_TOKENS=1024
LLM_TIMEOUT_SECONDS=120

# ── Gateway server ───────────────────────────────────────────────
HOST=127.0.0.1
PORT=8000

# ── Logging ──────────────────────────────────────────────────────
# DEBUG | INFO | WARNING | ERROR
LOG_LEVEL=INFO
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
        reload=True,    # safe here — gateway holds no GPU state
        log_level=settings.LOG_LEVEL.lower(),
    )
```

---

### Task 2 — `app/config.py`

```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # LLM backend
    LLM_BASE_URL: str = "http://localhost:11434/v1"
    LLM_MODEL: str = "gemma4:e4b"
    LLM_API_KEY: str = "none"
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 1024
    LLM_TIMEOUT_SECONDS: int = 120

    # Server
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()
```

---

### Task 3 — `app/models/common.py`

Every endpoint in the gateway returns this envelope. Features only vary in `data`.

```python
from pydantic import BaseModel
from typing import Any

class SuccessResponse(BaseModel):
    status: str = "success"
    data: Any                        # feature-specific payload
    metadata: dict[str, Any] = {}   # timing, model_id, image_size, etc.

class ErrorDetail(BaseModel):
    code: str          # e.g. "SCHEMA_INVALID", "IMAGE_ERROR", "LLM_TIMEOUT"
    message: str

class ErrorResponse(BaseModel):
    status: str = "error"
    error: ErrorDetail
```

---

### Task 4 — `app/models/ocr_models.py`

```python
from pydantic import BaseModel
from typing import Any

class OcrRequest(BaseModel):
    """
    Not used directly (OCR uses multipart form, not JSON body).
    Kept here to document the logical input shape.
    """
    schema_str: str    # stringified JSON schema

class OcrData(BaseModel):
    extracted_fields: dict[str, Any]   # matches client schema
    confidence_score: float            # 0.0 – 1.0, derived from LLM logprobs if available
    raw_llm_output: str                # the raw text the LLM returned, before JSON parse
```

---

### Task 5 — `app/validators/schema_validator.py`

Same strict rules as before. Implement `validate_client_schema(schema_str: str) -> dict`.

Rules (fail fast, in order):

1. `json.loads(schema_str)` — raise `HTTPException(400, ...)` with
   `code="SCHEMA_PARSE_ERROR"` on `JSONDecodeError`

2. Root must be `{"type": "object"}` with a `"properties"` key —
   `code="SCHEMA_STRUCTURE_ERROR"`

3. Max 15 properties — `code="SCHEMA_TOO_LARGE"`, message includes actual count

4. No nested objects — any property with `"type": "object"` or containing `"properties"`
   raises `code="SCHEMA_NESTED_NOT_ALLOWED"`

5. Every property must declare `"type"` — `code="SCHEMA_MISSING_TYPE"`

6. Allowed types: `string`, `number`, `integer`, `boolean`, `null` only —
   `code="SCHEMA_INVALID_TYPE"`, message includes the property name and invalid type

Return the parsed dict on success.

---

### Task 6 — `app/llm_client.py`

Module-level singleton. Created once, shared via dependency injection.

```python
from openai import AsyncOpenAI
from app.config import settings

_client: AsyncOpenAI | None = None

def init_llm_client() -> None:
    """Call once at FastAPI startup."""
    global _client
    _client = AsyncOpenAI(
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY,
        timeout=settings.LLM_TIMEOUT_SECONDS,
    )

def get_llm_client() -> AsyncOpenAI:
    if _client is None:
        raise RuntimeError("LLM client not initialized.")
    return _client
```

Note: `AsyncOpenAI` does not make any network calls at instantiation time. The
`init_llm_client()` call is essentially free — it only creates the HTTP session.
The first actual network call happens when a request comes in.

---

### Task 7 — `app/dependencies.py`

FastAPI dependency functions used across routers.

```python
from fastapi import Depends
from openai import AsyncOpenAI
from app.llm_client import get_llm_client

def llm_client_dep() -> AsyncOpenAI:
    """Inject the shared LLM client into route handlers."""
    return get_llm_client()
```

This is the only place routers import the LLM client. If the client ever needs to
change (e.g. add retry logic, swap library), only this file changes.

---

### Task 8 — `app/services/image_utils.py`

Shared preprocessing used by the OCR service (and any future feature that handles images).

```python
import base64
import io
import cv2
import numpy as np
from PIL import Image
from fastapi import UploadFile, HTTPException

ACCEPTED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}

async def load_image(file: UploadFile) -> tuple[Image.Image, int]:
    """
    Read upload, validate type, decode to PIL Image.
    Returns (pil_image, size_in_bytes).
    """
    if file.content_type not in ACCEPTED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail={"code": "UNSUPPORTED_FILE_TYPE",
                    "message": f"Accepted types: jpeg, png, webp. Got: {file.content_type}"}
        )
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail={"code": "IMAGE_DECODE_ERROR", "message": str(e)}
        )
    return image, len(contents)


def preprocess(image: Image.Image) -> tuple[Image.Image, str]:
    """
    Apply OCR-optimised preprocessing pipeline.
    Returns (preprocessed_PIL_image, base64_png_data_uri).

    Pipeline:
    1. numpy BGR conversion
    2. Upscale if min dimension < 1000px (2x, INTER_CUBIC)
    3. Grayscale
    4. CLAHE contrast enhancement (clipLimit=2.0, tileGridSize=8x8)
    5. Denoising (fastNlMeansDenoising, h=10)
    6. Deskew (HoughLinesP, correct if |angle| < 15°)
    7. Convert back to RGB PIL
    8. Base64-encode for metadata/debug
    """
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]

    if min(h, w) < 1000:
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    gray = cv2.fastNlMeansDenoising(gray, h=10)

    gray = _deskew(gray)

    result_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    result_pil = Image.fromarray(result_rgb)

    buf = io.BytesIO()
    result_pil.save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    return result_pil, b64


def _deskew(gray: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                             threshold=100, minLineLength=100, maxLineGap=10)
    if lines is None:
        return gray
    angles = [
        np.degrees(np.arctan2(y2 - y1, x2 - x1))
        for x1, y1, x2, y2 in (l[0] for l in lines)
        if (x2 := l[0][2]) != (x1 := l[0][0])
        and abs(np.degrees(np.arctan2(l[0][3] - l[0][1], l[0][2] - l[0][0]))) < 15
    ]
    if not angles or abs(np.median(angles)) < 0.5:
        return gray
    angle = float(np.median(angles))
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h),
                           flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REPLICATE)


def pil_to_base64(image: Image.Image) -> str:
    """Convert a PIL Image to a base64 data URI for embedding in LLM messages."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
```

---

### Task 9 — `app/services/ocr_service.py`

The OCR business logic. The router calls `OcrService.extract()` and gets back an
`OcrData` instance. The service knows nothing about HTTP — no `Request`, no `Response`.

```python
import json
import time
from openai import AsyncOpenAI
from app.config import settings
from app.models.ocr_models import OcrData
from app.services.image_utils import preprocess, pil_to_base64
from PIL import Image

SYSTEM_PROMPT = """You are a precise document data extraction engine.
Extract information exactly as it appears in the document image.
Do not correct spelling, transliterate, or infer missing data.
For Bengali text, preserve the original Unicode characters exactly.
If a field cannot be found in the document, use null for its value.
Return ONLY a valid JSON object. No explanation, no markdown, no code fences."""


class OcrService:
    def __init__(self, client: AsyncOpenAI):
        self._client = client

    async def extract(
        self,
        image: Image.Image,
        target_schema: dict,
    ) -> tuple[OcrData, dict]:
        """
        Preprocess image, call LLM, parse result.
        Returns (OcrData, timing_metadata_dict).
        """
        t_total = time.perf_counter()

        # 1. Preprocess
        t0 = time.perf_counter()
        processed_image, _ = preprocess(image)
        preprocess_ms = round((time.perf_counter() - t0) * 1000, 1)

        # 2. Build message with image + schema-aware prompt
        image_b64 = pil_to_base64(processed_image)
        schema_json = json.dumps(target_schema, ensure_ascii=False, indent=2)

        user_prompt = (
            f"Extract data from the document image above.\n\n"
            f"Return a JSON object matching this exact schema:\n{schema_json}\n\n"
            f"Return only the raw JSON object."
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": image_b64},
                    },
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]

        # 3. Call LLM
        t0 = time.perf_counter()
        response = await self._client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=messages,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
            # JSON mode — tells the model to return valid JSON
            # Works on Ollama and vLLM. Falls back gracefully if not supported.
            response_format={"type": "json_object"},
        )
        llm_ms = round((time.perf_counter() - t0) * 1000, 1)

        raw_output = response.choices[0].message.content or ""

        # 4. Parse JSON — the model was instructed to return JSON only
        try:
            extracted = json.loads(raw_output)
        except json.JSONDecodeError:
            # Fallback: try to find a JSON object inside the raw output
            import re
            match = re.search(r'\{.*\}', raw_output, re.DOTALL)
            extracted = json.loads(match.group(0)) if match else {}

        # 5. Confidence — use logprobs if backend provides them, else None
        confidence = self._compute_confidence(response)

        total_ms = round((time.perf_counter() - t_total) * 1000, 1)

        metadata = {
            "preprocess_time_ms": preprocess_ms,
            "llm_time_ms": llm_ms,
            "total_time_ms": total_ms,
            "model": settings.LLM_MODEL,
            "llm_base_url": settings.LLM_BASE_URL,
            "prompt_tokens": response.usage.prompt_tokens if response.usage else None,
            "completion_tokens": response.usage.completion_tokens if response.usage else None,
        }

        return OcrData(
            extracted_fields=extracted,
            confidence_score=confidence,
            raw_llm_output=raw_output,
        ), metadata

    @staticmethod
    def _compute_confidence(response) -> float:
        """
        Derive a 0-1 confidence score from logprobs if the backend returns them.
        Falls back to 0.0 if not available (Ollama does not return logprobs by default).
        Formula: exp(mean(logprob values)) — geometric mean of per-token probabilities.
        """
        import math
        try:
            logprobs = response.choices[0].logprobs
            if not logprobs or not logprobs.content:
                return 0.0
            scores = [t.logprob for t in logprobs.content if t.logprob is not None]
            if not scores:
                return 0.0
            return round(math.exp(sum(scores) / len(scores)), 4)
        except Exception:
            return 0.0
```

---

### Task 10 — `app/routers/health.py`

```python
from fastapi import APIRouter
from app.config import settings
from app.llm_client import get_llm_client

router = APIRouter(tags=["health"])

@router.get("/health")
async def health():
    """
    Returns gateway config. Does NOT ping the LLM backend —
    the gateway is stateless and ready immediately on startup.
    """
    return {
        "status": "ok",
        "gateway": "llm-api-gateway",
        "llm_base_url": settings.LLM_BASE_URL,
        "llm_model": settings.LLM_MODEL,
        "client_ready": get_llm_client() is not None,
    }
```

---

### Task 11 — `app/routers/ocr.py`

The router is thin — it handles only HTTP mechanics. All logic lives in `OcrService`.

```python
from fastapi import APIRouter, UploadFile, File, Form, Depends
from openai import AsyncOpenAI
from app.dependencies import llm_client_dep
from app.validators.schema_validator import validate_client_schema
from app.services.image_utils import load_image
from app.services.ocr_service import OcrService
from app.models.common import SuccessResponse

router = APIRouter(prefix="/api/v1/ocr", tags=["ocr"])


@router.post("/extract", response_model=SuccessResponse)
async def extract(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, WEBP)"),
    schema_str: str = Form(..., description="JSON schema defining fields to extract"),
    client: AsyncOpenAI = Depends(llm_client_dep),
):
    """
    Extract structured data from a document image.

    - **file**: The document image
    - **schema_str**: A flat JSON Schema object defining the fields to extract.
      Example:
      ```json
      {
        "type": "object",
        "properties": {
          "name_en":      {"type": "string"},
          "name_bn":      {"type": "string"},
          "dob":          {"type": "string"},
          "nid_no":       {"type": "string"},
          "fathers_name": {"type": "string"},
          "mothers_name": {"type": "string"}
        }
      }
      ```
    """
    # 1. Validate schema
    target_schema = validate_client_schema(schema_str)

    # 2. Load image
    image, size_bytes = await load_image(file)

    # 3. Run service
    service = OcrService(client)
    ocr_data, timing = await service.extract(image, target_schema)

    # 4. Return envelope
    return SuccessResponse(
        data=ocr_data.model_dump(),
        metadata={
            **timing,
            "filename": file.filename,
            "image_size_bytes": size_bytes,
            "image_dimensions": f"{image.width}x{image.height}",
        },
    )
```

---

### Task 12 — `app/middleware/logging_middleware.py`

ASGI middleware that logs every request/response with timing. Uses Python stdlib
`logging` — no external logging library required.

```python
import logging
import time
import uuid
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from app.config import settings

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger("gateway")


class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())[:8]
        t_start = time.perf_counter()

        # Log incoming request
        content_length = request.headers.get("content-length", "?")
        logger.info(
            f"[{request_id}] → {request.method} {request.url.path} "
            f"| content-length: {content_length}b"
        )

        # Process request
        try:
            response = await call_next(request)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)
            logger.error(
                f"[{request_id}] ✗ UNHANDLED EXCEPTION "
                f"| {elapsed_ms}ms | {type(exc).__name__}: {exc}"
            )
            raise

        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)
        status = response.status_code
        level = logging.INFO if status < 400 else logging.WARNING if status < 500 else logging.ERROR
        logger.log(
            level,
            f"[{request_id}] ← {status} | {elapsed_ms}ms | {request.url.path}"
        )

        # Attach request ID to response headers for tracing
        response.headers["X-Request-ID"] = request_id
        return response
```

Additionally, add a logger in `ocr_service.py` that logs the LLM call specifically:

```python
# Inside OcrService.extract(), before the LLM call:
logger.info(f"LLM call → model={settings.LLM_MODEL} | schema_keys={list(target_schema['properties'].keys())}")

# After the LLM call:
logger.info(f"LLM call ← {llm_ms}ms | tokens: {response.usage.prompt_tokens}p + {response.usage.completion_tokens}c")
```

---

### Task 13 — `app/main.py`

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from app.config import settings
from app.llm_client import init_llm_client
from app.middleware.logging_middleware import LoggingMiddleware
from app.routers import health, ocr


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup — initialize LLM client (instantaneous, no network call)
    init_llm_client()
    yield
    # Shutdown — nothing to clean up (no GPU state, no persistent connections)


app = FastAPI(
    title="LLM API Gateway",
    description="Extensible API gateway for OpenAI-compatible LLM backends.",
    version="1.0.0",
    lifespan=lifespan,
)

# ── Middleware ──────────────────────────────────────────────────
app.add_middleware(LoggingMiddleware)

# ── Routers ────────────────────────────────────────────────────
app.include_router(health.router)
app.include_router(ocr.router)
# Add new feature routers here:
# app.include_router(myfeature.router)

# ── Global exception handler ───────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "error": {
                "code": "INTERNAL_ERROR",
                "message": str(exc),
            }
        }
    )
```

---

### Task 14 — `README.md`

Include the following sections:

**What this is**
A FastAPI gateway that sits between your application and any OpenAI-compatible LLM
backend. It does not run any models — it routes requests to an external inference server.

**Prerequisites**
- Python 3.11+
- A running OpenAI-compatible backend:
  - Local: `ollama serve` with `ollama pull gemma4:e4b`
  - Production: vLLM running separately

**Setup**
```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env: set LLM_BASE_URL and LLM_MODEL for your environment

python run.py
# Gateway starts immediately — no model loading
```

**Switching backends (the key feature)**
```bash
# Local (Ollama)
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=gemma4:e4b

# Production (vLLM)
LLM_BASE_URL=http://your-vllm-host:8100/v1
LLM_MODEL=google/gemma-4-E4B-it
```

**Calling the OCR endpoint**
```bash
curl -X POST http://localhost:8000/api/v1/ocr/extract \
  -F "file=@nid.jpg" \
  -F 'schema_str={"type":"object","properties":{"name_en":{"type":"string"},"name_bn":{"type":"string"},"dob":{"type":"string"},"nid_no":{"type":"string"}}}'
```

**Example response**
```json
{
  "status": "success",
  "data": {
    "extracted_fields": {
      "name_en": "Md. Karim Hossain",
      "name_bn": "মোঃ করিম হোসেন",
      "dob": "01/01/1990",
      "nid_no": "1234567890"
    },
    "confidence_score": 0.0,
    "raw_llm_output": "{\"name_en\": \"Md. Karim Hossain\", ...}"
  },
  "metadata": {
    "preprocess_time_ms": 210,
    "llm_time_ms": 3840,
    "total_time_ms": 4050,
    "model": "gemma4:e4b",
    "llm_base_url": "http://localhost:11434/v1",
    "filename": "nid.jpg",
    "image_size_bytes": 184320,
    "image_dimensions": "600x380"
  }
}
```

**Adding a new feature**
See "How to add a new feature" section in this plan — it is a 4-file, no-touch-existing-code operation.

**Log output**
```
2025-04-27 10:30:01 | INFO     | gateway | [a3f2b1c4] → POST /api/v1/ocr/extract | content-length: 184320b
2025-04-27 10:30:01 | INFO     | gateway | LLM call → model=gemma4:e4b | schema_keys=['name_en', 'name_bn', 'dob', 'nid_no']
2025-04-27 10:30:05 | INFO     | gateway | LLM call ← 3840ms | tokens: 1024p + 48c
2025-04-27 10:30:05 | INFO     | gateway | [a3f2b1c4] ← 200 | 4050ms | /api/v1/ocr/extract
```

**Confidence score note**
`confidence_score` will be `0.0` when using Ollama — Ollama does not return logprobs
by default. It will be non-zero when using vLLM with logprobs enabled.

---

## Implementation Order for Claude Code

Implement strictly in this order:

1. Task 1 — `requirements.txt`, `.env.example`, `run.py`
2. Task 2 — `app/config.py`
3. Task 3 — `app/models/common.py`
4. Task 4 — `app/models/ocr_models.py`
5. Task 5 — `app/validators/schema_validator.py`
6. Task 6 — `app/llm_client.py`
7. Task 7 — `app/dependencies.py`
8. Task 8 — `app/services/image_utils.py`
9. Task 9 — `app/services/ocr_service.py`
10. Task 10 — `app/routers/health.py`
11. Task 11 — `app/routers/ocr.py`
12. Task 12 — `app/middleware/logging_middleware.py`
13. Task 13 — `app/main.py` (last — imports everything else)
14. Task 14 — `README.md`

Create all `__init__.py` files as empty files during Task 1.

---

## Key Differences from the Previous Plan

| Previous plan | This plan |
|---|---|
| vLLM engine embedded in FastAPI process | Gateway only — LLM is external |
| `AsyncLLMEngine` from vLLM | `AsyncOpenAI` from openai SDK |
| One monolithic app | Router-per-feature, service-per-feature |
| Fixed to vLLM | Works with Ollama, vLLM, LMStudio, any OpenAI-compatible backend |
| No hot-reload (GPU state) | `reload=True` safe (no GPU state in gateway) |
| Single feature (OCR) | Extensible — add features without touching existing code |
| `GuidedDecodingParams` (vLLM-specific) | `response_format={"type": "json_object"}` (standard) |
| `Semaphore(1)` for GPU serialization | Not needed — backend handles concurrency |

---

## Notes for Claude Code

- `response_format={"type": "json_object"}` requires the word "json" to appear somewhere
  in the prompt — the system prompt already says "Return ONLY a valid JSON object" which
  satisfies this requirement for both Ollama and vLLM.

- `reload=True` in `run.py` is intentional and safe — unlike the previous plan, the
  gateway holds no GPU state. File watchers work normally.

- `OcrService` is instantiated per-request (inside the route handler), not as a
  singleton. This is intentional — it keeps the service stateless and makes testing easy.
  The expensive object (`AsyncOpenAI` client) is the singleton, not the service.

- Ollama requires the model to already be pulled (`ollama pull gemma4:e4b`) before
  the first request. If the model is not pulled, the LLM call will return a 404-like
  error from Ollama. The gateway will surface this as a 500 with the Ollama error message.

- The `_deskew` function in `image_utils.py` uses a walrus operator (`:=`) for
  compactness. If Python < 3.8 compatibility is needed, rewrite it as a standard loop.
  Target is Python 3.11+ so this is fine.

- Do NOT add `pydantic-settings` to the import in `config.py` as `from pydantic import
  BaseSettings` — that was the Pydantic v1 pattern. The correct v2 import is
  `from pydantic_settings import BaseSettings`.