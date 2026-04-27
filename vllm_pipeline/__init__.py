"""vLLM + Gemma 4 inference package.

Public surface:
- `init_engine` / `is_engine_ready`: lifecycle, called from the FastAPI lifespan.
- `run_vllm`: NID-schema convenience wrapper used by the comparison harness.
  Returns `(raw_json_text, elapsed_seconds, [])` matching the engine tuple
  contract used by `ocr_comparison_service.process_card`.
- `extract_with_schema`: schema-agnostic entry point used by `/extract`.
- `router`: FastAPI APIRouter exposing `POST /extract` and `GET /health`.
- `settings`: env-driven configuration singleton.
"""

from .config import settings
from .engine import (
    NID_SCHEMA,
    extract_with_schema,
    init_engine,
    is_engine_ready,
    run_vllm,
)
from .api import router

__all__ = [
    "NID_SCHEMA",
    "extract_with_schema",
    "init_engine",
    "is_engine_ready",
    "router",
    "run_vllm",
    "settings",
]
