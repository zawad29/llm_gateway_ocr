"""Env-driven settings for the vLLM pipeline.

Plain `os.environ` reads (not pydantic-settings) to avoid pulling in another
runtime dep — the keys are few and flat.
"""

import os

from dotenv import load_dotenv  # type: ignore[import-not-found]


load_dotenv()


def _bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class _Settings:
    MODEL_ID: str = os.environ.get("MODEL_ID", "google/gemma-4-E4B-it")
    VLLM_QUANTIZATION: str | None = os.environ.get("VLLM_QUANTIZATION", "bitsandbytes") or None
    VLLM_LOAD_FORMAT: str | None = os.environ.get("VLLM_LOAD_FORMAT", "bitsandbytes") or None
    VLLM_DTYPE: str = os.environ.get("VLLM_DTYPE", "float16")
    GPU_MEMORY_UTILIZATION: float = float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.88"))
    MAX_MODEL_LEN: int = int(os.environ.get("MAX_MODEL_LEN", "2048"))
    MAX_NEW_TOKENS: int = int(os.environ.get("MAX_NEW_TOKENS", "384"))
    KV_CACHE_DTYPE: str = os.environ.get("KV_CACHE_DTYPE", "auto")
    TRUST_REMOTE_CODE: bool = _bool(os.environ.get("TRUST_REMOTE_CODE"), False)
    CPU_OFFLOAD_GB: float = float(os.environ.get("CPU_OFFLOAD_GB", "0"))


settings = _Settings()
