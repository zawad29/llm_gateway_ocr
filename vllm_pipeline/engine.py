"""vLLM engine singleton + extraction entry points.

The engine is expensive to initialize (weights download + bnb 4-bit quantization
on first run). It is loaded once from the FastAPI lifespan via `init_engine()`
and reused by both the comparison harness (`run_vllm`) and `/extract`
(`extract_with_schema`).

A single `asyncio.Semaphore(1)` serialises GPU access — vLLM handles one
generation at a time on a single GPU, and the comparison route + the public
endpoint share one engine.
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import time
import traceback
import uuid
from typing import Any

from PIL import Image

from .config import settings


_engine: Any = None
_inference_semaphore = asyncio.Semaphore(1)


# Hardcoded NID schema for the comparison column. Mirrors the keys used by
# the Ollama vision prompt (see ollama_engine._OLLAMA_SYSTEM_PROMPT) so the
# columns produce directly comparable parsed dicts.
NID_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name_en":    {"type": "string"},
        "name_bn":    {"type": "string"},
        "father":     {"type": "string"},
        "mother":     {"type": "string"},
        "dob":        {"type": "string"},
        "nid_number": {"type": "string"},
    },
    "required": ["name_en", "name_bn", "father", "mother", "dob", "nid_number"],
}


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


def is_engine_ready() -> bool:
    return _engine is not None


async def init_engine() -> None:
    """Initialise the vLLM AsyncLLMEngine. Blocks until weights are loaded."""
    global _engine
    if _engine is not None:
        return

    from vllm import AsyncEngineArgs, AsyncLLMEngine

    kwargs: dict[str, Any] = dict(
        model=settings.MODEL_ID,
        dtype=settings.VLLM_DTYPE,
        gpu_memory_utilization=settings.GPU_MEMORY_UTILIZATION,
        max_model_len=settings.MAX_MODEL_LEN,
        trust_remote_code=settings.TRUST_REMOTE_CODE,
        enforce_eager=True,
        max_num_seqs=1,
        cpu_offload_gb=settings.CPU_OFFLOAD_GB,
    )
    if settings.VLLM_QUANTIZATION:
        kwargs["quantization"] = settings.VLLM_QUANTIZATION
    if settings.VLLM_LOAD_FORMAT:
        kwargs["load_format"] = settings.VLLM_LOAD_FORMAT
    if settings.KV_CACHE_DTYPE and settings.KV_CACHE_DTYPE != "auto":
        kwargs["kv_cache_dtype"] = settings.KV_CACHE_DTYPE

    engine_args = AsyncEngineArgs(**kwargs)
    _engine = AsyncLLMEngine.from_engine_args(engine_args)


def _build_prompt(schema: dict) -> str:
    """Wrap the Ollama system prompt in Gemma 4 chat template + schema spec."""
    schema_json = json.dumps(schema, ensure_ascii=False, indent=2)
    body = (
        f"{_system_prompt()}\n\n"
        f"Return ONLY a single JSON object matching this exact schema:\n"
        f"{schema_json}\n\n"
        f"Rules:\n"
        f"- Extract text EXACTLY as it appears. Do not correct spelling or transliterate.\n"
        f"- For Bengali text, preserve the original Unicode characters.\n"
        f"- If a field cannot be found in the document, use an empty string.\n"
        f"- Return no explanation, no markdown, no code fences — only the raw JSON object."
    )
    return (
        "<bos><start_of_turn>user\n"
        "<image>\n\n"
        f"{body}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def _compute_confidence(logprobs: Any) -> float:
    """Geometric mean of per-token top-1 probabilities. 0.0 if unavailable."""
    if not logprobs:
        return 0.0
    scores: list[float] = []
    for token_logprob_dict in logprobs:
        if not token_logprob_dict:
            continue
        top = next(iter(token_logprob_dict.values()))
        lp = getattr(top, "logprob", None)
        if lp is not None:
            scores.append(float(lp))
    if not scores:
        return 0.0
    return round(math.exp(sum(scores) / len(scores)), 4)


async def extract_with_schema(
    image: Image.Image,
    schema: dict,
) -> tuple[str, float, float]:
    """Run vLLM with guided JSON decoding against the supplied schema.

    Returns `(raw_json_text, elapsed_seconds, confidence_0_to_1)`.
    """
    if _engine is None:
        raise RuntimeError("vLLM engine not initialised; call init_engine() at startup.")

    from vllm import SamplingParams
    from vllm.sampling_params import GuidedDecodingParams

    prompt = _build_prompt(schema)
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=settings.MAX_NEW_TOKENS,
        guided_decoding=GuidedDecodingParams(json=schema),
        logprobs=1,
    )
    inputs = {
        "prompt": prompt,
        "multi_modal_data": {"image": image},
    }

    request_id = str(uuid.uuid4())
    start = time.time()
    output = None
    async with _inference_semaphore:
        async for result in _engine.generate(inputs, sampling_params, request_id):
            output = result
    elapsed = time.time() - start

    if output is None or not output.outputs:
        raise RuntimeError("vLLM returned no output")

    generated = output.outputs[0]
    confidence = _compute_confidence(getattr(generated, "logprobs", None))
    return generated.text, elapsed, confidence


async def run_vllm(image_path: str) -> tuple[str, float, list[dict]]:
    """NID-schema convenience wrapper for the comparison harness.

    Matches the `(raw_text, elapsed_seconds, lines)` tuple shape used by
    `run_surya` / `run_ollama` so it slots into `ocr_comparison_service`
    without reshaping the `results` list. The third slot is always `[]` —
    vLLM produces no per-line bboxes.
    """
    try:
        with Image.open(image_path) as raw:
            image = raw.convert("RGB")
        text, elapsed, _confidence = await extract_with_schema(image, NID_SCHEMA)
        return text, elapsed, []
    except Exception as e:
        return f"[vLLM error: {e}]\n{traceback.format_exc()}", 0.0, []


def encode_image_b64(image: Image.Image) -> str:
    """Base64-encode a PIL image as PNG (debug helper)."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    import base64
    return base64.b64encode(buf.getvalue()).decode()
