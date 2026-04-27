"""Public `/extract` and `/health` endpoints for the vLLM pipeline.

Schema-agnostic — the client supplies a JSON Schema describing the fields to
extract on every request. Validation rules per plan.md Task 4: ≤15 properties,
flat object only, allowed scalar types only.
"""

from __future__ import annotations

import io
import json
import time
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from .config import settings
from .engine import extract_with_schema, is_engine_ready


_ALLOWED_TYPES = {"string", "number", "integer", "boolean", "null"}
_ACCEPTED_MIME = {"image/jpeg", "image/png", "image/webp"}
_MAX_PROPERTIES = 15


class ExtractionResponse(BaseModel):
    status: str
    data: dict[str, Any]
    confidence_score: float
    metadata: dict[str, Any]


class ErrorResponse(BaseModel):
    status: str = "error"
    detail: str
    code: str


def validate_client_schema(schema_str: str) -> dict:
    """Parse and validate a client-supplied JSON Schema string."""
    try:
        schema = json.loads(schema_str)
    except json.JSONDecodeError as e:
        raise HTTPException(400, detail=f"Schema is not valid JSON: {e}")

    if not isinstance(schema, dict) or schema.get("type") != "object" or "properties" not in schema:
        raise HTTPException(400, detail="Schema root must be an object with a 'properties' map.")

    props = schema["properties"]
    if not isinstance(props, dict):
        raise HTTPException(400, detail="'properties' must be an object.")

    if len(props) > _MAX_PROPERTIES:
        raise HTTPException(
            400,
            detail=f"Schema exceeds maximum of {_MAX_PROPERTIES} properties (got {len(props)}).",
        )

    for name, prop in props.items():
        if not isinstance(prop, dict):
            raise HTTPException(400, detail=f"Property '{name}' must be an object.")
        if prop.get("type") == "object" or "properties" in prop:
            raise HTTPException(
                400,
                detail="Nested objects are not allowed. Schema must be flat (max 1 level deep).",
            )
        if "type" not in prop:
            raise HTTPException(400, detail=f"Property '{name}' is missing a 'type' declaration.")
        prop_type = prop["type"]
        types = prop_type if isinstance(prop_type, list) else [prop_type]
        for t in types:
            if t not in _ALLOWED_TYPES:
                raise HTTPException(
                    400,
                    detail=(
                        f"Property '{name}' has disallowed type '{t}'. "
                        f"Allowed: {sorted(_ALLOWED_TYPES)}."
                    ),
                )

    return schema


router = APIRouter(prefix="", tags=["vllm"])


@router.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_ready": is_engine_ready(),
        "model_id": settings.MODEL_ID,
    }


@router.post("/extract", response_model=ExtractionResponse)
async def extract(
    file: UploadFile = File(...),
    schema_str: str = Form(...),
) -> ExtractionResponse:
    t_start = time.perf_counter()

    target_schema = validate_client_schema(schema_str)

    if file.content_type not in _ACCEPTED_MIME:
        raise HTTPException(
            415,
            detail=f"Unsupported file type '{file.content_type}'. Accepted: JPEG, PNG, WEBP.",
        )

    contents = await file.read()
    try:
        raw_image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, detail=f"Could not decode image: {e}")

    from .image_utils import preprocess_for_ocr

    try:
        processed_image = preprocess_for_ocr(raw_image)
    except Exception:
        processed_image = raw_image

    try:
        raw_json, _elapsed, confidence = await extract_with_schema(processed_image, target_schema)
    except Exception as e:
        raise HTTPException(500, detail=f"Inference failed: {e}")

    try:
        data = json.loads(raw_json)
        if not isinstance(data, dict):
            data = {}
    except json.JSONDecodeError as e:
        raise HTTPException(500, detail=f"vLLM output failed JSON parse despite guided decoding: {e}")

    processing_ms = round((time.perf_counter() - t_start) * 1000, 1)
    return ExtractionResponse(
        status="success",
        data=data,
        confidence_score=confidence,
        metadata={
            "processing_time_ms": processing_ms,
            "model_id": settings.MODEL_ID,
            "image_size": f"{raw_image.width}x{raw_image.height}",
        },
    )
