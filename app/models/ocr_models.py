from pydantic import BaseModel
from typing import Any


class OcrRequest(BaseModel):
    """Logical input shape (OCR endpoint uses multipart form, not JSON body)."""
    schema_str: str


class OcrData(BaseModel):
    extracted_fields: dict[str, Any]
    confidence_score: float
