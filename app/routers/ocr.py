from fastapi import APIRouter, UploadFile, File, Form, Depends
from openai import AsyncOpenAI

from app.dependencies import llm_client_dep
from app.validators.schema_validator import validate_client_schema
from app.services.image_utils import load_image
from app.services.ocr_service import OcrService

router = APIRouter(prefix="/api/v1/ocr", tags=["ocr"])


@router.post("/extract")
async def extract(
    file: UploadFile = File(..., description="Image file (JPEG, PNG, WEBP)"),
    schema_str: str = Form(
        ...,
        description=(
            "JSON schema defining fields to extract. Each property must have a "
            "'type' (string|number|integer|boolean|null) and may optionally include "
            "a 'description' string to guide the model toward the correct field."
        ),
    ),
    client: AsyncOpenAI = Depends(llm_client_dep),
):
    """Extract structured data from a document image."""
    target_schema = validate_client_schema(schema_str)
    image, size_bytes = await load_image(file)

    service = OcrService(client)
    ocr_data, timing = await service.extract(image, target_schema)

    return {
        "data": ocr_data.extracted_fields,
        "metadata": {
            **timing,
            "filename": file.filename,
            "image_size_bytes": size_bytes,
            "image_dimensions": f"{image.width}x{image.height}",
        },
    }
