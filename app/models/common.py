from pydantic import BaseModel
from typing import Any


class SuccessResponse(BaseModel):
    status: str = "success"
    data: Any
    metadata: dict[str, Any] = {}


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    status: str = "error"
    error: ErrorDetail
