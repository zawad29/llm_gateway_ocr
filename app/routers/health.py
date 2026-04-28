from fastapi import APIRouter
from app.config import settings
from app.llm_client import get_llm_client

router = APIRouter(tags=["health"])


@router.get("/health")
async def health():
    return {
        "status": "ok",
        "gateway": "llm-api-gateway",
        "llm_base_url": settings.LLM_BASE_URL,
        "llm_model": settings.LLM_MODEL,
        "client_ready": get_llm_client() is not None,
    }
