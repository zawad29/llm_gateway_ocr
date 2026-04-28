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
