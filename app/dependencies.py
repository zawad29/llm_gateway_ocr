from openai import AsyncOpenAI
from app.llm_client import get_llm_client


def llm_client_dep() -> AsyncOpenAI:
    """Inject the shared LLM client into route handlers."""
    return get_llm_client()
