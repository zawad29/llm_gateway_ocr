"""Standalone vLLM OCR microservice.

Exposes POST /extract (multipart file + schema_str) and GET /health.
The vLLM engine is loaded once at startup via the FastAPI lifespan and
shared across requests, serialised by an asyncio semaphore.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from vllm_pipeline import init_engine, router as vllm_router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await init_engine()
    yield


app = FastAPI(title="vLLM OCR Extraction Service", lifespan=lifespan)
app.include_router(vllm_router)
