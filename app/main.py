from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.llm_client import init_llm_client
from app.middleware.logging_middleware import LoggingMiddleware
from app.routers import health, ocr


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_llm_client()
    yield


app = FastAPI(
    title="LLM API Gateway",
    description="Extensible API gateway for OpenAI-compatible LLM backends.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(LoggingMiddleware)

app.include_router(health.router)
app.include_router(ocr.router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "error": {
                "code": "INTERNAL_ERROR",
                "message": str(exc),
            },
        },
    )
