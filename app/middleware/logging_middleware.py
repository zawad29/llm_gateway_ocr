import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.config import settings

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger("gateway")


class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = str(uuid.uuid4())[:8]
        t_start = time.perf_counter()

        content_length = request.headers.get("content-length", "?")
        logger.info(
            f"[{request_id}] → {request.method} {request.url.path} "
            f"| content-length: {content_length}b"
        )

        try:
            response = await call_next(request)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)
            logger.error(
                f"[{request_id}] ✗ UNHANDLED EXCEPTION "
                f"| {elapsed_ms}ms | {type(exc).__name__}: {exc}"
            )
            raise

        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)
        status = response.status_code
        level = (
            logging.INFO if status < 400
            else logging.WARNING if status < 500
            else logging.ERROR
        )
        logger.log(
            level,
            f"[{request_id}] ← {status} | {elapsed_ms}ms | {request.url.path}",
        )

        response.headers["X-Request-ID"] = request_id
        return response
