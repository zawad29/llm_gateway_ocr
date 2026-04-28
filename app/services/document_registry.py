import json
import logging
from enum import Enum
from pathlib import Path

from app.config import settings
from app.validators.schema_validator import validate_client_schema

logger = logging.getLogger("gateway")


def _load(path: Path) -> tuple[dict[str, dict], type[Enum]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path} must be a non-empty JSON object of document type → schema")

    registry: dict[str, dict] = {}
    for doc_type, schema in raw.items():
        validate_client_schema(json.dumps(schema))
        registry[doc_type] = schema

    enum_cls = Enum("DocumentType", {k: k for k in registry.keys()}, type=str)
    logger.info(f"loaded {len(registry)} document schemas: {list(registry.keys())}")
    return registry, enum_cls


_REGISTRY, DocumentType = _load(Path(settings.DOCUMENT_SCHEMAS_PATH))


def get_schema_for(doc_type: Enum) -> dict:
    return _REGISTRY[doc_type.value]
