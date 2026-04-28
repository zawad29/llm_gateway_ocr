import json
from fastapi import HTTPException

ALLOWED_TYPES = {"string", "number", "integer", "boolean", "null"}
MAX_PROPERTIES = 15


def _raise(code: str, message: str) -> None:
    raise HTTPException(status_code=400, detail={"code": code, "message": message})


def validate_client_schema(schema_str: str) -> dict:
    try:
        schema = json.loads(schema_str)
    except json.JSONDecodeError as e:
        _raise("SCHEMA_PARSE_ERROR", f"Invalid JSON: {e}")

    if not isinstance(schema, dict) or schema.get("type") != "object" or "properties" not in schema:
        _raise("SCHEMA_STRUCTURE_ERROR", 'Schema root must be {"type": "object"} with a "properties" key.')

    properties = schema["properties"]
    if not isinstance(properties, dict):
        _raise("SCHEMA_STRUCTURE_ERROR", '"properties" must be an object.')

    if len(properties) > MAX_PROPERTIES:
        _raise("SCHEMA_TOO_LARGE", f"Schema has {len(properties)} properties; maximum allowed is {MAX_PROPERTIES}.")

    for name, prop in properties.items():
        if not isinstance(prop, dict):
            _raise("SCHEMA_STRUCTURE_ERROR", f"Property '{name}' must be an object.")

        if prop.get("type") == "object" or "properties" in prop:
            _raise("SCHEMA_NESTED_NOT_ALLOWED", f"Property '{name}' is a nested object; nested objects are not allowed.")

        if "type" not in prop:
            _raise("SCHEMA_MISSING_TYPE", f"Property '{name}' is missing required 'type' field.")

        if prop["type"] not in ALLOWED_TYPES:
            _raise(
                "SCHEMA_INVALID_TYPE",
                f"Property '{name}' has invalid type '{prop['type']}'. Allowed: {sorted(ALLOWED_TYPES)}.",
            )

        if "description" in prop and not isinstance(prop["description"], str):
            _raise(
                "SCHEMA_INVALID_DESCRIPTION",
                f"Property '{name}' has a non-string 'description'.",
            )

    return schema
