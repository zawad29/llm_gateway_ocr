# LLM API Gateway

A FastAPI gateway that sits between your application and any OpenAI-compatible LLM
backend. It does not run any models — it routes requests to an external inference
server (Ollama, vLLM, LMStudio, llama.cpp, etc.).

OCR is the first feature. New features are added by dropping in a router + service —
no changes to the LLM client, middleware, or config.

## Prerequisites

- Python 3.11+
- A running OpenAI-compatible backend:
  - Local: `ollama serve` with `ollama pull gemma4:e4b`
  - Production: vLLM running separately

## Setup

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env: set LLM_BASE_URL and LLM_MODEL for your environment

python run.py
# Gateway starts immediately — no model loading
```

## Switching backends

```bash
# Local (Ollama)
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=gemma4:e4b

# Production (vLLM)
LLM_BASE_URL=http://your-vllm-host:8100/v1
LLM_MODEL=google/gemma-4-E4B-it
```

Two env vars. Zero code changes.

## Calling the OCR endpoint

```bash
curl -X POST http://localhost:8000/api/v1/ocr/extract \
  -F "file=@nid.jpg" \
  -F 'schema_str={"type":"object","properties":{"name_en":{"type":"string"},"name_bn":{"type":"string"},"dob":{"type":"string"},"nid_no":{"type":"string"}}}'
```

### Example response

```json
{
  "status": "success",
  "data": {
    "extracted_fields": {
      "name_en": "Md. Karim Hossain",
      "name_bn": "মোঃ করিম হোসেন",
      "dob": "01/01/1990",
      "nid_no": "1234567890"
    },
    "confidence_score": 0.0,
    "raw_llm_output": "{\"name_en\": \"Md. Karim Hossain\", ...}"
  },
  "metadata": {
    "preprocess_time_ms": 210,
    "llm_time_ms": 3840,
    "total_time_ms": 4050,
    "model": "gemma4:e4b",
    "llm_base_url": "http://localhost:11434/v1",
    "filename": "nid.jpg",
    "image_size_bytes": 184320,
    "image_dimensions": "600x380"
  }
}
```

## Adding a new feature

1. `app/routers/myfeature.py` — endpoint, accepts inputs, calls service
2. `app/services/myfeature_service.py` — business logic + LLM call
3. `app/models/myfeature_models.py` — request/response models
4. Register in `app/main.py`: `app.include_router(myfeature.router)`

No changes to `llm_client`, `middleware`, `config`, or any other file.

## Confidence score note

`confidence_score` will be `0.0` when using Ollama — Ollama does not return logprobs
by default. It will be non-zero when using vLLM with logprobs enabled.

## Log output

```
2026-04-27 10:30:01 | INFO     | gateway | [a3f2b1c4] → POST /api/v1/ocr/extract | content-length: 184320b
2026-04-27 10:30:01 | INFO     | gateway | LLM call → model=gemma4:e4b | schema_keys=['name_en', 'name_bn', 'dob', 'nid_no']
2026-04-27 10:30:05 | INFO     | gateway | LLM call ← 3840ms | tokens: 1024p + 48c
2026-04-27 10:30:05 | INFO     | gateway | [a3f2b1c4] ← 200 | 4050ms | /api/v1/ocr/extract
```
