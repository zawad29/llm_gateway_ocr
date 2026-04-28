import json
import logging
import math
import re
import time

from openai import AsyncOpenAI
from PIL import Image

from app.config import settings
from app.models.ocr_models import OcrData
from app.services.image_utils import preprocess, pil_to_base64

logger = logging.getLogger("gateway")

SYSTEM_PROMPT = """You are a precise document data extraction engine.
Extract information exactly as it appears in the document image.
The OCR text may have fields out of order, noise, or missing characters. 
Do not correct spelling, transliterate, or infer missing data.
CRITICAL: Copy each field value EXACTLY as it appears in the OCR text, character for character. 
If a value appears in Bengali script (অ-৿) in the OCR text, the output MUST remain in Bengali script.
Use an empty string for any field that is not present in the OCR text. 
Return ONLY a valid JSON object. No explanation, no markdown, no code fences."""


class OcrService:
    def __init__(self, client: AsyncOpenAI):
        self._client = client

    async def extract(
        self,
        image: Image.Image,
        target_schema: dict
    ) -> tuple[OcrData, dict]:
        t_total = time.perf_counter()

        t0 = time.perf_counter()
        processed_image, _ = preprocess(image)
        preprocess_ms = round((time.perf_counter() - t0) * 1000, 1)

        image_b64 = pil_to_base64(processed_image)
        schema_json = json.dumps(target_schema, ensure_ascii=False, indent=2)

        user_prompt = (
            f"Extract data from the document image above.\n\n"
            f"Return a JSON object matching this exact schema:\n{schema_json}\n\n"
            f"Return only the raw JSON object."
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_b64}},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]

        logger.info(
            f"LLM call → model={settings.LLM_MODEL} | "
            f"schema_keys={list(target_schema['properties'].keys())}"
        )

        t0 = time.perf_counter()
        response = await self._client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=messages,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
            response_format={"type": "json_object"},
        )
        llm_ms = round((time.perf_counter() - t0) * 1000, 1)

        prompt_tokens = response.usage.prompt_tokens if response.usage else None
        completion_tokens = response.usage.completion_tokens if response.usage else None
        logger.info(
            f"LLM call ← {llm_ms}ms | tokens: {prompt_tokens}p + {completion_tokens}c"
        )

        raw_output = response.choices[0].message.content or ""

        try:
            extracted = json.loads(raw_output)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw_output, re.DOTALL)
            extracted = json.loads(match.group(0)) if match else {}

        confidence = self._compute_confidence(response)

        total_ms = round((time.perf_counter() - t_total) * 1000, 1)

        metadata = {
            "preprocess_time_ms": preprocess_ms,
            "llm_time_ms": llm_ms,
            "total_time_ms": total_ms,
            "model": settings.LLM_MODEL,
            "llm_base_url": settings.LLM_BASE_URL,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

        return (
            OcrData(
                extracted_fields=extracted,
                confidence_score=confidence,
            ),
            metadata,
        )

    @staticmethod
    def _compute_confidence(response) -> float:
        try:
            logprobs = response.choices[0].logprobs
            if not logprobs or not logprobs.content:
                return 0.0
            scores = [t.logprob for t in logprobs.content if t.logprob is not None]
            if not scores:
                return 0.0
            return round(math.exp(sum(scores) / len(scores)), 4)
        except Exception:
            return 0.0
