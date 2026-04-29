import json
import logging
import re
import time

from openai import AsyncOpenAI
from PIL import Image

from app.config import settings
from app.models.ocr_models import OcrData
from app.services.image_utils import preprocess, pil_to_base64

logger = logging.getLogger("gateway")

SYSTEM_PROMPT = """You extract structured data from document images. Documents vary widely (IDs, certificates, forms, receipts, etc.) and may be printed or handwritten. Supported scripts: Bengali (অ-৿) and English.

Rules:
- The user provides a JSON schema. Return a JSON object with exactly those keys — no more, no fewer.
- Locate each field in the image by its semantic meaning, not its position. Field order on the document does not matter.
- Copy values verbatim, character for character. Do NOT correct spelling, grammar, casing, or formatting. Misspellings in the document must appear misspelled in the output.
- Do NOT translate or transliterate. Bengali stays in Bengali script; English stays in English.
- Do NOT infer, guess, or fill in missing data. If a field is not visibly present, return an empty string for it.
- For handwritten text, transcribe the closest legible reading; if illegible, return an empty string.
- Output ONLY the raw JSON object — no markdown, no code fences, no commentary."""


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

        user_prompt = f"Extract these fields from the image:\n{schema_json}"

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
            seed=42,
            reasoning_effort="low",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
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
            if match:
                try:
                    extracted = json.loads(match.group(0))
                except json.JSONDecodeError:
                    extracted = {}
            else:
                try:
                    extracted = json.loads("{" + raw_output + "}")
                except json.JSONDecodeError:
                    extracted = {}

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

        return OcrData(extracted_fields=extracted), metadata
