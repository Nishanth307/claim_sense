"""
ClaimSense — Agentic Motor Insurance Claims Processor
File   : app/llm.py
Purpose: The ONLY file that talks to Gemini. Every call returns (result, usage) so we can show
         the exact cost of processing each claim — a number every client asks for.

Three helpers:
  parse() -> structured output (a Pydantic object)
  write() -> free text (used for the customer letter)
  embed() -> embeddings for the policy-wording retrieval
"""

from functools import lru_cache
from pathlib import Path
import random
import re
import time

from google import genai
from google.genai import errors, types
import numpy as np
from pydantic import BaseModel

from app import config

_RETRYABLE_CODES = {429, 503}
_RETRY_DELAY_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


def _retry_delay(err: errors.APIError, attempt: int) -> float:
    match = _RETRY_DELAY_RE.search(str(err))
    base = float(match.group(1)) if match else min(5.0 * (2 ** attempt), 60.0)
    return base + random.uniform(0.5, 2.0)


def _call_with_retry(fn, *args, max_retries: int = 5, **kwargs):
    """Call a Gemini SDK method with exponential backoff on 429/503 transient errors."""
    for attempt in range(max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except errors.APIError as err:
            if err.code not in _RETRYABLE_CODES or attempt == max_retries:
                raise
            time.sleep(_retry_delay(err, attempt))


@lru_cache
def client() -> genai.Client:
    """Created on first use, so modules can be imported even before GEMINI_API_KEY is set."""
    return genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY from the environment / .env


def _usage(step: str, model: str, input_tokens: int, output_tokens: int) -> dict:
    """Token counts -> cost in rupees, tagged with the graph step that spent it."""
    price_in, price_out = config.PRICES_USD_PER_1M.get(model, (0.0, 0.0))
    cost_usd = (input_tokens * price_in + output_tokens * price_out) / 1_000_000
    return {"step": step, "model": model, "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cost_inr": round(cost_usd * config.USD_TO_INR, 4)}


def pdf_part(path: Path) -> types.Part:
    """Attach a PDF directly to the request. The model reads text AND layout (tables), so no OCR library needed."""
    return types.Part.from_bytes(data=path.read_bytes(), mime_type="application/pdf")


def text_part(text: str) -> types.Part:
    return types.Part.from_text(text=text)


def _token_counts(response) -> tuple[int, int]:
    meta = getattr(response, "usage_metadata", None)
    if not meta:
        return 0, 0
    return (getattr(meta, "prompt_token_count", 0) or 0), (getattr(meta, "candidates_token_count", 0) or 0)


def parse(step: str, instructions: str, content: list, schema: type[BaseModel]) -> tuple[BaseModel, dict]:
    """
    Ask the model for an answer that MUST match `schema` (Gemini structured outputs).
    temperature=0 -> same document gives (almost) the same extraction every time.
    """
    response = _call_with_retry(
        client().models.generate_content,
        model=config.GEMINI_MODEL,
        contents=content,
        config=types.GenerateContentConfig(
            system_instruction=instructions,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0,
        ),
    )
    in_tok, out_tok = _token_counts(response)
    usage = _usage(step, config.GEMINI_MODEL, in_tok, out_tok)
    if response.parsed is not None:
        parsed = response.parsed
    elif response.text:
        parsed = schema.model_validate_json(response.text)
    else:
        raise RuntimeError(f"Gemini returned an empty response for {step}")
    return parsed, usage


def write(step: str, instructions: str, text: str) -> tuple[str, dict]:
    """Plain-text generation (customer letters)."""
    response = _call_with_retry(
        client().models.generate_content,
        model=config.GEMINI_MODEL,
        contents=text,
        config=types.GenerateContentConfig(
            system_instruction=instructions,
            temperature=0.3,
        ),
    )
    in_tok, out_tok = _token_counts(response)
    usage = _usage(step, config.GEMINI_MODEL, in_tok, out_tok)
    return (response.text or "").strip(), usage


def embed(step: str, texts: list[str]) -> tuple[np.ndarray, dict]:
    """Embed a list of texts. Returns an (n, d) numpy array of unit-length vectors."""
    response = _call_with_retry(
        client().models.embed_content,
        model=config.EMBEDDING_MODEL,
        contents=texts,
    )
    vectors = np.array([item.values for item in response.embeddings], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    in_tok, _ = _token_counts(response)
    usage = _usage(step, config.EMBEDDING_MODEL, in_tok, 0)
    return vectors, usage
