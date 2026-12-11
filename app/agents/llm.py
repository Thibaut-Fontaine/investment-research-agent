import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.config import Settings, get_settings
from app.core.exceptions import LLMError

logger = logging.getLogger(__name__)


@dataclass
class LLMResult:
    data: dict[str, Any]
    raw_text: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    model: str
    configured: bool

    def complete_json(
        self, *, system: str, user: str, max_tokens: int = 2000, temperature: float | None = None
    ) -> LLMResult: ...


class NullLLM:
    """No key configured: callers must use deterministic fallbacks."""

    model = "deterministic-fallback"
    configured = False

    def complete_json(
        self, *, system: str, user: str, max_tokens: int = 2000, temperature: float | None = None
    ) -> LLMResult:
        raise LLMError("No LLM API key configured.")


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    raise LLMError("LLM response did not contain a valid JSON object.")


class DeepSeekClient:
    """OpenAI-compatible client, defaulting to DeepSeek."""

    def __init__(self, settings: Settings) -> None:
        from openai import OpenAI

        self.settings = settings
        self.model = settings.llm_model
        self.configured = settings.llm_configured
        self._client = (
            OpenAI(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                timeout=settings.llm_timeout_seconds,
            )
            if self.configured
            else None
        )

    def complete_json(
        self, *, system: str, user: str, max_tokens: int = 2000, temperature: float | None = None
    ) -> LLMResult:
        if self._client is None:
            raise LLMError("No LLM API key configured.")
        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(self.settings.llm_max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=self.settings.llm_temperature
                    if temperature is None
                    else temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
                raw = response.choices[0].message.content or ""
                usage = response.usage
                try:
                    data = _extract_json(raw)
                except LLMError as exc:
                    finish = response.choices[0].finish_reason
                    raise LLMError(
                        f"{exc} (finish_reason={finish}, content_chars={len(raw)}, "
                        f"max_tokens={max_tokens})"
                    ) from exc
                return LLMResult(
                    data=data,
                    raw_text=raw,
                    model=self.model,
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                )
            except Exception as exc:  # openai exceptions share no stable base class
                last_error = exc
                logger.warning(
                    "llm call failed",
                    extra={"attempt": attempt + 1, "error": str(exc)[:300]},
                )
                if attempt < self.settings.llm_max_retries:
                    time.sleep(min(2**attempt, 5))
        raise LLMError(f"LLM request failed: {last_error}") from last_error


def get_llm(settings: Settings | None = None) -> LLMClient:
    cfg = settings or get_settings()
    if not cfg.llm_configured:
        return NullLLM()
    return DeepSeekClient(cfg)
