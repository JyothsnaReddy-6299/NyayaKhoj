"""Groq LLM inference client using the official groq Python SDK."""

import json

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    NotFoundError,
    RateLimitError,
)
from pydantic import ValidationError

from app.core.config import Settings
from app.generation.exceptions import (
    GroqConfigError,
    GroqRateLimitError,
    GroqUpstreamError,
    MalformedModelOutputError,
)
from app.generation.schemas import LLMRawAnswer


def _sanitize(message: str, api_key: str) -> str:
    if api_key and api_key in message:
        return message.replace(api_key, "[REDACTED]")
    return message


class GroqAnswerClient:
    """Thin wrapper over Groq chat completions returning validated LLMRawAnswer."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str,
        temperature: float = 0.1,
        max_tokens: int = 1536,
    ) -> None:
        if not api_key or not api_key.strip():
            raise GroqConfigError("GROQ_API_KEY is not configured in backend/.env.")
        if not model_name or not model_name.strip():
            raise GroqConfigError("GROQ_MODEL cannot be blank.")

        self._api_key = api_key.strip()
        self._model_name = model_name.strip()
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = Groq(api_key=self._api_key)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def generate_answer(self, messages: list[dict[str, str]]) -> LLMRawAnswer:
        """Call Groq chat completions with JSON output and parse LLMRawAnswer."""
        try:
            completion = self._client.chat.completions.create(
                model=self._model_name,
                messages=messages,  # type: ignore[arg-type]
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                response_format={"type": "json_object"},
            )
        except RateLimitError as exc:
            raise GroqRateLimitError(
                f"Groq API rate limit exceeded: {_sanitize(str(exc), self._api_key)}"
            ) from exc
        except AuthenticationError as exc:
            raise GroqConfigError(
                "Groq API authentication failed. Verify GROQ_API_KEY in backend/.env."
            ) from exc
        except (BadRequestError, NotFoundError) as exc:
            safe_msg = _sanitize(str(exc), self._api_key)
            if "json_validate_failed" in safe_msg:
                raise MalformedModelOutputError(
                    f"Groq JSON generation failed: {safe_msg}"
                ) from exc
            raise GroqConfigError(
                f"Groq request/model configuration error: {safe_msg}"
            ) from exc
        except (APIConnectionError, APITimeoutError) as exc:
            raise GroqUpstreamError(
                f"Groq network/timeout error: {_sanitize(str(exc), self._api_key)}"
            ) from exc
        except APIStatusError as exc:
            raise GroqUpstreamError(
                f"Groq API error (HTTP {exc.status_code}): {_sanitize(str(exc), self._api_key)}"
            ) from exc
        except Exception as exc:
            raise GroqUpstreamError(
                f"Unexpected Groq client failure: {_sanitize(str(exc), self._api_key)}"
            ) from exc

        choices = getattr(completion, "choices", None) or []
        if not choices or not getattr(choices[0], "message", None):
            raise MalformedModelOutputError("Groq returned an empty completion without choices.")

        raw_content = choices[0].message.content
        if not raw_content or not raw_content.strip():
            raise MalformedModelOutputError("Groq returned empty message content.")

        try:
            parsed_json = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise MalformedModelOutputError(
                f"Groq returned non-JSON output: {exc.msg}"
            ) from exc

        try:
            return LLMRawAnswer.model_validate(parsed_json)
        except ValidationError as exc:
            raise MalformedModelOutputError(
                f"Groq JSON output failed schema validation: {exc.error_count()} error(s)."
            ) from exc


def create_groq_client(settings: Settings) -> GroqAnswerClient:
    """Instantiate GroqAnswerClient from environment Settings."""
    api_key = settings.get_groq_api_key()
    if not api_key:
        raise GroqConfigError("GROQ_API_KEY is not configured in backend/.env.")
    return GroqAnswerClient(
        api_key=api_key,
        model_name=settings.resolved_groq_model,
        temperature=settings.resolved_groq_temperature,
        max_tokens=settings.resolved_groq_max_tokens,
    )
