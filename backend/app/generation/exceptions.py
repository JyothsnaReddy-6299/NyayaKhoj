"""Exceptions for grounded legal QA generation."""


class GenerationError(RuntimeError):
    """Base error for QA generation failures."""


class GroqConfigError(GenerationError):
    """Raised when Groq API key or model configuration is missing or invalid."""


class GroqRateLimitError(GenerationError):
    """Raised when Groq rejects requests due to rate/quota limits."""


class GroqUpstreamError(GenerationError):
    """Raised on Groq network, authentication, or upstream API errors."""


class MalformedModelOutputError(GenerationError):
    """Raised when the LLM returns invalid JSON or violates the required schema."""
