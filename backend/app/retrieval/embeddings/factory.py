"""Factory resolving configured EmbeddingProvider from Settings."""

from app.core.config import Settings
from app.retrieval.embeddings.base import EmbeddingConfigError, EmbeddingProvider
from app.retrieval.embeddings.gemini import GeminiEmbeddingProvider


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the configured EmbeddingProvider without hardcoding credentials."""
    provider = settings.resolved_embedding_provider
    model = settings.resolved_embedding_model
    dim = settings.resolved_embedding_dim
    api_key = settings.get_embedding_api_key()

    if provider == "gemini":
        if not api_key:
            raise EmbeddingConfigError(
                "Missing Gemini API key. Set GEMINI_API_KEY (or EMBEDDING_API_KEY) in backend/.env."
            )
        return GeminiEmbeddingProvider(
            api_key=api_key,
            model_name=model,
            dimensions=dim,
            batch_size=4,
        )

    raise EmbeddingConfigError(f"Unsupported embedding provider configured: '{provider}'.")
