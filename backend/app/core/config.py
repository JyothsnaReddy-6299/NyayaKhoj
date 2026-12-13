"""Environment-based application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
DEFAULT_ENV_FILE = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(default="NyayaKhoj", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    api_v1_prefix: str = Field(default="/api/v1", alias="API_V1_PREFIX")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # PostgreSQL connection string (kept secret; never hardcoded)
    database_url: SecretStr | None = Field(default=None, alias="DATABASE_URL")

    # Read-only source Dataset directory
    dataset_root: Path = Field(
        default=PROJECT_ROOT / "Dataset",
        alias="DATASET_ROOT",
    )

    # Derived indexes directory (BM25 + FAISS artifacts)
    indexes_dir: Path = Field(
        default=PROJECT_ROOT / "data" / "indexes",
        alias="INDEXES_DIR",
    )

    # LLM inference (Groq API)
    groq_api_key: SecretStr | None = Field(default=None, alias="GROQ_API_KEY")
    groq_model: str | None = Field(default=None, alias="GROQ_MODEL")
    groq_temperature: float | None = Field(default=None, alias="GROQ_TEMPERATURE")
    groq_max_tokens: int | None = Field(default=None, alias="GROQ_MAX_TOKENS")
    groq_compare_max_tokens: int | None = Field(
        default=None, alias="GROQ_COMPARE_MAX_TOKENS"
    )
    groq_tpm_limit: int = Field(default=8000, alias="GROQ_TPM_LIMIT")
    groq_safety_margin_tokens: int = Field(default=600, alias="GROQ_SAFETY_MARGIN_TOKENS")

    # Gemini API key & configurable embedding provider settings
    gemini_api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")
    embedding_provider: str | None = Field(default=None, alias="EMBEDDING_PROVIDER")
    embedding_model: str | None = Field(default=None, alias="EMBEDDING_MODEL")
    embedding_api_key: SecretStr | None = Field(default=None, alias="EMBEDDING_API_KEY")
    embedding_dim: int | None = Field(default=None, alias="EMBEDDING_DIM")

    # Hybrid retrieval constant
    rrf_k: int = Field(default=60, alias="RRF_K")

    # CORS origins for local frontend development
    cors_allow_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
        ],
        alias="CORS_ALLOW_ORIGINS",
    )

    @field_validator(
        "database_url",
        "groq_api_key",
        "groq_model",
        "groq_temperature",
        "groq_max_tokens",
        "groq_compare_max_tokens",
        "gemini_api_key",
        "embedding_provider",
        "embedding_model",
        "embedding_api_key",
        "embedding_dim",
        mode="before",
    )
    @classmethod
    def _empty_string_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("dataset_root", mode="before")
    @classmethod
    def _resolve_dataset_root(cls, value: Any) -> Path:
        if value is None or (isinstance(value, str) and value.strip() == ""):
            return (PROJECT_ROOT / "Dataset").resolve()
        raw_path = Path(value)
        if not raw_path.is_absolute():
            return (BACKEND_DIR / raw_path).resolve()
        return raw_path.resolve()

    @field_validator("indexes_dir", mode="before")
    @classmethod
    def _resolve_indexes_dir(cls, value: Any) -> Path:
        if value is None or (isinstance(value, str) and value.strip() == ""):
            return (PROJECT_ROOT / "data" / "indexes").resolve()
        raw_path = Path(value)
        if not raw_path.is_absolute():
            return (BACKEND_DIR / raw_path).resolve()
        return raw_path.resolve()

    @field_validator("cors_allow_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> list[str]:
        defaults = [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5174",
            "http://127.0.0.1:5174",
        ]
        if value is None:
            return defaults
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return defaults
            return [origin.strip() for origin in stripped.split(",") if origin.strip()]
        return list(value)

    @field_validator("embedding_dim")
    @classmethod
    def _validate_positive_dim(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("EMBEDDING_DIM must be a positive integer.")
        return value

    @field_validator("groq_temperature")
    @classmethod
    def _validate_groq_temperature(cls, value: float | None) -> float | None:
        if value is not None and not (0.0 <= value <= 1.0):
            raise ValueError("GROQ_TEMPERATURE must be between 0.0 and 1.0.")
        return value

    @field_validator("groq_max_tokens", "groq_compare_max_tokens")
    @classmethod
    def _validate_groq_max_tokens(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("GROQ_MAX_TOKENS must be a positive integer.")
        return value

    def get_database_url(self) -> str | None:
        """Return raw DATABASE_URL string when configured, else None."""
        if self.database_url is None:
            return None
        url = self.database_url.get_secret_value().strip()
        return url or None

    def get_groq_api_key(self) -> str | None:
        """Return raw GROQ_API_KEY string when configured, else None."""
        if self.groq_api_key is None:
            return None
        key = self.groq_api_key.get_secret_value().strip()
        return key or None

    @property
    def resolved_groq_model(self) -> str:
        """Return configured Groq model or conservative default."""
        return (self.groq_model or "openai/gpt-oss-120b").strip()

    @property
    def resolved_groq_temperature(self) -> float:
        """Return configured Groq temperature or low factual default 0.1."""
        return 0.1 if self.groq_temperature is None else float(self.groq_temperature)

    @property
    def resolved_groq_max_tokens(self) -> int:
        """Return configured Groq max tokens or default 1536."""
        return self.groq_max_tokens or 1536

    @property
    def resolved_groq_compare_max_tokens(self) -> int:
        """Return completion reserve for dual-judgment comparison within request budget."""
        target = self.groq_compare_max_tokens or max(self.resolved_groq_max_tokens, 2700)
        # Preserve at least 2000 tokens for comparison instructions + dual-document evidence
        max_safe = max(1024, self.resolved_groq_request_budget - 2000)
        return min(target, max_safe)

    @property
    def resolved_groq_request_budget(self) -> int:
        """Return max total (input + output) tokens allowed per Groq QA call."""
        return max(1024, self.groq_tpm_limit - self.groq_safety_margin_tokens)

    @property
    def resolved_embedding_provider(self) -> str:
        """Return configured embedding provider or default 'gemini'."""
        return (self.embedding_provider or "gemini").strip().lower()

    @property
    def resolved_embedding_model(self) -> str:
        """Return configured embedding model or default 'gemini-embedding-001'."""
        return (self.embedding_model or "gemini-embedding-001").strip()

    @property
    def resolved_embedding_dim(self) -> int:
        """Return configured embedding dimensionality or default 768."""
        return self.embedding_dim or 768

    def get_embedding_api_key(self) -> str | None:
        """Return configured API key for the active embedding provider."""
        if self.resolved_embedding_provider == "gemini" and self.gemini_api_key is not None:
            key = self.gemini_api_key.get_secret_value().strip()
            if key:
                return key
        if self.embedding_api_key is not None:
            key = self.embedding_api_key.get_secret_value().strip()
            if key:
                return key
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear cached settings (primarily for isolated tests)."""
    get_settings.cache_clear()
