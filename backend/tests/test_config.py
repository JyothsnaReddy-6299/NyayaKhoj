"""Tests for environment-based configuration loading."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings, clear_settings_cache


def test_settings_defaults_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_settings_cache()
    for key in (
        "DATABASE_URL",
        "DATASET_ROOT",
        "GROQ_API_KEY",
        "EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL",
        "EMBEDDING_API_KEY",
        "EMBEDDING_DIM",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)
    assert settings.app_name == "NyayaKhoj"
    assert settings.api_v1_prefix == "/api/v1"
    assert settings.get_database_url() is None
    assert settings.dataset_root.name == "Dataset"
    assert settings.dataset_root.exists()
    assert settings.embedding_provider is None
    assert settings.embedding_dim is None


def test_settings_handles_blank_env_values_and_relative_dataset_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "   ")
    monkeypatch.setenv("EMBEDDING_DIM", "")
    monkeypatch.setenv("DATASET_ROOT", "../Dataset")

    settings = Settings(_env_file=None)
    assert settings.get_database_url() is None
    assert settings.embedding_dim is None
    assert isinstance(settings.dataset_root, Path)
    assert settings.dataset_root.is_absolute()
    assert settings.dataset_root.name == "Dataset"


def test_settings_rejects_non_positive_embedding_dim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMBEDDING_DIM", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
