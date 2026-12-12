"""Tests for FastAPI app startup and GET /api/v1/health."""

from fastapi.testclient import TestClient

from app.api.deps import get_app_settings, get_db_health_status
from app.core.config import Settings, clear_settings_cache
from app.main import create_app


def test_health_endpoint_without_database_configured(monkeypatch) -> None:
    clear_settings_cache()
    monkeypatch.setenv("DATABASE_URL", "")

    app = create_app()
    app.dependency_overrides[get_app_settings] = lambda: Settings(_env_file=None)
    app.dependency_overrides[get_db_health_status] = lambda: (
        "not_configured",
        "DATABASE_URL is not configured.",
    )
    client = TestClient(app)
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["app_name"] == "NyayaKhoj"
    assert payload["dataset_root_exists"] is True
    assert payload["database"]["status"] == "not_configured"
    assert "postgresql://" not in str(payload).lower()


def test_health_endpoint_when_database_connected() -> None:
    clear_settings_cache()
    app = create_app()
    app.dependency_overrides[get_db_health_status] = lambda: (
        "connected",
        "PostgreSQL connection succeeded.",
    )

    client = TestClient(app)
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == {
        "status": "connected",
        "detail": "PostgreSQL connection succeeded.",
    }
