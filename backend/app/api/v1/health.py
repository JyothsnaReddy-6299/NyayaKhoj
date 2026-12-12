"""Health check endpoint for NyayaKhoj backend."""

from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.deps import get_app_settings, get_db_health_status
from app.core.config import Settings

router = APIRouter(tags=["health"])


class DatabaseHealth(BaseModel):
    """Sanitized database connectivity status (no credentials exposed)."""

    status: Literal["connected", "not_configured", "unreachable"]
    detail: str


class HealthResponse(BaseModel):
    """Response schema for GET /api/v1/health."""

    status: Literal["ok", "degraded"]
    app_name: str
    environment: str
    dataset_root_exists: bool
    database: DatabaseHealth


@router.get("/health", response_model=HealthResponse, summary="Application and database health check")
def health_check(
    settings: Settings = Depends(get_app_settings),
    db_health: tuple[str, str] = Depends(get_db_health_status),
) -> HealthResponse:
    """Report application status and PostgreSQL connectivity without exposing credentials."""
    db_status, db_detail = db_health
    app_status: Literal["ok", "degraded"] = "ok" if db_status == "connected" else "degraded"

    return HealthResponse(
        status=app_status,
        app_name=settings.app_name,
        environment=settings.app_env,
        dataset_root_exists=settings.dataset_root.exists(),
        database=DatabaseHealth(
            status=db_status,  # type: ignore[arg-type]
            detail=db_detail,
        ),
    )
