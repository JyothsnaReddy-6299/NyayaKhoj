"""Top-level API v1 router."""

from fastapi import APIRouter

from app.api.v1.citations import router as citations_router
from app.api.v1.documents import router as documents_router
from app.api.v1.health import router as health_router
from app.api.v1.qa import router as qa_router
from app.api.v1.search import router as search_router

api_v1_router = APIRouter()
api_v1_router.include_router(health_router)
api_v1_router.include_router(search_router)
api_v1_router.include_router(qa_router)
api_v1_router.include_router(documents_router)
api_v1_router.include_router(citations_router)
