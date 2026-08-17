from fastapi import APIRouter

from app.api.endpoints import upload, documents, search, query

api_router = APIRouter()

# Include all endpoint routers
api_router.include_router(upload.router, prefix="/upload", tags=["upload"])
api_router.include_router(documents.router, prefix="/documents", tags=["documents"])
api_router.include_router(search.router, prefix="/search", tags=["search"])
api_router.include_router(query.router, prefix="/query", tags=["query"])

__all__ = ["api_router"]
