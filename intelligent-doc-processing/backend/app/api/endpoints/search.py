from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
import logging
from pydantic import BaseModel

from app.services.search_service import SearchService

logger = logging.getLogger(__name__)
router = APIRouter()

search_service = SearchService()


class SearchRequest(BaseModel):
    query: str
    limit: int = 10
    document_type: str | None = None


@router.post("/")
async def search_documents(request: SearchRequest):
    """
    Semantic search across all documents

    Uses vector embeddings to find relevant documents
    """
    try:
        if not request.query or len(request.query.strip()) == 0:
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        results = await search_service.search(
            query=request.query,
            limit=request.limit,
            document_type=request.document_type
        )

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "data": {
                    "query": request.query,
                    "results": results,
                    "count": len(results)
                }
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Search failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Search failed")
