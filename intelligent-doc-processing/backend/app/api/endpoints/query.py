from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
import logging
from pydantic import BaseModel

from app.services.rag_service import RAGService

logger = logging.getLogger(__name__)
router = APIRouter()

rag_service = RAGService()


class QueryRequest(BaseModel):
    document_id: str
    question: str


class QueryResponse(BaseModel):
    document_id: str
    question: str
    answer: str
    sources: list


@router.post("/", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    """
    Ask questions about a specific document using RAG

    Examples:
    - "What is the invoice amount?"
    - "When does this contract expire?"
    - "Who is the vendor?"
    """
    try:
        if not request.question or len(request.question.strip()) == 0:
            raise HTTPException(status_code=400, detail="Question cannot be empty")

        result = await rag_service.query(
            document_id=request.document_id,
            question=request.question
        )

        if not result:
            raise HTTPException(
                status_code=404,
                detail="Document not found or not processed yet"
            )

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "data": result
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Query failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Query processing failed")
