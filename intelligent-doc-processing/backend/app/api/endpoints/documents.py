from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
import logging
from typing import Optional

from app.services.document_service import DocumentService

logger = logging.getLogger(__name__)
router = APIRouter()

doc_service = DocumentService()


@router.get("/{document_id}")
async def get_document(document_id: str):
    """Get document metadata and details"""
    try:
        document = await doc_service.get_document(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "data": document
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get document: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to retrieve document")


@router.get("/{document_id}/summary")
async def get_document_summary(document_id: str):
    """Get AI-generated summary of the document"""
    try:
        summary = await doc_service.get_summary(document_id)
        if not summary:
            raise HTTPException(status_code=404, detail="Summary not available")

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "data": {
                    "document_id": document_id,
                    "summary": summary
                }
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get summary: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to generate summary")


@router.get("/{document_id}/metadata")
async def get_document_metadata(document_id: str):
    """Get extracted metadata (vendor, date, amount, etc.)"""
    try:
        metadata = await doc_service.get_metadata(document_id)
        if not metadata:
            raise HTTPException(status_code=404, detail="Metadata not available")

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "data": {
                    "document_id": document_id,
                    "metadata": metadata
                }
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get metadata: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to retrieve metadata")


@router.get("/")
async def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    document_type: Optional[str] = None
):
    """List all documents with pagination"""
    try:
        documents = await doc_service.list_documents(
            skip=skip,
            limit=limit,
            document_type=document_type
        )

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "data": {
                    "documents": documents,
                    "skip": skip,
                    "limit": limit,
                    "total": len(documents)
                }
            }
        )
    except Exception as e:
        logger.error(f"Failed to list documents: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to list documents")


@router.delete("/{document_id}")
async def delete_document(document_id: str):
    """Delete a document and all associated data"""
    try:
        success = await doc_service.delete_document(document_id)
        if not success:
            raise HTTPException(status_code=404, detail="Document not found")

        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "message": "Document deleted successfully"
            }
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete document: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to delete document")
