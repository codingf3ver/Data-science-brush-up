from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
import logging
from typing import Optional

from app.schemas.document import DocumentUploadResponse
from app.services.document_processor import DocumentProcessor
from app.core.config import settings

logger = logging.getLogger(__name__)
router = APIRouter()

# Initialize document processor
doc_processor = DocumentProcessor()


@router.post("/", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None
):
    """
    Upload a document for processing

    Supports: PDF, PNG, JPG, JPEG, TIFF
    Max size: 10MB

    Process:
    1. Validate file
    2. Upload to S3
    3. Queue for async processing (OCR, Classification, Embedding)
    """
    try:
        # Validate file extension
        file_ext = file.filename.split('.')[-1].lower()
        if file_ext not in settings.get_allowed_extensions_set():
            raise HTTPException(
                status_code=400,
                detail=f"File type not allowed. Allowed types: {', '.join(settings.ALLOWED_EXTENSIONS)}"
            )

        # Validate file size
        contents = await file.read()
        if len(contents) > settings.MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Max size: {settings.MAX_UPLOAD_SIZE / 1024 / 1024}MB"
            )

        # Reset file pointer
        await file.seek(0)

        # Process document
        logger.info(f"Processing upload: {file.filename}")

        if settings.ENABLE_ASYNC_PROCESSING:
            # Queue for background processing
            result = await doc_processor.queue_document(file, contents)
            logger.info(f"Document queued for processing: {result['document_id']}")
        else:
            # Process synchronously
            result = await doc_processor.process_document(file, contents)
            logger.info(f"Document processed: {result['document_id']}")

        return JSONResponse(
            status_code=201,
            content={
                "status": "success",
                "message": "Document uploaded successfully",
                "data": result
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.get("/status/{document_id}")
async def get_upload_status(document_id: str):
    """Get processing status of an uploaded document"""
    try:
        status = await doc_processor.get_processing_status(document_id)
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "data": status
            }
        )
    except Exception as e:
        logger.error(f"Failed to get status: {str(e)}", exc_info=True)
        raise HTTPException(status_code=404, detail="Document not found")
