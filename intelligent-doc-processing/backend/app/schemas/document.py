from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from datetime import datetime
from enum import Enum


class DocumentType(str, Enum):
    """Document classification types"""
    INVOICE = "invoice"
    BANK_STATEMENT = "bank_statement"
    INSURANCE = "insurance"
    RESUME = "resume"
    CONTRACT = "contract"
    MEDICAL_REPORT = "medical_report"
    RECEIPT = "receipt"
    OTHER = "other"


class ProcessingStatus(str, Enum):
    """Document processing status"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentUploadResponse(BaseModel):
    """Response after document upload"""
    document_id: str
    filename: str
    file_size: int
    s3_key: str
    status: ProcessingStatus
    upload_timestamp: datetime


class DocumentMetadata(BaseModel):
    """Extracted document metadata"""
    vendor: Optional[str] = None
    date: Optional[str] = None
    amount: Optional[float] = None
    currency: Optional[str] = None
    invoice_number: Optional[str] = None
    customer: Optional[str] = None
    policy_number: Optional[str] = None
    account_number: Optional[str] = None
    gstin: Optional[str] = None
    tax_amount: Optional[float] = None
    total_amount: Optional[float] = None
    additional_fields: Optional[Dict[str, Any]] = Field(default_factory=dict)


class Document(BaseModel):
    """Complete document information"""
    id: str
    filename: str
    file_size: int
    file_type: str
    s3_key: str
    document_type: DocumentType
    status: ProcessingStatus
    extracted_text: Optional[str] = None
    summary: Optional[str] = None
    metadata: Optional[DocumentMetadata] = None
    created_at: datetime
    updated_at: datetime
    processed_at: Optional[datetime] = None

    class Config:
        from_attributes = True
