# Architecture

## System Overview

The Intelligent Document Processing Platform is a microservices-based system designed to process, classify, and extract insights from various document types.

## Components

### 1. API Layer (FastAPI)
- **Purpose**: REST API for document operations
- **Endpoints**:
  - `/upload` - Document upload
  - `/documents` - Document CRUD operations
  - `/search` - Semantic search
  - `/query` - RAG-based Q&A

### 2. Processing Services

#### OCR Service
- **Technology**: Tesseract + AWS Textract
- **Purpose**: Extract text from images and PDFs
- **Flow**:
  1. Receive document
  2. Determine if image-based or native PDF
  3. Apply appropriate extraction method
  4. Return extracted text

#### Classification Service
- **Technology**: LLM (GPT-4)
- **Purpose**: Classify documents into categories
- **Categories**:
  - Invoice
  - Bank Statement
  - Insurance
  - Resume
  - Contract
  - Medical Report
  - Other

#### Metadata Extraction Service
- **Technology**: LLM with structured output
- **Purpose**: Extract key information
- **Extracts**:
  - Vendor/Customer names
  - Dates
  - Amounts
  - Policy/Invoice numbers
  - Tax information

#### RAG Service
- **Technology**: LangChain + FAISS + OpenAI
- **Purpose**: Answer questions about documents
- **Flow**:
  1. Split document into chunks
  2. Generate embeddings
  3. Store in vector database
  4. Query with question
  5. Retrieve relevant chunks
  6. Generate answer using LLM

#### Summarization Service
- **Technology**: LLM (GPT-4)
- **Purpose**: Generate document summaries
- **Output**: 2-3 paragraph summary

### 3. Storage Layer

#### PostgreSQL
- **Purpose**: Metadata and structured data
- **Schema**:
  - `documents` - Document metadata
  - `processing_status` - Processing state
  - `metadata` - Extracted information

#### S3
- **Purpose**: Document storage
- **Structure**:
  ```
  bucket/
  ├── uploads/{document_id}/
  │   └── original_file
  └── processed/{document_id}/
      └── extracted_text.txt
  ```

#### Vector Database (FAISS)
- **Purpose**: Document embeddings for semantic search
- **Storage**: Local filesystem (production: managed service)

#### Redis
- **Purpose**: Caching and message queue
- **Uses**:
  - Session management
  - Rate limiting
  - Celery broker

### 4. Async Processing

#### SQS Queue
- **Purpose**: Decouple upload from processing
- **Flow**:
  1. Document uploaded
  2. Message sent to SQS
  3. Worker picks up message
  4. Processing starts
  5. Status updated in database

#### Celery Workers
- **Purpose**: Background job processing
- **Tasks**:
  - OCR processing
  - Classification
  - Metadata extraction
  - Embedding generation

## Data Flow

### Upload Flow
```
User → API → S3 Upload → SQS Queue → Celery Worker
                ↓
           Database (status: pending)
                ↓
           Celery Worker → OCR → Classification → Metadata → Embeddings
                ↓
           Database (status: completed)
```

### Query Flow
```
User → API → Vector DB (retrieve chunks) → LLM (generate answer) → User
```

### Search Flow
```
User → API → Generate Query Embedding → Vector DB Search → Ranked Results → User
```

## AWS Architecture

### Development
- Local Docker Compose
- LocalStack for AWS services (optional)

### Production
```
Internet Gateway
     ↓
Application Load Balancer
     ↓
ECS Fargate (API)
     ↓
├── S3 (documents)
├── RDS PostgreSQL (metadata)
├── SQS (queue)
└── Lambda/ECS Workers (processing)
     ↓
CloudWatch (logs & metrics)
```

## Security

1. **Authentication**: JWT tokens
2. **Authorization**: Role-based access control
3. **Data Encryption**:
   - At rest: S3 encryption, RDS encryption
   - In transit: TLS/HTTPS
4. **API Rate Limiting**: Redis-based
5. **Input Validation**: Pydantic schemas

## Scalability

1. **Horizontal Scaling**:
   - ECS auto-scaling based on CPU/memory
   - Multiple Celery workers

2. **Vertical Scaling**:
   - Adjustable instance sizes
   - Database read replicas

3. **Caching**:
   - Redis for frequently accessed data
   - CloudFront for static assets

## Monitoring

1. **Logs**: CloudWatch Logs
2. **Metrics**: CloudWatch Metrics
3. **Tracing**: AWS X-Ray (optional)
4. **Alerts**: CloudWatch Alarms

## Future Enhancements

1. Real-time WebSocket updates for processing status
2. Batch document processing
3. Multi-language support
4. Custom model training for classification
5. Document comparison features
