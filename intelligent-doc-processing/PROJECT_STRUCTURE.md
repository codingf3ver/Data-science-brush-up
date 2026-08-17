# Project Structure

```
intelligent-doc-processing/
│
├── .github/
│   └── workflows/
│       └── ci.yml                    # GitHub Actions CI/CD pipeline
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── endpoints/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── upload.py         # Document upload endpoint
│   │   │   │   ├── documents.py      # Document CRUD operations
│   │   │   │   ├── search.py         # Semantic search endpoint
│   │   │   │   └── query.py          # RAG Q&A endpoint
│   │   │   └── __init__.py           # API router aggregation
│   │   │
│   │   ├── core/
│   │   │   ├── __init__.py
│   │   │   ├── config.py             # Application configuration
│   │   │   └── logging_config.py     # Logging setup
│   │   │
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── document.py           # Document database model (TODO)
│   │   │   └── user.py               # User model (TODO)
│   │   │
│   │   ├── schemas/
│   │   │   ├── __init__.py
│   │   │   └── document.py           # Pydantic schemas
│   │   │
│   │   ├── services/
│   │   │   ├── __init__.py
│   │   │   ├── document_processor.py # Main processing orchestrator
│   │   │   ├── document_service.py   # Document retrieval service
│   │   │   ├── ocr_service.py        # OCR extraction (TODO)
│   │   │   ├── classifier_service.py # Document classification (TODO)
│   │   │   ├── metadata_service.py   # Metadata extraction (TODO)
│   │   │   ├── embedding_service.py  # Vector embeddings (TODO)
│   │   │   ├── rag_service.py        # RAG Q&A service
│   │   │   ├── search_service.py     # Semantic search
│   │   │   ├── s3_service.py         # S3 operations (TODO)
│   │   │   ├── sqs_service.py        # SQS operations (TODO)
│   │   │   └── celery_worker.py      # Celery tasks (TODO)
│   │   │
│   │   ├── utils/
│   │   │   ├── __init__.py
│   │   │   ├── file_utils.py         # File handling utilities (TODO)
│   │   │   └── text_processing.py    # Text processing utilities (TODO)
│   │   │
│   │   ├── __init__.py
│   │   └── main.py                   # FastAPI application entry point
│   │
│   ├── tests/
│   │   ├── __init__.py
│   │   ├── test_main.py              # Basic API tests
│   │   ├── test_upload.py            # Upload endpoint tests (TODO)
│   │   ├── test_search.py            # Search tests (TODO)
│   │   └── test_rag.py               # RAG tests (TODO)
│   │
│   └── requirements.txt              # Python dependencies
│
├── infrastructure/
│   ├── docker/
│   │   ├── Dockerfile.backend        # Backend container
│   │   └── Dockerfile.worker         # Worker container (TODO)
│   │
│   ├── terraform/
│   │   ├── main.tf                   # Main Terraform config (TODO)
│   │   ├── variables.tf              # Terraform variables (TODO)
│   │   ├── outputs.tf                # Terraform outputs (TODO)
│   │   ├── ecs.tf                    # ECS configuration (TODO)
│   │   ├── rds.tf                    # RDS configuration (TODO)
│   │   ├── s3.tf                     # S3 configuration (TODO)
│   │   └── sqs.tf                    # SQS configuration (TODO)
│   │
│   └── k8s/
│       ├── deployment.yaml           # Kubernetes deployment (TODO)
│       └── service.yaml              # Kubernetes service (TODO)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb     # Data exploration (TODO)
│   ├── 02_ocr_experiments.ipynb      # OCR testing (TODO)
│   ├── 03_classification.ipynb       # Classification experiments (TODO)
│   └── 04_rag_testing.ipynb          # RAG testing (TODO)
│
├── scripts/
│   ├── seed_db.py                    # Database seeding (TODO)
│   ├── test_upload.sh                # Upload test script (TODO)
│   └── deploy.sh                     # Deployment script (TODO)
│
├── docs/
│   ├── architecture.md               # System architecture
│   ├── deployment.md                 # Deployment guide
│   ├── api.md                        # API documentation (TODO)
│   └── development.md                # Development guide (TODO)
│
├── .env.example                      # Example environment variables
├── .gitignore                        # Git ignore rules
├── docker-compose.yml                # Docker Compose configuration
├── Makefile                          # Common commands
├── pytest.ini                        # Pytest configuration
├── README.md                         # Project documentation
└── PROJECT_STRUCTURE.md              # This file

```

## Implementation Priority

### Phase 1: Core Infrastructure ✅
- [x] Project structure
- [x] FastAPI setup
- [x] Configuration management
- [x] Docker setup
- [x] Basic API endpoints (placeholders)
- [x] Testing framework
- [x] CI/CD pipeline

### Phase 2: Storage & Processing (NEXT)
- [ ] S3 integration
- [ ] PostgreSQL models & migrations
- [ ] OCR service (Tesseract + Textract)
- [ ] Document upload implementation
- [ ] Celery worker setup
- [ ] SQS integration

### Phase 3: AI/ML Features
- [ ] OpenAI integration
- [ ] Document classification
- [ ] Metadata extraction
- [ ] Vector database (FAISS)
- [ ] Embedding generation
- [ ] RAG implementation
- [ ] Semantic search

### Phase 4: Production Ready
- [ ] Authentication & authorization
- [ ] Rate limiting
- [ ] Comprehensive tests
- [ ] AWS deployment (Terraform)
- [ ] Monitoring & logging
- [ ] Documentation

### Phase 5: Advanced Features
- [ ] Batch processing
- [ ] Real-time updates (WebSocket)
- [ ] Multi-language support
- [ ] Custom model training
- [ ] Performance optimization

## Key Technologies by Component

| Component | Technology | Purpose |
|-----------|-----------|---------|
| API Framework | FastAPI | REST API |
| Database | PostgreSQL | Metadata storage |
| Vector DB | FAISS | Embeddings |
| Cache/Queue | Redis | Caching & Celery broker |
| Storage | AWS S3 | Document storage |
| Queue | AWS SQS | Async processing |
| OCR | Tesseract + Textract | Text extraction |
| LLM | OpenAI GPT-4 | Classification, RAG, Summarization |
| Embeddings | OpenAI text-embedding-3-small | Vector generation |
| Container | Docker | Containerization |
| Orchestration | AWS ECS/Fargate | Container orchestration |
| IaC | Terraform | Infrastructure |
| CI/CD | GitHub Actions | Automation |
| Testing | pytest | Testing framework |

## Next Steps

1. **Implement S3 Service** (`backend/app/services/s3_service.py`)
2. **Implement OCR Service** (`backend/app/services/ocr_service.py`)
3. **Create Database Models** (`backend/app/models/document.py`)
4. **Setup Alembic Migrations**
5. **Implement Classification Service**
6. **Implement RAG Pipeline**
7. **Add Comprehensive Tests**
8. **Create Terraform Configurations**
9. **Deploy to AWS**

## Development Workflow

1. Create feature branch
2. Implement feature with tests
3. Run tests locally: `make test`
4. Format code: `make format`
5. Lint: `make lint`
6. Push and create PR
7. CI runs automatically
8. Merge to main
9. Auto-deploy to staging (if configured)

## Useful Commands

```bash
# Development
make dev                 # Start development server
make test               # Run tests
make format             # Format code
make lint               # Run linting

# Docker
make docker-build       # Build images
make docker-up          # Start containers
make docker-down        # Stop containers
make docker-logs        # View logs

# Database
make migrate            # Run migrations
make migrate-create msg="message"  # Create migration
```
