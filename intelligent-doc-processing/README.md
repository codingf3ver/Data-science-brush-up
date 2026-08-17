# Intelligent Document Processing Platform

A production-ready document processing system using OCR, LLM classification, RAG, and AWS services.

## Features

- 📄 **Document Upload & Storage**: Support for PDF, images, and scanned documents
- 🔍 **OCR Processing**: Extract text using Tesseract and AWS Textract
- 🏷️ **Document Classification**: AI-powered classification (Invoice, Bank Statement, Insurance, Resume, etc.)
- 💬 **RAG Q&A**: Ask questions about your documents
- 📝 **Summarization**: Auto-generate document summaries
- 🔎 **Semantic Search**: Vector-based document search
- ⚡ **Async Processing**: SQS + Lambda/ECS worker architecture
- 🐳 **Containerized**: Full Docker support
- ☁️ **AWS Native**: ECS, S3, Lambda, SQS, CloudWatch

## Architecture

```
User → FastAPI Backend → [OCR Service, LLM Service]
                        ↓
                [S3, Vector DB, Metadata DB]
                        ↓
                    ECS Fargate
                        ↓
                  CloudWatch Logs
```

## Tech Stack

**Backend**: Python, FastAPI, LangChain  
**ML/AI**: OpenAI, FAISS, Tesseract, AWS Textract  
**Data**: Pandas, NumPy, Pillow  
**Infrastructure**: Docker, AWS ECS/Fargate, S3, Lambda, SQS  
**Monitoring**: CloudWatch  
**CI/CD**: GitHub Actions  
**Testing**: pytest  

## Project Structure

```
intelligent-doc-processing/
├── backend/
│   ├── app/
│   │   ├── api/          # API endpoints
│   │   ├── core/         # Config, security, logging
│   │   ├── models/       # Database models
│   │   ├── schemas/      # Pydantic schemas
│   │   ├── services/     # Business logic (OCR, LLM, RAG)
│   │   └── utils/        # Helper functions
│   └── tests/
├── infrastructure/
│   ├── docker/           # Dockerfiles
│   ├── terraform/        # AWS infrastructure as code
│   └── k8s/              # Kubernetes manifests (optional)
├── notebooks/            # Jupyter notebooks for experimentation
├── scripts/              # Deployment and utility scripts
└── docs/                 # Documentation
```

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- AWS Account (for production)
- OpenAI API Key

### Local Development

1. **Clone and setup**:
```bash
cd intelligent-doc-processing
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r backend/requirements.txt
```

2. **Configure environment**:
```bash
cp .env.example .env
# Edit .env with your API keys and AWS credentials
```

3. **Run with Docker Compose**:
```bash
docker-compose up --build
```

4. **Access the API**:
- API: http://localhost:8000
- Docs: http://localhost:8000/docs
- Redoc: http://localhost:8000/redoc

## API Endpoints

### Upload Document
```bash
POST /api/v1/upload
Content-Type: multipart/form-data

curl -X POST "http://localhost:8000/api/v1/upload" \
  -F "file=@invoice.pdf"
```

### Query Document (RAG)
```bash
POST /api/v1/query
Content-Type: application/json

{
  "document_id": "doc-123",
  "question": "What is the invoice amount?"
}
```

### Get Summary
```bash
GET /api/v1/documents/{document_id}/summary
```

### Search Documents
```bash
POST /api/v1/search
Content-Type: application/json

{
  "query": "insurance policy expiring in 2024",
  "limit": 10
}
```

## AWS Deployment

### Using Terraform

```bash
cd infrastructure/terraform
terraform init
terraform plan
terraform apply
```

### Manual ECS Setup

See [docs/deployment.md](docs/deployment.md) for detailed instructions.

## Development

### Running Tests
```bash
pytest backend/tests/ -v --cov=app
```

### Code Quality
```bash
# Format
black backend/

# Lint
flake8 backend/

# Type check
mypy backend/
```

## Environment Variables

See `.env.example` for required configuration:

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_REGION`
- `S3_BUCKET_NAME`
- `OPENAI_API_KEY`
- `DATABASE_URL`
- `VECTOR_DB_PATH`

## Monitoring

- **CloudWatch Logs**: All application logs
- **CloudWatch Metrics**: Custom metrics for processing times
- **X-Ray**: Distributed tracing (optional)

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License

## Contact

For questions or support, please open an issue.
