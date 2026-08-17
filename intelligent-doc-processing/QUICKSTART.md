# Quickstart Guide

Get the Intelligent Document Processing Platform running in 5 minutes!

## Prerequisites

- Python 3.11+
- Docker & Docker Compose
- OpenAI API Key (for LLM features)

## Option 1: Docker (Recommended)

### 1. Setup Environment

```bash
cd intelligent-doc-processing
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:
```bash
OPENAI_API_KEY=sk-your-key-here
```

### 2. Start All Services

```bash
docker-compose up --build
```

This starts:
- FastAPI Backend (port 8000)
- PostgreSQL Database (port 5432)
- Redis (port 6379)
- Celery Worker
- pgAdmin (port 5050)

### 3. Test the API

```bash
# Health check
curl http://localhost:8000/health

# View API documentation
open http://localhost:8000/api/v1/docs
```

### 4. Upload a Document

```bash
curl -X POST "http://localhost:8000/api/v1/upload/" \
  -F "file=@/path/to/your/document.pdf"
```

## Option 2: Local Development

### 1. Create Virtual Environment

```bash
cd intelligent-doc-processing
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r backend/requirements.txt
```

### 3. Setup Environment

```bash
cp .env.example .env
# Edit .env with your configuration
```

### 4. Start Development Server

```bash
make dev
# Or manually:
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Access the API

- API: http://localhost:8000
- Docs: http://localhost:8000/api/v1/docs
- Redoc: http://localhost:8000/api/v1/redoc

## Testing the API

### Upload a Document

```python
import requests

files = {'file': open('invoice.pdf', 'rb')}
response = requests.post('http://localhost:8000/api/v1/upload/', files=files)
print(response.json())
```

### Query a Document (RAG)

```python
import requests

data = {
    "document_id": "doc-xxx",
    "question": "What is the invoice amount?"
}
response = requests.post('http://localhost:8000/api/v1/query/', json=data)
print(response.json())
```

### Search Documents

```python
import requests

data = {
    "query": "insurance policy",
    "limit": 10
}
response = requests.post('http://localhost:8000/api/v1/search/', json=data)
print(response.json())
```

### Get Document Summary

```bash
curl http://localhost:8000/api/v1/documents/{document_id}/summary
```

## Development Commands

```bash
# Run tests
make test

# Format code
make format

# Lint code
make lint

# View Docker logs
make docker-logs

# Stop all services
make docker-down
```

## Next Steps

1. **Implement Full Features**: The current setup has placeholder services. Next steps:
   - Implement S3 integration
   - Add OCR processing
   - Complete classification service
   - Implement RAG pipeline
   - Add vector database

2. **Check Documentation**:
   - [Architecture](docs/architecture.md)
   - [Deployment Guide](docs/deployment.md)
   - [Project Structure](PROJECT_STRUCTURE.md)

3. **Run Tests**:
   ```bash
   pytest backend/tests/ -v
   ```

4. **Customize Configuration**:
   - Edit `backend/app/core/config.py`
   - Modify `.env` for your needs

## Troubleshooting

### Port Already in Use

```bash
# Find and kill process using port 8000
lsof -ti:8000 | xargs kill -9
```

### Docker Issues

```bash
# Clean up Docker
docker-compose down -v
docker system prune -a
```

### Database Connection Failed

```bash
# Check if PostgreSQL is running
docker-compose ps

# View PostgreSQL logs
docker-compose logs postgres
```

### Import Errors

```bash
# Reinstall dependencies
pip install -r backend/requirements.txt --force-reinstall
```

## Project Status

✅ **Completed**:
- Project structure
- FastAPI setup
- Docker configuration
- Basic API endpoints
- Configuration management
- Testing framework
- CI/CD pipeline

🚧 **In Progress**:
- OCR integration
- S3 service
- Database models
- LLM services

📋 **Planned**:
- Full RAG implementation
- Authentication
- AWS deployment
- Monitoring

## Support

For issues or questions:
1. Check [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)
2. Review [docs/architecture.md](docs/architecture.md)
3. Open an issue on GitHub

## License

MIT License
