# JSON ↔ Text RAG API

A FastAPI-based Retrieval-Augmented Generation (RAG) system that converts between JSON and natural language text using Ollama LLM and FAISS vector storage.

## Features

- **Text to JSON**: Convert natural language descriptions into structured JSON
- **JSON to Text**: Generate human-readable descriptions from JSON objects
- **RAG-Powered**: Uses vector similarity search to retrieve relevant examples for better conversions
- **Prompt History**: Tracks and stores the last 5 prompts sent to the model
- **Persistent Storage**: FAISS index and prompt history persist across container restarts

## Architecture

- **FastAPI**: REST API framework
- **Ollama**: Local LLM (llama3.1:8b)
- **LangChain**: LLM orchestration and RAG chains
- **FAISS**: Vector database for similarity search
- **Docker Compose**: Container orchestration

## Prerequisites

- Docker and Docker Compose
- At least 16GB RAM (for running llama3.1:8b)
- Python 3.12+ (if running locally)

## Quick Start

1. **Start the services**:
```bash
docker compose up
```

2. **Wait for initialization** (takes ~20-30 seconds):
```bash
docker compose exec curl curl http://rag-api:8001/health
```

3. **Ingest example data** (takes ~8 minutes):
```bash
docker compose exec curl curl -X POST http://rag-api:8001/ingest-paired
```

## API Endpoints

### Health Check
```bash
GET /health
```
Returns the initialization status of the API.

### Ingest Paired Examples
```bash
POST /ingest-paired
```
Loads JSON/text pairs from `context_examples.json` into the vector store.

### Ingest Single Example
```bash
POST /ingest-example
Content-Type: application/json

{
  "json": {
    "name": "string",
    "age": "integer",
    "email": "string",
    "hobbies": ["string"],
    "isActive": "boolean"
  },
  "text": "A user profile containing name, age, email, list of hobbies, and active status."
}
```

Response:
```json
{
  "success": true,
  "message": "Example added to vector store",
  "ingestion_time": "120.45s"
}
```

Adds a single JSON/text pair directly to the vector store without modifying the context file.

### Text to JSON
```bash
POST /text-to-json
Content-Type: application/json

{
  "text": "A user profile containing name, age, email, list of hobbies, and active status."
}
```

Response:
```json
{
  "json": {
    "name": "string",
    "age": "integer",
    "email": "string",
    "hobbies": ["string"],
    "isActive": "boolean"
  }
}
```

### JSON to Text
```bash
POST /json-to-text
Content-Type: application/json

{
  "json_str": "{\"name\":\"John\",\"age\":30}"
}
```

Response:
```json
{
  "description": "A user profile with name John and age 30."
}
```

### Prompt History
```bash
GET /prompt-history
```
Returns the last 5 prompts sent to the model with timestamps, inputs, and outputs.

## Configuration

### Retrieval Settings
The system retrieves the top `k` most similar examples for context. Default is `k=2`.

To change this, edit `main.py`:
```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
```

### Context Examples
Add your own JSON/text pairs to `context_examples.json`:
```json
[
  {
    "json": { "field": "value" },
    "text": "Description of the JSON structure"
  }
]
```

## File Structure

```
.
├── main.py                    # FastAPI application
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Container image definition
├── docker-compose.yml         # Service orchestration
├── context_examples.json      # Training examples for RAG
├── faiss_index/              # Vector database (persisted)
└── prompt_history.json       # Logged prompts (persisted)
```

## Development

### Local Setup
```bash
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8001
```

### Clear FAISS Index
```bash
docker compose down
docker volume rm json-rag-tool_faiss_data
docker compose up
```

### View Logs
```bash
docker compose logs -f rag-api
```

## Performance Notes

- **Embedding Generation**: Takes ~8 minutes for 4 examples on CPU
- **Inference**: Text-to-JSON conversion takes ~5-10 seconds per request
- **GPU Acceleration**: Not currently configured (CPU-only mode)

## Troubleshooting

### Model Not Found
If you see "model 'llama3.1:8b' not found", pull the model:
```bash
docker compose exec ollama ollama pull llama3.1:8b
```

### Slow Ingestion
Embedding generation is CPU-intensive. Consider:
- Reducing the number of examples
- Using a smaller model
- Adding GPU support

### API Not Ready
Check initialization status:
```bash
docker compose exec curl curl http://rag-api:8001/health
```

## License

MIT
