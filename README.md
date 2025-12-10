# JSON ↔ Text RAG API

A FastAPI-based Retrieval-Augmented Generation (RAG) system that converts between JSON and natural language text using Ollama LLM and FAISS vector storage.

## Features

- **Text to JSON**: Convert natural language descriptions into structured JSON.
- **JSON to Text**: Generate human-readable descriptions from JSON objects.
- **RAG-Powered**: Uses vector similarity search to retrieve relevant examples for better conversions.
- **Duplicate Detection & Cleanup**: Prevents ingestion of duplicate examples and provides an endpoint to verify and clean up the vector store.
- **Prompt History**: Tracks and stores the last 5 prompts sent to the model.
- **Persistent Storage**: FAISS index, prompt history, and document hashes persist across container restarts.

## Architecture

- **FastAPI**: REST API framework
- **Ollama**: Local LLM (llama3.1:8b)
- **LangChain**: LLM orchestration and RAG chains
- **FAISS**: Vector database for similarity search
- **Docker Compose**: Container orchestration with three services:
  - `rag-api`: The main FastAPI application
  - `ollama`: LLM inference server
  - `curl`: Helper container for testing API endpoints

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
  "ingestion_time": "120.45s",
  "hash": "..."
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

### Get Document Hashes
```bash
GET /document-hashes
```
Returns the total count and list of all unique document hashes currently tracked in the vector store.

### Verify and Cleanup Duplicates
```bash
POST /verify-and-cleanup-duplicates
```
Scans the entire FAISS index for duplicate entries, rebuilds the index with only unique documents, and returns a summary of the operation. This is useful for maintaining data integrity.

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
├── Dockerfile.gpu             # GPU-specific container definition
├── docker-compose.yml         # Service orchestration
├── docker-compose.gpu.yml     # GPU-specific service overrides
├── context_examples.json      # Training examples for RAG
├── faiss_index/               # Vector database (persisted in Docker volume)
├── prompt_history.json        # Logged prompts (created at runtime, persisted)
└── document_hashes.json       # Hashes of ingested documents (created at runtime, persisted)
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
# List volumes to find the correct name (format: <directory-name>_faiss_data)
docker volume ls
# Remove the volume (replace with your actual volume name)
docker volume rm <your-directory-name>_faiss_data
docker compose up
```

### View Logs
```bash
docker compose logs -f rag-api
```

## Docker Compose Commands

Here are some common commands for managing the application with Docker Compose:

| Command | Description |
| --- | --- |
| `docker compose up -d` | Start all services in detached mode (in the background). |
| `docker compose down` | Stop and remove all containers, networks, and volumes. |
| `docker compose ps` | List all running service containers. |
| `docker compose logs -f` | Follow the logs from all running services. |
| `docker compose logs -f <service_name>` | Follow logs for a specific service (e.g., `rag-api`, `ollama`). |
| `docker compose exec <service> <cmd>` | Execute a command inside a running service container. |
| `docker compose build` | Rebuild the service images. |
| `docker compose pull` | Pull the latest images for all services. |

## GPU Acceleration

To run the application with GPU acceleration, you must have:
1. An NVIDIA GPU
2. [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed
3. Docker configured to use the NVIDIA runtime (verify with `docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi`)

The `docker-compose.gpu.yml` file overrides the base `docker-compose.yml` to enable GPU access for both the `ollama` and `rag-api` services.

**To start the services in GPU mode, run:**
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```
This command merges the configurations, builds the GPU-specific `rag-api` image using `Dockerfile.gpu`, and starts the containers with GPU resources allocated.

**To verify GPU is being used:**
```bash
docker compose exec ollama nvidia-smi
```

## Performance Notes

- **Embedding Generation**: Significantly faster on GPU.
- **Inference**: Text-to-JSON conversion takes ~1-3 seconds per request on GPU.
- **GPU Acceleration**: Enabled by using the `docker-compose.gpu.yml` override file. See the "GPU Acceleration" section for details.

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
