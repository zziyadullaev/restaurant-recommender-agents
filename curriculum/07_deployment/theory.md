# Module 7: Deployment — Containerization, Orchestration, and Environment Management

## Overview

Deployment transforms a working local application into a reproducible, portable, and production-ready service. For GenAI applications, deployment carries additional complexity: external API dependencies (LLM providers, observability platforms), stateful components (vector databases), and multi-service architectures (API + UI layers).

This module covers three pillars of modern deployment:
1. **Docker containerization** — packaging your application with all dependencies into an immutable, portable unit
2. **Service orchestration** — composing multiple containers into a cohesive system with networking, volumes, and lifecycle management
3. **Environment management** — handling secrets, configuration, and environment-specific behavior safely across deployment targets

---

## 1. Docker Containerization

### Why Containers for GenAI Applications

GenAI applications have particularly complex dependency graphs: ML libraries (sentence-transformers, torch), API clients (langchain, anthropic), data stores (chromadb), and web frameworks (fastapi, streamlit). Containers freeze the entire dependency tree — OS packages, Python versions, native libraries — into a reproducible image.

### Multi-Stage Builds

Multi-stage builds separate the build environment from the runtime environment. This is critical for Python ML applications where build-time dependencies (compilers, headers) are substantial but unnecessary at runtime.

```dockerfile
# Stage 1: Build — install all dependencies including those requiring compilation
FROM python:3.11-slim as builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Stage 2: Runtime — minimal image with only installed packages
FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /install /usr/local
COPY src/ ./src/
COPY data/ ./data/
EXPOSE 8000
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

**Key principles:**
- The `builder` stage handles `pip install` — any compilation, wheel building, or native extension compilation happens here
- The runtime stage copies only the installed packages (`/install`) without build tooling
- Final image size can be 60-80% smaller than a single-stage equivalent

### Layer Caching Strategy

Docker builds layers from top to bottom. When a layer changes, all subsequent layers are rebuilt. Structure your Dockerfile to maximize cache hits:

```dockerfile
# Rarely changes — cached long-term
FROM python:3.11-slim as builder
WORKDIR /app

# Changes only when dependencies change — cached until requirements.txt is modified
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Changes frequently — rebuilt on every code change
COPY src/ ./src/
COPY data/ ./data/
```

The dependency installation layer (the most time-consuming step) is only rebuilt when `requirements.txt` changes. Code changes trigger only the final `COPY` layers.

### Security Considerations

- **Non-root execution**: Run the application as a non-root user inside the container
- **Minimal base images**: `python:3.11-slim` over `python:3.11` eliminates unnecessary system packages
- **No secrets in images**: Never `COPY .env` or embed API keys in the Dockerfile — use runtime environment injection
- **Pin base image digests** in production: `FROM python:3.11-slim@sha256:abc123...` prevents supply chain drift
- **Scan images**: Use `docker scout` or `trivy` to detect known CVEs in base images and dependencies

```dockerfile
# Security-hardened runtime stage
FROM python:3.11-slim
RUN useradd --create-home appuser
WORKDIR /app
COPY --from=builder /install /usr/local
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser data/ ./data/
USER appuser
EXPOSE 8000
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## 2. Service Orchestration with Docker Compose

### Multi-Service Architecture

The Restaurant Recommender runs as two services:
- **api**: The FastAPI backend serving the recommendation endpoint
- **ui**: The Streamlit frontend consuming the API

Docker Compose defines these services, their networking, shared state, and lifecycle in a single declarative file.

```yaml
version: "3.8"

services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - chroma_data:/app/chroma_db
    env_file:
      - .env
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  ui:
    build: .
    ports:
      - "8501:8501"
    env_file:
      - .env
    depends_on:
      api:
        condition: service_healthy
    command: ["streamlit", "run", "src/ui/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]

volumes:
  chroma_data:
    driver: local
```

### Networking

Docker Compose creates a default network for all services in the file. Services communicate using their service name as a hostname:

- The UI service connects to `http://api:8000/api/v1/recommend` — not `localhost`
- Port mappings (`"8000:8000"`) expose services to the host machine; inter-service communication uses internal ports directly
- For production, consider creating explicit named networks to isolate concerns (e.g., a `frontend` network for UI and a `backend` network for API + DB)

### Volumes and State Persistence

ChromaDB persists embeddings to disk. Without a volume, container restarts would lose all ingested data:

```yaml
volumes:
  chroma_data:
    driver: local
```

The named volume `chroma_data` is mounted at `/app/chroma_db` inside the `api` container. It persists across container restarts, rebuilds, and even `docker-compose down` (unless `--volumes` is passed).

### Health Checks

Health checks determine when a service is ready to accept traffic. The `depends_on: condition: service_healthy` pattern ensures the UI doesn't start until the API is confirmed healthy:

```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
  interval: 30s    # Check every 30 seconds
  timeout: 10s     # Fail if no response in 10 seconds
  retries: 3       # Mark unhealthy after 3 consecutive failures
```

This is essential for GenAI applications where the API may need time to load models or establish connections to external services before accepting requests.

### Restart Policies

For production deployments, add restart policies to handle transient failures:

```yaml
services:
  api:
    restart: unless-stopped
    # ...
  ui:
    restart: on-failure
    # ...
```

- `unless-stopped`: Restart always, except when explicitly stopped — suitable for the primary API service
- `on-failure`: Restart only on non-zero exit codes — suitable for services that should stop cleanly on success

---

## 3. Environment Management

### The Secrets Problem

GenAI applications depend on external API keys (Anthropic, LangSmith) and infrastructure configuration (database paths, model names). These must be:
1. **Never committed to source control** — rotate immediately if exposed
2. **Injected at runtime** — containers receive configuration through environment variables
3. **Scoped per environment** — development, staging, and production use different keys and endpoints

### `.env` Files and `env_file` Directive

The `.env` file pattern provides a local secrets store that Docker Compose reads at startup:

```bash
# .env (never committed — listed in .gitignore)
ANTHROPIC_API_KEY=sk-ant-...
LANGCHAIN_API_KEY=ls-...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=restaurant-recommender
CHROMA_PERSIST_DIRECTORY=./chroma_db
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

The `.env.example` file documents required variables without real values — this IS committed:

```bash
# .env.example (committed to source control)
ANTHROPIC_API_KEY=your-anthropic-api-key-here
LANGCHAIN_API_KEY=your-langsmith-api-key-here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=restaurant-recommender
CHROMA_PERSIST_DIRECTORY=./chroma_db
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

### Environment Variable Hierarchy

Variables are resolved in this precedence (highest to lowest):
1. Shell environment (already exported in the terminal)
2. `docker-compose.yml` `environment:` block
3. `.env` file referenced by `env_file:`
4. Dockerfile `ENV` instructions
5. Application defaults (e.g., Pydantic `Settings` defaults)

This allows production deployments to override `.env` values via platform-specific secret managers without modifying any files.

### Pydantic Settings Integration

The application uses `pydantic-settings` to validate and load environment variables at startup:

```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    anthropic_api_key: str                    # Required — no default, fails fast if missing
    anthropic_model: str = "claude-sonnet-4-20250514"  # Optional with default
    langchain_tracing_v2: bool = True
    langchain_api_key: str                    # Required
    langchain_project: str = "restaurant-recommender"
    chroma_persist_directory: str = "./chroma_db"
    embedding_model: str = "all-MiniLM-L6-v2"

    class Config:
        env_file = ".env"
```

If a required variable is missing, the application fails immediately at startup with a clear validation error — not at the point of first use deep inside an LLM call.

### Production Secret Management

For production deployments beyond local Docker Compose:
- **AWS**: Use AWS Secrets Manager or SSM Parameter Store, injected via ECS task definitions
- **GCP**: Use Secret Manager, mounted as volumes or injected as environment variables in Cloud Run
- **Kubernetes**: Use Kubernetes Secrets mounted as environment variables or volumes
- **Platform-agnostic**: Use HashiCorp Vault with auto-rotation

---

## 4. Deployment Strategies

### Development vs. Production

| Concern | Development | Production |
|---------|------------|------------|
| Hot reload | Enabled (mount source code as volume) | Disabled (code baked into image) |
| Debug logging | Verbose | Structured JSON, minimal |
| Worker count | 1 (for debugging) | Multiple (uvicorn `--workers`) |
| Health check interval | Shorter (10s) | Standard (30s) |
| Restart policy | `no` | `unless-stopped` |
| Secret source | `.env` file | Secret manager |
| Image tag | `latest` or `dev` | Semantic version or commit SHA |

### Development Override

Use `docker-compose.override.yml` for development-specific configuration that layers on top of the base file:

```yaml
# docker-compose.override.yml (development only)
services:
  api:
    volumes:
      - ./src:/app/src    # Hot-reload source changes
    environment:
      - LOG_LEVEL=debug
    command: ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
```

### Production Deployment Checklist

1. **Build tagged images**: `docker build -t restaurant-recommender:v1.0.0 .`
2. **Scan for vulnerabilities**: `docker scout cves restaurant-recommender:v1.0.0`
3. **Push to registry**: `docker push your-registry/restaurant-recommender:v1.0.0`
4. **Configure secrets**: Inject API keys via platform secret manager
5. **Set resource limits**: Constrain memory/CPU to prevent runaway LLM processing from starving the host
6. **Enable health checks**: Ensure orchestrator can detect and replace unhealthy instances
7. **Configure logging**: Route container stdout/stderr to a centralized log aggregator
8. **Set up monitoring**: Track latency, error rates, and token usage

### Resource Constraints

GenAI applications can consume significant memory (embedding models, vector stores) and CPU (tokenization, response parsing). Set limits:

```yaml
services:
  api:
    deploy:
      resources:
        limits:
          memory: 2G
          cpus: "1.0"
        reservations:
          memory: 512M
          cpus: "0.25"
```

---

## Summary

| Concept | Purpose | Key Consideration |
|---------|---------|-------------------|
| Multi-stage builds | Smaller, faster images | Separate build-time from runtime dependencies |
| Layer caching | Faster rebuilds | Put infrequently-changing layers first |
| Docker Compose | Multi-service orchestration | Service discovery via container names |
| Named volumes | State persistence | ChromaDB data survives container restarts |
| Health checks | Readiness signaling | Prevent traffic to unready services |
| `.env` + `env_file` | Local secrets | Never commit real keys |
| Pydantic Settings | Validated configuration | Fail fast on missing variables |
| Override files | Environment-specific config | Layer dev settings on top of prod base |

The exercise that follows walks through the project's actual Dockerfile and docker-compose.yml, demonstrating how to build, run, and manage the Restaurant Recommender as a containerized multi-service application.
