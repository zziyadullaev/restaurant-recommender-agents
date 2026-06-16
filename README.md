# 🍽️ Restaurant Recommender — GenAI Engineering Portfolio

> An AI-powered restaurant recommendation system demonstrating production-grade GenAI engineering: RAG from first principles, agentic AI with ReAct reasoning, LangChain orchestration, LangSmith observability, guardrails, and containerized deployment.

📖 **[Installation Guide](docs/INSTALL.md)** · 🏗️ **[Architecture](docs/ARCHITECTURE.md)** · 🤝 **[Contributing](docs/CONTRIBUTING.md)** · 📚 **[Curriculum](#curriculum-modules)**

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         PRESENTATION LAYER                               │
│                                                                          │
│   ┌───────────────────────┐         ┌───────────────────────────────┐   │
│   │    Streamlit UI        │         │     FastAPI REST API           │   │
│   │    (Port 8501)         │         │     (Port 8000)               │   │
│   │                        │         │     /api/v1/recommend         │   │
│   └───────────┬───────────┘         └──────────────┬────────────────┘   │
└───────────────┼────────────────────────────────────┼────────────────────┘
                │           HTTP/JSON                 │
┌───────────────┼────────────────────────────────────┼────────────────────┐
│               ▼          GUARDRAILS LAYER          ▼                    │
│                                                                          │
│   ┌───────────────────┐                  ┌────────────────────────┐     │
│   │  Input Validator   │                  │   Output Filter         │     │
│   │  • Injection check │                  │   • Content safety      │     │
│   │  • PII redaction   │                  │   • Pattern matching    │     │
│   │  • Length limit    │                  │   • Violation flagging  │     │
│   └─────────┬─────────┘                  └───────────▲────────────┘     │
│             │                                        │                   │
│             │         ┌──────────────────┐           │                   │
│             │         │  Fallback Handler │           │                   │
│             │         │  (on any failure) │           │                   │
│             │         └──────────────────┘           │                   │
└─────────────┼────────────────────────────────────────┼───────────────────┘
              │                                        │
┌─────────────┼────────────────────────────────────────┼───────────────────┐
│             ▼        ORCHESTRATION LAYER             │                    │
│                                                                          │
│   ┌──────────────────────────────────────────────────────────────┐      │
│   │             LangChain ReAct Agent (Claude)                    │      │
│   │                                                               │      │
│   │   Thought → Action → Observation → ... → Final Answer        │      │
│   │                                                               │      │
│   │   ┌────────────┐ ┌────────────┐ ┌──────────┐ ┌───────────┐ │      │
│   │   │ Location   │ │ Cuisine    │ │ Review   │ │ Price     │ │      │
│   │   │ Search     │ │ Filter     │ │ Summary  │ │ Compare   │ │      │
│   │   └─────┬──────┘ └─────┬──────┘ └────┬─────┘ └─────┬─────┘ │      │
│   └─────────┼──────────────┼─────────────┼─────────────┼────────┘      │
└─────────────┼──────────────┼─────────────┼─────────────┼────────────────┘
              │              │             │             │
┌─────────────┼──────────────┼─────────────┼─────────────┼────────────────┐
│             ▼              ▼             ▼             ▼                 │
│                       RETRIEVAL LAYER (RAG)                               │
│                                                                          │
│   ┌──────────────────────────────────────────────────────────────┐      │
│   │              RAG Pipeline (Retrieval Chain)                    │      │
│   │                                                               │      │
│   │   ┌─────────────┐  ┌──────────────┐  ┌───────────────────┐  │      │
│   │   │ Embeddings  │  │ Vector       │  │ Document          │  │      │
│   │   │ (MiniLM-L6) │  │ Search       │  │ Retriever         │  │      │
│   │   └─────────────┘  └──────────────┘  └───────────────────┘  │      │
│   └──────────────────────────┬───────────────────────────────────┘      │
└──────────────────────────────┼───────────────────────────────────────────┘
                               │
┌──────────────────────────────┼───────────────────────────────────────────┐
│                         DATA LAYER                                        │
│                                                                          │
│   ┌──────────────────┐  ┌─────────────────┐  ┌──────────────────────┐  │
│   │   ChromaDB        │  │  Restaurant     │  │   LangSmith          │  │
│   │   (Vector Store)  │  │  Data (JSON)    │  │   (Traces/Evals)     │  │
│   └──────────────────┘  └─────────────────┘  └──────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Key Features & GenAI Capabilities

| Capability | Implementation | What It Demonstrates |
|------------|----------------|---------------------|
| **RAG Pipeline** | ChromaDB + HuggingFace embeddings | Document ingestion, chunking strategies, vector similarity search |
| **Agentic AI** | LangChain ReAct agent | Multi-step reasoning, tool selection, observation loops |
| **Tool Use** | 4 custom tools (search, filter, summarize, compare) | Autonomous tool orchestration with structured I/O |
| **Guardrails** | Input validator + output filter + fallback | Injection detection, PII redaction, content safety |
| **Observability** | LangSmith tracing + evaluation datasets | Chain tracing, latency analysis, evaluation runs |
| **Production API** | FastAPI with Pydantic schemas | Type-safe contracts, dependency injection, error handling |
| **Deployment** | Docker multi-stage build + Compose | Containerized services, health checks, volume persistence |

---

## Tech Stack

| Layer | Technology | Version |
|-------|-----------|---------|
| LLM | Claude (Anthropic) via `langchain-anthropic` | ≥0.3.0 |
| Orchestration | LangChain (ReAct agent pattern) | ≥0.3.0 |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` via `sentence-transformers` | ≥3.0.0 |
| Vector Database | ChromaDB via `langchain-chroma` | ≥0.5.0 |
| Observability | LangSmith | ≥0.2.0 |
| API Framework | FastAPI + Uvicorn | ≥0.115.0 |
| UI | Streamlit | ≥1.40.0 |
| Configuration | Pydantic Settings | ≥2.6.0 |
| Testing | pytest + Hypothesis (property-based) | ≥8.3.0 / ≥6.100.0 |
| Tokenization | tiktoken | ≥0.7.0 |
| Deployment | Docker (multi-stage) + Docker Compose | 3.8 |
| Language | Python | 3.11 |

---

## Quick Start

### Option A: Docker Compose (Recommended)

```bash
# 1. Clone and navigate to the project
cd restaurant-recommender

# 2. Configure environment variables
cp .env.example .env
# Edit .env — set ANTHROPIC_API_KEY and LANGCHAIN_API_KEY

# 3. Build and start all services
docker-compose up --build
```

Services will be available at:
- **API**: http://localhost:8000
- **API Docs (Swagger)**: http://localhost:8000/docs
- **UI**: http://localhost:8501

### Option B: Manual Installation

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env with your API keys (see Environment Variables below)

# 4. Ingest restaurant data into ChromaDB
python -m src.rag.ingestion

# 5. Start the FastAPI server
uvicorn src.main:app --reload --port 8000

# 6. (In a separate terminal) Start the Streamlit UI
streamlit run src/ui/streamlit_app.py
```

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | Yes | Anthropic API key for Claude |
| `ANTHROPIC_MODEL` | No | Model name (default: `claude-sonnet-4-20250514`) |
| `LANGCHAIN_API_KEY` | Yes | LangSmith API key for tracing |
| `LANGCHAIN_TRACING_V2` | No | Enable tracing (default: `true`) |
| `LANGCHAIN_PROJECT` | No | LangSmith project name (default: `restaurant-recommender`) |
| `CHROMA_PERSIST_DIRECTORY` | No | ChromaDB storage path (default: `./chroma_db`) |
| `EMBEDDING_MODEL` | No | Sentence-transformer model (default: `all-MiniLM-L6-v2`) |
| `MAX_QUERY_LENGTH` | No | Max input length (default: `500`) |
| `MAX_RESULTS` | No | Max recommendations returned (default: `10`) |

---

## Project Structure

```
restaurant-recommender/
├── src/
│   ├── config.py                   # Pydantic Settings — centralized env config
│   ├── main.py                     # FastAPI application entry point
│   ├── agent/
│   │   ├── react_agent.py          # LangChain ReAct agent with Claude
│   │   └── tools/
│   │       ├── location_search.py  # Geo-based restaurant search
│   │       ├── cuisine_filter.py   # Cuisine + dietary preference filter
│   │       ├── review_summary.py   # LLM-powered review summarization
│   │       └── price_compare.py    # Multi-restaurant price comparison
│   ├── rag/
│   │   ├── pipeline.py             # Retrieval pipeline (query → docs)
│   │   ├── embeddings.py           # HuggingFace embedding generation
│   │   ├── chunking.py             # Recursive text splitting strategies
│   │   └── ingestion.py            # Document ingestion into ChromaDB
│   ├── guardrails/
│   │   ├── input_validator.py      # Injection detection + PII redaction
│   │   ├── output_filter.py        # Content safety filtering
│   │   └── fallback.py             # Graceful fallback responses
│   ├── observability/
│   │   ├── tracing.py              # LangSmith tracing configuration
│   │   └── evaluation.py           # Evaluation datasets + runners
│   ├── api/
│   │   ├── routes.py               # POST /api/v1/recommend
│   │   ├── schemas.py              # Pydantic request/response models
│   │   └── dependencies.py         # FastAPI dependency injection
│   └── ui/
│       └── streamlit_app.py        # Streamlit chat interface
├── data/
│   ├── restaurants.json            # Restaurant seed data
│   └── evaluation/
│       └── test_queries.json       # LangSmith evaluation queries
├── curriculum/                     # 7-module learning curriculum (see below)
├── tests/                          # pytest + Hypothesis property tests
├── .env.example                    # Environment variable template
├── requirements.txt                # Python dependencies (pinned ranges)
├── Dockerfile                      # Multi-stage production build
├── docker-compose.yml              # API + UI service orchestration
└── README.md                       # ← You are here
```

---

## Curriculum Modules

This project is the capstone of a 7-module GenAI engineering curriculum. Each module pairs theory with hands-on implementation.

| # | Module | Topics | Files |
|---|--------|--------|-------|
| 1 | [LLM Internals](curriculum/01_llm_internals/) | Transformer architecture, attention, tokenization, inference | `theory.md`, `exercise.py` |
| 2 | [RAG First Principles](curriculum/02_rag_first_principles/) | Embeddings, vector search, chunking, retrieval pipelines | `theory.md`, `exercise.py` |
| 3 | [Agentic AI & ReAct](curriculum/03_agentic_ai_react/) | Agent architectures, reasoning loops, ReAct pattern | `theory.md`, `exercise.py` |
| 4 | [LangChain Agents with Tools](curriculum/04_langchain_agents_tools/) | Tool definitions, AgentExecutor, multi-tool orchestration | `theory.md`, `exercise.py` |
| 5 | [LangSmith Observability](curriculum/05_langsmith_observability/) | Tracing, evaluation datasets, latency analysis, monitoring | `theory.md`, `exercise.py` |
| 6 | [Guardrails](curriculum/06_guardrails/) | Input validation, output filtering, fallback mechanisms | `theory.md`, `exercise.py` |
| 7 | [Deployment](curriculum/07_deployment/) | Docker, Compose, environment config, production readiness | `theory.md`, `exercise.py` |

📄 **[Career Readiness Guide](curriculum/career_readiness.md)** — Core competencies, portfolio strategies, interview prep, and additional learning areas for the GenAI Engineer role.

---

## Deployment

### Docker (Production)

The project uses a multi-stage Docker build for minimal image size and a non-root user for security.

```bash
# Build and run with Docker Compose
docker-compose up --build -d

# Check service health
docker-compose ps
curl http://localhost:8000/health

# View logs
docker-compose logs -f api
docker-compose logs -f ui

# Stop services
docker-compose down
```

**Services:**

| Service | Port | Description |
|---------|------|-------------|
| `api` | 8000 | FastAPI REST API with health check |
| `ui` | 8501 | Streamlit UI (depends on API health) |

**Volumes:**
- `chroma_data` — Persisted ChromaDB vector store (survives container restarts)

### Manual Deployment

```bash
# Production run (without --reload)
uvicorn src.main:app --host 0.0.0.0 --port 8000 --workers 4
```

---

## API Usage

```bash
# Basic recommendation query
curl -X POST http://localhost:8000/api/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{"query": "Best Italian restaurant downtown under $30"}'

# With filters
curl -X POST http://localhost:8000/api/v1/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Quiet place for a date night",
    "cuisine": "french",
    "max_price": 3,
    "max_results": 3
  }'
```

**Response format:**

```json
{
  "query": "Best Italian restaurant downtown",
  "recommendations": [
    {
      "name": "Trattoria Milano",
      "cuisine": "Italian",
      "price_level": 2,
      "rating": 4.5,
      "location": "Downtown",
      "summary": "Authentic pasta and wood-fired pizzas..."
    }
  ],
  "reasoning": "Based on your preference for Italian cuisine...",
  "reasoning_steps": [
    {
      "thought": "User wants Italian food downtown...",
      "tool": "cuisine_filter",
      "tool_input": "italian",
      "observation": "Found 3 Italian restaurants..."
    }
  ],
  "is_fallback": false
}
```

Interactive API documentation: http://localhost:8000/docs

---

## Demo Screenshots

### Streamlit UI

| | |
|---|---|
| ![UI Main](docs/screenshots/ui-main-1.jpeg) | ![UI Results](docs/screenshots/ui-main-2.jpeg) |
| *Main chat interface* | *Restaurant recommendations* |
| ![UI Detail](docs/screenshots/ui-main-3.jpeg) | ![UI Metrics](docs/screenshots/ui-main-4.jpeg) |
| *Recommendation details* | *Response metrics* |

### LangSmith Observability

| | |
|---|---|
| ![Overview](docs/screenshots/langsmith-overview-tracing.jpeg) | ![Latency](docs/screenshots/langsmith-trace-latency.jpeg) |
| *Project tracing dashboard* | *Trace latency breakdown* |
| ![Token Input](docs/screenshots/langsmith-token-input.jpeg) | ![Token Output](docs/screenshots/langsmith-token-output.jpeg) |
| *Input token analysis* | *Output token analysis* |

![Costs](docs/screenshots/langsmith-costs.jpeg)
*LangSmith cost tracking per trace*

### Agent Trace Details

| | |
|---|---|
| ![Agent Trace 1](docs/screenshots/agent-trace-1.jpeg) | ![Agent Trace 2](docs/screenshots/agent-trace-2.jpeg) |
| *Agent reasoning chain* | *Tool invocation details* |

![Agent Trace 3](docs/screenshots/agent-trace-3.jpeg)
*Full agent trace showing reasoning → tool calls → final output*

---

## Evaluation & Testing

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run property-based tests only
pytest tests/ -v -k "property"

# Run with coverage
pytest tests/ --cov=src --cov-report=term-missing

# Run specific test modules
pytest tests/test_guardrails.py -v      # Guardrail property tests
pytest tests/test_rag_pipeline.py -v    # RAG retrieval tests
pytest tests/test_agent.py -v           # Agent behavior tests
pytest tests/test_api.py -v             # API contract tests
pytest tests/test_curriculum.py -v      # Curriculum structure tests
```

### Testing Strategy

| Type | Framework | Purpose |
|------|-----------|---------|
| **Property-Based** | Hypothesis | Universal invariants across random inputs (guardrails, schemas, retrieval) |
| **Unit** | pytest | Specific scenarios, edge cases, integration points |
| **API Contract** | httpx + pytest | Request/response schema validation |
| **Curriculum** | pytest | Module structure and ordering verification |

### LangSmith Evaluation

```bash
# Run evaluation against test dataset
python -m src.observability.evaluation
```

Evaluation covers:
- Query relevance (do recommendations match user intent?)
- Response safety (do guardrails catch problematic outputs?)
- Latency benchmarks (are responses within SLA?)

---

## License

This project is part of a personal GenAI engineering learning portfolio.

---

*Built as a capstone project demonstrating production-grade GenAI engineering patterns.*
