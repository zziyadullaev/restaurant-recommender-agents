# Installation Guide

## Prerequisites

- **Python 3.11+** (tested on 3.11 and 3.13)
- **Anthropic API key** — [Get one here](https://console.anthropic.com/)
- **LangSmith API key** (optional) — [Sign up here](https://smith.langchain.com/)
- **Docker** (optional) — for containerized deployment

## Quick Start (Local)

### 1. Clone the repository

```bash
git clone https://github.com/zziyadullaev/restaurant-recommender-agents.git
cd restaurant-recommender-agents
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Linux/Mac
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set your API keys:

```env
ANTHROPIC_API_KEY=sk-ant-...your-key-here...
LANGCHAIN_API_KEY=lsv2_pt_...your-key-here...  # optional
```

### 5. Seed the vector database

```bash
python run_ingestion.py
```

This loads 25 restaurants into ChromaDB (~50 chunks). Takes ~30s on first run (downloads the embedding model).

### 6. Start the API server

```bash
python -m uvicorn src.main:app --host 0.0.0.0 --port 8000
```

### 7. Start the Streamlit UI (separate terminal)

```bash
streamlit run src/ui/streamlit_app.py --server.port 8501
```

### 8. Open in browser

- **UI**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

---

## Docker Deployment

### Build and run with Docker Compose

```bash
# Configure environment
cp .env.example .env
# Edit .env with your API keys

# Build and start
docker-compose up --build -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f
```

Services:
- API: http://localhost:8000
- UI: http://localhost:8501

### Stop services

```bash
docker-compose down           # Keep data
docker-compose down --volumes # Delete ChromaDB data
```

---

## Running Tests

```bash
# All tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=term-missing

# Property-based tests only
pytest tests/ -v -k "property"
```

---

## Troubleshooting

### `ImportError: sentence_transformers`

```bash
pip install sentence-transformers
```

### `tensorflow` / `keras` conflicts

If you have TensorFlow installed globally, remove it (not needed for this project):

```bash
pip uninstall tensorflow tensorflow-intel keras torchvision torchaudio -y
```

### Model not found (404 error)

Check your `.env` file — the `ANTHROPIC_MODEL` must match what your API key has access to:

```env
# Try one of these:
ANTHROPIC_MODEL=claude-sonnet-4-6
ANTHROPIC_MODEL=claude-3-5-sonnet-20241022
ANTHROPIC_MODEL=claude-3-haiku-20240307
```

### ChromaDB empty (no results)

Re-run ingestion:

```bash
python run_ingestion.py
```

### Slow responses (>30s)

Normal for the first request (model loading). Subsequent requests should be 10-20s. The agent makes 2-3 Claude API calls per query.
