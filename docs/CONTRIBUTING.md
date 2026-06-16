# Contributing

## Development Setup

1. Fork and clone the repository
2. Create a virtual environment: `python -m venv venv`
3. Install dependencies: `pip install -r requirements.txt`
4. Copy environment config: `cp .env.example .env`
5. Run tests: `pytest tests/ -v`

## Code Structure

- `src/` — Application source code
- `tests/` — Test suite (pytest + Hypothesis)
- `curriculum/` — Learning modules (theory + exercises)
- `data/` — Restaurant seed data and evaluation queries
- `docs/` — Documentation and architecture guides

## Testing

All changes should pass the existing test suite:

```bash
pytest tests/ -v --tb=short
```

Property-based tests use Hypothesis with 100 examples per property. They validate invariants across random inputs.

## Adding a New Tool

1. Create `src/agent/tools/your_tool.py`
2. Implement with the `@tool` decorator
3. Add a `get_pipeline()` helper if it needs RAG access
4. Wire it into `src/agent/react_agent.py` → `create_restaurant_agent()`
5. Add property tests in `tests/test_tools.py`

## Adding Restaurants

1. Add entries to `data/restaurants.json` following the existing schema
2. Re-run ingestion: `python run_ingestion.py`
