# Architecture

## System Overview

The Restaurant Recommender is a multi-layered GenAI application that uses a ReAct agent backed by RAG retrieval to provide intelligent restaurant recommendations.

## Request Lifecycle

```
┌──────────────────────────────────────────────────────────────────┐
│ 1. USER QUERY                                                     │
│    "Best Italian restaurant downtown"                             │
└──────────────────────┬───────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│ 2. INPUT GUARDRAIL (src/guardrails/input_validator.py)            │
│    • Reject empty / too-long queries                              │
│    • Detect prompt injection patterns                             │
│    • Redact PII (phone numbers, emails, SSNs)                     │
│    • Output: sanitized query string                               │
└──────────────────────┬───────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│ 3. REACT AGENT (src/agent/react_agent.py)                         │
│                                                                   │
│    Claude receives the query + tool descriptions.                 │
│    It reasons step-by-step:                                       │
│                                                                   │
│    Thought: "User wants Italian food downtown.                    │
│              I'll use cuisine_filter."                             │
│    Action:  cuisine_filter("Italian")                             │
│    Observation: "Found: Bella Napoli, Nonna's Kitchen..."         │
│    Thought: "I have enough info to recommend."                    │
│    Final Answer: "Here are the best Italian restaurants..."       │
│                                                                   │
│    Max 3 tool calls per request.                                  │
└──────────────────────┬───────────────────────────────────────────┘
                       │
          ┌────────────┼────────────┐
          │            │            │
          ▼            ▼            ▼
┌─────────────┐ ┌───────────┐ ┌──────────────┐
│ TOOL CALL   │ │ TOOL CALL │ │ TOOL CALL    │
│             │ │           │ │              │
│ Each tool   │ │           │ │              │
│ queries the │ │           │ │              │
│ RAG pipeline│ │           │ │              │
└──────┬──────┘ └─────┬─────┘ └──────┬───────┘
       │              │              │
       ▼              ▼              ▼
┌──────────────────────────────────────────────────────────────────┐
│ 4. RAG PIPELINE (src/rag/pipeline.py)                             │
│                                                                   │
│    • Embed the query using all-MiniLM-L6-v2 (384 dimensions)     │
│    • Search ChromaDB for similar restaurant chunks                │
│    • Apply metadata filters (cuisine, location, price_level)      │
│    • Return top-k matching documents with metadata                │
└──────────────────────┬───────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│ 5. CHROMADB (chroma_db/)                                          │
│                                                                   │
│    Persistent vector store containing:                            │
│    • 50 document chunks from 25 restaurants                       │
│    • 384-dimensional embeddings per chunk                         │
│    • Metadata: name, cuisine, location, price_level, rating       │
│                                                                   │
│    Populated via: python run_ingestion.py                         │
└──────────────────────────────────────────────────────────────────┘
                       │
                       │ (results flow back up)
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│ 6. OUTPUT GUARDRAIL (src/guardrails/output_filter.py)             │
│    • Check for dangerous content patterns                         │
│    • Reject empty responses                                       │
│    • Pass safe responses through                                  │
└──────────────────────┬───────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│ 7. JSON RESPONSE → Streamlit UI                                   │
│    {                                                              │
│      "query": "Best Italian restaurant downtown",                 │
│      "recommendations": [...],                                    │
│      "reasoning": "Based on your preference...",                  │
│      "reasoning_steps": [{tool, thought, observation}...],        │
│      "is_fallback": false                                         │
│    }                                                              │
└──────────────────────────────────────────────────────────────────┘
```

## Layer Responsibilities

| Layer | Module | Responsibility |
|-------|--------|----------------|
| Presentation | `src/ui/streamlit_app.py` | User interface, query input, result display |
| API | `src/api/routes.py` | HTTP endpoint, request validation, response formatting |
| Guardrails | `src/guardrails/` | Input safety, output safety, fallback responses |
| Orchestration | `src/agent/react_agent.py` | LLM reasoning, tool selection, answer synthesis |
| Tools | `src/agent/tools/` | Domain-specific operations (search, filter, compare, summarize) |
| Retrieval | `src/rag/pipeline.py` | Vector similarity search with metadata filtering |
| Data | `src/rag/ingestion.py` | Document loading, chunking, embedding, storage |
| Observability | `src/observability/` | LangSmith tracing, evaluation, latency analysis |
| Config | `src/config.py` | Environment variable management via Pydantic Settings |

## Tools

| Tool | Purpose | RAG Query Strategy |
|------|---------|-------------------|
| `location_search` | Find restaurants in a neighborhood | Semantic search + location metadata filter |
| `cuisine_filter` | Filter by cuisine type | Semantic search + cuisine metadata filter |
| `review_summary` | Summarize customer reviews | Retrieve review chunks → Claude summarization |
| `price_compare` | Compare prices across restaurants | Retrieve by name → sort by price_level |

## Technology Choices

| Decision | Choice | Why |
|----------|--------|-----|
| LLM | Claude (Anthropic) | Strong reasoning, native tool use, reliable |
| Embeddings | all-MiniLM-L6-v2 | Fast, 384d, good quality for general text |
| Vector DB | ChromaDB | Simple, local, no infrastructure needed |
| Agent Framework | LangChain + LangGraph | create_react_agent with native tool calling |
| API | FastAPI | Async, auto-docs, Pydantic integration |
| UI | Streamlit | Rapid prototyping, good for demos |
| Observability | LangSmith | Purpose-built for LangChain tracing |
| Testing | pytest + Hypothesis | Property-based testing for invariants |
