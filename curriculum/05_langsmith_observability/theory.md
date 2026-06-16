# Module 05: LangSmith Observability

## Introduction

Shipping an LLM application without observability is like flying blind. You can't debug non-deterministic outputs, you can't tell whether your retrieval pipeline returns useful context, and you have no way to measure whether prompt changes actually improve quality. LangSmith provides structured observability for LangChain applications — tracing every chain execution, capturing tool calls, and enabling systematic evaluation.

This module covers four core concepts: **tracing**, **evaluation datasets**, **feedback loops**, and **production monitoring**. By the end, you'll be able to instrument the Restaurant Recommender, run evaluations against known queries, and interpret trace data to identify bottlenecks.

---

## 1. Tracing

### What is a Trace?

A trace is a structured record of a single end-to-end execution through your LangChain application. Each trace captures:

- **Runs**: Individual units of work (LLM call, tool invocation, retriever query, chain step)
- **Parent-child relationships**: How runs nest inside each other (e.g., an agent run contains multiple tool runs)
- **Inputs and outputs**: The exact data flowing through each step
- **Metadata**: Latency, token counts, model parameters, error information

A trace for our Restaurant Recommender might look like:

```
AgentExecutor (12.3s)
├── LLM Call: reasoning step (2.1s, 340 tokens)
├── Tool: location_search("Downtown", 5.0) (3.2s)
│   └── Retriever: vector similarity search (2.8s)
├── LLM Call: reasoning step (1.8s, 280 tokens)
├── Tool: cuisine_filter("Italian") (2.4s)
│   └── Retriever: filtered vector search (2.0s)
├── LLM Call: final answer (2.8s, 520 tokens)
└── Output Guardrail: filter_output (0.01s)
```

### How LangSmith Tracing Works

LangSmith uses **callback-based instrumentation**. When you set the environment variable `LANGCHAIN_TRACING_V2=true`, LangChain automatically attaches tracing callbacks to every component in the execution graph. No code changes required for basic tracing.

Under the hood:

1. Each LangChain component (LLM, tool, retriever, chain) emits lifecycle events: `on_start`, `on_end`, `on_error`
2. The LangSmith callback handler captures these events with timing, inputs, outputs
3. Events are batched and sent asynchronously to the LangSmith API
4. The trace tree is reconstructed server-side from parent-child run IDs

### Configuration

Tracing requires three environment variables:

| Variable | Purpose |
|----------|---------|
| `LANGCHAIN_TRACING_V2` | Enable/disable tracing (`true`/`false`) |
| `LANGCHAIN_API_KEY` | Your LangSmith API key for authentication |
| `LANGCHAIN_PROJECT` | Project name for grouping traces |

In our project, `src/observability/tracing.py` handles this:

```python
def configure_tracing(settings: Settings) -> None:
    os.environ["LANGCHAIN_TRACING_V2"] = str(settings.langchain_tracing_v2).lower()
    os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
```

### Custom Metadata and Tags

Beyond automatic tracing, you can enrich traces with custom metadata:

```python
from langchain_core.tracers.context import tracing_v2_enabled

with tracing_v2_enabled(project_name="restaurant-recommender"):
    result = agent.invoke(
        {"input": query},
        config={"metadata": {"user_id": "u-123", "session_id": "s-456"}},
    )
```

Tags allow you to filter traces in the LangSmith UI:

```python
result = agent.invoke(
    {"input": query},
    config={"tags": ["production", "v2.1", "cuisine-query"]},
)
```

---

## 2. Evaluation Datasets

### Why Evaluate Systematically?

LLM outputs are non-deterministic. A prompt change that improves one query category might degrade another. Without a structured evaluation dataset, you're relying on manual spot-checks — which don't scale and miss regressions.

### Dataset Structure

An evaluation dataset consists of:

- **Inputs**: The queries or prompts your application receives
- **Reference outputs** (optional): Expected or "gold standard" outputs for comparison
- **Metadata**: Category labels, difficulty levels, expected behaviors

Our project stores evaluation queries in `data/evaluation/test_queries.json`:

```json
{
  "query": "Find me the best Italian restaurant downtown",
  "category": "cuisine_and_location",
  "expected": {
    "should_mention": ["Italian", "Downtown"],
    "cuisine_filter": "Italian",
    "expected_restaurants": ["Bella Napoli"]
  }
}
```

### LangSmith Datasets

LangSmith provides a hosted dataset registry. You can:

1. **Create datasets** programmatically via the SDK
2. **Version datasets** as your test suite evolves
3. **Share datasets** across team members
4. **Run evaluations** directly against datasets using evaluators

Creating a dataset with the LangSmith client:

```python
from langsmith import Client

client = Client()
dataset = client.create_dataset(dataset_name="restaurant-eval")

# Add examples
client.create_example(
    inputs={"query": "Best sushi near Midtown"},
    outputs={"expected_restaurant": "Sakura Omakase"},
    dataset_id=dataset.id,
)
```

### Evaluators

Evaluators are functions that score model outputs against reference data. LangSmith supports:

- **Exact match**: Binary correctness for structured outputs
- **LLM-as-judge**: Use a separate LLM to grade output quality
- **Custom scoring**: Write your own evaluator functions with any scoring logic
- **Heuristic evaluators**: String containment, regex matching, JSON schema validation

```python
from langsmith.evaluation import evaluate

def relevance_evaluator(run, example):
    """Check if the output mentions expected restaurants."""
    output = run.outputs.get("answer", "")
    expected = example.outputs.get("expected_restaurants", [])
    mentioned = [r for r in expected if r.lower() in output.lower()]
    return {"score": len(mentioned) / len(expected) if expected else 1.0}

results = evaluate(
    agent_fn,
    data="restaurant-eval",
    evaluators=[relevance_evaluator],
)
```

---

## 3. Feedback Loops

### The Evaluation Cycle

Production observability isn't a one-time setup — it's a continuous loop:

```
Deploy → Trace → Evaluate → Identify Issues → Fix → Re-evaluate → Deploy
```

### Types of Feedback

1. **Automated feedback**: Evaluator scores computed on every run (latency, token count, success/failure)
2. **Human feedback**: Manual annotations on traces (thumbs up/down, corrections, quality scores)
3. **User feedback**: End-user signals (was the recommendation helpful? did they click the restaurant?)

### Using Feedback in LangSmith

```python
from langsmith import Client

client = Client()

# Attach feedback to a specific run
client.create_feedback(
    run_id="<run-id-from-trace>",
    key="quality",
    score=0.8,
    comment="Good recommendation but missed the price constraint",
)
```

### Building Regression Datasets from Feedback

The most powerful pattern: when users flag bad outputs, add those cases to your evaluation dataset. This creates a growing regression suite that prevents known failures from recurring.

```
User reports bad output → Add to eval dataset → Run eval → 
Fix prompt/logic → Verify fix passes → Deploy
```

### Annotation Queues

LangSmith supports **annotation queues** — curated sets of traces that need human review. Use these for:

- Edge cases the automated evaluator can't handle
- Ambiguous queries where "correctness" is subjective
- High-value interactions (e.g., enterprise customer queries)

---

## 4. Production Monitoring

### What to Monitor

For an LLM application in production, track:

| Metric | Why It Matters |
|--------|---------------|
| **Latency (p50, p95, p99)** | User experience degrades above 5s |
| **Token usage** | Cost control — each token costs money |
| **Error rate** | Detect model API failures, rate limits, timeouts |
| **Tool call frequency** | Identify if the agent over-uses or under-uses tools |
| **Retrieval relevance** | RAG returning irrelevant context wastes tokens and hurts output |
| **Guardrail trigger rate** | High input rejection might mean your filters are too aggressive |

### Latency Breakdown

The trace tree lets you identify exactly where time is spent:

```
Total: 12.3s
├── LLM calls: 6.7s (54%) ← usually the bottleneck
├── Tool execution: 5.5s (45%)
│   └── Vector search: 4.8s (39%) ← consider caching
└── Guardrails: 0.1s (1%)
```

If p95 latency spikes, you can filter traces by duration in LangSmith and drill into the slowest runs.

### Error Pattern Analysis

Group errors by type and category to find systemic issues:

- **Timeout errors**: Agent hitting `max_iterations` — your prompt might be causing loops
- **Rate limit errors**: Too many concurrent LLM calls — implement backoff or request queuing
- **Tool errors**: A tool consistently failing — check the underlying data source
- **Parse errors**: Agent generating malformed tool inputs — refine the prompt or add output parsing

### Alerting

In production, set up alerts on:

- Error rate exceeding threshold (e.g., > 5% in a 5-minute window)
- P95 latency exceeding SLA (e.g., > 15s)
- Token usage spike (potential prompt injection causing long outputs)
- Guardrail rejection rate spike (possible attack or UX issue)

### Cost Tracking

LangSmith traces include token counts. Aggregate these to track cost:

```python
# From trace data
input_tokens = sum(run.input_tokens for run in llm_runs)
output_tokens = sum(run.output_tokens for run in llm_runs)
estimated_cost = (input_tokens * 0.003 + output_tokens * 0.015) / 1000  # Claude pricing
```

---

## Key Takeaways

1. **Tracing is the foundation** — enable it from day one, not after things break
2. **Evaluation datasets grow over time** — start with 10-20 queries, expand from production feedback
3. **Feedback loops prevent regressions** — every bug report should become a test case
4. **Monitor latency percentiles, not averages** — p95 tells you about your worst user experience
5. **Decompose latency using the trace tree** — the bottleneck is almost always LLM calls or retrieval
6. **Error patterns reveal systemic issues** — a single error is noise, a pattern is a bug

---

## What's Next

In the exercise that follows, you'll:
- Configure LangSmith tracing for the Restaurant Recommender
- Create evaluation datasets and run evaluations programmatically
- Analyze traces to identify latency bottlenecks and error patterns
- Build an interpretation pipeline using the project's `src/observability/` module
