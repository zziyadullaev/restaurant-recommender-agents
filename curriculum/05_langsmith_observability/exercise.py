"""
Module 05 Exercise: LangSmith Observability
============================================

This exercise integrates LangSmith tracing into the Restaurant Recommender,
demonstrates creating evaluation datasets and running evaluations, and shows
how to interpret traces to identify latency bottlenecks and error patterns.

Prerequisites:
    - LANGCHAIN_API_KEY set in .env (get one at https://smith.langchain.com)
    - ANTHROPIC_API_KEY set in .env
    - Project dependencies installed (pip install -r requirements.txt)

Run this exercise from the project root:
    python -m curriculum.05_langsmith_observability.exercise
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Path setup — ensure imports resolve from project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.observability.tracing import configure_tracing, get_langsmith_client
from src.observability.evaluation import (
    EvaluationResult,
    EvaluationSummary,
    analyze_errors,
    analyze_latency,
    create_langsmith_dataset,
    interpret_traces,
    load_evaluation_dataset,
    run_evaluation,
)


# ===========================================================================
# Part 1: Configuring LangSmith Tracing
# ===========================================================================

def demonstrate_tracing_configuration() -> Settings:
    """Configure LangSmith tracing for the Restaurant Recommender.

    LangSmith tracing is callback-based. When LANGCHAIN_TRACING_V2 is set to
    'true', every LangChain component (LLMs, tools, retrievers, chains)
    automatically emits lifecycle events captured by the LangSmith callback.

    This function shows how our project's src/observability/tracing.py module
    configures the environment for full trace capture.

    Returns:
        The loaded Settings instance.
    """
    print("=" * 70)
    print("PART 1: Configuring LangSmith Tracing")
    print("=" * 70)

    # Load settings from .env — this validates that required keys are present
    settings = Settings()

    # configure_tracing sets the three required env vars:
    #   LANGCHAIN_TRACING_V2 = "true"
    #   LANGCHAIN_API_KEY    = <your key>
    #   LANGCHAIN_PROJECT    = "restaurant-recommender"
    configure_tracing(settings)

    print(f"\n[✓] Tracing enabled: {os.environ.get('LANGCHAIN_TRACING_V2')}")
    print(f"[✓] Project name:    {os.environ.get('LANGCHAIN_PROJECT')}")
    print(f"[✓] API key set:     {'yes' if os.environ.get('LANGCHAIN_API_KEY') else 'no'}")

    # Verify client connectivity
    client = get_langsmith_client(settings)
    print(f"\n[✓] LangSmith client initialized")
    print(f"    Client API URL: {client.api_url}")

    return settings


def demonstrate_traced_agent_invocation(settings: Settings) -> Dict:
    """Run the agent with tracing enabled, showing how traces are captured.

    Every LangChain component in the execution path is automatically traced:
    - AgentExecutor: top-level run
    - LLM calls: each reasoning step
    - Tool invocations: location_search, cuisine_filter, etc.
    - Retriever calls: vector similarity searches

    The trace appears in LangSmith UI under the configured project.

    Args:
        settings: Loaded application settings.

    Returns:
        Agent output dictionary with answer and reasoning steps.
    """
    print("\n" + "-" * 70)
    print("Traced Agent Invocation")
    print("-" * 70)

    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import HumanMessage

    # For this demonstration, we'll make a simple traced LLM call.
    # In production, the full agent (src/agent/react_agent.py) would be used,
    # and every tool call, retriever query, and chain step would be traced.
    llm = ChatAnthropic(
        model=settings.anthropic_model,
        temperature=settings.temperature,
        anthropic_api_key=settings.anthropic_api_key,
    )

    print("\nInvoking LLM with tracing enabled...")
    print("(This call will appear as a trace in your LangSmith dashboard)")

    start = time.perf_counter()
    response = llm.invoke(
        [HumanMessage(content="Recommend one Italian restaurant in NYC. Be brief.")],
        config={
            "metadata": {"exercise": "05_langsmith_observability", "part": "tracing"},
            "tags": ["curriculum", "exercise", "tracing-demo"],
        },
    )
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(f"\n[✓] LLM response received ({elapsed_ms:.0f}ms)")
    print(f"    Content: {response.content[:200]}...")
    print(f"\n    → Check your LangSmith dashboard: https://smith.langchain.com")
    print(f"      Project: '{settings.langchain_project}'")
    print(f"      Look for the trace tagged 'tracing-demo'")

    return {"answer": response.content, "latency_ms": elapsed_ms}


# ===========================================================================
# Part 2: Creating Evaluation Datasets
# ===========================================================================

def demonstrate_evaluation_datasets(settings: Settings) -> None:
    """Create and upload evaluation datasets to LangSmith.

    Evaluation datasets are collections of input/output pairs used to
    systematically test your agent against known queries. Our project
    maintains a local dataset at data/evaluation/test_queries.json.

    This function demonstrates:
    1. Loading the local evaluation dataset
    2. Uploading it to LangSmith for hosted evaluation
    3. Inspecting the dataset structure

    Args:
        settings: Loaded application settings.
    """
    print("\n" + "=" * 70)
    print("PART 2: Creating Evaluation Datasets")
    print("=" * 70)

    # --- Step 1: Load the local dataset ---
    print("\n[Step 1] Loading local evaluation dataset...")
    queries = load_evaluation_dataset()
    print(f"  Loaded {len(queries)} evaluation queries")

    # Show category distribution
    categories: Dict[str, int] = {}
    for q in queries:
        cat = q.get("category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1

    print("\n  Category distribution:")
    for cat, count in sorted(categories.items()):
        print(f"    {cat}: {count} queries")

    # Show a sample entry
    sample = queries[0]
    print(f"\n  Sample entry:")
    print(f"    Query:    '{sample['query']}'")
    print(f"    Category: {sample['category']}")
    print(f"    Expected: {sample['expected'].get('description', '')}")

    # --- Step 2: Upload to LangSmith ---
    print("\n[Step 2] Creating LangSmith dataset...")
    dataset_id = create_langsmith_dataset(settings, dataset_name="restaurant-eval-exercise")

    if dataset_id:
        print(f"  [✓] Dataset created with ID: {dataset_id}")
        print(f"      View at: https://smith.langchain.com/datasets")
    else:
        print("  [!] LangSmith not configured — dataset creation skipped.")
        print("      Local evaluation still works without LangSmith hosting.")

    # --- Step 3: Demonstrate programmatic dataset creation ---
    print("\n[Step 3] Programmatic dataset creation example...")
    print("  The following shows how to create a custom dataset:")
    print("""
    from langsmith import Client

    client = Client(api_key=settings.langchain_api_key)
    dataset = client.create_dataset(
        dataset_name="restaurant-regression-tests",
        description="Regression tests from production failures",
    )

    # Add examples from production failures
    client.create_example(
        inputs={"query": "cheap vegan food near me"},
        outputs={
            "should_mention": ["vegetarian", "vegan"],
            "max_price_level": 2,
        },
        dataset_id=dataset.id,
    )
    """)


# ===========================================================================
# Part 3: Running Evaluations
# ===========================================================================

def demonstrate_running_evaluations(settings: Settings) -> EvaluationSummary:
    """Run evaluations against the agent using the test dataset.

    This demonstrates the full evaluation pipeline:
    1. Define an agent invocation function
    2. Run it against the evaluation dataset
    3. Collect per-query results with latency and success/failure
    4. Compute aggregate statistics

    In a real setup, this would invoke the full RestaurantAgent. For this
    exercise, we use a simulated agent to demonstrate the evaluation
    framework without requiring the full RAG pipeline and vector DB.

    Args:
        settings: Loaded application settings.

    Returns:
        EvaluationSummary with results and statistics.
    """
    print("\n" + "=" * 70)
    print("PART 3: Running Evaluations")
    print("=" * 70)

    # --- Simulated agent function ---
    # In production, this would be:
    #   from src.agent.react_agent import RestaurantAgent
    #   agent = RestaurantAgent(settings, tools)
    #   agent_fn = agent.invoke
    #
    # For this exercise, we simulate varied agent behavior to demonstrate
    # the evaluation and analysis pipeline.

    import random

    random.seed(42)  # Reproducible results for the exercise

    def simulated_agent_invoke(query: str) -> Dict:
        """Simulate agent behavior with realistic latency and occasional errors.

        This simulates what the real agent would produce, including:
        - Variable latency based on query complexity
        - Occasional failures (timeout, parsing errors)
        - Reasoning steps showing tool usage
        """
        # Simulate variable latency
        base_latency = random.uniform(0.5, 2.0)

        # Multi-tool queries take longer
        if "compare" in query.lower():
            base_latency += random.uniform(1.0, 3.0)
        if "review" in query.lower() or "summarize" in query.lower():
            base_latency += random.uniform(0.5, 2.0)

        time.sleep(base_latency * 0.01)  # Scale down for exercise speed

        # Simulate occasional failures (~10% error rate)
        if random.random() < 0.10:
            error_types = [
                "AgentTimeout: max_iterations exceeded",
                "RateLimitError: anthropic API rate limit hit",
                "ToolExecutionError: vector DB connection timeout",
            ]
            raise RuntimeError(random.choice(error_types))

        # Generate mock reasoning steps
        tools_used = []
        if "italian" in query.lower() or "sushi" in query.lower():
            tools_used.append("cuisine_filter")
        if "downtown" in query.lower() or "midtown" in query.lower():
            tools_used.append("location_search")
        if "compare" in query.lower():
            tools_used.append("price_compare")
        if "review" in query.lower() or "say about" in query.lower():
            tools_used.append("review_summary")
        if not tools_used:
            tools_used.append("location_search")

        reasoning_steps = [
            {
                "thought": f"I should use {tool} to answer this query",
                "tool": tool,
                "tool_input": query[:50],
                "observation": f"Found relevant results using {tool}",
            }
            for tool in tools_used
        ]

        return {
            "answer": f"Based on your query '{query[:60]}...', here are my recommendations.",
            "reasoning_steps": reasoning_steps,
        }

    # --- Run the evaluation ---
    print("\n[Running evaluation against 20 test queries...]")
    print("  (Using simulated agent for exercise — replace with real agent in production)")

    summary = run_evaluation(
        settings=settings,
        agent_invoke_fn=simulated_agent_invoke,
    )

    # --- Display results ---
    print(f"\n{'─' * 50}")
    print("  Evaluation Results:")
    print(f"{'─' * 50}")
    print(f"  Total queries:  {summary.total_queries}")
    print(f"  Successful:     {summary.successful}")
    print(f"  Failed:         {summary.failed}")
    print(f"  Success rate:   {summary.success_rate:.1%}")
    print(f"  Avg latency:    {summary.avg_latency_ms:.1f}ms")
    print(f"  P50 latency:    {summary.p50_latency_ms:.1f}ms")
    print(f"  P95 latency:    {summary.p95_latency_ms:.1f}ms")
    print(f"  Max latency:    {summary.max_latency_ms:.1f}ms")

    if summary.errors:
        print(f"\n  Errors encountered:")
        for err in summary.errors[:5]:
            print(f"    [{err['category']}] {err['error']}")

    return summary


# ===========================================================================
# Part 4: Interpreting Traces — Latency and Error Analysis
# ===========================================================================

def demonstrate_trace_interpretation(summary: EvaluationSummary) -> None:
    """Interpret evaluation traces to identify bottlenecks and error patterns.

    This is the core observability skill: turning raw trace data into
    actionable insights. We use the project's src/observability/evaluation.py
    module which provides:
    - analyze_latency(): Identifies slow queries and category patterns
    - analyze_errors(): Groups errors by type and frequency
    - interpret_traces(): Combines both into recommendations

    Args:
        summary: EvaluationSummary from a completed evaluation run.
    """
    print("\n" + "=" * 70)
    print("PART 4: Interpreting Traces — Latency & Error Analysis")
    print("=" * 70)

    # --- Latency Analysis ---
    print("\n[Latency Analysis]")
    print("-" * 50)

    latency = analyze_latency(summary.results, slow_threshold_ms=25.0)

    print(f"  Average:  {latency.avg_latency_ms:.2f}ms")
    print(f"  P50:      {latency.p50_latency_ms:.2f}ms")
    print(f"  P95:      {latency.p95_latency_ms:.2f}ms")
    print(f"  P99:      {latency.p99_latency_ms:.2f}ms")
    print(f"  Max:      {latency.max_latency_ms:.2f}ms")
    print(f"  Min:      {latency.min_latency_ms:.2f}ms")

    if latency.latency_by_category:
        print(f"\n  Latency by query category:")
        sorted_cats = sorted(
            latency.latency_by_category.items(), key=lambda x: x[1], reverse=True
        )
        for cat, avg_ms in sorted_cats:
            bar = "█" * int(avg_ms / 2)  # Visual bar
            print(f"    {cat:<25} {avg_ms:>8.2f}ms  {bar}")

    if latency.slow_queries:
        print(f"\n  ⚠ Slow queries ({len(latency.slow_queries)} above threshold):")
        for sq in latency.slow_queries[:5]:
            print(f"    [{sq['category']}] {sq['query'][:50]}...")
            print(f"      Latency: {sq['latency_ms']:.1f}ms | Steps: {sq['num_reasoning_steps']}")

    # --- Error Analysis ---
    print("\n\n[Error Pattern Analysis]")
    print("-" * 50)

    errors = analyze_errors(summary.results)

    print(f"  Total errors:  {errors.total_errors}")
    print(f"  Error rate:    {errors.error_rate:.1%}")

    if errors.error_types:
        print(f"\n  Error types:")
        for err_type, count in errors.error_types.items():
            print(f"    {err_type}: {count} occurrence(s)")

    if errors.errors_by_category:
        print(f"\n  Errors by query category:")
        for cat, count in errors.errors_by_category.items():
            print(f"    {cat}: {count} error(s)")

    # --- Combined Interpretation ---
    print("\n\n[Combined Trace Interpretation]")
    print("-" * 50)

    interpretation = interpret_traces(summary)

    print(f"\n  Summary:")
    print(f"    Queries evaluated:  {interpretation['summary']['total_queries']}")
    print(f"    Success rate:       {interpretation['summary']['success_rate']:.1%}")
    print(f"    Avg latency:        {interpretation['summary']['avg_latency_ms']:.1f}ms")

    if interpretation["recommendations"]:
        print(f"\n  📋 Recommendations:")
        for i, rec in enumerate(interpretation["recommendations"], 1):
            print(f"    {i}. {rec}")

    # --- Demonstrate how to use this in production ---
    print("\n\n[Production Integration Pattern]")
    print("-" * 50)
    print("""
    In production, you would:

    1. Run evaluations on a schedule (e.g., after each deployment):

        from src.observability.evaluation import run_evaluation, interpret_traces
        from src.agent.react_agent import RestaurantAgent

        agent = RestaurantAgent(settings, tools)
        summary = run_evaluation(settings, agent.invoke)
        report = interpret_traces(summary)

        if report["errors"]["rate"] > 0.05:
            alert("Error rate exceeded 5% threshold")

    2. Track metrics over time:

        # Store reports in a time-series DB or log aggregator
        log_evaluation_report(report, timestamp=datetime.utcnow())

    3. Compare before/after deployments:

        baseline = load_previous_report()
        current = interpret_traces(new_summary)
        latency_delta = current["latency"]["p95_ms"] - baseline["latency"]["p95_ms"]

        if latency_delta > 1000:  # P95 regressed by more than 1s
            rollback("Latency regression detected")

    4. Feed errors back into the evaluation dataset:

        for error in report["errors"]["by_category"]:
            if error not in existing_dataset:
                add_to_eval_dataset(error)
    """)


# ===========================================================================
# Part 5: Advanced — Custom Evaluators and LangSmith SDK Usage
# ===========================================================================

def demonstrate_advanced_patterns(settings: Settings) -> None:
    """Show advanced LangSmith patterns for production use.

    Covers:
    - Writing custom evaluators for domain-specific quality checks
    - Using run_on_dataset for hosted evaluation
    - Attaching feedback to traces
    - Building annotation queues

    Args:
        settings: Loaded application settings.
    """
    print("\n" + "=" * 70)
    print("PART 5: Advanced Patterns")
    print("=" * 70)

    print("""
    ┌─────────────────────────────────────────────────────────────────┐
    │  Custom Evaluators for Restaurant Recommendations               │
    └─────────────────────────────────────────────────────────────────┘

    Write domain-specific evaluators that check output quality:
    """)

    # --- Custom evaluator examples (code demonstration) ---
    print("""
    from langsmith.evaluation import evaluate, EvaluationResult

    def restaurant_mention_evaluator(run, example) -> dict:
        \"\"\"Check if the output mentions expected restaurants.\"\"\"
        output = run.outputs.get("answer", "").lower()
        expected = example.outputs.get("expected_restaurants", [])
        if not expected:
            return {"key": "restaurant_mention", "score": 1.0}
        mentioned = sum(1 for r in expected if r.lower() in output)
        return {"key": "restaurant_mention", "score": mentioned / len(expected)}


    def tool_usage_evaluator(run, example) -> dict:
        \"\"\"Verify the agent used the expected tool for the query.\"\"\"
        expected_tool = example.outputs.get("should_use_tool")
        if not expected_tool:
            return {"key": "tool_usage", "score": 1.0}
        steps = run.outputs.get("reasoning_steps", [])
        tools_used = [s.get("tool") for s in steps]
        score = 1.0 if expected_tool in tools_used else 0.0
        return {"key": "tool_usage", "score": score}


    def price_constraint_evaluator(run, example) -> dict:
        \"\"\"Check if recommendations respect the price constraint.\"\"\"
        max_price = example.outputs.get("max_price_level")
        if max_price is None:
            return {"key": "price_constraint", "score": 1.0}
        recommendations = run.outputs.get("recommendations", [])
        if not recommendations:
            return {"key": "price_constraint", "score": 0.0}
        within_budget = sum(
            1 for r in recommendations if r.get("price_level", 5) <= max_price
        )
        return {"key": "price_constraint", "score": within_budget / len(recommendations)}


    # Run evaluation with multiple custom evaluators
    results = evaluate(
        target=agent_fn,
        data="restaurant-eval-exercise",
        evaluators=[
            restaurant_mention_evaluator,
            tool_usage_evaluator,
            price_constraint_evaluator,
        ],
        experiment_prefix="v2.1-prompt-update",
    )
    """)

    print("""
    ┌─────────────────────────────────────────────────────────────────┐
    │  Attaching Feedback to Traces                                    │
    └─────────────────────────────────────────────────────────────────┘

    Use the LangSmith client to annotate runs with quality scores:
    """)

    print("""
    from langsmith import Client

    client = Client(api_key=settings.langchain_api_key)

    # After reviewing a trace in the UI, attach feedback:
    client.create_feedback(
        run_id="<run-id>",
        key="recommendation_quality",
        score=0.9,
        comment="Correct restaurant, good reasoning, but slightly verbose",
    )

    # Batch feedback from automated checks:
    for result in evaluation_results:
        client.create_feedback(
            run_id=result.run_id,
            key="latency_acceptable",
            score=1.0 if result.latency_ms < 5000 else 0.0,
        )
    """)

    print("""
    ┌─────────────────────────────────────────────────────────────────┐
    │  Trace Filtering and Querying                                    │
    └─────────────────────────────────────────────────────────────────┘

    Query traces programmatically for analysis:
    """)

    print("""
    from langsmith import Client
    from datetime import datetime, timedelta

    client = Client(api_key=settings.langchain_api_key)

    # List recent runs in the project
    runs = client.list_runs(
        project_name="restaurant-recommender",
        start_time=datetime.utcnow() - timedelta(hours=24),
        error=True,  # Only failed runs
    )

    for run in runs:
        print(f"Run {run.id}:")
        print(f"  Error: {run.error}")
        print(f"  Latency: {run.end_time - run.start_time}")
        print(f"  Input: {run.inputs}")

    # Filter by tags
    tagged_runs = client.list_runs(
        project_name="restaurant-recommender",
        filter='has(tags, "production")',
    )
    """)


# ===========================================================================
# Main — Run all exercise parts
# ===========================================================================

def main():
    """Run the complete LangSmith Observability exercise.

    Executes all parts sequentially:
    1. Configure tracing
    2. Create evaluation datasets
    3. Run evaluations
    4. Interpret traces (latency + error analysis)
    5. Advanced patterns (custom evaluators, feedback)
    """
    print("\n" + "╔" + "═" * 68 + "╗")
    print("║" + " Module 05: LangSmith Observability Exercise".center(68) + "║")
    print("╚" + "═" * 68 + "╝\n")

    # Part 1: Configure tracing
    try:
        settings = demonstrate_tracing_configuration()
    except Exception as e:
        print(f"\n[!] Could not load settings: {e}")
        print("    Ensure .env file exists with ANTHROPIC_API_KEY and LANGCHAIN_API_KEY")
        print("    Continuing with parts that don't require live API access...\n")

        # Fall back to demonstrate evaluation without live API
        settings = None

    # Part 2: Evaluation datasets
    if settings:
        demonstrate_evaluation_datasets(settings)
    else:
        print("\n[Skipping Part 2 — requires Settings]")

    # Part 3: Run evaluations (works with simulated agent)
    if settings:
        summary = demonstrate_running_evaluations(settings)
    else:
        # Create a minimal settings-free demo
        print("\n[Running Part 3 with simulated data...]")
        # Build synthetic results for demonstration
        summary = _create_synthetic_summary()

    # Part 4: Trace interpretation (works on any EvaluationSummary)
    demonstrate_trace_interpretation(summary)

    # Part 5: Advanced patterns (code demonstrations)
    if settings:
        demonstrate_advanced_patterns(settings)
    else:
        demonstrate_advanced_patterns(None)

    print("\n" + "╔" + "═" * 68 + "╗")
    print("║" + " Exercise Complete!".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    print("""
    Next steps:
    1. Check your LangSmith dashboard for traces
    2. Replace the simulated agent with RestaurantAgent for real evaluations
    3. Add custom evaluators specific to your use cases
    4. Set up scheduled evaluation runs in CI/CD
    5. Build a regression dataset from production failures
    """)


def _create_synthetic_summary() -> EvaluationSummary:
    """Create a synthetic EvaluationSummary for offline demonstration."""
    import random

    random.seed(42)

    results = []
    categories = [
        "cuisine_and_location", "combined_preference", "price_comparison",
        "review_based", "price_focused", "dietary_preference",
        "location_and_price", "cuisine_specific",
    ]

    for i in range(20):
        cat = categories[i % len(categories)]
        latency = random.uniform(10, 50)
        if cat == "price_comparison":
            latency += random.uniform(10, 30)
        success = random.random() > 0.1

        results.append(
            EvaluationResult(
                query=f"Sample query {i+1} [{cat}]",
                category=cat,
                expected={},
                actual_answer="Sample response" if success else "",
                reasoning_steps=[{"tool": "location_search"}] if success else [],
                success=success,
                error="AgentTimeout: max_iterations exceeded" if not success else None,
                latency_ms=latency,
            )
        )

    latencies = sorted(r.latency_ms for r in results)
    successful = sum(1 for r in results if r.success)

    return EvaluationSummary(
        total_queries=len(results),
        successful=successful,
        failed=len(results) - successful,
        success_rate=successful / len(results),
        avg_latency_ms=sum(latencies) / len(latencies),
        p50_latency_ms=latencies[len(latencies) // 2],
        p95_latency_ms=latencies[int(len(latencies) * 0.95)],
        max_latency_ms=max(latencies),
        min_latency_ms=min(latencies),
        results=results,
        errors=[
            {"query": r.query, "category": r.category, "error": r.error}
            for r in results
            if not r.success
        ],
    )


if __name__ == "__main__":
    main()
