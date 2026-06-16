"""Evaluation runner for testing the agent against evaluation datasets.

Loads test queries from data/evaluation/test_queries.json and runs them
through the agent, capturing results including latency, success/failure,
and agent outputs. Provides utilities for trace interpretation and
LangSmith dataset management.

Gracefully degrades when LangSmith is not configured.
"""

import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from src.config import Settings


@dataclass
class EvaluationResult:
    """Result of a single evaluation query execution."""

    query: str
    category: str
    expected: Dict
    actual_answer: str
    reasoning_steps: List[Dict]
    success: bool
    error: Optional[str]
    latency_ms: float


@dataclass
class EvaluationSummary:
    """Summary of a full evaluation run."""

    total_queries: int
    successful: int
    failed: int
    success_rate: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float
    min_latency_ms: float
    results: List[EvaluationResult]
    errors: List[Dict] = field(default_factory=list)


@dataclass
class LatencyAnalysis:
    """Analysis of latency patterns across evaluation results."""

    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    max_latency_ms: float
    min_latency_ms: float
    slow_queries: List[Dict]
    latency_by_category: Dict[str, float]


@dataclass
class ErrorPatternAnalysis:
    """Analysis of error patterns across evaluation results."""

    total_errors: int
    error_rate: float
    error_types: Dict[str, int]
    errors_by_category: Dict[str, int]
    frequent_errors: List[Dict]


def load_evaluation_dataset(json_path: Optional[str] = None) -> List[Dict]:
    """Load evaluation test queries from a JSON file.

    Args:
        json_path: Path to the test queries JSON file. Defaults to
            data/evaluation/test_queries.json relative to project root.

    Returns:
        List of evaluation query dictionaries with 'query', 'category',
        and 'expected' keys.
    """
    if json_path is None:
        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        json_path = os.path.join(
            project_root, "data", "evaluation", "test_queries.json"
        )

    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _is_langsmith_configured(settings: Settings) -> bool:
    """Check if LangSmith is properly configured.

    Args:
        settings: Application settings.

    Returns:
        True if LangSmith API key is available and tracing is enabled.
    """
    try:
        return bool(
            settings.langchain_api_key
            and settings.langchain_tracing_v2
            and settings.langchain_api_key.strip()
        )
    except Exception:
        return False


def _compute_percentile(sorted_values: List[float], percentile: float) -> float:
    """Compute a percentile from a sorted list of values.

    Args:
        sorted_values: Pre-sorted list of numeric values.
        percentile: Percentile to compute (0-100).

    Returns:
        The value at the given percentile.
    """
    if not sorted_values:
        return 0.0
    index = (percentile / 100.0) * (len(sorted_values) - 1)
    lower = int(index)
    upper = lower + 1
    if upper >= len(sorted_values):
        return sorted_values[-1]
    fraction = index - lower
    return sorted_values[lower] + fraction * (
        sorted_values[upper] - sorted_values[lower]
    )


def run_evaluation(
    settings: Settings,
    agent_invoke_fn: Callable[[str], Dict],
    dataset_path: Optional[str] = None,
) -> EvaluationSummary:
    """Run evaluation of the agent against the test dataset.

    Executes each test query through the agent and collects results
    including latency, success/failure, and agent outputs.

    Args:
        settings: Application settings.
        agent_invoke_fn: A callable that takes a query string and returns
            an agent output dict with 'answer' and 'reasoning_steps'.
        dataset_path: Optional path to test queries JSON.

    Returns:
        EvaluationSummary with per-query results and aggregate statistics.
    """
    queries = load_evaluation_dataset(dataset_path)
    results: List[EvaluationResult] = []

    for item in queries:
        query = item["query"]
        category = item.get("category", "unknown")
        expected = item.get("expected", {})

        start_time = time.perf_counter()
        try:
            output = agent_invoke_fn(query)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            results.append(
                EvaluationResult(
                    query=query,
                    category=category,
                    expected=expected,
                    actual_answer=output.get("answer", ""),
                    reasoning_steps=output.get("reasoning_steps", []),
                    success=True,
                    error=None,
                    latency_ms=elapsed_ms,
                )
            )
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            results.append(
                EvaluationResult(
                    query=query,
                    category=category,
                    expected=expected,
                    actual_answer="",
                    reasoning_steps=[],
                    success=False,
                    error=str(e),
                    latency_ms=elapsed_ms,
                )
            )

    # Compute summary statistics
    total = len(results)
    successful = sum(1 for r in results if r.success)
    latencies = sorted(r.latency_ms for r in results)

    errors = [
        {"query": r.query, "category": r.category, "error": r.error}
        for r in results
        if not r.success
    ]

    return EvaluationSummary(
        total_queries=total,
        successful=successful,
        failed=total - successful,
        success_rate=successful / total if total > 0 else 0.0,
        avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        p50_latency_ms=_compute_percentile(latencies, 50),
        p95_latency_ms=_compute_percentile(latencies, 95),
        max_latency_ms=max(latencies) if latencies else 0.0,
        min_latency_ms=min(latencies) if latencies else 0.0,
        results=results,
        errors=errors,
    )


def analyze_latency(results: List[EvaluationResult], slow_threshold_ms: float = 5000.0) -> LatencyAnalysis:
    """Analyze latency patterns from evaluation results.

    Identifies slow queries, computes percentiles, and breaks down
    latency by query category for trace interpretation.

    Args:
        results: List of EvaluationResult from an evaluation run.
        slow_threshold_ms: Threshold in milliseconds to flag a query as slow.
            Defaults to 5000ms (5 seconds).

    Returns:
        LatencyAnalysis with percentiles, slow queries, and category breakdown.
    """
    if not results:
        return LatencyAnalysis(
            avg_latency_ms=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            p99_latency_ms=0.0,
            max_latency_ms=0.0,
            min_latency_ms=0.0,
            slow_queries=[],
            latency_by_category={},
        )

    latencies = sorted(r.latency_ms for r in results)

    # Identify slow queries
    slow_queries = [
        {
            "query": r.query,
            "category": r.category,
            "latency_ms": r.latency_ms,
            "num_reasoning_steps": len(r.reasoning_steps),
        }
        for r in results
        if r.latency_ms > slow_threshold_ms
    ]

    # Latency by category
    category_latencies: Dict[str, List[float]] = {}
    for r in results:
        category_latencies.setdefault(r.category, []).append(r.latency_ms)

    latency_by_category = {
        cat: sum(vals) / len(vals) for cat, vals in category_latencies.items()
    }

    return LatencyAnalysis(
        avg_latency_ms=sum(latencies) / len(latencies),
        p50_latency_ms=_compute_percentile(latencies, 50),
        p95_latency_ms=_compute_percentile(latencies, 95),
        p99_latency_ms=_compute_percentile(latencies, 99),
        max_latency_ms=max(latencies),
        min_latency_ms=min(latencies),
        slow_queries=slow_queries,
        latency_by_category=latency_by_category,
    )


def analyze_errors(results: List[EvaluationResult]) -> ErrorPatternAnalysis:
    """Analyze error patterns from evaluation results.

    Groups errors by type and category to identify systemic issues
    and recurring failure modes.

    Args:
        results: List of EvaluationResult from an evaluation run.

    Returns:
        ErrorPatternAnalysis with error counts, types, and category breakdown.
    """
    total = len(results)
    failed = [r for r in results if not r.success]

    if not failed:
        return ErrorPatternAnalysis(
            total_errors=0,
            error_rate=0.0,
            error_types={},
            errors_by_category={},
            frequent_errors=[],
        )

    # Classify error types by extracting the exception class name
    error_types: Dict[str, int] = {}
    for r in failed:
        error_str = r.error or "Unknown"
        # Extract error type (first word or class-like pattern)
        error_type = error_str.split(":")[0].strip() if ":" in error_str else error_str[:50]
        error_types[error_type] = error_types.get(error_type, 0) + 1

    # Errors by category
    errors_by_category: Dict[str, int] = {}
    for r in failed:
        errors_by_category[r.category] = errors_by_category.get(r.category, 0) + 1

    # Most frequent errors (sorted by count descending)
    frequent_errors = sorted(
        [{"error_type": k, "count": v} for k, v in error_types.items()],
        key=lambda x: x["count"],
        reverse=True,
    )

    return ErrorPatternAnalysis(
        total_errors=len(failed),
        error_rate=len(failed) / total if total > 0 else 0.0,
        error_types=error_types,
        errors_by_category=errors_by_category,
        frequent_errors=frequent_errors,
    )


def create_langsmith_dataset(
    settings: Settings, dataset_name: str = "restaurant-eval"
) -> Optional[str]:
    """Create a LangSmith evaluation dataset from the test queries.

    Uploads the local evaluation queries to LangSmith for use in
    their evaluation framework. Gracefully returns None if LangSmith
    is not configured.

    Args:
        settings: Application settings with LangSmith API key.
        dataset_name: Name for the LangSmith dataset.

    Returns:
        The dataset ID as a string if successful, or None if LangSmith
        is not configured or an error occurs.
    """
    if not _is_langsmith_configured(settings):
        print(
            "LangSmith is not configured. Skipping dataset upload. "
            "Set LANGCHAIN_API_KEY and enable LANGCHAIN_TRACING_V2 to use this feature."
        )
        return None

    try:
        from src.observability.tracing import get_langsmith_client

        client = get_langsmith_client(settings)
        queries = load_evaluation_dataset()

        # Create or get existing dataset
        dataset = client.create_dataset(dataset_name=dataset_name)

        for item in queries:
            client.create_example(
                inputs={"query": item["query"], "category": item.get("category", "")},
                outputs=item.get("expected", {}),
                dataset_id=dataset.id,
            )

        print(
            f"Created LangSmith dataset '{dataset_name}' with "
            f"{len(queries)} examples (ID: {dataset.id})."
        )
        return str(dataset.id)

    except Exception as e:
        print(f"Failed to create LangSmith dataset: {e}")
        return None


def interpret_traces(summary: EvaluationSummary) -> Dict:
    """Interpret evaluation traces for latency and error patterns.

    Combines latency analysis and error analysis into a single
    interpretive report for observability dashboards or logging.

    Args:
        summary: EvaluationSummary from a completed evaluation run.

    Returns:
        Dictionary with 'latency', 'errors', and 'recommendations' keys
        providing actionable insights from the evaluation traces.
    """
    latency = analyze_latency(summary.results)
    errors = analyze_errors(summary.results)

    recommendations: List[str] = []

    # Latency-based recommendations
    if latency.p95_latency_ms > 10000:
        recommendations.append(
            "P95 latency exceeds 10s. Consider reducing max_iterations "
            "or optimizing tool execution."
        )
    if latency.slow_queries:
        recommendations.append(
            f"{len(latency.slow_queries)} queries exceeded the slow threshold. "
            "Review these queries for complex multi-tool reasoning chains."
        )

    # Error-based recommendations
    if errors.error_rate > 0.2:
        recommendations.append(
            f"Error rate is {errors.error_rate:.1%}. "
            "Investigate the most frequent error types for systemic issues."
        )
    if errors.frequent_errors:
        top_error = errors.frequent_errors[0]
        recommendations.append(
            f"Most common error: '{top_error['error_type']}' "
            f"({top_error['count']} occurrences). Prioritize fixing this."
        )

    # Category-specific insights
    if latency.latency_by_category:
        slowest_category = max(
            latency.latency_by_category.items(), key=lambda x: x[1]
        )
        recommendations.append(
            f"Slowest query category: '{slowest_category[0]}' "
            f"(avg {slowest_category[1]:.0f}ms). "
            "May need tool optimization for this query type."
        )

    return {
        "latency": {
            "avg_ms": latency.avg_latency_ms,
            "p50_ms": latency.p50_latency_ms,
            "p95_ms": latency.p95_latency_ms,
            "p99_ms": latency.p99_latency_ms,
            "max_ms": latency.max_latency_ms,
            "min_ms": latency.min_latency_ms,
            "slow_queries_count": len(latency.slow_queries),
            "latency_by_category": latency.latency_by_category,
        },
        "errors": {
            "total": errors.total_errors,
            "rate": errors.error_rate,
            "types": errors.error_types,
            "by_category": errors.errors_by_category,
        },
        "recommendations": recommendations,
        "summary": {
            "total_queries": summary.total_queries,
            "success_rate": summary.success_rate,
            "avg_latency_ms": summary.avg_latency_ms,
        },
    }
