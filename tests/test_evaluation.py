"""Tests for the evaluation runner module."""

import json
import os
import tempfile
from unittest.mock import patch

import pytest

from src.observability.evaluation import (
    EvaluationResult,
    EvaluationSummary,
    _compute_percentile,
    _is_langsmith_configured,
    analyze_errors,
    analyze_latency,
    create_langsmith_dataset,
    interpret_traces,
    load_evaluation_dataset,
    run_evaluation,
)


@pytest.fixture
def sample_test_queries():
    """Sample test queries dataset."""
    return [
        {
            "query": "Find Italian restaurants downtown",
            "category": "cuisine_and_location",
            "expected": {
                "should_mention": ["Italian", "Downtown"],
                "min_results": 1,
            },
        },
        {
            "query": "Best sushi in Midtown",
            "category": "cuisine_and_location",
            "expected": {
                "should_mention": ["Japanese", "Midtown"],
                "min_results": 1,
            },
        },
        {
            "query": "Compare prices of Restaurant A and B",
            "category": "price_comparison",
            "expected": {
                "should_use_tool": "price_compare",
            },
        },
    ]


@pytest.fixture
def sample_test_queries_file(sample_test_queries, tmp_path):
    """Create a temporary test queries JSON file."""
    file_path = tmp_path / "test_queries.json"
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(sample_test_queries, f)
    return str(file_path)


@pytest.fixture
def mock_settings():
    """Mock settings for testing."""
    with patch("src.observability.evaluation.Settings") as MockSettings:
        settings = MockSettings()
        settings.langchain_api_key = "test-api-key"
        settings.langchain_tracing_v2 = True
        settings.langchain_project = "test-project"
        return settings


@pytest.fixture
def successful_agent_fn():
    """Agent function that always succeeds."""

    def _invoke(query: str) -> dict:
        return {
            "answer": f"Here are recommendations for: {query}",
            "reasoning_steps": [
                {
                    "thought": "I should search for restaurants",
                    "tool": "location_search",
                    "tool_input": {"location": "downtown"},
                    "observation": "Found 3 restaurants",
                }
            ],
        }

    return _invoke


@pytest.fixture
def failing_agent_fn():
    """Agent function that always fails."""

    def _invoke(query: str) -> dict:
        raise RuntimeError(f"Agent failed on query: {query}")

    return _invoke


@pytest.fixture
def mixed_agent_fn():
    """Agent function that fails on certain queries."""
    call_count = {"n": 0}

    def _invoke(query: str) -> dict:
        call_count["n"] += 1
        if call_count["n"] % 3 == 0:
            raise TimeoutError("Agent timed out")
        return {
            "answer": f"Recommendation for: {query}",
            "reasoning_steps": [],
        }

    return _invoke


@pytest.fixture
def sample_results():
    """Sample evaluation results for analysis tests."""
    return [
        EvaluationResult(
            query="Italian downtown",
            category="cuisine_and_location",
            expected={},
            actual_answer="Found restaurants",
            reasoning_steps=[{"tool": "search"}],
            success=True,
            error=None,
            latency_ms=1200.0,
        ),
        EvaluationResult(
            query="Compare prices",
            category="price_comparison",
            expected={},
            actual_answer="Price comparison",
            reasoning_steps=[{"tool": "price_compare"}, {"tool": "search"}],
            success=True,
            error=None,
            latency_ms=3500.0,
        ),
        EvaluationResult(
            query="Sushi midtown",
            category="cuisine_and_location",
            expected={},
            actual_answer="",
            reasoning_steps=[],
            success=False,
            error="TimeoutError: Agent timed out",
            latency_ms=10000.0,
        ),
        EvaluationResult(
            query="Budget eats",
            category="price_focused",
            expected={},
            actual_answer="Found cheap restaurants",
            reasoning_steps=[],
            success=True,
            error=None,
            latency_ms=800.0,
        ),
        EvaluationResult(
            query="Review summary",
            category="review_based",
            expected={},
            actual_answer="",
            reasoning_steps=[],
            success=False,
            error="ValueError: Invalid response",
            latency_ms=500.0,
        ),
    ]


class TestLoadEvaluationDataset:
    """Tests for load_evaluation_dataset."""

    def test_loads_from_custom_path(self, sample_test_queries_file, sample_test_queries):
        result = load_evaluation_dataset(sample_test_queries_file)
        assert len(result) == 3
        assert result[0]["query"] == sample_test_queries[0]["query"]

    def test_loads_default_dataset(self):
        """Test loading from the default project path."""
        result = load_evaluation_dataset()
        assert len(result) >= 10  # Task 8.3 guarantees at least 10
        assert all("query" in item for item in result)
        assert all("category" in item for item in result)

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_evaluation_dataset("/nonexistent/path.json")


class TestIsLangsmithConfigured:
    """Tests for _is_langsmith_configured."""

    def test_configured_when_key_and_tracing(self, mock_settings):
        assert _is_langsmith_configured(mock_settings) is True

    def test_not_configured_with_empty_key(self, mock_settings):
        mock_settings.langchain_api_key = ""
        assert _is_langsmith_configured(mock_settings) is False

    def test_not_configured_with_tracing_disabled(self, mock_settings):
        mock_settings.langchain_tracing_v2 = False
        assert _is_langsmith_configured(mock_settings) is False

    def test_not_configured_on_exception(self):
        """Graceful handling when settings access raises."""

        class BadSettings:
            @property
            def langchain_api_key(self):
                raise AttributeError("missing")

        assert _is_langsmith_configured(BadSettings()) is False


class TestComputePercentile:
    """Tests for _compute_percentile utility."""

    def test_empty_list(self):
        assert _compute_percentile([], 50) == 0.0

    def test_single_value(self):
        assert _compute_percentile([100.0], 50) == 100.0
        assert _compute_percentile([100.0], 95) == 100.0

    def test_median(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert _compute_percentile(values, 50) == 3.0

    def test_p95(self):
        values = sorted(float(i) for i in range(1, 101))
        p95 = _compute_percentile(values, 95)
        assert 94.0 <= p95 <= 96.0


class TestRunEvaluation:
    """Tests for run_evaluation."""

    def test_all_successful(
        self, mock_settings, successful_agent_fn, sample_test_queries_file
    ):
        summary = run_evaluation(
            mock_settings, successful_agent_fn, sample_test_queries_file
        )
        assert summary.total_queries == 3
        assert summary.successful == 3
        assert summary.failed == 0
        assert summary.success_rate == 1.0
        assert summary.avg_latency_ms >= 0
        assert all(r.success for r in summary.results)

    def test_all_failed(
        self, mock_settings, failing_agent_fn, sample_test_queries_file
    ):
        summary = run_evaluation(
            mock_settings, failing_agent_fn, sample_test_queries_file
        )
        assert summary.total_queries == 3
        assert summary.successful == 0
        assert summary.failed == 3
        assert summary.success_rate == 0.0
        assert all(not r.success for r in summary.results)
        assert all(r.error is not None for r in summary.results)

    def test_mixed_results(
        self, mock_settings, mixed_agent_fn, sample_test_queries_file
    ):
        summary = run_evaluation(
            mock_settings, mixed_agent_fn, sample_test_queries_file
        )
        assert summary.total_queries == 3
        assert summary.successful == 2
        assert summary.failed == 1

    def test_latency_tracked(
        self, mock_settings, successful_agent_fn, sample_test_queries_file
    ):
        summary = run_evaluation(
            mock_settings, successful_agent_fn, sample_test_queries_file
        )
        for r in summary.results:
            assert r.latency_ms >= 0
        assert summary.avg_latency_ms >= 0
        assert summary.p50_latency_ms >= 0
        assert summary.p95_latency_ms >= 0

    def test_captures_category(
        self, mock_settings, successful_agent_fn, sample_test_queries_file
    ):
        summary = run_evaluation(
            mock_settings, successful_agent_fn, sample_test_queries_file
        )
        categories = {r.category for r in summary.results}
        assert "cuisine_and_location" in categories
        assert "price_comparison" in categories


class TestAnalyzeLatency:
    """Tests for analyze_latency."""

    def test_empty_results(self):
        analysis = analyze_latency([])
        assert analysis.avg_latency_ms == 0.0
        assert analysis.slow_queries == []
        assert analysis.latency_by_category == {}

    def test_identifies_slow_queries(self, sample_results):
        analysis = analyze_latency(sample_results, slow_threshold_ms=5000.0)
        assert len(analysis.slow_queries) == 1
        assert analysis.slow_queries[0]["query"] == "Sushi midtown"

    def test_computes_percentiles(self, sample_results):
        analysis = analyze_latency(sample_results)
        assert analysis.min_latency_ms == 500.0
        assert analysis.max_latency_ms == 10000.0
        assert analysis.avg_latency_ms > 0

    def test_latency_by_category(self, sample_results):
        analysis = analyze_latency(sample_results)
        assert "cuisine_and_location" in analysis.latency_by_category
        assert "price_comparison" in analysis.latency_by_category
        assert "price_focused" in analysis.latency_by_category


class TestAnalyzeErrors:
    """Tests for analyze_errors."""

    def test_no_errors(self):
        results = [
            EvaluationResult(
                query="test",
                category="test",
                expected={},
                actual_answer="ok",
                reasoning_steps=[],
                success=True,
                error=None,
                latency_ms=100.0,
            )
        ]
        analysis = analyze_errors(results)
        assert analysis.total_errors == 0
        assert analysis.error_rate == 0.0

    def test_identifies_error_types(self, sample_results):
        analysis = analyze_errors(sample_results)
        assert analysis.total_errors == 2
        assert analysis.error_rate == 2 / 5

    def test_errors_by_category(self, sample_results):
        analysis = analyze_errors(sample_results)
        assert "cuisine_and_location" in analysis.errors_by_category
        assert "review_based" in analysis.errors_by_category

    def test_frequent_errors_sorted(self, sample_results):
        analysis = analyze_errors(sample_results)
        assert len(analysis.frequent_errors) > 0
        # Sorted by count descending
        counts = [e["count"] for e in analysis.frequent_errors]
        assert counts == sorted(counts, reverse=True)


class TestInterpretTraces:
    """Tests for interpret_traces."""

    def test_produces_complete_report(self, sample_results):
        summary = EvaluationSummary(
            total_queries=5,
            successful=3,
            failed=2,
            success_rate=0.6,
            avg_latency_ms=3200.0,
            p50_latency_ms=1200.0,
            p95_latency_ms=10000.0,
            max_latency_ms=10000.0,
            min_latency_ms=500.0,
            results=sample_results,
            errors=[],
        )
        report = interpret_traces(summary)
        assert "latency" in report
        assert "errors" in report
        assert "recommendations" in report
        assert "summary" in report

    def test_recommendations_for_slow_queries(self, sample_results):
        summary = EvaluationSummary(
            total_queries=5,
            successful=3,
            failed=2,
            success_rate=0.6,
            avg_latency_ms=3200.0,
            p50_latency_ms=1200.0,
            p95_latency_ms=12000.0,
            max_latency_ms=12000.0,
            min_latency_ms=500.0,
            results=sample_results,
            errors=[],
        )
        report = interpret_traces(summary)
        # Should have slow-query or latency-related recommendation
        recs = " ".join(report["recommendations"]).lower()
        assert "slow" in recs or "latency" in recs or "threshold" in recs

    def test_recommendations_for_high_error_rate(self, sample_results):
        summary = EvaluationSummary(
            total_queries=5,
            successful=3,
            failed=2,
            success_rate=0.6,
            avg_latency_ms=1000.0,
            p50_latency_ms=800.0,
            p95_latency_ms=3000.0,
            max_latency_ms=10000.0,
            min_latency_ms=500.0,
            results=sample_results,
            errors=[],
        )
        report = interpret_traces(summary)
        recs = " ".join(report["recommendations"])
        assert "error" in recs.lower() or "Error" in recs


class TestCreateLangsmithDataset:
    """Tests for create_langsmith_dataset."""

    def test_gracefully_skips_when_not_configured(self, mock_settings, capsys):
        mock_settings.langchain_api_key = ""
        result = create_langsmith_dataset(mock_settings)
        assert result is None
        captured = capsys.readouterr()
        assert "not configured" in captured.out.lower()

    def test_gracefully_handles_exception(self, mock_settings, capsys):
        """Should not raise even if LangSmith client fails."""
        with patch(
            "src.observability.tracing.Client",
            side_effect=Exception("Connection refused"),
        ):
            result = create_langsmith_dataset(mock_settings)
        assert result is None
        captured = capsys.readouterr()
        assert "failed" in captured.out.lower()
