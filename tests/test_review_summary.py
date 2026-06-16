"""Unit tests for the review_summary agent tool."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.agent.tools.review_summary import review_summary


@pytest.fixture
def mock_documents():
    """Create mock documents returned from the retrieval pipeline."""
    return [
        Document(
            page_content="The pasta here is incredible, made fresh daily.",
            metadata={"name": "Pasta Palace"},
        ),
        Document(
            page_content="Great wine selection and romantic atmosphere.",
            metadata={"name": "Pasta Palace"},
        ),
        Document(
            page_content="Service was a bit slow but food makes up for it.",
            metadata={"name": "Pasta Palace"},
        ),
    ]


@patch("src.agent.tools.review_summary.get_llm")
@patch("src.agent.tools.review_summary.get_pipeline")
def test_review_summary_returns_summary(mock_get_pipeline, mock_get_llm, mock_documents):
    """Test that review_summary returns an LLM-generated summary when reviews exist."""
    mock_pipeline = MagicMock()
    mock_pipeline.retrieve.return_value = mock_documents
    mock_get_pipeline.return_value = mock_pipeline

    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Pasta Palace is known for fresh pasta and great wine in a romantic setting."
    mock_llm.invoke.return_value = mock_response
    mock_get_llm.return_value = mock_llm

    result = review_summary.invoke({"restaurant_name": "Pasta Palace"})

    assert isinstance(result, str)
    assert len(result) > 0
    assert "Pasta Palace" in result
    mock_pipeline.retrieve.assert_called_once_with(
        query="reviews for Pasta Palace",
        k=3,
        filters={"name": "Pasta Palace"},
    )
    mock_llm.invoke.assert_called_once()


@patch("src.agent.tools.review_summary.get_llm")
@patch("src.agent.tools.review_summary.get_pipeline")
def test_review_summary_no_reviews(mock_get_pipeline, mock_get_llm):
    """Test that review_summary returns a friendly message when no reviews are found."""
    mock_pipeline = MagicMock()
    mock_pipeline.retrieve.return_value = []
    mock_get_pipeline.return_value = mock_pipeline

    result = review_summary.invoke({"restaurant_name": "Unknown Place"})

    assert isinstance(result, str)
    assert "No reviews found" in result
    assert "Unknown Place" in result
    # LLM should not be called if no reviews exist
    mock_get_llm.assert_not_called()


@patch("src.agent.tools.review_summary.get_llm")
@patch("src.agent.tools.review_summary.get_pipeline")
def test_review_summary_always_returns_non_empty_string(mock_get_pipeline, mock_get_llm):
    """Property 9: Tool response validity — always returns a non-empty string."""
    mock_pipeline = MagicMock()
    mock_pipeline.retrieve.return_value = [
        Document(page_content="Decent food.", metadata={"name": "Diner"})
    ]
    mock_get_pipeline.return_value = mock_pipeline

    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "A simple diner with decent food."
    mock_llm.invoke.return_value = mock_response
    mock_get_llm.return_value = mock_llm

    result = review_summary.invoke({"restaurant_name": "Diner"})

    assert isinstance(result, str)
    assert len(result) > 0
