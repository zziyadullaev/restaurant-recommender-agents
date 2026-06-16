"""Unit tests for the location_search agent tool."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.agent.tools.location_search import location_search, get_pipeline


@pytest.fixture
def mock_pipeline():
    """Create a mock RetrievalPipeline."""
    return MagicMock()


@pytest.fixture
def sample_documents():
    """Return sample restaurant documents as returned by the pipeline."""
    return [
        Document(
            page_content="A cozy Italian spot in Downtown.",
            metadata={
                "name": "Bella Italia",
                "cuisine": "Italian",
                "rating": 4.5,
                "price_level": 2,
                "location": "Downtown",
            },
        ),
        Document(
            page_content="Fresh sushi in the heart of Downtown.",
            metadata={
                "name": "Sushi Master",
                "cuisine": "Japanese",
                "rating": 4.8,
                "price_level": 3,
                "location": "Downtown",
            },
        ),
    ]


class TestLocationSearch:
    """Tests for the location_search tool."""

    @patch("src.agent.tools.location_search.get_pipeline")
    def test_returns_formatted_results(self, mock_get_pipeline, sample_documents):
        """Tool returns a formatted string with restaurant details."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = sample_documents
        mock_get_pipeline.return_value = mock_pipeline

        result = location_search.invoke({"location": "Downtown"})

        assert "Restaurants near Downtown:" in result
        assert "Bella Italia (Italian)" in result
        assert "Rating: 4.5/5" in result
        assert "Price: $$" in result
        assert "Sushi Master (Japanese)" in result
        assert "Rating: 4.8/5" in result
        assert "Price: $$$" in result

    @patch("src.agent.tools.location_search.get_pipeline")
    def test_returns_no_results_message(self, mock_get_pipeline):
        """Tool returns a helpful message when no restaurants are found."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = []
        mock_get_pipeline.return_value = mock_pipeline

        result = location_search.invoke({"location": "Remote Village"})

        assert result == "No restaurants found near Remote Village."

    @patch("src.agent.tools.location_search.get_pipeline")
    def test_always_returns_non_empty_string(self, mock_get_pipeline):
        """Tool always returns a non-empty string (Property 9)."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = []
        mock_get_pipeline.return_value = mock_pipeline

        result = location_search.invoke({"location": "Anywhere"})

        assert isinstance(result, str)
        assert len(result) > 0

    @patch("src.agent.tools.location_search.get_pipeline")
    def test_passes_location_filter_to_pipeline(self, mock_get_pipeline):
        """Tool passes the location as a metadata filter to the pipeline."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = []
        mock_get_pipeline.return_value = mock_pipeline

        location_search.invoke({"location": "Midtown"})

        mock_pipeline.retrieve.assert_called_once_with(
            query="restaurants near Midtown",
            k=5,
            filters={"location": "Midtown"},
        )

    @patch("src.agent.tools.location_search.get_pipeline")
    def test_handles_missing_metadata_gracefully(self, mock_get_pipeline):
        """Tool handles documents with missing metadata fields."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = [
            Document(
                page_content="A restaurant.",
                metadata={},  # No metadata fields
            )
        ]
        mock_get_pipeline.return_value = mock_pipeline

        result = location_search.invoke({"location": "Downtown"})

        assert "Unknown (Unknown)" in result
        assert "Rating: N/A/5" in result
        assert "Price: N/A" in result

    @patch("src.agent.tools.location_search.get_pipeline")
    def test_default_radius_parameter(self, mock_get_pipeline):
        """Tool accepts optional radius_km parameter."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = []
        mock_get_pipeline.return_value = mock_pipeline

        # Should not raise even with explicit radius
        result = location_search.invoke({"location": "Downtown", "radius_km": 10.0})

        assert isinstance(result, str)
        assert len(result) > 0
