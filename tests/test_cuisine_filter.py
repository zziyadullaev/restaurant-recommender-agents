"""Unit tests for the cuisine_filter agent tool."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.agent.tools.cuisine_filter import cuisine_filter, get_pipeline


@pytest.fixture
def sample_documents():
    """Return sample restaurant documents as returned by the pipeline."""
    return [
        Document(
            page_content="Authentic Italian pasta and wood-fired pizza.",
            metadata={
                "name": "Trattoria Roma",
                "cuisine": "Italian",
                "rating": 4.6,
                "price_level": 3,
                "location": "Downtown",
            },
        ),
        Document(
            page_content="Family-style Italian dining with homemade sauces.",
            metadata={
                "name": "Mama Mia's",
                "cuisine": "Italian",
                "rating": 4.2,
                "price_level": 2,
                "location": "Midtown",
            },
        ),
    ]


class TestCuisineFilter:
    """Tests for the cuisine_filter tool."""

    @patch("src.agent.tools.cuisine_filter.get_pipeline")
    def test_returns_formatted_results(self, mock_get_pipeline, sample_documents):
        """Tool returns a formatted string with restaurant details."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = sample_documents
        mock_get_pipeline.return_value = mock_pipeline

        result = cuisine_filter.invoke({"cuisine_type": "Italian"})

        assert "Italian restaurants:" in result
        assert "Trattoria Roma in Downtown" in result
        assert "Rating: 4.6/5" in result
        assert "Price: $$$" in result
        assert "Mama Mia's in Midtown" in result
        assert "Rating: 4.2/5" in result
        assert "Price: $$" in result

    @patch("src.agent.tools.cuisine_filter.get_pipeline")
    def test_returns_no_results_message(self, mock_get_pipeline):
        """Tool returns a helpful message when no restaurants are found."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = []
        mock_get_pipeline.return_value = mock_pipeline

        result = cuisine_filter.invoke({"cuisine_type": "Ethiopian"})

        assert result == "No Ethiopian restaurants found matching your preferences."

    @patch("src.agent.tools.cuisine_filter.get_pipeline")
    def test_always_returns_non_empty_string(self, mock_get_pipeline):
        """Tool always returns a non-empty string (Property 9)."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = []
        mock_get_pipeline.return_value = mock_pipeline

        result = cuisine_filter.invoke({"cuisine_type": "Thai"})

        assert isinstance(result, str)
        assert len(result) > 0

    @patch("src.agent.tools.cuisine_filter.get_pipeline")
    def test_passes_cuisine_filter_to_pipeline(self, mock_get_pipeline):
        """Tool passes the cuisine type as a metadata filter to the pipeline."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = []
        mock_get_pipeline.return_value = mock_pipeline

        cuisine_filter.invoke({"cuisine_type": "Japanese"})

        mock_pipeline.retrieve.assert_called_once_with(
            query="Japanese restaurants",
            k=5,
            filters={"cuisine": "Japanese"},
        )

    @patch("src.agent.tools.cuisine_filter.get_pipeline")
    def test_includes_preferences_in_query(self, mock_get_pipeline):
        """Tool appends dietary preferences to the query."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = []
        mock_get_pipeline.return_value = mock_pipeline

        cuisine_filter.invoke(
            {"cuisine_type": "Indian", "preferences": "vegetarian"}
        )

        mock_pipeline.retrieve.assert_called_once_with(
            query="Indian restaurants with vegetarian",
            k=5,
            filters={"cuisine": "Indian"},
        )

    @patch("src.agent.tools.cuisine_filter.get_pipeline")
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

        result = cuisine_filter.invoke({"cuisine_type": "Mexican"})

        assert "Unknown in Unknown" in result
        assert "Rating: N/A/5" in result
        assert "Price: N/A" in result

    @patch("src.agent.tools.cuisine_filter.get_pipeline")
    def test_empty_preferences_not_appended(self, mock_get_pipeline):
        """Tool does not append empty preferences to the query."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = []
        mock_get_pipeline.return_value = mock_pipeline

        cuisine_filter.invoke({"cuisine_type": "Chinese", "preferences": ""})

        mock_pipeline.retrieve.assert_called_once_with(
            query="Chinese restaurants",
            k=5,
            filters={"cuisine": "Chinese"},
        )
