"""Property-based tests for agent tool response validity.

**Validates: Requirements 8.3**

Property 9: Tool response validity
For any valid input to a registered agent tool (location_search, cuisine_filter,
review_summary, price_compare), the tool SHALL return a non-empty string response
without raising an unhandled exception.
"""

from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given, settings, assume, HealthCheck
from hypothesis import strategies as st
from langchain_core.documents import Document


# --- Strategies ---

# Generate non-empty text strings suitable as tool inputs
valid_text = st.text(
    alphabet=st.characters(categories=("L", "N", "P", "Z")),
    min_size=1,
    max_size=100,
).filter(lambda s: s.strip() != "")

# Generate positive floats for radius
positive_float = st.floats(min_value=0.1, max_value=100.0, allow_nan=False, allow_infinity=False)

# Generate comma-separated restaurant name lists (at least one name)
comma_separated_names = st.lists(
    valid_text,
    min_size=1,
    max_size=5,
).map(lambda names: ", ".join(names))


# --- Helper fixtures ---

def make_mock_documents(count=2):
    """Create mock Document objects mimicking RAG pipeline results."""
    docs = []
    for i in range(count):
        doc = Document(
            page_content=f"Great restaurant with excellent food. Review {i+1}.",
            metadata={
                "name": f"Restaurant {i+1}",
                "cuisine": "Italian",
                "location": "Downtown",
                "rating": 4.5,
                "price_level": 2,
            },
        )
        docs.append(doc)
    return docs


def make_empty_documents():
    """Return empty list simulating no results."""
    return []


# --- Property Tests ---


# Shared settings for all property tests: 100 examples, no deadline, suppress slow health check
pbt_settings = settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


class TestToolResponseValidity:
    """Property 9: Tool response validity.

    **Validates: Requirements 8.3**
    """

    @given(location=valid_text, radius_km=positive_float)
    @pbt_settings
    def test_location_search_returns_nonempty_string_with_results(
        self, location, radius_km
    ):
        """location_search returns a non-empty string when RAG pipeline returns results."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = make_mock_documents()

        with patch(
            "src.agent.tools.location_search.get_pipeline",
            return_value=mock_pipeline,
        ):
            from src.agent.tools.location_search import location_search

            result = location_search.invoke({"location": location, "radius_km": radius_km})

        assert isinstance(result, str)
        assert len(result) > 0

    @given(location=valid_text, radius_km=positive_float)
    @pbt_settings
    def test_location_search_returns_nonempty_string_no_results(
        self, location, radius_km
    ):
        """location_search returns a non-empty string even when no results found."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = make_empty_documents()

        with patch(
            "src.agent.tools.location_search.get_pipeline",
            return_value=mock_pipeline,
        ):
            from src.agent.tools.location_search import location_search

            result = location_search.invoke({"location": location, "radius_km": radius_km})

        assert isinstance(result, str)
        assert len(result) > 0

    @given(cuisine_type=valid_text, preferences=st.one_of(st.just(""), valid_text))
    @pbt_settings
    def test_cuisine_filter_returns_nonempty_string_with_results(
        self, cuisine_type, preferences
    ):
        """cuisine_filter returns a non-empty string when RAG pipeline returns results."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = make_mock_documents()

        with patch(
            "src.agent.tools.cuisine_filter.get_pipeline",
            return_value=mock_pipeline,
        ):
            from src.agent.tools.cuisine_filter import cuisine_filter

            result = cuisine_filter.invoke(
                {"cuisine_type": cuisine_type, "preferences": preferences}
            )

        assert isinstance(result, str)
        assert len(result) > 0

    @given(cuisine_type=valid_text, preferences=st.one_of(st.just(""), valid_text))
    @pbt_settings
    def test_cuisine_filter_returns_nonempty_string_no_results(
        self, cuisine_type, preferences
    ):
        """cuisine_filter returns a non-empty string even when no results found."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = make_empty_documents()

        with patch(
            "src.agent.tools.cuisine_filter.get_pipeline",
            return_value=mock_pipeline,
        ):
            from src.agent.tools.cuisine_filter import cuisine_filter

            result = cuisine_filter.invoke(
                {"cuisine_type": cuisine_type, "preferences": preferences}
            )

        assert isinstance(result, str)
        assert len(result) > 0

    @given(restaurant_name=valid_text)
    @pbt_settings
    def test_review_summary_returns_nonempty_string_with_results(
        self, restaurant_name
    ):
        """review_summary returns a non-empty string when RAG + LLM produce output."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = make_mock_documents()

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(
            content="This restaurant has great food and a nice ambiance."
        )

        with patch(
            "src.agent.tools.review_summary.get_pipeline",
            return_value=mock_pipeline,
        ), patch(
            "src.agent.tools.review_summary.get_llm",
            return_value=mock_llm,
        ):
            from src.agent.tools.review_summary import review_summary

            result = review_summary.invoke({"restaurant_name": restaurant_name})

        assert isinstance(result, str)
        assert len(result) > 0

    @given(restaurant_name=valid_text)
    @pbt_settings
    def test_review_summary_returns_nonempty_string_no_results(
        self, restaurant_name
    ):
        """review_summary returns a non-empty string even when no reviews found."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = make_empty_documents()

        with patch(
            "src.agent.tools.review_summary.get_pipeline",
            return_value=mock_pipeline,
        ):
            from src.agent.tools.review_summary import review_summary

            result = review_summary.invoke({"restaurant_name": restaurant_name})

        assert isinstance(result, str)
        assert len(result) > 0

    @given(restaurant_names=comma_separated_names)
    @pbt_settings
    def test_price_compare_returns_nonempty_string_with_results(
        self, restaurant_names
    ):
        """price_compare returns a non-empty string when RAG pipeline returns results."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = make_mock_documents(count=1)

        with patch(
            "src.agent.tools.price_compare.get_pipeline",
            return_value=mock_pipeline,
        ):
            from src.agent.tools.price_compare import price_compare

            result = price_compare.invoke({"restaurant_names": restaurant_names})

        assert isinstance(result, str)
        assert len(result) > 0

    @given(restaurant_names=comma_separated_names)
    @pbt_settings
    def test_price_compare_returns_nonempty_string_no_results(
        self, restaurant_names
    ):
        """price_compare returns a non-empty string even when no results found."""
        mock_pipeline = MagicMock()
        mock_pipeline.retrieve.return_value = make_empty_documents()

        with patch(
            "src.agent.tools.price_compare.get_pipeline",
            return_value=mock_pipeline,
        ):
            from src.agent.tools.price_compare import price_compare

            result = price_compare.invoke({"restaurant_names": restaurant_names})

        assert isinstance(result, str)
        assert len(result) > 0
