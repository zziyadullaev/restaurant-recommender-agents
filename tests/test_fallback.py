"""Unit tests for the fallback response handler."""

import pytest
from unittest.mock import MagicMock
from src.guardrails.fallback import get_fallback_response


@pytest.fixture
def mock_settings():
    """Create a mock Settings object with fallback_message."""
    settings = MagicMock()
    settings.fallback_message = (
        "I'm unable to process that request. "
        "Please try rephrasing your restaurant query."
    )
    return settings


class TestGetFallbackResponse:
    """Tests for get_fallback_response function."""

    def test_returns_dict(self, mock_settings):
        """Fallback response is always a dictionary."""
        result = get_fallback_response(mock_settings, "test_reason")
        assert isinstance(result, dict)

    def test_contains_required_keys(self, mock_settings):
        """Response contains all required keys: answer, is_fallback, reason, suggestions."""
        result = get_fallback_response(mock_settings, "injection_attempt")
        assert "answer" in result
        assert "is_fallback" in result
        assert "reason" in result
        assert "suggestions" in result

    def test_is_fallback_flag_is_true(self, mock_settings):
        """The is_fallback flag is always True."""
        result = get_fallback_response(mock_settings, "some_reason")
        assert result["is_fallback"] is True

    def test_answer_uses_settings_fallback_message(self, mock_settings):
        """The answer field uses the fallback_message from settings."""
        result = get_fallback_response(mock_settings, "empty_query")
        assert result["answer"] == mock_settings.fallback_message

    def test_reason_matches_rejection_reason(self, mock_settings):
        """The reason field matches the provided rejection_reason."""
        result = get_fallback_response(mock_settings, "exceeds_max_length")
        assert result["reason"] == "exceeds_max_length"

    def test_suggestions_is_non_empty_list(self, mock_settings):
        """Suggestions is a non-empty list of strings."""
        result = get_fallback_response(mock_settings, "injection_attempt")
        assert isinstance(result["suggestions"], list)
        assert len(result["suggestions"]) > 0
        assert all(isinstance(s, str) for s in result["suggestions"])

    def test_answer_is_non_empty_string(self, mock_settings):
        """The answer is always a non-empty string (Property 8)."""
        result = get_fallback_response(mock_settings, "test")
        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0

    @pytest.mark.parametrize(
        "rejection_reason",
        [
            "empty_query",
            "exceeds_max_length",
            "injection_attempt",
            "unsafe_output",
            "unknown_error",
        ],
    )
    def test_valid_response_for_various_rejection_reasons(
        self, mock_settings, rejection_reason
    ):
        """Produces a valid response structure for any rejection reason."""
        result = get_fallback_response(mock_settings, rejection_reason)
        assert result["is_fallback"] is True
        assert result["reason"] == rejection_reason
        assert len(result["answer"]) > 0
        assert len(result["suggestions"]) > 0

    def test_custom_fallback_message(self):
        """Works with a custom fallback message in settings."""
        settings = MagicMock()
        settings.fallback_message = "Custom fallback message for testing."
        result = get_fallback_response(settings, "custom_reason")
        assert result["answer"] == "Custom fallback message for testing."
