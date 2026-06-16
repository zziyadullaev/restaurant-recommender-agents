"""Unit tests for the observability tracing module."""

import os
from unittest.mock import patch, MagicMock

import pytest

from src.observability.tracing import configure_tracing, get_langsmith_client


class FakeSettings:
    """Minimal settings object for testing tracing configuration."""

    def __init__(
        self,
        langchain_tracing_v2=True,
        langchain_api_key="test-api-key-123",
        langchain_project="test-project",
    ):
        self.langchain_tracing_v2 = langchain_tracing_v2
        self.langchain_api_key = langchain_api_key
        self.langchain_project = langchain_project


class TestConfigureTracing:
    """Tests for configure_tracing function."""

    def test_sets_tracing_v2_true(self):
        settings = FakeSettings(langchain_tracing_v2=True)
        configure_tracing(settings)
        assert os.environ["LANGCHAIN_TRACING_V2"] == "true"

    def test_sets_tracing_v2_false(self):
        settings = FakeSettings(langchain_tracing_v2=False)
        configure_tracing(settings)
        assert os.environ["LANGCHAIN_TRACING_V2"] == "false"

    def test_sets_api_key(self):
        settings = FakeSettings(langchain_api_key="my-secret-key")
        configure_tracing(settings)
        assert os.environ["LANGCHAIN_API_KEY"] == "my-secret-key"

    def test_sets_project_name(self):
        settings = FakeSettings(langchain_project="my-project")
        configure_tracing(settings)
        assert os.environ["LANGCHAIN_PROJECT"] == "my-project"

    def test_overwrites_existing_env_vars(self):
        os.environ["LANGCHAIN_PROJECT"] = "old-project"
        settings = FakeSettings(langchain_project="new-project")
        configure_tracing(settings)
        assert os.environ["LANGCHAIN_PROJECT"] == "new-project"


class TestGetLangsmithClient:
    """Tests for get_langsmith_client function."""

    @patch("src.observability.tracing.Client")
    def test_returns_client_instance(self, mock_client_class):
        mock_instance = MagicMock()
        mock_client_class.return_value = mock_instance

        settings = FakeSettings(langchain_api_key="test-key")
        client = get_langsmith_client(settings)

        mock_client_class.assert_called_once_with(api_key="test-key")
        assert client is mock_instance

    @patch("src.observability.tracing.Client")
    def test_passes_correct_api_key(self, mock_client_class):
        settings = FakeSettings(langchain_api_key="specific-key-456")
        get_langsmith_client(settings)

        mock_client_class.assert_called_once_with(api_key="specific-key-456")
