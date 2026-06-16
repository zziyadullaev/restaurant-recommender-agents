"""Tests for the embedding generation module."""

from unittest.mock import patch

import pytest

from src.config import Settings
from src.rag.embeddings import create_embedding_function


@pytest.fixture
def settings(monkeypatch):
    """Provide a Settings instance with required env vars set."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
    monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")
    return Settings(_env_file=None)


class TestCreateEmbeddingFunction:
    """Test that create_embedding_function returns a properly configured embeddings object."""

    @patch("src.rag.embeddings.HuggingFaceEmbeddings")
    def test_returns_huggingface_embeddings_with_default_model(self, mock_hf, settings):
        create_embedding_function(settings)

        mock_hf.assert_called_once_with(model_name="all-MiniLM-L6-v2")

    @patch("src.rag.embeddings.HuggingFaceEmbeddings")
    def test_uses_custom_model_from_settings(self, mock_hf, settings, monkeypatch):
        monkeypatch.setenv("EMBEDDING_MODEL", "all-mpnet-base-v2")
        custom_settings = Settings(_env_file=None)

        create_embedding_function(custom_settings)

        mock_hf.assert_called_once_with(model_name="all-mpnet-base-v2")

    @patch("src.rag.embeddings.HuggingFaceEmbeddings")
    def test_returns_the_embeddings_instance(self, mock_hf, settings):
        result = create_embedding_function(settings)

        assert result is mock_hf.return_value
