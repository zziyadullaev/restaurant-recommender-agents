"""Tests for the configuration module."""

import pytest
from pydantic import ValidationError

from src.config import Settings


class TestSettingsDefaults:
    """Test that Settings loads correctly with required vars and applies defaults."""

    def test_loads_with_required_vars(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")

        settings = Settings(_env_file=None)

        assert settings.anthropic_api_key == "sk-test-key"
        assert settings.langchain_api_key == "ls-test-key"

    def test_default_anthropic_model(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")

        settings = Settings(_env_file=None)

        assert settings.anthropic_model == "claude-sonnet-4-20250514"

    def test_default_temperature(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")

        settings = Settings(_env_file=None)

        assert settings.temperature == 0.7

    def test_default_chroma_persist_directory(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")

        settings = Settings(_env_file=None)

        assert settings.chroma_persist_directory == "./chroma_db"

    def test_default_embedding_model(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")

        settings = Settings(_env_file=None)

        assert settings.embedding_model == "all-MiniLM-L6-v2"

    def test_default_langsmith_config(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")

        settings = Settings(_env_file=None)

        assert settings.langchain_tracing_v2 is True
        assert settings.langchain_project == "restaurant-recommender"

    def test_default_app_config(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")

        settings = Settings(_env_file=None)

        assert settings.max_query_length == 500
        assert settings.max_results == 10
        assert "unable to process" in settings.fallback_message.lower()


class TestSettingsOverrides:
    """Test that Settings can be overridden via environment variables."""

    def test_override_anthropic_model(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")
        monkeypatch.setenv("ANTHROPIC_MODEL", "claude-3-haiku-20240307")

        settings = Settings(_env_file=None)

        assert settings.anthropic_model == "claude-3-haiku-20240307"

    def test_override_max_results(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")
        monkeypatch.setenv("MAX_RESULTS", "20")

        settings = Settings(_env_file=None)

        assert settings.max_results == 20

    def test_override_temperature(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")
        monkeypatch.setenv("TEMPERATURE", "0.3")

        settings = Settings(_env_file=None)

        assert settings.temperature == 0.3


class TestSettingsValidation:
    """Test that startup fails clearly on missing required variables."""

    def test_fails_without_anthropic_api_key(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setenv("LANGCHAIN_API_KEY", "ls-test-key")

        with pytest.raises(ValidationError) as exc_info:
            Settings(_env_file=None)

        errors = exc_info.value.errors()
        field_names = [e["loc"][0] for e in errors]
        assert "anthropic_api_key" in field_names

    def test_fails_without_langchain_api_key(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")
        monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)

        with pytest.raises(ValidationError) as exc_info:
            Settings(_env_file=None)

        errors = exc_info.value.errors()
        field_names = [e["loc"][0] for e in errors]
        assert "langchain_api_key" in field_names

    def test_fails_without_any_required_vars(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)

        with pytest.raises(ValidationError) as exc_info:
            Settings(_env_file=None)

        errors = exc_info.value.errors()
        field_names = [e["loc"][0] for e in errors]
        assert "anthropic_api_key" in field_names
        assert "langchain_api_key" in field_names
