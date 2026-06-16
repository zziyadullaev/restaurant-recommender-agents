"""Tests for the RAG retrieval pipeline."""

from unittest.mock import patch, MagicMock

import pytest
from langchain_core.documents import Document

from src.rag.pipeline import RetrievalPipeline


@pytest.fixture
def mock_settings():
    """Create mock settings for testing."""
    settings = MagicMock()
    settings.chroma_persist_directory = "./test_chroma_db"
    settings.embedding_model = "all-MiniLM-L6-v2"
    return settings


@pytest.fixture
def sample_documents():
    """Create sample documents for testing."""
    return [
        Document(
            page_content="Restaurant: Bella Italia\nCuisine: Italian\nLocation: Downtown",
            metadata={"cuisine": "Italian", "location": "Downtown", "price_level": 3, "rating": 4.5},
        ),
        Document(
            page_content="Restaurant: Sakura Sushi\nCuisine: Japanese\nLocation: Midtown",
            metadata={"cuisine": "Japanese", "location": "Midtown", "price_level": 4, "rating": 4.8},
        ),
        Document(
            page_content="Restaurant: Taco Fiesta\nCuisine: Mexican\nLocation: Eastside",
            metadata={"cuisine": "Mexican", "location": "Eastside", "price_level": 2, "rating": 4.2},
        ),
    ]


@patch("src.rag.pipeline.Chroma")
@patch("src.rag.pipeline.create_embedding_function")
class TestRetrievalPipelineInit:
    """Tests for RetrievalPipeline initialization."""

    def test_creates_embedding_function_from_settings(self, mock_embed_fn, mock_chroma, mock_settings):
        """Pipeline creates an embedding function using the provided settings."""
        RetrievalPipeline(mock_settings)
        mock_embed_fn.assert_called_once_with(mock_settings)

    def test_creates_chroma_vectorstore_with_correct_params(self, mock_embed_fn, mock_chroma, mock_settings):
        """Pipeline initializes Chroma with persist directory, embeddings, and collection name."""
        mock_embed_fn.return_value = MagicMock()
        RetrievalPipeline(mock_settings)
        mock_chroma.assert_called_once_with(
            persist_directory="./test_chroma_db",
            embedding_function=mock_embed_fn.return_value,
            collection_name="restaurants",
        )

    def test_stores_settings(self, mock_embed_fn, mock_chroma, mock_settings):
        """Pipeline stores the settings instance for later use."""
        pipeline = RetrievalPipeline(mock_settings)
        assert pipeline.settings is mock_settings


@patch("src.rag.pipeline.Chroma")
@patch("src.rag.pipeline.create_embedding_function")
class TestRetrievalPipelineRetrieve:
    """Tests for RetrievalPipeline.retrieve() method."""

    def test_retrieve_returns_documents(self, mock_embed_fn, mock_chroma, mock_settings, sample_documents):
        """retrieve() returns documents from the vector store."""
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = sample_documents
        mock_chroma.return_value.as_retriever.return_value = mock_retriever

        pipeline = RetrievalPipeline(mock_settings)
        results = pipeline.retrieve("Italian food downtown")

        assert len(results) == 3
        assert results[0].metadata["cuisine"] == "Italian"

    def test_retrieve_uses_default_k(self, mock_embed_fn, mock_chroma, mock_settings):
        """retrieve() defaults to k=5 when not specified."""
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        mock_chroma.return_value.as_retriever.return_value = mock_retriever

        pipeline = RetrievalPipeline(mock_settings)
        pipeline.retrieve("sushi")

        mock_chroma.return_value.as_retriever.assert_called_once_with(
            search_kwargs={"k": 5}
        )

    def test_retrieve_with_custom_k(self, mock_embed_fn, mock_chroma, mock_settings):
        """retrieve() passes custom k value to the retriever."""
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        mock_chroma.return_value.as_retriever.return_value = mock_retriever

        pipeline = RetrievalPipeline(mock_settings)
        pipeline.retrieve("tacos", k=3)

        mock_chroma.return_value.as_retriever.assert_called_once_with(
            search_kwargs={"k": 3}
        )

    def test_retrieve_with_metadata_filters(self, mock_embed_fn, mock_chroma, mock_settings):
        """retrieve() passes metadata filters to Chroma retriever."""
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        mock_chroma.return_value.as_retriever.return_value = mock_retriever

        pipeline = RetrievalPipeline(mock_settings)
        pipeline.retrieve("food", filters={"cuisine": "Italian"})

        mock_chroma.return_value.as_retriever.assert_called_once_with(
            search_kwargs={"k": 5, "filter": {"cuisine": "Italian"}}
        )

    def test_retrieve_with_filters_and_custom_k(self, mock_embed_fn, mock_chroma, mock_settings):
        """retrieve() combines custom k and metadata filters."""
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        mock_chroma.return_value.as_retriever.return_value = mock_retriever

        pipeline = RetrievalPipeline(mock_settings)
        pipeline.retrieve("cheap eats", k=10, filters={"price_level": 1})

        mock_chroma.return_value.as_retriever.assert_called_once_with(
            search_kwargs={"k": 10, "filter": {"price_level": 1}}
        )

    def test_retrieve_without_filters_does_not_add_filter_key(self, mock_embed_fn, mock_chroma, mock_settings):
        """retrieve() with filters=None does not include 'filter' in search_kwargs."""
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        mock_chroma.return_value.as_retriever.return_value = mock_retriever

        pipeline = RetrievalPipeline(mock_settings)
        pipeline.retrieve("any query", filters=None)

        call_kwargs = mock_chroma.return_value.as_retriever.call_args
        assert "filter" not in call_kwargs[1]["search_kwargs"]

    def test_retrieve_passes_query_to_retriever_invoke(self, mock_embed_fn, mock_chroma, mock_settings):
        """retrieve() passes the query string to the retriever's invoke method."""
        mock_retriever = MagicMock()
        mock_retriever.invoke.return_value = []
        mock_chroma.return_value.as_retriever.return_value = mock_retriever

        pipeline = RetrievalPipeline(mock_settings)
        pipeline.retrieve("best pizza nearby")

        mock_retriever.invoke.assert_called_once_with("best pizza nearby")


@patch("src.rag.pipeline.Chroma")
@patch("src.rag.pipeline.create_embedding_function")
class TestRetrievalPipelineAddDocuments:
    """Tests for RetrievalPipeline.add_documents() method."""

    def test_add_documents_calls_vectorstore(self, mock_embed_fn, mock_chroma, mock_settings, sample_documents):
        """add_documents() delegates to the vectorstore's add_documents method."""
        pipeline = RetrievalPipeline(mock_settings)
        pipeline.add_documents(sample_documents)

        mock_chroma.return_value.add_documents.assert_called_once_with(sample_documents)

    def test_add_empty_document_list(self, mock_embed_fn, mock_chroma, mock_settings):
        """add_documents() handles an empty list without errors."""
        pipeline = RetrievalPipeline(mock_settings)
        pipeline.add_documents([])

        mock_chroma.return_value.add_documents.assert_called_once_with([])

    def test_add_single_document(self, mock_embed_fn, mock_chroma, mock_settings):
        """add_documents() works with a single document."""
        doc = Document(
            page_content="Restaurant: New Place",
            metadata={"cuisine": "French", "price_level": 4},
        )
        pipeline = RetrievalPipeline(mock_settings)
        pipeline.add_documents([doc])

        mock_chroma.return_value.add_documents.assert_called_once_with([doc])
