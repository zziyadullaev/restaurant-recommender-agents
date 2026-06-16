"""Tests for document chunking functionality."""

import pytest
from langchain_core.documents import Document
from src.rag.chunking import chunk_restaurant_documents


@pytest.fixture
def sample_documents():
    """Create sample documents for chunking tests."""
    return [
        Document(
            page_content="This is a short document about an Italian restaurant.",
            metadata={"cuisine": "italian", "price_level": 2},
        ),
        Document(
            page_content=(
                "This is a much longer document that describes a restaurant in great detail. "
                "The restaurant offers a wide variety of dishes including pasta, pizza, and risotto. "
                "The atmosphere is warm and inviting with dim lighting and soft music. "
                "Located in the heart of downtown, it has been serving customers for over 20 years. "
                "The chef trained in Rome and brings authentic Italian flavors to every dish. "
                "They also have an extensive wine list featuring selections from Tuscany and Piedmont. "
                "The dessert menu includes tiramisu, panna cotta, and gelato made fresh daily. "
                "Reservations are recommended especially on weekends when the restaurant is busiest. "
                "They also offer private dining rooms for special events and celebrations. "
                "The service is attentive and knowledgeable about wine pairings and menu recommendations."
            ),
            metadata={"cuisine": "italian", "price_level": 3, "location": "downtown"},
        ),
    ]


def test_chunk_short_document_unchanged():
    """A document shorter than chunk_size should not be split."""
    docs = [Document(page_content="Short text.", metadata={"key": "value"})]
    chunks = chunk_restaurant_documents(docs, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 1
    assert chunks[0].page_content == "Short text."
    assert chunks[0].metadata == {"key": "value"}


def test_chunk_long_document_splits(sample_documents):
    """A document longer than chunk_size should be split into multiple chunks."""
    long_doc = [sample_documents[1]]
    chunks = chunk_restaurant_documents(long_doc, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 1


def test_chunk_preserves_metadata(sample_documents):
    """All chunks should preserve the metadata from the original document."""
    long_doc = [sample_documents[1]]
    chunks = chunk_restaurant_documents(long_doc, chunk_size=200, chunk_overlap=20)
    for chunk in chunks:
        assert chunk.metadata["cuisine"] == "italian"
        assert chunk.metadata["price_level"] == 3
        assert chunk.metadata["location"] == "downtown"


def test_chunk_respects_chunk_size():
    """No chunk should exceed the specified chunk_size."""
    doc = Document(page_content="word " * 500, metadata={})
    chunks = chunk_restaurant_documents([doc], chunk_size=100, chunk_overlap=10)
    for chunk in chunks:
        assert len(chunk.page_content) <= 100


def test_chunk_empty_list():
    """Chunking an empty list should return an empty list."""
    chunks = chunk_restaurant_documents([], chunk_size=500, chunk_overlap=50)
    assert chunks == []


def test_chunk_default_parameters(sample_documents):
    """The function should work with default parameters (500 size, 50 overlap)."""
    chunks = chunk_restaurant_documents(sample_documents)
    assert len(chunks) >= len(sample_documents)
    for chunk in chunks:
        assert len(chunk.page_content) <= 500
