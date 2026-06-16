"""Embedding generation for the RAG pipeline using HuggingFace sentence-transformers."""

from langchain_huggingface import HuggingFaceEmbeddings

from src.config import Settings


def create_embedding_function(settings: Settings) -> HuggingFaceEmbeddings:
    """Create an embedding function configured from application settings.

    Uses the HuggingFace sentence-transformers library to generate embeddings
    for document ingestion and query retrieval.

    Args:
        settings: Application settings containing the embedding model name.

    Returns:
        A HuggingFaceEmbeddings instance configured with the specified model.
    """
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
    )
