"""RAG retrieval pipeline for querying the restaurant vector store."""

from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import Settings
from src.rag.embeddings import create_embedding_function


class RetrievalPipeline:
    """Retrieval pipeline that queries the Chroma vector store for relevant restaurant documents.

    Supports configurable top-k results and optional metadata filters for
    narrowing results by cuisine, location, price level, etc.

    Args:
        settings: Application settings with vector DB and embedding configuration.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.embeddings = create_embedding_function(settings)
        self.vectorstore = Chroma(
            persist_directory=settings.chroma_persist_directory,
            embedding_function=self.embeddings,
            collection_name="restaurants",
        )

    def retrieve(
        self, query: str, k: int = 5, filters: Optional[dict] = None
    ) -> List[Document]:
        """Retrieve relevant documents from the vector store based on a query.

        Args:
            query: Natural language query string for similarity search.
            k: Number of top results to return (default: 5).
            filters: Optional Chroma metadata filter dict (e.g., {"cuisine": "Italian"}).

        Returns:
            List of LangChain Document objects ranked by relevance.
        """
        search_kwargs = {"k": k}
        if filters:
            search_kwargs["filter"] = filters
        retriever = self.vectorstore.as_retriever(search_kwargs=search_kwargs)
        return retriever.invoke(query)

    def add_documents(self, documents: List[Document]) -> None:
        """Add new documents to the vector store.

        Args:
            documents: List of LangChain Document objects to ingest.
        """
        self.vectorstore.add_documents(documents)
