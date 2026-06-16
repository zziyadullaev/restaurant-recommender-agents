"""Document ingestion pipeline for loading restaurant data into the Chroma vector store."""

import json
import os
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import Settings
from src.rag.chunking import chunk_restaurant_documents
from src.rag.embeddings import create_embedding_function


def load_restaurants(json_path: str) -> List[Document]:
    """Load restaurant data from a JSON file and convert to LangChain Documents.

    Each restaurant is converted into a Document with rich text content combining
    name, cuisine, description, location, and reviews. Metadata includes structured
    fields for filtering during retrieval.

    Args:
        json_path: Path to the restaurants JSON file.

    Returns:
        List of LangChain Document objects with metadata.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        restaurants = json.load(f)

    documents = []
    for restaurant in restaurants:
        # Build rich text content combining all relevant information
        reviews_text = "\n".join(
            f"- {review}" for review in restaurant.get("reviews", [])
        )
        tags_text = ", ".join(restaurant.get("tags", []))

        page_content = (
            f"Restaurant: {restaurant['name']}\n"
            f"Cuisine: {restaurant['cuisine']}\n"
            f"Location: {restaurant['location']}\n"
            f"Address: {restaurant.get('address', '')}\n"
            f"Price Level: {'$' * restaurant['price_level']} ({restaurant['price_level']}/4)\n"
            f"Rating: {restaurant['rating']}/5.0\n"
            f"Tags: {tags_text}\n\n"
            f"Description: {restaurant['description']}\n\n"
            f"Customer Reviews:\n{reviews_text}"
        )

        metadata = {
            "id": restaurant["id"],
            "name": restaurant["name"],
            "cuisine": restaurant["cuisine"],
            "price_level": restaurant["price_level"],
            "location": restaurant["location"],
            "rating": restaurant["rating"],
            "tags": ", ".join(restaurant.get("tags", [])),
            "latitude": restaurant.get("latitude"),
            "longitude": restaurant.get("longitude"),
        }

        documents.append(Document(page_content=page_content, metadata=metadata))

    return documents


def run_ingestion(settings: Settings) -> None:
    """Run the full ingestion pipeline: load, chunk, embed, and store documents.

    Loads restaurant data from the JSON file, converts to Documents, chunks them
    using the configured strategy, and stores them in the Chroma vector database.

    Args:
        settings: Application settings with paths and model configuration.
    """
    # Resolve the path to restaurants.json relative to the project root
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    json_path = os.path.join(project_root, "data", "restaurants.json")

    print(f"Loading restaurant data from: {json_path}")
    documents = load_restaurants(json_path)
    print(f"Loaded {len(documents)} restaurant documents.")

    # Chunk documents for better retrieval granularity
    chunked_documents = chunk_restaurant_documents(documents)
    print(f"Chunked into {len(chunked_documents)} document chunks.")

    # Create embedding function
    embedding_function = create_embedding_function(settings)

    # Ingest into Chroma vector store
    vectorstore = Chroma.from_documents(
        documents=chunked_documents,
        embedding=embedding_function,
        persist_directory=settings.chroma_persist_directory,
        collection_name="restaurants",
    )
    print(
        f"Ingested {len(chunked_documents)} chunks into Chroma "
        f"at '{settings.chroma_persist_directory}'."
    )


if __name__ == "__main__":
    from src.config import Settings

    settings = Settings()
    run_ingestion(settings)
