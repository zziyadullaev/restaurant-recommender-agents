"""
RAG From First Principles — Hands-On Exercise
===============================================

This exercise builds a retrieval pipeline from scratch, demonstrating:
1. Generating embeddings with sentence-transformers
2. Computing cosine similarity manually
3. Building a retrieval pipeline using ChromaDB
4. Ingesting restaurant data and querying it
5. Experimenting with chunk size effects on retrieval quality
6. Integrating with the Portfolio Project's production RAG modules (src/rag/)

Prerequisites:
    pip install sentence-transformers chromadb langchain-chroma langchain-huggingface langchain-text-splitters

Run:
    python -m curriculum.02_rag_first_principles.exercise
"""

import json
import os
import shutil
import numpy as np
from typing import List, Tuple

from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ---------------------------------------------------------------------------
# Section 1: Generating Embeddings with Sentence-Transformers
# ---------------------------------------------------------------------------

def demonstrate_embeddings():
    """Generate embeddings and inspect their properties."""
    print("=" * 70)
    print("SECTION 1: Generating Embeddings")
    print("=" * 70)

    # Load a pre-trained sentence-transformer model
    # all-MiniLM-L6-v2: 384 dimensions, fast, good quality for general retrieval
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Encode restaurant-related sentences
    sentences = [
        "Authentic Italian pizza with wood-fired oven and hand-stretched dough",
        "Best Neapolitan-style margherita pizza in downtown",
        "Spicy Szechuan mapo tofu with numbing peppercorns",
        "Budget-friendly Thai street food with fiery green curry",
        "Fine dining French restaurant with Michelin star",
    ]

    embeddings = model.encode(sentences)

    print(f"\nModel: all-MiniLM-L6-v2")
    print(f"Embedding dimensions: {embeddings.shape[1]}")
    print(f"Number of sentences encoded: {embeddings.shape[0]}")
    print(f"Embedding dtype: {embeddings.dtype}")
    print(f"\nFirst embedding (first 10 dims): {embeddings[0][:10]}")
    print(f"L2 norm of first embedding: {np.linalg.norm(embeddings[0]):.4f}")
    print("  → Note: ≈1.0 because sentence-transformers normalizes by default")

    return model, sentences, embeddings


# ---------------------------------------------------------------------------
# Section 2: Computing Cosine Similarity Manually
# ---------------------------------------------------------------------------

def cosine_similarity_manual(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors from scratch.

    cos(a, b) = (a · b) / (‖a‖ × ‖b‖)

    For unit-normalized vectors (sentence-transformers default),
    this simplifies to just the dot product.
    """
    dot_product = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def demonstrate_similarity(model: SentenceTransformer, sentences: list, embeddings: np.ndarray):
    """Show how cosine similarity captures semantic relationships."""
    print("\n" + "=" * 70)
    print("SECTION 2: Cosine Similarity — Semantic Relationships")
    print("=" * 70)

    # Compute pairwise similarities for the first three sentences
    print("\nPairwise similarities:")
    print(f"  [0] {sentences[0][:60]}...")
    print(f"  [1] {sentences[1][:60]}...")
    print(f"  [2] {sentences[2][:60]}...")
    print()

    sim_01 = cosine_similarity_manual(embeddings[0], embeddings[1])
    sim_02 = cosine_similarity_manual(embeddings[0], embeddings[2])
    sim_12 = cosine_similarity_manual(embeddings[1], embeddings[2])

    print(f"  Similarity(Italian pizza, Neapolitan pizza):  {sim_01:.4f}  ← HIGH (same topic)")
    print(f"  Similarity(Italian pizza, Szechuan tofu):     {sim_02:.4f}  ← LOW (different cuisine)")
    print(f"  Similarity(Neapolitan pizza, Szechuan tofu):  {sim_12:.4f}  ← LOW (different cuisine)")

    # Demonstrate query-document retrieval with a query
    query = "I want affordable spicy Asian food"
    query_embedding = model.encode([query])[0]

    print(f"\n  Query: '{query}'")
    print(f"  Similarities to all documents:")
    for i, sentence in enumerate(sentences):
        sim = cosine_similarity_manual(query_embedding, embeddings[i])
        print(f"    [{i}] {sim:.4f} — {sentence[:55]}...")

    # Show that cosine similarity == dot product for normalized vectors
    print("\n  Verification: cosine ≡ dot product for normalized vectors")
    dot_01 = np.dot(embeddings[0], embeddings[1])
    print(f"    cosine_similarity(0, 1) = {sim_01:.6f}")
    print(f"    dot_product(0, 1)       = {dot_01:.6f}")
    print(f"    difference              = {abs(sim_01 - dot_01):.2e}")


# ---------------------------------------------------------------------------
# Section 3: Building a Retrieval Pipeline with ChromaDB
# ---------------------------------------------------------------------------

def load_restaurant_documents() -> List[Document]:
    """Load restaurant data from JSON and convert to LangChain Documents.

    This mirrors the production ingestion pipeline in src/rag/ingestion.py
    but builds the understanding step-by-step.
    """
    # Resolve path relative to project root
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    json_path = os.path.join(project_root, "data", "restaurants.json")

    with open(json_path, "r", encoding="utf-8") as f:
        restaurants = json.load(f)

    documents = []
    for restaurant in restaurants:
        reviews_text = "\n".join(f"- {r}" for r in restaurant.get("reviews", []))
        tags_text = ", ".join(restaurant.get("tags", []))

        # Construct rich text content for embedding
        page_content = (
            f"Restaurant: {restaurant['name']}\n"
            f"Cuisine: {restaurant['cuisine']}\n"
            f"Location: {restaurant['location']}\n"
            f"Price Level: {'$' * restaurant['price_level']} ({restaurant['price_level']}/4)\n"
            f"Rating: {restaurant['rating']}/5.0\n"
            f"Tags: {tags_text}\n\n"
            f"Description: {restaurant['description']}\n\n"
            f"Customer Reviews:\n{reviews_text}"
        )

        # Metadata enables filtering during retrieval
        metadata = {
            "id": restaurant["id"],
            "name": restaurant["name"],
            "cuisine": restaurant["cuisine"],
            "price_level": restaurant["price_level"],
            "location": restaurant["location"],
            "rating": restaurant["rating"],
        }

        documents.append(Document(page_content=page_content, metadata=metadata))

    return documents


def build_retrieval_pipeline(documents: List[Document], chunk_size: int = 500, chunk_overlap: int = 50) -> Chroma:
    """Build a complete retrieval pipeline: chunk → embed → store.

    Args:
        documents: Raw restaurant documents
        chunk_size: Characters per chunk
        chunk_overlap: Overlapping characters between chunks

    Returns:
        A Chroma vector store ready for querying
    """
    # Step 1: Chunk documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(documents)

    # Step 2: Create embedding function
    embedding_fn = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Step 3: Store in ChromaDB (in-memory for this exercise)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_fn,
        collection_name=f"restaurants_chunk{chunk_size}",
    )

    return vectorstore


def demonstrate_retrieval_pipeline():
    """Build and query a ChromaDB-backed retrieval pipeline."""
    print("\n" + "=" * 70)
    print("SECTION 3: Retrieval Pipeline with ChromaDB")
    print("=" * 70)

    # Load and inspect documents
    documents = load_restaurant_documents()
    print(f"\nLoaded {len(documents)} restaurant documents")
    print(f"Sample document content (first 200 chars):")
    print(f"  {documents[0].page_content[:200]}...")
    print(f"  Metadata: {documents[0].metadata}")

    # Build the pipeline
    print(f"\nBuilding retrieval pipeline (chunk_size=500, overlap=50)...")
    vectorstore = build_retrieval_pipeline(documents, chunk_size=500, chunk_overlap=50)

    # Query the pipeline
    queries = [
        "best sushi omakase for a special occasion",
        "cheap spicy food late at night",
        "romantic Italian restaurant downtown",
        "vegetarian friendly restaurants with good reviews",
    ]

    print(f"\n--- Retrieval Results (top-3 per query) ---\n")
    for query in queries:
        results = vectorstore.similarity_search_with_score(query, k=3)
        print(f"  Query: '{query}'")
        for doc, score in results:
            name = doc.metadata.get("name", "unknown")
            cuisine = doc.metadata.get("cuisine", "unknown")
            # ChromaDB returns L2 distance by default (lower = more similar)
            print(f"    → {name} ({cuisine}) | L2 distance: {score:.4f}")
        print()

    # Demonstrate metadata filtering
    print("--- Metadata Filtering ---\n")
    query = "best restaurant for a date"
    print(f"  Query: '{query}' with filter: cuisine='French'")
    filtered_results = vectorstore.similarity_search(
        query, k=3, filter={"cuisine": "French"}
    )
    for doc in filtered_results:
        print(f"    → {doc.metadata['name']} ({doc.metadata['location']})")

    print(f"\n  Query: '{query}' with filter: price_level <= 2")
    budget_results = vectorstore.similarity_search(
        query, k=3, filter={"price_level": {"$lte": 2}}
    )
    for doc in budget_results:
        print(f"    → {doc.metadata['name']} (${doc.metadata['price_level']})")

    return vectorstore, documents


# ---------------------------------------------------------------------------
# Section 4: Chunk Size Experimentation
# ---------------------------------------------------------------------------

def experiment_chunk_sizes(documents: List[Document]):
    """Compare retrieval quality across different chunk sizes.

    Demonstrates how chunk size affects:
    - Number of chunks created
    - Retrieval precision (are top results relevant?)
    - Context granularity (how much info per result?)
    """
    print("\n" + "=" * 70)
    print("SECTION 4: Chunk Size Experimentation")
    print("=" * 70)

    chunk_configs = [
        {"chunk_size": 200, "chunk_overlap": 20},
        {"chunk_size": 500, "chunk_overlap": 50},
        {"chunk_size": 1000, "chunk_overlap": 100},
    ]

    query = "authentic spicy Asian food that's affordable"
    print(f"\n  Fixed query: '{query}'")
    print(f"  Comparing chunk sizes: {[c['chunk_size'] for c in chunk_configs]}\n")

    for config in chunk_configs:
        # Build pipeline with this chunk configuration
        vectorstore = build_retrieval_pipeline(
            documents,
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
        )

        # Count total chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
            separators=["\n\n", "\n", ". ", " "],
        )
        chunks = splitter.split_documents(documents)

        # Retrieve top-3
        results = vectorstore.similarity_search_with_score(query, k=3)

        print(f"  chunk_size={config['chunk_size']}, overlap={config['chunk_overlap']}")
        print(f"  Total chunks: {len(chunks)}")
        print(f"  Top-3 results:")
        for doc, score in results:
            name = doc.metadata.get("name", "unknown")
            content_preview = doc.page_content[:80].replace("\n", " ")
            print(f"    → {name} (L2: {score:.4f}) | '{content_preview}...'")
        print()

    print("  Observations:")
    print("  • Smaller chunks (200) — more precise matches but less context per result")
    print("  • Medium chunks (500) — balanced precision and context (our default)")
    print("  • Larger chunks (1000) — more context but may dilute relevance signal")
    print("  • Total chunk count inversely proportional to chunk size")
    print("  • Overlap prevents information loss at chunk boundaries")


# ---------------------------------------------------------------------------
# Section 5: Putting It All Together — Full Pipeline Demo
# ---------------------------------------------------------------------------

def full_pipeline_demo():
    """End-to-end demonstration: ingest → embed → store → query → retrieve.

    This mirrors the production pipeline architecture from src/rag/
    but in a self-contained educational context.
    """
    print("\n" + "=" * 70)
    print("SECTION 5: Full Pipeline — From Ingestion to Retrieval")
    print("=" * 70)

    # 1. INGEST: Load raw data
    documents = load_restaurant_documents()
    print(f"\n  [INGEST]   Loaded {len(documents)} restaurant documents from JSON")

    # 2. CHUNK: Split into retrieval units
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(documents)
    print(f"  [CHUNK]    Split into {len(chunks)} chunks (size=500, overlap=50)")

    # 3. EMBED + STORE: Generate embeddings and store in ChromaDB
    embedding_fn = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_fn,
        collection_name="restaurants_full_demo",
    )
    print(f"  [EMBED]    Generated 384-dim embeddings for all chunks")
    print(f"  [STORE]    Stored in ChromaDB (in-memory)")

    # 4. QUERY + RETRIEVE: Simulate user queries
    user_queries = [
        "I'm looking for a romantic dinner spot with great wine",
        "Where can I get the best ramen or pho nearby?",
        "Group dinner for 8 people, everyone likes different cuisines",
    ]

    print(f"\n  [QUERY + RETRIEVE] Processing {len(user_queries)} queries:\n")

    for query in user_queries:
        # The query is embedded using the SAME model, producing a vector
        # in the same space as the document embeddings
        results = vectorstore.similarity_search_with_score(query, k=3)

        print(f"  Query: '{query}'")
        print(f"  Retrieved (top-3):")
        for doc, score in results:
            name = doc.metadata.get("name", "unknown")
            cuisine = doc.metadata.get("cuisine", "")
            location = doc.metadata.get("location", "")
            print(f"    → {name} | {cuisine} | {location} | L2: {score:.3f}")
        print()

    # 5. AUGMENT: Show how retrieved context would be formatted for an LLM
    print("  [AUGMENT]  Constructing prompt with retrieved context:")
    sample_query = "romantic Italian restaurant for date night"
    sample_results = vectorstore.similarity_search(sample_query, k=2)

    context = "\n---\n".join(doc.page_content for doc in sample_results)
    augmented_prompt = (
        f"Based on the following restaurant information, recommend the best option "
        f"for the user's request.\n\n"
        f"User request: {sample_query}\n\n"
        f"Retrieved context:\n{context}\n\n"
        f"Recommendation:"
    )
    print(f"\n{augmented_prompt[:500]}...")
    print(f"\n  [GENERATE] → This augmented prompt would be sent to the LLM")
    print(f"               The LLM generates a grounded answer using the retrieved context")


# ---------------------------------------------------------------------------
# Section 6: Integration with the Portfolio Project (src/rag/)
# ---------------------------------------------------------------------------

def demonstrate_project_integration():
    """Demonstrate using the project's production RAG modules from src/rag/.

    This section shows how the concepts from earlier sections map directly
    to the production pipeline used by the Restaurant Recommender application.

    The project's src/rag/ package contains:
      - embeddings.py  → create_embedding_function(settings)
      - chunking.py    → chunk_restaurant_documents(docs, chunk_size, overlap)
      - ingestion.py   → load_restaurants(path), run_ingestion(settings)
      - pipeline.py    → RetrievalPipeline(settings).retrieve(query, k, filters)

    Here we import and use these modules directly, demonstrating how the
    learning exercise maps to production code.
    """
    print("\n" + "=" * 70)
    print("SECTION 6: Integration with Portfolio Project (src/rag/)")
    print("=" * 70)

    import sys
    import tempfile

    # Ensure the project root is on the Python path so we can import src.*
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from src.rag.embeddings import create_embedding_function
    from src.rag.chunking import chunk_restaurant_documents
    from src.rag.ingestion import load_restaurants
    from src.rag.pipeline import RetrievalPipeline
    from src.config import Settings

    # --- Step 1: Use the production ingestion module to load data ---
    json_path = os.path.join(project_root, "data", "restaurants.json")
    print(f"\n  [src.rag.ingestion] Loading restaurants from: {json_path}")
    documents = load_restaurants(json_path)
    print(f"  Loaded {len(documents)} documents via src.rag.ingestion.load_restaurants()")
    print(f"  Sample metadata keys: {list(documents[0].metadata.keys())}")

    # --- Step 2: Use the production chunking module ---
    print(f"\n  [src.rag.chunking] Chunking with chunk_restaurant_documents()")
    chunks = chunk_restaurant_documents(documents, chunk_size=500, chunk_overlap=50)
    print(f"  Produced {len(chunks)} chunks from {len(documents)} documents")
    print(f"  Chunk 0 length: {len(chunks[0].page_content)} chars")
    print(f"  Chunk 0 metadata preserved: {chunks[0].metadata.get('name', 'N/A')}")

    # --- Step 3: Use the production embedding module ---
    # Create a temporary settings object pointing to a temp directory
    # so we don't pollute the real vector store
    temp_dir = tempfile.mkdtemp(prefix="rag_exercise_")
    print(f"\n  [src.rag.embeddings] Creating embedding function via Settings")
    print(f"  Using temporary chroma directory: {temp_dir}")

    # Build settings with defaults — in production these come from .env
    settings = Settings(
        anthropic_api_key="not-needed-for-rag-exercise",
        langchain_api_key="not-needed-for-rag-exercise",
        chroma_persist_directory=temp_dir,
        langchain_tracing_v2=False,
    )
    embedding_fn = create_embedding_function(settings)
    print(f"  Embedding model: {settings.embedding_model}")

    # --- Step 4: Use the production RetrievalPipeline ---
    print(f"\n  [src.rag.pipeline] Initializing RetrievalPipeline")
    pipeline = RetrievalPipeline(settings)

    # Ingest documents through the pipeline
    pipeline.add_documents(chunks)
    print(f"  Ingested {len(chunks)} chunks into RetrievalPipeline")

    # --- Step 5: Query using the production retrieval interface ---
    test_queries = [
        ("best sushi for a special occasion", None),
        ("affordable spicy food", None),
        ("romantic Italian restaurant", {"cuisine": "Italian"}),
        ("late night food options", None),
    ]

    print(f"\n  --- Production Pipeline Retrieval Results ---\n")
    for query, filters in test_queries:
        results = pipeline.retrieve(query, k=3, filters=filters)
        filter_str = f" [filter: {filters}]" if filters else ""
        print(f"  Query: '{query}'{filter_str}")
        for doc in results:
            name = doc.metadata.get("name", "unknown")
            cuisine = doc.metadata.get("cuisine", "")
            rating = doc.metadata.get("rating", "N/A")
            print(f"    → {name} | {cuisine} | rating: {rating}")
        print()

    # Cleanup
    shutil.rmtree(temp_dir, ignore_errors=True)
    print(f"  [Cleanup] Removed temp vector store: {temp_dir}")

    # --- Architectural Connection ---
    print(f"""
  ┌─────────────────────────────────────────────────────────────────────┐
  │  How This Exercise Maps to the Production Architecture              │
  ├─────────────────────────────────────────────────────────────────────┤
  │                                                                     │
  │  Exercise Section        →  Production Module                       │
  │  ─────────────────          ──────────────────                      │
  │  Section 1 (Embeddings)  →  src/rag/embeddings.py                   │
  │  Section 3 (Chunking)    →  src/rag/chunking.py                     │
  │  Section 3 (Ingestion)   →  src/rag/ingestion.py                    │
  │  Section 3 (Retrieval)   →  src/rag/pipeline.py                     │
  │  Section 5 (Full Flow)   →  src/rag/ingestion.run_ingestion()       │
  │                                                                     │
  │  The Restaurant Recommender agent (src/agent/) uses                 │
  │  RetrievalPipeline.retrieve() as the backbone for its               │
  │  location_search and cuisine_filter tools.                          │
  └─────────────────────────────────────────────────────────────────────┘
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run all exercise sections sequentially."""
    print("\n🔍 RAG From First Principles — Exercise\n")
    print("This exercise builds understanding of embeddings, similarity,")
    print("and retrieval pipelines using the restaurant recommender data.\n")

    # Section 1: Embeddings
    model, sentences, embeddings = demonstrate_embeddings()

    # Section 2: Cosine Similarity
    demonstrate_similarity(model, sentences, embeddings)

    # Section 3: ChromaDB Pipeline
    vectorstore, documents = demonstrate_retrieval_pipeline()

    # Section 4: Chunk Size Experiments
    experiment_chunk_sizes(documents)

    # Section 5: Full Pipeline
    full_pipeline_demo()

    # Section 6: Portfolio Project Integration
    demonstrate_project_integration()

    print("\n" + "=" * 70)
    print("EXERCISE COMPLETE")
    print("=" * 70)
    print("""
Next steps to deepen understanding:
1. Try different embedding models (all-mpnet-base-v2 for higher quality)
2. Experiment with semantic chunking using embedding-based boundary detection
3. Add a re-ranking step after retrieval (cross-encoder models)
4. Measure retrieval quality with precision@k and recall@k metrics
5. Compare pre-filtering vs post-filtering performance on metadata queries
6. Run the full production ingestion: python -m src.rag.ingestion
7. Explore how the agent tools in src/agent/tools/ use the retrieval pipeline
""")


if __name__ == "__main__":
    main()
