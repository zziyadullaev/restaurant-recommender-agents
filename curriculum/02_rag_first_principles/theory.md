# RAG From First Principles

## What Are Embeddings?

An embedding is a learned mapping from discrete, high-dimensional data (text, images, audio) into a continuous, lower-dimensional vector space where geometric proximity encodes semantic similarity.

### Dense Vector Representations

Traditional representations (bag-of-words, TF-IDF) produce sparse vectors where most dimensions are zero. Embeddings produce **dense vectors** — every dimension carries signal. A sentence-transformers model like `all-MiniLM-L6-v2` maps any text to a 384-dimensional dense vector.

Why dense matters:
- **Generalization** — synonyms and paraphrases land near each other even without lexical overlap ("cheap eats" ≈ "budget-friendly restaurants")
- **Compositionality** — the vector captures meaning of the full input, not just individual tokens
- **Efficiency** — approximate nearest neighbor (ANN) algorithms work well in dense spaces

### Semantic Similarity and Embedding Spaces

The embedding space is structured so that semantically related inputs cluster together. This structure emerges from contrastive training objectives — the model learns to place similar pairs close and dissimilar pairs far apart.

Key intuition: the embedding function `f(text) → ℝⁿ` creates a space where **distance = semantic dissimilarity**. A query embedding and a document embedding that are close together suggest the document is relevant to the query.

### How Embedding Models Are Trained

Most embedding models used in RAG are trained via:
1. **Contrastive learning** — given (query, positive_doc, negative_doc) triples, minimize distance to positive and maximize distance to negative
2. **Knowledge distillation** — a smaller model learns to reproduce the embedding geometry of a larger teacher model
3. **Multi-task fine-tuning** — trained on retrieval, NLI, STS, and clustering tasks simultaneously to produce general-purpose embeddings

The training objective directly shapes what "similarity" means in the resulting space. Models trained on retrieval tasks produce embeddings tuned for asymmetric search (short query → long document).

---

## Vector Similarity Metrics

Given two vectors **a** and **b** in ℝⁿ, there are three standard ways to quantify their relationship:

### Cosine Similarity

```
cos(a, b) = (a · b) / (‖a‖ × ‖b‖)
```

- Range: [-1, 1] (for normalized embeddings: [0, 1])
- Measures the angle between vectors, invariant to magnitude
- **When to use**: default choice for text embeddings — you care about semantic direction, not vector length
- Most sentence-transformer models produce L2-normalized embeddings, so cosine similarity degenerates to dot product

### Euclidean Distance (L2)

```
L2(a, b) = √(Σ(aᵢ - bᵢ)²)
```

- Range: [0, ∞)
- Measures absolute distance in the embedding space
- **When to use**: when magnitude differences carry meaning (e.g., confidence-weighted embeddings)
- Sensitive to the scale of individual dimensions

### Dot Product (Inner Product)

```
dot(a, b) = Σ(aᵢ × bᵢ)
```

- Range: (-∞, ∞)
- Combines both direction and magnitude information
- **When to use**: Maximum Inner Product Search (MIPS) — when vector norms encode relevance scores
- For unit-normalized vectors, identical to cosine similarity

### Practical Guidance

| Metric | Normalization | Speed | Use Case |
|--------|--------------|-------|----------|
| Cosine | Required | Fast (with normalization) | General text retrieval |
| L2 | Optional | Fast (ANN-friendly) | Image embeddings, spatial data |
| Dot Product | Not required | Fastest | Pre-normalized embeddings, MIPS |

ChromaDB defaults to L2 distance. Most sentence-transformer models normalize their outputs, making cosine and dot product equivalent. Always check your model's documentation.

---

## Chunking Strategies

Documents rarely fit neatly into a single embedding. Chunking breaks documents into retrieval units that balance semantic coherence with embedding model context limits.

### Fixed-Size Chunking

Split text at fixed character or token boundaries.

```
chunk_size = 500 characters
chunk_overlap = 50 characters
```

- **Pros**: Simple, deterministic, predictable token counts
- **Cons**: Splits mid-sentence or mid-thought, breaking semantic coherence
- **When to use**: Homogeneous text without clear structural boundaries

### Recursive Character Splitting

Split hierarchically using a priority list of separators: `["\n\n", "\n", ". ", " "]`. Try the highest-priority separator first; if chunks are still too large, fall back to the next.

- **Pros**: Respects document structure (paragraphs > sentences > words)
- **Cons**: Chunk sizes vary; some chunks may be very small
- **When to use**: Structured documents with paragraphs — this is the default in LangChain and our restaurant pipeline

### Semantic Chunking

Use embeddings to detect topic boundaries. Compute similarity between consecutive sentences; split where similarity drops below a threshold.

- **Pros**: Chunks align with topic boundaries regardless of formatting
- **Cons**: Requires an embedding pass before chunking (chicken-and-egg), computationally expensive
- **When to use**: Long-form unstructured content where topic shifts matter (research papers, transcripts)

### Chunk Size Trade-offs

| Factor | Small Chunks (100-300) | Large Chunks (500-1500) |
|--------|----------------------|------------------------|
| Precision | Higher — retrieves focused passages | Lower — retrieves broad context |
| Recall | Lower — might miss context | Higher — captures surrounding information |
| Embedding quality | Better — model sees focused input | Worse — meaning diluted across content |
| Storage cost | Higher — more vectors | Lower — fewer vectors |
| Token budget | Leaves room for more chunks in context | Fewer chunks fit in prompt |

For restaurant data (structured, short descriptions), 300-500 character chunks with 50 character overlap work well. For long reviews or articles, 500-1000 with 100 overlap preserves more context.

---

## Retrieval Pipeline Architecture

A complete RAG pipeline has seven stages:

```
┌──────────────────────────────────────────────────────────────────────────┐
│                      RAG Pipeline Architecture                            │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  OFFLINE (Indexing)                                                       │
│  ─────────────────                                                       │
│  ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────────────┐      │
│  │ INGEST  │ →  │  CHUNK  │ →  │  EMBED  │ →  │  STORE          │      │
│  │ (Load)  │    │ (Split) │    │(Vectorize)│   │ (Vector DB)     │      │
│  └─────────┘    └─────────┘    └─────────┘    └─────────────────┘      │
│                                                                          │
│  ONLINE (Query)                                                          │
│  ──────────────                                                          │
│  ┌─────────┐    ┌──────────┐    ┌──────────┐    ┌───────────────┐      │
│  │  QUERY  │ →  │ RETRIEVE │ →  │ AUGMENT  │ →  │   GENERATE    │      │
│  │ (Embed) │    │ (Search) │    │ (Prompt) │    │   (LLM Call)  │      │
│  └─────────┘    └──────────┘    └──────────┘    └───────────────┘      │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

### 1. Ingest
Load raw data from source (JSON, PDF, web scrape, database) and convert into a standard document format with content + metadata.

### 2. Chunk
Split documents into retrieval-sized units using one of the strategies above. Preserve source metadata on each chunk for filtering and attribution.

### 3. Embed
Pass each chunk through the embedding model to produce a dense vector. This is the most computationally expensive offline step.

### 4. Store
Write (vector, metadata, content) tuples into the vector database. Create appropriate indexes for fast ANN search.

### 5. Query
At query time, embed the user's question using the **same embedding model** used for documents. This produces a query vector in the same space.

### 6. Retrieve
Perform approximate nearest neighbor search in the vector DB. Return top-k documents ranked by similarity to the query vector. Optionally apply metadata filters.

### 7. Augment + Generate
Construct a prompt that includes the retrieved documents as context, then call the LLM to generate a grounded response.

---

## Trade-offs

### Chunk Size vs Precision
- Smaller chunks = more precise retrieval but risk losing context
- Larger chunks = more context per result but lower semantic precision
- **Strategy**: Start with 500 chars, measure retrieval quality, adjust based on your data

### Top-k vs Recall
- Higher k = better recall (less likely to miss relevant docs) but more noise in context
- Lower k = less noise but risk missing relevant information
- **Strategy**: Use k=5 as baseline; increase if answer quality suffers, decrease if context window is tight

### Embedding Model Quality
- Larger models (e.g., `all-mpnet-base-v2`, 768d) produce richer embeddings but are slower
- Smaller models (e.g., `all-MiniLM-L6-v2`, 384d) are faster but less nuanced
- Domain-specific fine-tuned models outperform general-purpose models on specialized corpora
- **Strategy**: Start with MiniLM for iteration speed; upgrade to larger models when retrieval quality is the bottleneck

### Metadata Filtering vs Pure Semantic Search
- Pre-filtering (filter then search) reduces the search space but may exclude relevant results
- Post-filtering (search then filter) always finds the best semantic matches but wastes top-k slots
- **Strategy**: Use pre-filtering for hard constraints (cuisine=Italian) and semantic search for soft preferences

---

## When RAG Beats Fine-Tuning (and Vice Versa)

### Use RAG When:
- **Data changes frequently** — restaurant menus, inventory, news. Re-indexing is cheaper than re-training.
- **You need source attribution** — RAG naturally tracks which documents informed the answer.
- **Factual accuracy is critical** — grounding in retrieved documents reduces hallucination.
- **You have limited compute budget** — no GPU training required; only inference.
- **The knowledge base is large** — embedding + retrieval scales to millions of documents without increasing model parameters.

### Use Fine-Tuning When:
- **You need a specific output style or format** — RAG doesn't change how the model writes, only what it knows.
- **The knowledge is stable and well-defined** — medical guidelines, legal codes that don't change daily.
- **Latency is critical** — fine-tuned models don't need the retrieval round-trip.
- **The task requires reasoning patterns** — fine-tuning can teach the model new reasoning strategies; RAG only provides context.

### Hybrid Approach
In practice, many production systems combine both:
- Fine-tune for output format, tone, and domain reasoning
- RAG for factual grounding, freshness, and attribution

Our restaurant recommender uses RAG because restaurant data changes (new reviews, new restaurants), we need attribution (which restaurant was recommended and why), and the knowledge base is well-structured for retrieval.

---

## How This Maps to Our Restaurant Recommender

The theory above maps directly to the production code in `src/rag/`:

| Concept | Production Module | Responsibility |
|---------|------------------|----------------|
| Embedding generation | `src/rag/embeddings.py` | Creates `HuggingFaceEmbeddings` using `all-MiniLM-L6-v2` |
| Chunking strategy | `src/rag/chunking.py` | `RecursiveCharacterTextSplitter` with restaurant-tuned parameters |
| Document ingestion | `src/rag/ingestion.py` | Loads `data/restaurants.json`, chunks, embeds, stores in Chroma |
| Retrieval pipeline | `src/rag/pipeline.py` | `RetrievalPipeline.retrieve(query, k, filters)` — the core API |

The agent tools (`src/agent/tools/`) call `RetrievalPipeline.retrieve()` with appropriate metadata filters:
- `location_search` filters by location metadata
- `cuisine_filter` filters by cuisine type
- `review_summary` retrieves a specific restaurant's content
- `price_compare` retrieves multiple restaurants filtered by price level

This architecture means the retrieval layer is decoupled from the agent — the pipeline handles embedding, similarity search, and filtering, while the agent decides *which* queries to run and *how* to interpret results.

---

## Key Takeaways

1. Embeddings are the foundation — choose your model carefully and understand its training objective
2. Cosine similarity is the safe default for text retrieval with normalized embeddings
3. Chunking is where most retrieval quality is won or lost — experiment with your data
4. The retrieval pipeline separates offline indexing from online querying for scalability
5. RAG excels when data is dynamic, attribution matters, or you can't afford fine-tuning
6. Always measure retrieval quality (precision@k, recall@k) before optimizing generation
7. Decouple retrieval from orchestration — the agent shouldn't know or care about embedding internals
