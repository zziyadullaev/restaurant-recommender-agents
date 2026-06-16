# LLM Internals

## The Transformer Architecture

Large Language Models are built on the **Transformer** architecture, introduced in the 2017 paper "Attention Is All You Need." Unlike previous sequence models (RNNs, LSTMs) that process tokens sequentially, Transformers process entire sequences in parallel through self-attention — enabling massive parallelization during training and scaling to billions of parameters.

### High-Level Structure

A Transformer consists of stacked layers, each containing two sub-layers:

```
┌─────────────────────────────────────────────────────────────┐
│                    Transformer Block (×N)                     │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Input Embeddings + Positional Encoding                      │
│         │                                                    │
│         ▼                                                    │
│  ┌──────────────────────────────────────┐                   │
│  │   Multi-Head Self-Attention          │                   │
│  │   (Attend to all positions)          │                   │
│  └──────────────┬───────────────────────┘                   │
│         │       │                                            │
│         ▼    (Residual Connection + LayerNorm)               │
│  ┌──────────────────────────────────────┐                   │
│  │   Feed-Forward Network (FFN)         │                   │
│  │   (Position-wise transformation)     │                   │
│  └──────────────┬───────────────────────┘                   │
│         │       │                                            │
│         ▼    (Residual Connection + LayerNorm)               │
│                                                              │
│  → Output to next layer                                      │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

Modern LLMs (GPT, Claude, LLaMA) use **decoder-only** Transformers — they're trained autoregressively to predict the next token given all preceding tokens. The key architectural distinction: causal (masked) self-attention ensures each position can only attend to earlier positions, preserving the left-to-right generation order.

### Why This Matters for Engineers

Understanding the architecture tells you:
- **Why context windows have hard limits** — attention is O(n²) in sequence length; longer contexts require more memory and compute
- **Why prompting order matters** — attention patterns can exhibit recency and primacy biases
- **Why models "hallucinate"** — they predict probable continuations, not factual retrievals
- **Why fine-tuning works** — you're adjusting learned attention patterns and FFN weights for new domains

---

## Attention Mechanisms

Attention is the core innovation that makes Transformers work. It allows each token to "look at" every other token in the sequence and decide how much information to pull from each.

### Scaled Dot-Product Attention

The fundamental attention computation:

```
Attention(Q, K, V) = softmax(QKᵀ / √d_k) × V
```

Where:
- **Q** (Query) — "What am I looking for?"
- **K** (Key) — "What do I contain?"
- **V** (Value) — "What information do I provide?"
- **d_k** — dimension of keys (scaling factor prevents softmax saturation)

Each token produces Q, K, V vectors by multiplying its embedding with learned weight matrices (W_Q, W_K, W_V). The dot product QKᵀ computes pairwise compatibility scores between all positions. Softmax normalizes these into a probability distribution, which weights the values.

### Multi-Head Attention

Rather than computing a single attention function, the model runs multiple attention "heads" in parallel:

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) × W_O

where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
```

Each head can learn different attention patterns:
- **Head A** might focus on syntactic relationships (subject-verb agreement)
- **Head B** might capture semantic similarity (coreference resolution)
- **Head C** might track positional patterns (adjacent token relationships)

Claude Sonnet uses many attention heads across its layers. This diversity is what enables the model to simultaneously track multiple aspects of language.

### Causal Masking

For autoregressive generation, attention is **masked** so that position `i` can only attend to positions `≤ i`. This is implemented by setting future positions to `-∞` before softmax, which zeroes them out:

```
Mask = [0, -∞, -∞, -∞]
       [0,  0, -∞, -∞]
       [0,  0,  0, -∞]
       [0,  0,  0,  0]
```

This masking is why LLMs can only "see" preceding context during generation — they cannot peek at future tokens.

### Attention Patterns and Prompt Engineering

Understanding attention helps explain prompt engineering heuristics:
- **"Put important context at the beginning or end"** — attention scores often concentrate at the start (primacy) and recent tokens (recency) in long sequences
- **"Be explicit and specific"** — clear tokens create stronger key-value associations
- **"Use consistent formatting"** — models learn attention patterns over structural tokens (headers, delimiters, bullet points)

---

## Tokenization

Before any neural computation happens, raw text must be converted into a sequence of integer token IDs. Tokenization is the bridge between human-readable text and model-processable numbers.

### Subword Tokenization

Modern LLMs use **subword tokenization** (BPE, WordPiece, SentencePiece) — a middle ground between character-level (too granular, long sequences) and word-level (too sparse, can't handle novel words).

Byte Pair Encoding (BPE) works by:
1. Start with individual bytes/characters as the vocabulary
2. Iteratively merge the most frequent adjacent pair into a new token
3. Repeat until vocabulary reaches desired size (typically 50k-100k tokens)

Result: common words are single tokens ("the" → `[the]`), rare words are split into subwords ("tokenization" → `[token, ization]`), and truly unknown strings decompose to characters/bytes.

### Tokenization Properties

Key properties every GenAI engineer should internalize:

- **Non-determinism across models** — "hello" might be 1 token for Claude and 2 for another model. Never assume consistent tokenization across providers.
- **Whitespace sensitivity** — leading spaces are often separate tokens. `" hello"` ≠ `"hello"` in token space.
- **Language bias** — BPE vocabularies are trained on corpora dominated by English. Non-English text and code often fragment into more tokens, consuming more context window.
- **Token ≠ word** — a single token might be a word, a subword, a punctuation mark, or a whitespace character. "Artificial intelligence" might be `["Art", "ificial", " intelligence"]`.

### Why Tokenization Matters Practically

1. **Context window budgeting** — you're limited by token count, not character count. Dense English prose averages ~4 characters per token; code and non-English text use more tokens per character.
2. **Cost calculation** — API pricing is per-token. The same semantic content in verbose vs. concise form has different costs.
3. **Prompt formatting** — structured prompts with clear delimiters use tokens efficiently. XML tags, markdown headers, and consistent formatting create predictable token patterns.
4. **Output length control** — `max_tokens` controls generation length in token units. Understanding tokenization helps predict actual output length.

---

## The Inference Process

When you call an LLM API, here's what happens internally:

### Step 1: Tokenization

```
"Recommend a restaurant" → [15339, 264, 9307]  (hypothetical token IDs)
```

### Step 2: Embedding Lookup

Each token ID maps to a learned embedding vector (typically 4096-12288 dimensions for large models):

```
[15339] → [0.012, -0.034, 0.078, ...]  (d_model dimensions)
[264]   → [0.045, 0.012, -0.056, ...]
[9307]  → [-0.023, 0.067, 0.011, ...]
```

### Step 3: Positional Encoding

Position information is added (via RoPE, learned positions, or sinusoidal encoding) so the model knows token order — attention is position-agnostic without this.

### Step 4: Forward Pass Through Layers

The sequence passes through all Transformer layers. Each layer refines the representations through attention and FFN sub-layers. By the final layer, each token's hidden state encodes its meaning in context of the full sequence.

### Step 5: Logits and Sampling

The final hidden state of the last token is projected to vocabulary size, producing **logits** — unnormalized scores for every token in the vocabulary:

```
logits = hidden_state × W_vocab  → [score_for_token_0, score_for_token_1, ..., score_for_token_100k]
```

### Step 6: Token Selection

Logits are converted to probabilities via softmax, then a token is **sampled** according to the configured strategy:

- **Greedy (temperature=0)** — always pick the highest-probability token. Deterministic but repetitive.
- **Temperature sampling** — divide logits by temperature before softmax. Higher T → flatter distribution → more randomness.
- **Top-k sampling** — only consider the k highest-probability tokens.
- **Top-p (nucleus) sampling** — only consider tokens whose cumulative probability exceeds threshold p.

### Step 7: Autoregressive Loop

The selected token is appended to the sequence, and steps 2-6 repeat. Each new token sees all previous tokens through causal attention. Generation continues until a stop token is produced or `max_tokens` is reached.

### KV Cache Optimization

In practice, inference uses a **KV cache**: the Key and Value matrices from previous positions are cached and reused. Only the new token needs to compute its attention against the full sequence. This makes generation O(n) per token rather than O(n²).

---

## Parameters, Context Windows, and Output Quality

### Model Parameters

The "size" of an LLM is measured in parameters — the total number of learnable weights in the model:

| Component | Parameter Count Formula |
|-----------|----------------------|
| Embedding layer | vocab_size × d_model |
| Each attention layer | 4 × d_model² (Q, K, V, O projections) |
| Each FFN layer | 2 × d_model × d_ff (typically d_ff = 4 × d_model) |
| Total (N layers) | N × (4d² + 2 × d × 4d) + vocab × d |

Practical implications of parameter count:
- **More parameters = more knowledge capacity** — larger models memorize more facts and patterns from training data
- **More parameters = better reasoning** — emergent capabilities (chain-of-thought, code generation) appear at scale
- **More parameters = slower inference** — larger models require more compute per token
- **Diminishing returns** — doubling parameters doesn't double quality; scaling laws show logarithmic improvement

### Context Windows

The context window is the maximum number of tokens the model can process in a single forward pass. Claude's context window is large (200K tokens for Claude 3+), enabling processing of entire codebases or long documents.

Context window implications:
- **Longer context ≠ better understanding** — attention quality can degrade in the middle of very long sequences ("lost in the middle" problem)
- **Cost scales linearly with input** — longer prompts cost more tokens
- **RAG vs. long context** — for very large knowledge bases, RAG can be more cost-effective than stuffing everything into context

### The Quality Triangle

Output quality depends on three interacting factors:

```
              Model Capability
                    ▲
                   / \
                  /   \
                 /     \
                /       \
               /  QUALITY \
              /     ZONE   \
             /               \
            ▼─────────────────▼
    Context Quality      Prompt Design
```

1. **Model capability** (parameters, training data, RLHF alignment) — sets the ceiling for what's achievable
2. **Context quality** (relevant retrieved documents, few-shot examples, system instructions) — determines what knowledge is available
3. **Prompt design** (clarity, structure, constraints, output format specification) — determines how effectively the model uses its capabilities and context

### Temperature and Sampling Parameters

These parameters directly control the quality/creativity trade-off:

| Parameter | Low Value | High Value | Use Case |
|-----------|-----------|------------|----------|
| Temperature | Focused, deterministic | Creative, diverse | 0.0 for factual; 0.7-1.0 for creative |
| Top-p | Restrictive token set | Permissive token set | 0.9 for general; 0.5 for constrained |
| Top-k | Few candidates | Many candidates | 10-40 for focused; 100+ for exploration |
| Max tokens | Short responses | Long responses | Set based on expected output length |

**Key insight**: temperature doesn't change what the model "knows" — it changes how it samples from its distribution. A model at temperature=0 and temperature=1.0 have the same knowledge; they differ in output diversity.

---

## Practical Implications for GenAI Engineers

### Prompting Strategies Informed by Architecture

1. **System prompts work because** attention layers learn to give high weight to early context — system instructions set the attention context for everything that follows.

2. **Few-shot examples work because** in-context learning exploits the pattern-matching capability of attention. The model doesn't "learn" from examples; it identifies the pattern and continues it.

3. **Chain-of-thought works because** intermediate reasoning tokens create intermediate hidden states that capture partial computations. The model uses its own output as "working memory."

4. **Structured output (JSON, XML) works because** models learn strong attention patterns over structural tokens during training on code and markup.

### Common Pitfalls

- **Assuming the model "remembers" previous conversations** — each API call is stateless. The model only knows what's in the current context window.
- **Conflating tokens with words** — API limits and costs are in tokens. Always check tokenization.
- **Ignoring temperature for production** — use temperature=0 for deterministic, reproducible outputs in production pipelines.
- **Exceeding context window silently** — many APIs truncate rather than error. Always track your token usage.

---

## Key Takeaways

1. Transformers process sequences in parallel through self-attention — this is why they scale and why context windows have hard limits.
2. Multi-head attention lets the model simultaneously track syntax, semantics, coreference, and structural patterns across the full context.
3. Tokenization is the often-overlooked bridge between text and model — it determines cost, context usage, and cross-lingual performance.
4. Inference is autoregressive: one token at a time, each attending to all previous tokens. KV caching makes this efficient.
5. Model size, context quality, and prompt design form a quality triangle — optimizing all three produces the best results.
6. Temperature controls sampling diversity, not model knowledge. Use low temperature for factual/production tasks, higher for creative exploration.
