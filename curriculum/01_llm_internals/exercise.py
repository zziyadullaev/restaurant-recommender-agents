"""
LLM Internals — Hands-On Exercise
===================================

This exercise demonstrates core LLM internals through practical code:
1. Tokenization — exploring how text maps to tokens and back
2. Prompt formatting — structured prompts and token-efficient patterns
3. Temperature and sampling effects — observing how parameters shape output

Prerequisites:
    pip install anthropic tiktoken

    Set environment variable:
        ANTHROPIC_API_KEY=your-key-here

Run:
    python -m curriculum.01_llm_internals.exercise
"""

import os
import time
from typing import Optional

import anthropic
import tiktoken


# ---------------------------------------------------------------------------
# Section 1: Tokenization — The Bridge Between Text and Model
# ---------------------------------------------------------------------------

def demonstrate_tokenization():
    """Explore tokenization properties using tiktoken (OpenAI's BPE tokenizer).

    Note: Claude uses its own tokenizer, but tiktoken (cl100k_base) illustrates
    the same BPE principles. We use it here because Anthropic doesn't expose
    their tokenizer publicly, and the concepts transfer directly.
    """
    print("=" * 70)
    print("SECTION 1: Tokenization")
    print("=" * 70)

    # cl100k_base is the tokenizer for GPT-4 / GPT-3.5 — demonstrates BPE concepts
    # Claude's tokenizer differs in vocabulary but follows the same BPE algorithm
    enc = tiktoken.get_encoding("cl100k_base")

    # --- 1A: Basic tokenization ---
    print("\n--- 1A: Basic Tokenization ---\n")

    examples = [
        "Hello, world!",
        "Recommend a restaurant",
        "tokenization",
        "antidisestablishmentarianism",
        "café résumé naïve",     # Non-ASCII characters
        "def fibonacci(n):",     # Code
        "{'cuisine': 'Italian', 'price': 3}",  # Structured data
    ]

    for text in examples:
        tokens = enc.encode(text)
        # Decode each token individually to see the splits
        token_strings = [enc.decode([t]) for t in tokens]
        print(f"  '{text}'")
        print(f"    Tokens ({len(tokens)}): {token_strings}")
        print(f"    IDs: {tokens}")
        print(f"    Chars/token ratio: {len(text)/len(tokens):.1f}")
        print()

    # --- 1B: Whitespace sensitivity ---
    print("--- 1B: Whitespace Sensitivity ---\n")

    whitespace_examples = [
        ("hello", "no leading space"),
        (" hello", "leading space"),
        ("  hello", "two leading spaces"),
        ("hello world", "single space between"),
        ("hello  world", "double space between"),
    ]

    for text, description in whitespace_examples:
        tokens = enc.encode(text)
        token_strings = [repr(enc.decode([t])) for t in tokens]
        print(f"  {description:30s} | '{text}' → {token_strings}")

    # --- 1C: Language and domain efficiency ---
    print("\n\n--- 1C: Token Efficiency Across Languages & Domains ---\n")

    multilingual = [
        ("English prose", "The restaurant serves excellent Italian cuisine"),
        ("French prose", "Le restaurant sert une excellente cuisine italienne"),
        ("Japanese", "レストランは素晴らしいイタリア料理を提供しています"),
        ("Python code", "def recommend(cuisine: str, budget: int) -> list[dict]:"),
        ("JSON", '{"name": "Bella Italia", "cuisine": "Italian", "rating": 4.5}'),
    ]

    for label, text in multilingual:
        tokens = enc.encode(text)
        ratio = len(text) / len(tokens)
        print(f"  {label:20s} | {len(tokens):3d} tokens | {ratio:.1f} chars/token | '{text[:50]}...'")

    print("\n  Key insight: English text is ~4 chars/token. Non-Latin scripts and code")
    print("  fragment into more tokens — consuming more context window per semantic unit.")

    # --- 1D: Round-trip verification ---
    print("\n\n--- 1D: Tokenization Round-Trip ---\n")

    test_strings = [
        "Normal English text",
        "Special chars: @#$%^&*()",
        "Unicode: 你好世界 🍕🍣🌮",
        "Mixed: Code is `x = λ.body`",
        "\n\nMultiple\n\nnewlines\n\n",
    ]

    all_pass = True
    for text in test_strings:
        tokens = enc.encode(text)
        decoded = enc.decode(tokens)
        matches = text == decoded
        status = "✓" if matches else "✗"
        if not matches:
            all_pass = False
        print(f"  {status} '{text[:40]:40s}' → {len(tokens)} tokens → round-trip {'PASS' if matches else 'FAIL'}")

    print(f"\n  Round-trip property: encode(decode(text)) == text → {'ALL PASS' if all_pass else 'FAILURES DETECTED'}")
    print("  This is a fundamental invariant — tokenization must be lossless.")


# ---------------------------------------------------------------------------
# Section 2: Prompt Formatting — Structure and Token Efficiency
# ---------------------------------------------------------------------------

def demonstrate_prompt_formatting():
    """Show how prompt structure affects token usage and model behavior."""
    print("\n\n" + "=" * 70)
    print("SECTION 2: Prompt Formatting")
    print("=" * 70)

    enc = tiktoken.get_encoding("cl100k_base")

    # --- 2A: Comparing prompt formats ---
    print("\n--- 2A: Prompt Format Comparison ---\n")

    # Same semantic content, different formats
    unstructured_prompt = """You are a restaurant recommendation assistant. When the user asks for a restaurant, you should consider their cuisine preference, budget, location, and any dietary restrictions. Please provide the restaurant name, a brief description, the price range, and the cuisine type. Also mention if it's good for groups or dates. The user wants: Find me a good Italian restaurant downtown that's not too expensive."""

    structured_prompt = """<role>Restaurant recommendation assistant</role>

<constraints>
- Consider: cuisine, budget, location, dietary restrictions
- Output: name, description, price range, cuisine type, occasion fit
</constraints>

<query>Find me a good Italian restaurant downtown that's not too expensive.</query>"""

    xml_prompt = """<system>
You are a restaurant recommendation assistant.
</system>

<request>
  <cuisine>Italian</cuisine>
  <location>downtown</location>
  <budget>moderate</budget>
  <output_format>
    - name
    - description  
    - price_range
    - cuisine_type
    - occasion_fit
  </output_format>
</request>"""

    prompts = [
        ("Unstructured (narrative)", unstructured_prompt),
        ("Structured (XML-like)", structured_prompt),
        ("Highly structured (XML)", xml_prompt),
    ]

    for label, prompt in prompts:
        tokens = enc.encode(prompt)
        print(f"  {label}")
        print(f"    Tokens: {len(tokens)}")
        print(f"    Chars:  {len(prompt)}")
        print(f"    Efficiency: {len(prompt)/len(tokens):.1f} chars/token")
        print()

    print("  Insight: Structured prompts are slightly more tokens but dramatically")
    print("  improve output quality and consistency. The token cost is negligible")
    print("  compared to the quality gain from clear structure.")

    # --- 2B: System prompt patterns ---
    print("\n\n--- 2B: System Prompt Patterns ---\n")

    # Demonstrate patterns that leverage attention mechanics
    patterns = {
        "Role + Constraints + Format": (
            "You are a restaurant expert.\n"
            "Rules:\n"
            "1. Only recommend restaurants you have data for\n"
            "2. Always include price level\n"
            "3. Note dietary accommodations\n"
            "Response format: JSON with keys: name, cuisine, price, rating, notes"
        ),
        "Few-shot (in-context learning)": (
            "Recommend restaurants based on user preferences.\n\n"
            "User: cheap sushi near campus\n"
            "Assistant: {\"name\": \"Sushi Express\", \"cuisine\": \"Japanese\", "
            "\"price\": 1, \"rating\": 3.8, \"notes\": \"Quick, affordable, student-friendly\"}\n\n"
            "User: romantic French dinner\n"
            "Assistant: {\"name\": \"Le Petit Bistro\", \"cuisine\": \"French\", "
            "\"price\": 4, \"rating\": 4.7, \"notes\": \"Intimate setting, wine pairings\"}\n\n"
            "User: {query}"
        ),
        "Chain-of-thought trigger": (
            "You are a restaurant recommendation engine.\n"
            "For each query, think step by step:\n"
            "1. Identify the user's preferences (cuisine, budget, occasion)\n"
            "2. Consider which restaurants match these criteria\n"
            "3. Rank by relevance to the specific request\n"
            "4. Provide your top recommendation with reasoning\n\n"
            "Think through your reasoning before giving the final answer."
        ),
    }

    for name, pattern in patterns.items():
        tokens = enc.encode(pattern)
        print(f"  {name}")
        print(f"    Tokens: {len(tokens)} | Preview: '{pattern[:80]}...'")
        print()

    print("  Each pattern exploits different attention mechanics:")
    print("  • Role + Constraints — sets attention context for all subsequent tokens")
    print("  • Few-shot — creates pattern for the model to continue (in-context learning)")
    print("  • Chain-of-thought — forces intermediate reasoning tokens as 'working memory'")


# ---------------------------------------------------------------------------
# Section 3: Temperature and Sampling Effects
# ---------------------------------------------------------------------------

def demonstrate_temperature_effects(client: Optional[anthropic.Anthropic] = None):
    """Show how temperature affects output diversity and quality.

    Requires ANTHROPIC_API_KEY to be set. If unavailable, shows the
    experimental setup with explanatory output.
    """
    print("\n\n" + "=" * 70)
    print("SECTION 3: Temperature and Sampling Effects")
    print("=" * 70)

    if client is None:
        print("\n  [DEMO MODE] No Anthropic client available.")
        print("  Set ANTHROPIC_API_KEY to run live experiments.")
        print("  Below is the experimental setup and expected behavior.\n")
        _show_temperature_theory()
        return

    # --- 3A: Temperature comparison ---
    print("\n--- 3A: Same Prompt, Different Temperatures ---\n")

    prompt = "Recommend one restaurant for a first date. Be concise (2-3 sentences)."

    temperatures = [0.0, 0.3, 0.7, 1.0]

    for temp in temperatures:
        print(f"  Temperature = {temp}")
        print(f"  {'─' * 60}")

        # Run the same prompt 3 times at each temperature to show variance
        responses = []
        for i in range(3):
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=150,
                temperature=temp,
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text.strip()
            responses.append(text)
            print(f"    Run {i+1}: {text[:100]}{'...' if len(text) > 100 else ''}")
            time.sleep(0.5)  # Rate limit courtesy

        # Check diversity
        unique_responses = len(set(responses))
        print(f"    → Unique responses: {unique_responses}/3")
        print()

    print("  Observations:")
    print("  • temperature=0.0 — deterministic, same response every time")
    print("  • temperature=0.3 — slight variation, mostly consistent")
    print("  • temperature=0.7 — noticeable diversity, still coherent")
    print("  • temperature=1.0 — high diversity, occasionally surprising choices")

    # --- 3B: Temperature effect on factual vs creative tasks ---
    print("\n\n--- 3B: Temperature × Task Type ---\n")

    tasks = [
        {
            "label": "Factual (structured output)",
            "prompt": (
                "List exactly 3 Italian dishes. "
                "Respond as JSON: [{\"dish\": \"...\", \"category\": \"...\"}]"
            ),
            "best_temp": 0.0,
        },
        {
            "label": "Creative (restaurant description)",
            "prompt": (
                "Write a one-sentence creative description for a Japanese "
                "fusion restaurant that just opened."
            ),
            "best_temp": 0.8,
        },
        {
            "label": "Analytical (comparison)",
            "prompt": (
                "Compare Italian and Japanese cuisine in terms of typical "
                "price points and dining pace. One paragraph."
            ),
            "best_temp": 0.3,
        },
    ]

    for task in tasks:
        print(f"  Task: {task['label']} (recommended temp: {task['best_temp']})")

        for temp in [0.0, 1.0]:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=200,
                temperature=temp,
                messages=[{"role": "user", "content": task["prompt"]}],
            )
            text = response.content[0].text.strip()
            print(f"    temp={temp}: {text[:120]}{'...' if len(text) > 120 else ''}")
            time.sleep(0.5)

        print()

    # --- 3C: Max tokens and stop sequences ---
    print("\n--- 3C: Controlling Output Length ---\n")

    prompt = "List your top 10 restaurant recommendations in Tokyo."

    for max_tokens in [50, 150, 500]:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=max_tokens,
            temperature=0.3,
            messages=[{"role": "user", "content": prompt}],
        )
        text = response.content[0].text.strip()
        stop_reason = response.stop_reason
        usage = response.usage
        print(f"  max_tokens={max_tokens:3d} | stop_reason={stop_reason:12s} | "
              f"output_tokens={usage.output_tokens:3d} | "
              f"text='{text[:60]}...'")
        time.sleep(0.5)

    print("\n  Key points:")
    print("  • stop_reason='end_turn' — model finished naturally")
    print("  • stop_reason='max_tokens' — output was truncated")
    print("  • Always set max_tokens appropriate to your expected output length")
    print("  • In production, check stop_reason to detect truncation")


def _show_temperature_theory():
    """Show temperature concepts without requiring an API key."""
    print("--- Temperature Sampling Theory ---\n")
    print("  Given logits (raw model output scores) for next token:")
    print()
    print("  logits = [2.0, 1.5, 1.0, 0.5, -0.5, -1.0, -2.0]")
    print()

    import math

    logits = [2.0, 1.5, 1.0, 0.5, -0.5, -1.0, -2.0]
    token_labels = ["pizza", "sushi", "burger", "tacos", "salad", "soup", "bread"]

    for temp in [0.1, 0.5, 1.0, 2.0]:
        # Apply temperature: divide logits by temp, then softmax
        scaled = [l / temp for l in logits]
        exp_scaled = [math.exp(s) for s in scaled]
        total = sum(exp_scaled)
        probs = [e / total for e in exp_scaled]

        print(f"  Temperature = {temp}")
        for label, prob in zip(token_labels, probs):
            bar = "█" * int(prob * 40)
            print(f"    {label:8s} {prob:.3f} {bar}")
        print()

    print("  Observations:")
    print("  • temp=0.1 — nearly deterministic, all probability on top token")
    print("  • temp=0.5 — top tokens dominate but others have a chance")
    print("  • temp=1.0 — baseline distribution, moderate diversity")
    print("  • temp=2.0 — very flat, almost uniform sampling (high randomness)")
    print()
    print("  Temperature does NOT change what the model 'knows'.")
    print("  It changes the sharpness of the probability distribution over next tokens.")
    print("  Lower = more deterministic. Higher = more random/creative.")


# ---------------------------------------------------------------------------
# Section 4: Putting It All Together — Token Budget Planning
# ---------------------------------------------------------------------------

def demonstrate_token_budgeting():
    """Show how to plan token budgets for production LLM applications."""
    print("\n\n" + "=" * 70)
    print("SECTION 4: Token Budget Planning for Production")
    print("=" * 70)

    enc = tiktoken.get_encoding("cl100k_base")

    # Simulate a restaurant recommendation request pipeline
    print("\n--- Token Budget Breakdown ---\n")

    system_prompt = (
        "You are a restaurant recommendation assistant. "
        "Consider cuisine, price, location, and dietary needs. "
        "Respond with a JSON object containing: name, cuisine, "
        "price_level (1-4), rating, location, and a brief summary."
    )

    # Simulated RAG context (retrieved restaurant documents)
    rag_context = """
Restaurant: Bella Notte
Cuisine: Italian
Location: Downtown, 123 Main St
Price Level: $$ (3/4)
Rating: 4.6/5.0
Description: Authentic Neapolitan pizza and handmade pasta in a cozy brick-walled setting.
Reviews:
- "Best carbonara I've had outside Rome. The tiramisu is divine."
- "Perfect date night spot. Intimate atmosphere, excellent wine list."
---
Restaurant: Sakura Garden
Cuisine: Japanese
Location: Midtown, 456 Oak Ave
Price Level: $$$ (4/4)
Rating: 4.8/5.0
Description: Omakase-focused Japanese restaurant with fish flown in daily from Tsukiji.
Reviews:
- "The chef's omakase is a 12-course journey. Worth every penny."
- "Exceptional quality. The uni and otoro were unforgettable."
"""

    user_query = "I want a romantic dinner spot for my anniversary, preferably Italian"

    # Build the full prompt as it would be sent to the model
    full_prompt = (
        f"System: {system_prompt}\n\n"
        f"Context (retrieved restaurants):\n{rag_context}\n\n"
        f"User query: {user_query}\n\n"
        f"Respond with your recommendation as JSON."
    )

    # Calculate token budgets
    system_tokens = len(enc.encode(system_prompt))
    context_tokens = len(enc.encode(rag_context))
    query_tokens = len(enc.encode(user_query))
    overhead_tokens = len(enc.encode(full_prompt)) - system_tokens - context_tokens - query_tokens
    total_input_tokens = len(enc.encode(full_prompt))

    # Estimate output (JSON response ~100-200 tokens)
    estimated_output_tokens = 150

    print(f"  Component breakdown:")
    print(f"    System prompt:      {system_tokens:4d} tokens")
    print(f"    RAG context:        {context_tokens:4d} tokens")
    print(f"    User query:         {query_tokens:4d} tokens")
    print(f"    Formatting overhead:{overhead_tokens:4d} tokens")
    print(f"    ─────────────────────────────────")
    print(f"    Total input:        {total_input_tokens:4d} tokens")
    print(f"    Estimated output:   ~{estimated_output_tokens:3d} tokens")
    print(f"    Total request:      ~{total_input_tokens + estimated_output_tokens:3d} tokens")
    print()

    # Context window utilization
    context_window = 200_000  # Claude 3 Sonnet context window
    utilization = (total_input_tokens + estimated_output_tokens) / context_window * 100

    print(f"  Context window utilization:")
    print(f"    Model context window: {context_window:,} tokens")
    print(f"    This request uses:    {utilization:.2f}% of available context")
    print(f"    Remaining capacity:   {context_window - total_input_tokens - estimated_output_tokens:,} tokens")
    print()

    # Cost estimation (approximate Claude pricing)
    input_cost_per_mtok = 3.00    # $/million input tokens (approximate)
    output_cost_per_mtok = 15.00  # $/million output tokens (approximate)

    input_cost = (total_input_tokens / 1_000_000) * input_cost_per_mtok
    output_cost = (estimated_output_tokens / 1_000_000) * output_cost_per_mtok
    total_cost = input_cost + output_cost

    print(f"  Cost estimation (approximate Claude Sonnet pricing):")
    print(f"    Input:  {total_input_tokens} tokens × ${input_cost_per_mtok}/Mtok = ${input_cost:.6f}")
    print(f"    Output: {estimated_output_tokens} tokens × ${output_cost_per_mtok}/Mtok = ${output_cost:.6f}")
    print(f"    Total per request: ${total_cost:.6f}")
    print(f"    At 10,000 requests/day: ${total_cost * 10000:.2f}/day")
    print()

    # Optimization strategies
    print("  Optimization strategies:")
    print("  • Reduce system prompt verbosity — save tokens on every request")
    print("  • Limit RAG context to top-2 instead of top-5 — fewer context tokens")
    print("  • Use structured output format — prevents verbose natural language responses")
    print("  • Cache system prompt — Anthropic's prompt caching reduces repeat costs")
    print("  • Set max_tokens precisely — prevents runaway output generation")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run all exercise sections sequentially."""
    print("\n🧠 LLM Internals — Exercise\n")
    print("This exercise explores tokenization, prompt formatting, and sampling")
    print("parameters through hands-on experimentation with real tools.\n")

    # Section 1: Tokenization (no API key needed)
    demonstrate_tokenization()

    # Section 2: Prompt formatting (no API key needed)
    demonstrate_prompt_formatting()

    # Section 3: Temperature effects (requires API key for live demo)
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    client = None
    if api_key:
        client = anthropic.Anthropic(api_key=api_key)
        print("\n  ✓ Anthropic client initialized — running live experiments")
    else:
        print("\n  ⚠ ANTHROPIC_API_KEY not set — running in demo mode")
        print("    Set the key to see live Claude responses at different temperatures")

    demonstrate_temperature_effects(client)

    # Section 4: Token budget planning (no API key needed)
    demonstrate_token_budgeting()

    print("\n" + "=" * 70)
    print("EXERCISE COMPLETE")
    print("=" * 70)
    print("""
Next steps to deepen understanding:
1. Experiment with Anthropic's token counting API to see Claude's actual tokenization
2. Compare output quality across temperature values for your specific use case
3. Build a token budget calculator for your production pipeline
4. Try prompt caching (beta) to reduce costs on repeated system prompts
5. Measure latency vs output quality trade-offs with different max_tokens settings
""")


if __name__ == "__main__":
    main()
