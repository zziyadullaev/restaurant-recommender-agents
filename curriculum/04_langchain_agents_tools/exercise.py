"""
LangChain Agents with Tools — Hands-On Exercise
=================================================

This exercise demonstrates:
1. Defining tools using the @tool decorator (schema auto-generation)
2. Defining tools using BaseTool subclass (full control)
3. Defining tools using StructuredTool.from_function (dynamic creation)
4. Wiring tools into a LangChain agent with the modern create_agent API
5. Configuring agent behavior (recursion limits, system prompts)
6. Inspecting agent reasoning traces and tool call sequences

Prerequisites:
    pip install langchain langchain-anthropic langchain-core langchain-chroma
    pip install langchain-huggingface sentence-transformers chromadb

    Set environment variable: ANTHROPIC_API_KEY=<your-key>

Run:
    python -m curriculum.04_langchain_agents_tools.exercise
"""

import json
import os
from typing import List, Type

from pydantic import BaseModel, Field
from langchain_core.tools import tool, BaseTool, StructuredTool, ToolException
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------------
# Shared Setup: In-memory vector store with restaurant data
# ---------------------------------------------------------------------------

def load_vectorstore() -> Chroma:
    """Load restaurant data into an in-memory ChromaDB for tool demos.

    This mirrors the production pipeline (src/rag/pipeline.py) but runs
    entirely in-memory for this exercise.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    json_path = os.path.join(project_root, "data", "restaurants.json")

    with open(json_path, "r", encoding="utf-8") as f:
        restaurants = json.load(f)

    documents = []
    for r in restaurants:
        reviews_text = "\n".join(f"- {rev}" for rev in r.get("reviews", []))
        tags_text = ", ".join(r.get("tags", []))
        page_content = (
            f"Restaurant: {r['name']}\n"
            f"Cuisine: {r['cuisine']}\n"
            f"Location: {r['location']}\n"
            f"Price Level: {'$' * r['price_level']} ({r['price_level']}/4)\n"
            f"Rating: {r['rating']}/5.0\n"
            f"Tags: {tags_text}\n\n"
            f"Description: {r['description']}\n\n"
            f"Customer Reviews:\n{reviews_text}"
        )
        metadata = {
            "name": r["name"],
            "cuisine": r["cuisine"],
            "price_level": r["price_level"],
            "location": r["location"],
            "rating": r["rating"],
        }
        documents.append(Document(page_content=page_content, metadata=metadata))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.split_documents(documents)

    embedding_fn = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_fn,
        collection_name="exercise_restaurants",
    )
    return vectorstore


# ---------------------------------------------------------------------------
# Section 1: Tool Definition — @tool Decorator
# ---------------------------------------------------------------------------

# Module-level vectorstore (initialized in main)
_vectorstore: Chroma = None


def demonstrate_tool_decorator():
    """Show how the @tool decorator auto-generates schemas from type hints."""
    print("=" * 70)
    print("SECTION 1: Tool Definition with @tool Decorator")
    print("=" * 70)

    @tool
    def location_search(location: str, radius_km: float = 5.0) -> str:
        """Search for restaurants near a specific location within a given radius.

        Args:
            location: The location or area to search near (e.g., "Downtown").
            radius_km: Search radius in kilometers (default: 5.0).

        Returns:
            A formatted string listing restaurants found near the location.
        """
        results = _vectorstore.similarity_search(
            f"restaurants near {location}", k=3, filter={"location": location}
        )
        if not results:
            return f"No restaurants found near {location}."

        lines = [f"Restaurants near {location} (within {radius_km}km):"]
        for doc in results:
            name = doc.metadata.get("name", "Unknown")
            cuisine = doc.metadata.get("cuisine", "Unknown")
            rating = doc.metadata.get("rating", "N/A")
            lines.append(f"  - {name} ({cuisine}) — Rating: {rating}/5")
        return "\n".join(lines)

    # Inspect the auto-generated schema
    print("\n  Tool name:       ", location_search.name)
    print("  Tool description:", location_search.description)
    print("  Tool args schema:", location_search.args)
    print("\n  Input schema (JSON):")
    schema = location_search.get_input_schema().model_json_schema()
    print(f"    {json.dumps(schema, indent=4)}")

    # Execute the tool directly
    print("\n  --- Direct Tool Invocation ---")
    result = location_search.invoke({"location": "Downtown", "radius_km": 5.0})
    print(f"  {result}")

    return location_search


# ---------------------------------------------------------------------------
# Section 2: Tool Definition — BaseTool Subclass
# ---------------------------------------------------------------------------

class PriceCompareInput(BaseModel):
    """Input schema for price comparison tool with validation."""
    restaurant_names: str = Field(
        description="Comma-separated list of restaurant names to compare"
    )
    include_ratings: bool = Field(
        default=True,
        description="Whether to include ratings in the comparison output"
    )


class PriceCompareTool(BaseTool):
    """Compare prices across restaurants using a custom BaseTool.

    This pattern gives full control over:
    - Input schema (Pydantic model with validation)
    - Sync and async execution
    - Error handling behavior
    """
    name: str = "price_compare"
    description: str = (
        "Compare prices across multiple restaurants and return a ranked comparison. "
        "Use when the user wants to know which restaurants are cheaper or more expensive."
    )
    args_schema: Type[BaseModel] = PriceCompareInput

    # Instance state — BaseTool can hold references the decorator cannot
    vectorstore: Chroma = None

    class Config:
        arbitrary_types_allowed = True

    def _run(self, restaurant_names: str, include_ratings: bool = True) -> str:
        """Synchronous execution of price comparison."""
        names = [n.strip() for n in restaurant_names.split(",")]
        price_data = []

        for name in names:
            results = self.vectorstore.similarity_search(
                f"price for {name}", k=1, filter={"name": name}
            )
            if results:
                price = results[0].metadata.get("price_level", 0)
                rating = results[0].metadata.get("rating", 0)
                price_data.append((name, price, rating))
            else:
                price_data.append((name, None, None))

        # Sort cheapest first
        price_data.sort(key=lambda x: x[1] if x[1] is not None else 99)

        lines = ["Price comparison (cheapest first):"]
        for name, price, rating in price_data:
            if price is not None:
                line = f"  - {name}: {'$' * price} (Level {price}/4)"
                if include_ratings:
                    line += f" — Rating: {rating}/5"
                lines.append(line)
            else:
                lines.append(f"  - {name}: Price data unavailable")
        return "\n".join(lines)

    async def _arun(self, restaurant_names: str, include_ratings: bool = True) -> str:
        """Async variant (delegates to sync for this exercise)."""
        return self._run(restaurant_names, include_ratings)


def demonstrate_base_tool():
    """Show how BaseTool subclass gives full schema and execution control."""
    print("\n" + "=" * 70)
    print("SECTION 2: Tool Definition with BaseTool Subclass")
    print("=" * 70)

    price_tool = PriceCompareTool(vectorstore=_vectorstore)

    print("\n  Tool name:       ", price_tool.name)
    print("  Tool description:", price_tool.description[:70] + "...")
    print("  Args schema:     ", price_tool.args_schema.__name__)
    print("\n  Input schema (JSON):")
    schema = price_tool.get_input_schema().model_json_schema()
    print(f"    {json.dumps(schema, indent=4)}")

    # Execute directly
    print("\n  --- Direct Tool Invocation ---")
    result = price_tool.invoke({
        "restaurant_names": "Bella Italia, Sakura Sushi, Pasta House",
        "include_ratings": True,
    })
    print(f"  {result}")

    return price_tool


# ---------------------------------------------------------------------------
# Section 3: Tool Definition — StructuredTool.from_function
# ---------------------------------------------------------------------------

class CuisineFilterInput(BaseModel):
    """Input schema for cuisine filtering."""
    cuisine_type: str = Field(description="Cuisine category (e.g., 'Italian', 'Japanese')")
    preferences: str = Field(
        default="",
        description="Optional dietary preferences (e.g., 'vegetarian', 'gluten-free')"
    )


def _filter_by_cuisine(cuisine_type: str, preferences: str = "") -> str:
    """Filter restaurants by cuisine type with optional dietary preferences."""
    query = f"{cuisine_type} restaurants"
    if preferences:
        query += f" with {preferences}"

    results = _vectorstore.similarity_search(query, k=5, filter={"cuisine": cuisine_type})
    if not results:
        # Fall back to semantic search without metadata filter
        results = _vectorstore.similarity_search(query, k=3)

    if not results:
        return f"No {cuisine_type} restaurants found."

    lines = [f"{cuisine_type} restaurants" + (f" ({preferences})" if preferences else "") + ":"]
    for doc in results:
        name = doc.metadata.get("name", "Unknown")
        location = doc.metadata.get("location", "Unknown")
        rating = doc.metadata.get("rating", "N/A")
        price = doc.metadata.get("price_level", 0)
        lines.append(f"  - {name} in {location} — {'$' * price}, Rating: {rating}/5")
    return "\n".join(lines)


def demonstrate_structured_tool():
    """Show StructuredTool.from_function for dynamic/programmatic tool creation."""
    print("\n" + "=" * 70)
    print("SECTION 3: Tool Definition with StructuredTool.from_function")
    print("=" * 70)

    cuisine_tool = StructuredTool.from_function(
        func=_filter_by_cuisine,
        name="cuisine_filter",
        description=(
            "Filter restaurants by cuisine type with optional dietary preferences. "
            "Use when the user asks about a specific cuisine (Italian, Japanese, etc.)."
        ),
        args_schema=CuisineFilterInput,
        return_direct=False,
        handle_tool_error=True,
    )

    print("\n  Tool name:       ", cuisine_tool.name)
    print("  Tool description:", cuisine_tool.description[:70] + "...")
    print("  return_direct:   ", cuisine_tool.return_direct)
    print("  handle_error:    ", cuisine_tool.handle_tool_error)
    print("\n  Input schema (JSON):")
    schema = cuisine_tool.get_input_schema().model_json_schema()
    print(f"    {json.dumps(schema, indent=4)}")

    # Execute
    print("\n  --- Direct Tool Invocation ---")
    result = cuisine_tool.invoke({"cuisine_type": "Italian", "preferences": ""})
    print(f"  {result}")

    # Show dynamic creation pattern — generating tools from config
    print("\n  --- Dynamic Tool Generation Pattern ---")
    tool_configs = [
        {"name": "search_by_rating", "desc": "Find restaurants above a rating threshold"},
        {"name": "search_by_tag", "desc": "Find restaurants matching specific tags"},
    ]
    print(f"  Could generate {len(tool_configs)} tools from configuration:")
    for cfg in tool_configs:
        print(f"    → {cfg['name']}: {cfg['desc']}")

    return cuisine_tool


# ---------------------------------------------------------------------------
# Section 4: Wiring Tools into a LangChain Agent
# ---------------------------------------------------------------------------

def demonstrate_agent_with_tools(tools: List):
    """Wire tools into a working agent and execute queries."""
    print("\n" + "=" * 70)
    print("SECTION 4: Wiring Tools into a LangChain Agent")
    print("=" * 70)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("\n  ⚠️  ANTHROPIC_API_KEY not set — skipping live agent execution.")
        print("     Set the environment variable to run this section.")
        print("\n  The code below shows how the agent would be configured:\n")
        _print_agent_setup_code()
        return

    # Initialize the LLM
    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        temperature=0.7,
        anthropic_api_key=api_key,
    )

    # Modern approach: create_agent (LangGraph-based)
    from langchain.agents import create_agent

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are a restaurant recommendation assistant. "
            "Use your tools to find the best restaurants based on user preferences. "
            "Think step by step: identify what information is needed, "
            "use the appropriate tool, then synthesize a recommendation. "
            "Always explain your reasoning."
        ),
    )

    # Execute queries and inspect reasoning
    queries = [
        "I want Italian food downtown — what's available and how do prices compare?",
        "Find me a highly rated Japanese restaurant",
    ]

    for query in queries:
        print(f"\n  {'─' * 60}")
        print(f"  Query: '{query}'")
        print(f"  {'─' * 60}")

        result = agent.invoke(
            {"messages": [HumanMessage(content=query)]},
            config={"recursion_limit": 11},  # ~5 tool calls max
        )

        messages = result.get("messages", [])
        _print_agent_trace(messages)


def _print_agent_trace(messages: list):
    """Pretty-print the agent's reasoning trace from message history."""
    step_num = 0
    for msg in messages:
        if isinstance(msg, HumanMessage):
            continue
        elif isinstance(msg, AIMessage):
            if msg.tool_calls:
                for tc in msg.tool_calls:
                    step_num += 1
                    thought = msg.content or "(implicit reasoning)"
                    print(f"\n  Step {step_num}:")
                    if msg.content:
                        print(f"    Thought: {msg.content[:120]}...")
                    print(f"    Action:  {tc['name']}({json.dumps(tc['args'])})")
            elif msg.content:
                # Final answer
                print(f"\n  Final Answer:")
                # Truncate for display
                answer = msg.content[:300]
                for line in answer.split("\n"):
                    print(f"    {line}")
                if len(msg.content) > 300:
                    print(f"    ... (truncated)")
        elif isinstance(msg, ToolMessage):
            observation = msg.content[:150]
            print(f"    Observation: {observation}{'...' if len(msg.content) > 150 else ''}")


def _print_agent_setup_code():
    """Print the agent setup code for reference when API key is not available."""
    code = '''
    from langchain.agents import create_agent
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import HumanMessage

    # 1. Initialize LLM
    llm = ChatAnthropic(model="claude-sonnet-4-20250514", temperature=0.7)

    # 2. Collect tools (from Sections 1-3)
    tools = [location_search, price_compare_tool, cuisine_filter_tool]

    # 3. Create the agent (modern LangGraph-based API)
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="You are a restaurant recommendation assistant...",
    )

    # 4. Invoke with a query
    result = agent.invoke(
        {"messages": [HumanMessage(content="Find Italian food downtown")]},
        config={"recursion_limit": 11},  # ~5 tool calls max
    )

    # 5. Extract reasoning steps from message history
    messages = result["messages"]
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            print(f"Tool: {msg.tool_calls[0]['name']}")
            print(f"Args: {msg.tool_calls[0]['args']}")
    '''
    for line in code.strip().split("\n"):
        print(f"  {line}")


# ---------------------------------------------------------------------------
# Section 5: Agent Configuration and Behavior Tuning
# ---------------------------------------------------------------------------

def demonstrate_agent_configuration():
    """Show different configuration options and their effects."""
    print("\n" + "=" * 70)
    print("SECTION 5: Agent Configuration and Behavior Tuning")
    print("=" * 70)

    print("""
  Configuration options for agent behavior:

  ┌─────────────────────────────────────────────────────────────────────┐
  │ Modern API (create_agent + LangGraph)                                │
  ├─────────────────────────────────────────────────────────────────────┤
  │                                                                     │
  │  agent = create_agent(                                              │
  │      model=llm,                                                     │
  │      tools=tools,                                                   │
  │      system_prompt="...",    # Controls agent personality/behavior   │
  │  )                                                                  │
  │                                                                     │
  │  result = agent.invoke(                                             │
  │      {"messages": [...]},                                           │
  │      config={                                                       │
  │          "recursion_limit": 11,  # Max graph steps (~5 tool calls)  │
  │      },                                                             │
  │  )                                                                  │
  │                                                                     │
  └─────────────────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────────────────┐
  │ Legacy API (AgentExecutor)                                           │
  ├─────────────────────────────────────────────────────────────────────┤
  │                                                                     │
  │  executor = AgentExecutor(                                          │
  │      agent=agent,                                                   │
  │      tools=tools,                                                   │
  │      max_iterations=5,              # Hard cap on loops             │
  │      max_execution_time=30.0,       # Timeout (seconds)            │
  │      verbose=True,                  # Print trace to stdout         │
  │      return_intermediate_steps=True,# Include steps in output       │
  │      handle_parsing_errors=True,    # Recover from bad LLM output   │
  │      early_stopping_method="generate",  # Synthesize if cut off     │
  │  )                                                                  │
  │                                                                     │
  └─────────────────────────────────────────────────────────────────────┘

  Key tuning decisions:
  ──────────────────────
  • recursion_limit / max_iterations:
    - Too low (3) → Agent gives up before finding good answers
    - Too high (20) → Risk of runaway cost, hallucinated loops
    - Sweet spot: 5-7 for focused recommendation tasks

  • System prompt engineering:
    - Explicit tool-use guidance reduces hallucinated tool names
    - "Think step by step" improves reasoning quality
    - "Use at most N tools" constrains exploration

  • Temperature:
    - 0.0 → Deterministic tool selection (good for production)
    - 0.3-0.7 → Some exploration (good for recommendations)
    - 1.0 → Too random for reliable tool use

  • Error handling:
    - handle_parsing_errors=True → Retries on malformed output
    - ToolException → Returns error text as observation (agent can adapt)
    """)


# ---------------------------------------------------------------------------
# Section 6: Tool Error Handling and Edge Cases
# ---------------------------------------------------------------------------

def demonstrate_error_handling():
    """Show how to handle tool errors gracefully."""
    print("\n" + "=" * 70)
    print("SECTION 6: Tool Error Handling and Edge Cases")
    print("=" * 70)

    @tool(handle_tool_error=True)
    def flaky_search(query: str) -> str:
        """Search that demonstrates error handling.

        Args:
            query: Search query text.
        """
        if not query.strip():
            raise ToolException("Empty query — please provide a search term.")
        if len(query) > 200:
            raise ToolException(
                f"Query too long ({len(query)} chars). Max 200 characters."
            )
        # Simulate successful search
        results = _vectorstore.similarity_search(query, k=2)
        if not results:
            raise ToolException(f"No results for '{query}'. Try different keywords.")
        return "\n".join(
            f"  - {doc.metadata.get('name', 'Unknown')}" for doc in results
        )

    # Test error cases
    test_cases = [
        ("", "Empty input"),
        ("a" * 250, "Too-long input"),
        ("sushi near me", "Valid input"),
    ]

    print("\n  Testing error handling behavior:")
    for input_val, label in test_cases:
        print(f"\n  Case: {label}")
        print(f"    Input: '{input_val[:50]}{'...' if len(input_val) > 50 else ''}'")
        try:
            result = flaky_search.invoke({"query": input_val})
            print(f"    Result: {result}")
        except Exception as e:
            print(f"    Error (handled): {e}")

    print("""
  Key patterns for robust tools:
  • Use ToolException (not generic Exception) for recoverable errors
  • Set handle_tool_error=True so the agent sees the error as an observation
  • Provide actionable error messages the agent can reason about
  • Validate inputs early to avoid partial execution
  • Return "no results" as a normal string, not an exception
    """)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run all exercise sections sequentially."""
    global _vectorstore

    print("\n🔧 LangChain Agents with Tools — Exercise\n")
    print("This exercise demonstrates three tool definition patterns,")
    print("agent wiring, configuration, and error handling.\n")

    # Initialize shared vectorstore
    print("Loading restaurant data into vector store...")
    _vectorstore = load_vectorstore()
    print(f"  ✓ Vector store ready\n")

    # Section 1: @tool decorator
    location_tool = demonstrate_tool_decorator()

    # Section 2: BaseTool subclass
    price_tool = demonstrate_base_tool()

    # Section 3: StructuredTool.from_function
    cuisine_tool = demonstrate_structured_tool()

    # Section 4: Wire into agent
    all_tools = [location_tool, price_tool, cuisine_tool]
    demonstrate_agent_with_tools(all_tools)

    # Section 5: Configuration reference
    demonstrate_agent_configuration()

    # Section 6: Error handling
    demonstrate_error_handling()

    print("\n" + "=" * 70)
    print("EXERCISE COMPLETE")
    print("=" * 70)
    print("""
Next steps:
1. Add a new tool (e.g., "hours_lookup") and observe how the agent decides to use it
2. Modify the system prompt and see how it changes tool selection behavior
3. Set recursion_limit=3 and observe how the agent handles truncated reasoning
4. Try return_direct=True on the cuisine_filter and compare agent behavior
5. Implement an async tool and run the agent with async invocation
6. Add LangSmith tracing (Module 05) to visualize tool call sequences
""")


if __name__ == "__main__":
    main()
