# Module 4: LangChain Agents with Tools

## 1. LangChain Agent Abstractions

LangChain provides a layered abstraction for building agents. Understanding each layer is essential for debugging, customizing, and extending agent behavior.

### The Agent Stack

```
┌─────────────────────────────────────────────────────────────┐
│  AgentExecutor / LangGraph create_agent                      │
│  (orchestration: loop control, error handling, stopping)     │
├─────────────────────────────────────────────────────────────┤
│  Agent (reasoning core)                                      │
│  (parses LLM output → decides next action or final answer)   │
├─────────────────────────────────────────────────────────────┤
│  LLM (ChatAnthropic, ChatOpenAI, etc.)                       │
│  (generates text/structured output given prompt + history)    │
├─────────────────────────────────────────────────────────────┤
│  Tools (callable functions with schemas)                     │
│  (executed by orchestrator, results fed back to agent)       │
└─────────────────────────────────────────────────────────────┘
```

### Key Classes and Functions

| Abstraction | Import | Purpose |
|---|---|---|
| `AgentExecutor` | `langchain.agents` | Legacy orchestrator — runs the agent loop with stopping logic |
| `create_react_agent` | `langchain.agents` | Creates an agent that uses ReAct-style text parsing |
| `create_agent` | `langchain.agents` | Modern API — wraps LLM + tools into a LangGraph-based agent |
| `BaseTool` | `langchain_core.tools` | Base class for all tools |
| `@tool` | `langchain_core.tools` | Decorator for quick tool creation |
| `StructuredTool` | `langchain_core.tools` | Programmatic tool creation from function + schema |

### Two Eras of LangChain Agents

LangChain has two paradigms for agent orchestration:

**Legacy: `AgentExecutor`** — A while-loop that repeatedly calls the agent, executes tools, and appends observations. Simple but limited in control flow.

```python
from langchain.agents import AgentExecutor, create_react_agent

agent = create_react_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
result = executor.invoke({"input": "Find cheap sushi downtown"})
```

**Modern: `create_agent` (LangGraph-based)** — Uses a state machine (graph) for orchestration. More flexible: supports branching, parallel tool calls, human-in-the-loop, and streaming.

```python
from langchain.agents import create_agent

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a restaurant recommendation assistant.",
)
result = agent.invoke({"messages": [HumanMessage(content="Find cheap sushi")]})
```

The modern API is what our Restaurant Recommender uses (see `src/agent/react_agent.py`). The graph-based approach gives you:
- Native support for parallel tool calls (if the LLM emits multiple)
- Checkpoint-based state (resumable agents)
- Human-in-the-loop approval before tool execution
- Streaming of intermediate steps

## 2. Tool Definition Patterns

LangChain offers three patterns for defining tools, each suited to different scenarios.

### Pattern 1: The `@tool` Decorator

The simplest approach. LangChain infers the tool schema from type hints and docstring.

```python
from langchain_core.tools import tool

@tool
def location_search(location: str, radius_km: float = 5.0) -> str:
    """Search for restaurants near a specific location within a given radius.

    Args:
        location: The location or area to search near (e.g., "Downtown").
        radius_km: Search radius in kilometers (default: 5.0).
    """
    # Implementation...
    return f"Found restaurants near {location}"
```

**Schema auto-generation rules:**
- **Name**: function name (`location_search`)
- **Description**: first line of docstring
- **Parameters**: extracted from type annotations
- **Required vs optional**: inferred from default values
- **Argument descriptions**: parsed from `Args:` block in docstring

**When to use:** Quick prototyping, tools with simple input schemas, most production tools.

### Pattern 2: `BaseTool` Subclass

Full control over schema, validation, async execution, and error handling.

```python
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type


class PriceCompareInput(BaseModel):
    """Input schema for price comparison tool."""
    restaurant_names: list[str] = Field(
        description="List of restaurant names to compare"
    )
    include_ratings: bool = Field(
        default=True,
        description="Whether to include ratings in comparison"
    )


class PriceCompareTool(BaseTool):
    name: str = "price_compare"
    description: str = "Compare prices across multiple restaurants"
    args_schema: Type[BaseModel] = PriceCompareInput

    def _run(self, restaurant_names: list[str], include_ratings: bool = True) -> str:
        """Synchronous execution."""
        # Implementation...
        return "Price comparison results"

    async def _arun(self, restaurant_names: list[str], include_ratings: bool = True) -> str:
        """Async execution (for async agent loops)."""
        return self._run(restaurant_names, include_ratings)
```

**When to use:**
- You need a custom Pydantic input schema with complex validation
- You want separate sync/async implementations
- You need to maintain state in the tool instance
- You want to override error handling (`handle_tool_error`)

### Pattern 3: `StructuredTool.from_function`

Programmatic tool creation without a class or decorator. Useful when generating tools dynamically.

```python
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


class CuisineFilterInput(BaseModel):
    cuisine_type: str = Field(description="Cuisine category to filter by")
    preferences: str = Field(default="", description="Dietary preferences")


def filter_by_cuisine(cuisine_type: str, preferences: str = "") -> str:
    """Filter restaurants by cuisine type."""
    # Implementation...
    return f"Filtered results for {cuisine_type}"


cuisine_tool = StructuredTool.from_function(
    func=filter_by_cuisine,
    name="cuisine_filter",
    description="Filter restaurants by cuisine type with optional dietary preferences",
    args_schema=CuisineFilterInput,
    return_direct=False,  # If True, the tool output becomes the final answer
)
```

**When to use:**
- Wrapping existing functions that you can't decorate (third-party code)
- Generating tools dynamically from configuration/database
- When you want an explicit Pydantic schema separate from the function

### Pattern Comparison

| Feature | `@tool` | `BaseTool` | `StructuredTool.from_function` |
|---|---|---|---|
| Lines of code | Low | High | Medium |
| Schema control | Inferred | Full (Pydantic model) | Explicit (Pydantic model) |
| Async support | Via `@tool(async)` | `_arun` method | `coroutine` param |
| State/instance vars | No | Yes | No |
| Dynamic creation | No | No | Yes |
| Error handling | Default | Override `handle_tool_error` | `handle_tool_error` param |

### Tool Description Best Practices

The tool description is the primary signal the LLM uses to decide when to call a tool. Write descriptions that:

1. **State what the tool does** in one clear sentence
2. **Specify when to use it** (if ambiguous with other tools)
3. **Describe expected inputs** with examples
4. **Clarify what it returns** so the agent knows what to expect

```python
# BAD: Vague description
@tool
def search(query: str) -> str:
    """Search for things."""

# GOOD: Specific, actionable description
@tool
def location_search(location: str, radius_km: float = 5.0) -> str:
    """Search for restaurants near a specific location within a given radius.

    Use this tool when the user mentions a neighborhood, area, or address.
    Returns a list of restaurants with names, cuisines, ratings, and prices.
    """
```

## 3. AgentExecutor Configuration

### Legacy AgentExecutor Parameters

The `AgentExecutor` wraps the reasoning loop with operational controls:

```python
from langchain.agents import AgentExecutor, create_react_agent

agent = create_react_agent(llm, tools, react_prompt)

executor = AgentExecutor(
    agent=agent,
    tools=tools,

    # --- Iteration Control ---
    max_iterations=5,             # Hard cap on Thought→Action→Observation loops
    max_execution_time=30.0,      # Wall-clock timeout in seconds
    early_stopping_method="generate",  # "force" or "generate"

    # --- Observability ---
    verbose=True,                 # Print each step to stdout
    return_intermediate_steps=True,  # Include steps in output dict

    # --- Error Handling ---
    handle_parsing_errors=True,   # Recover from malformed LLM output
    # Can also be a string: handle_parsing_errors="Please output valid JSON"
    # Or a callable: handle_parsing_errors=my_error_handler

    # --- Tool Behavior ---
    trim_intermediate_steps=None,  # Function to trim history if context gets too long
)
```

#### `max_iterations`

Prevents runaway loops. When hit:
- `early_stopping_method="force"` — returns the last observation as-is
- `early_stopping_method="generate"` — prompts the LLM one more time: "Given what you've found so far, provide a final answer"

Rule of thumb: set to 3–5 for focused tasks, 8–10 for complex multi-step tasks.

#### `return_intermediate_steps`

When `True`, the output dict includes:
```python
{
    "output": "Final answer text",
    "intermediate_steps": [
        (AgentAction(tool="location_search", tool_input={...}, log="Thought: ..."), "observation text"),
        (AgentAction(tool="price_compare", tool_input={...}, log="Thought: ..."), "observation text"),
    ]
}
```

Essential for debugging, tracing (LangSmith), and showing reasoning to users.

#### `verbose`

Prints the full Thought/Action/Observation trace to stdout. Useful in development, disable in production (use LangSmith tracing instead).

### Modern `create_agent` Configuration

The modern API uses LangGraph's `recursion_limit` instead of `max_iterations`:

```python
from langchain.agents import create_agent

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a restaurant assistant.",
)

# recursion_limit controls max graph steps (each tool call = ~2 steps)
result = agent.invoke(
    {"messages": [HumanMessage(content="Find sushi downtown")]},
    config={"recursion_limit": 11},  # ~5 tool calls max
)
```

The relationship: `recursion_limit ≈ (max_tool_calls × 2) + 1`

Each tool invocation requires two graph steps:
1. LLM generates tool call(s)
2. Tool(s) execute and results are added to messages

## 4. How Tools Interact with the RAG Pipeline

In the Restaurant Recommender, tools are the bridge between the agent's reasoning and the vector database. The interaction flow:

```
User: "Find Italian restaurants near downtown under $30"
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│ Agent Reasoning (LLM)                                    │
│                                                          │
│ Thought: Need to search by location first, then filter   │
│ Action: location_search("Downtown")                      │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│ location_search Tool                                     │
│                                                          │
│ → Calls RetrievalPipeline.retrieve(                      │
│       query="restaurants near Downtown",                 │
│       filters={"location": "Downtown"}                   │
│   )                                                      │
│ → Pipeline embeds query, searches Chroma, applies filter │
│ → Returns matching Documents with metadata               │
│ → Tool formats results into readable string              │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│ Agent Reasoning (continues with observation)             │
│                                                          │
│ Observation: "Found: Bella Italia (Italian, $$), ..."    │
│ Thought: Now filter by cuisine to confirm Italian ones   │
│ Action: cuisine_filter("Italian")                        │
└─────────────────────────────────────────────────────────┘
```

### Tool → RAG Pipeline Architecture

Each tool in our project follows the same pattern:

```python
@tool
def some_tool(params) -> str:
    # 1. Get the shared pipeline instance
    pipeline = get_pipeline()

    # 2. Construct a semantic query from the parameters
    query = f"relevant query text from {params}"

    # 3. Retrieve from vector DB with metadata filters
    results = pipeline.retrieve(query=query, k=5, filters={...})

    # 4. Format results into a string the LLM can reason about
    return format_results(results)
```

### Why Tools Wrap the Pipeline (Instead of Giving the Agent Direct DB Access)

1. **Abstraction** — The agent doesn't need to know about embeddings or vector search mechanics
2. **Schema enforcement** — Tools validate inputs via type annotations before querying
3. **Formatting** — Tools convert raw Document objects into LLM-friendly text
4. **Filtering logic** — Each tool applies domain-specific metadata filters
5. **Caching opportunity** — Tools can cache frequent queries without agent awareness

### Tool Composition: Simple vs. Complex

**Simple tools** (location_search, cuisine_filter, price_compare): Pure retrieval — query the vector DB, format results, return.

**Complex tools** (review_summary): Chain retrieval with an LLM call — retrieve review documents, then use Claude to generate a summary. This is a mini-chain inside a tool:

```python
@tool
def review_summary(restaurant_name: str) -> str:
    # Step 1: Retrieve review documents from vector DB
    results = pipeline.retrieve(query=f"reviews for {restaurant_name}", k=3)

    # Step 2: Use LLM to summarize retrieved content
    reviews_text = "\n".join(doc.page_content for doc in results)
    summary = llm.invoke(f"Summarize these reviews:\n{reviews_text}")
    return summary.content
```

This pattern — tool as a sub-chain — is powerful for tasks requiring both retrieval and generation.

## 5. Advanced Patterns

### Dynamic Tool Selection

Not all tools need to be available for every query. You can dynamically select tools based on the query:

```python
def select_tools(query: str, all_tools: list) -> list:
    """Select relevant tools based on query analysis."""
    query_lower = query.lower()
    selected = []

    if any(word in query_lower for word in ["near", "location", "area", "downtown"]):
        selected.append(next(t for t in all_tools if t.name == "location_search"))
    if any(word in query_lower for word in ["cuisine", "food type", "italian", "japanese"]):
        selected.append(next(t for t in all_tools if t.name == "cuisine_filter"))
    # ... etc

    return selected or all_tools  # Fall back to all tools if no match
```

### Tool Error Handling

Tools can fail. Handle this gracefully:

```python
from langchain_core.tools import tool, ToolException

@tool(handle_tool_error=True)
def location_search(location: str) -> str:
    """Search for restaurants near a location."""
    try:
        results = pipeline.retrieve(query=location)
        if not results:
            raise ToolException(f"No restaurants found near '{location}'. Try a different area.")
        return format_results(results)
    except ConnectionError:
        raise ToolException("Database temporarily unavailable. Please try again.")
```

When `handle_tool_error=True`, the exception message is returned to the agent as the observation, allowing it to recover (try a different tool or rephrase).

### Parallel Tool Calls

Modern LLMs (Claude, GPT-4) can emit multiple tool calls in a single response. The LangGraph-based agent handles this natively:

```
LLM Output:
  tool_call_1: location_search("Downtown")
  tool_call_2: cuisine_filter("Italian")

→ Both execute in parallel
→ Both observations added to message history
→ LLM continues reasoning with both results
```

This reduces latency for independent queries. The agent learns to batch independent tool calls when the system prompt encourages it.

### Return Direct

Setting `return_direct=True` on a tool means its output becomes the final answer without further LLM processing:

```python
@tool(return_direct=True)
def restaurant_details(name: str) -> str:
    """Get complete details for a restaurant. Returns formatted info directly."""
    # Output goes straight to user without LLM post-processing
    return detailed_info
```

Use sparingly — it skips the agent's ability to synthesize or combine information from multiple tools.

---

## Summary

| Concept | Key Takeaway |
|---|---|
| Agent Stack | Orchestrator → Agent → LLM → Tools (each layer has its role) |
| `@tool` decorator | Fastest path to a working tool — schema from type hints + docstring |
| `BaseTool` subclass | Full control — custom schemas, state, async, error handling |
| `StructuredTool.from_function` | Programmatic/dynamic creation without classes |
| `AgentExecutor` | Legacy loop controller — `max_iterations`, `verbose`, `return_intermediate_steps` |
| `create_agent` | Modern graph-based — `recursion_limit`, parallel tool calls, streaming |
| Tools ↔ RAG | Tools abstract the vector DB — query, filter, format, return to agent |
| Error handling | `ToolException` + `handle_tool_error` for graceful recovery |
| Description quality | The #1 factor in whether the agent picks the right tool |

## References

- LangChain Tools Documentation: https://python.langchain.com/docs/how_to/#tools
- LangChain Agents How-To: https://python.langchain.com/docs/how_to/#agents
- LangGraph Agent Docs: https://langchain-ai.github.io/langgraph/
- Anthropic Function Calling: https://docs.anthropic.com/en/docs/build-with-claude/tool-use
