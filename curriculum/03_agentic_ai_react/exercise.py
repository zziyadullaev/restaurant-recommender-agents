"""
Agentic AI & ReAct Pattern — Hands-On Exercise
=================================================

This exercise builds a LangChain agent with multiple tools, demonstrating:
1. Defining tools with the @tool decorator and structured schemas
2. Wiring tools into a ReAct agent using create_react_agent
3. Running the agent and inspecting explicit reasoning traces
4. Understanding how the agent selects tools based on the query
5. Connecting to the project's own src/agent/ implementation

Prerequisites:
    pip install langchain langchain-anthropic langchain-core langgraph

    Environment variables (set in .env or export):
        ANTHROPIC_API_KEY=your-key-here

Run:
    python -m curriculum.03_agentic_ai_react.exercise
"""

import os
import sys
from typing import List

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.prebuilt import create_react_agent


# ---------------------------------------------------------------------------
# Section 1: Defining Tools with the @tool Decorator
# ---------------------------------------------------------------------------

# Tools are the agent's interface to the world. Each tool is a function with:
# - A clear, descriptive docstring (the LLM uses this to decide when to call it)
# - Type-annotated parameters (generates the JSON schema the LLM fills in)
# - A string return value (fed back to the LLM as an observation)


# In-memory restaurant database for this exercise.
# Production code uses ChromaDB (see src/rag/pipeline.py).
RESTAURANT_DB = [
    {
        "name": "Bella Italia",
        "cuisine": "Italian",
        "location": "Downtown",
        "price_level": 3,
        "rating": 4.5,
        "reviews": [
            "Incredible homemade pasta, the carbonara is a must-try.",
            "Cozy atmosphere, attentive service, slightly pricey wine list.",
            "Best tiramisu in the city, period.",
        ],
    },
    {
        "name": "Sakura House",
        "cuisine": "Japanese",
        "location": "Midtown",
        "price_level": 4,
        "rating": 4.8,
        "reviews": [
            "Omakase experience was transcendent — 12 courses, each perfect.",
            "Fresh fish flown in daily from Tsukiji. Worth every penny.",
            "Intimate seating, expect a 2-week reservation wait.",
        ],
    },
    {
        "name": "Taco Loco",
        "cuisine": "Mexican",
        "location": "East Side",
        "price_level": 1,
        "rating": 4.2,
        "reviews": [
            "Authentic street tacos, the al pastor is unreal.",
            "Cash only, no frills, but the salsa verde is addictive.",
            "Best bang for your buck — $3 tacos that taste like Mexico City.",
        ],
    },
    {
        "name": "Le Petit Bistro",
        "cuisine": "French",
        "location": "Downtown",
        "price_level": 4,
        "rating": 4.7,
        "reviews": [
            "Duck confit melts in your mouth. Classic French done right.",
            "Romantic ambiance with candlelit tables and live jazz on Fridays.",
            "Expensive but justified — Michelin-quality without the pretension.",
        ],
    },
    {
        "name": "Spice Route",
        "cuisine": "Indian",
        "location": "Uptown",
        "price_level": 2,
        "rating": 4.3,
        "reviews": [
            "Authentic North Indian curries with real tandoor oven naan.",
            "Spice levels are no joke — ask for medium unless you're brave.",
            "Great lunch buffet at $15, generous portions.",
        ],
    },
]


@tool
def location_search(location: str) -> str:
    """Search for restaurants near a specific location.

    Args:
        location: The area or neighborhood to search in (e.g., "Downtown", "Midtown").
    """
    matches = [r for r in RESTAURANT_DB if r["location"].lower() == location.lower()]
    if not matches:
        return f"No restaurants found near {location}."

    lines = [f"Restaurants near {location}:"]
    for r in matches:
        price = "$" * r["price_level"]
        lines.append(f"- {r['name']} ({r['cuisine']}) — Rating: {r['rating']}/5, Price: {price}")
    return "\n".join(lines)


@tool
def cuisine_filter(cuisine_type: str) -> str:
    """Filter restaurants by cuisine type.

    Args:
        cuisine_type: The cuisine category (e.g., "Italian", "Japanese", "Mexican").
    """
    matches = [r for r in RESTAURANT_DB if r["cuisine"].lower() == cuisine_type.lower()]
    if not matches:
        return f"No {cuisine_type} restaurants found."

    lines = [f"{cuisine_type} restaurants:"]
    for r in matches:
        price = "$" * r["price_level"]
        lines.append(f"- {r['name']} in {r['location']} — Rating: {r['rating']}/5, Price: {price}")
    return "\n".join(lines)


@tool
def review_summary(restaurant_name: str) -> str:
    """Get a summary of customer reviews for a specific restaurant.

    Args:
        restaurant_name: Exact name of the restaurant to look up reviews for.
    """
    restaurant = next(
        (r for r in RESTAURANT_DB if r["name"].lower() == restaurant_name.lower()),
        None,
    )
    if not restaurant:
        return f"No reviews found for '{restaurant_name}'."

    reviews = restaurant["reviews"]
    return (
        f"Reviews for {restaurant['name']} ({len(reviews)} reviews, "
        f"avg rating: {restaurant['rating']}/5):\n"
        + "\n".join(f"  • {review}" for review in reviews)
    )


@tool
def price_compare(restaurant_names: str) -> str:
    """Compare prices across multiple restaurants, ranked cheapest to most expensive.

    Args:
        restaurant_names: Comma-separated list of restaurant names to compare.
    """
    names = [n.strip() for n in restaurant_names.split(",")]
    found = []
    for name in names:
        match = next((r for r in RESTAURANT_DB if r["name"].lower() == name.lower()), None)
        if match:
            found.append(match)
        else:
            found.append({"name": name, "price_level": None, "rating": None})

    # Sort by price (cheapest first)
    found.sort(key=lambda r: r["price_level"] if r["price_level"] is not None else 99)

    lines = ["Price comparison (cheapest → most expensive):"]
    for r in found:
        if r["price_level"] is not None:
            price = "$" * r["price_level"]
            lines.append(f"  {r['name']}: {price} (level {r['price_level']}/4) — Rating: {r['rating']}/5")
        else:
            lines.append(f"  {r['name']}: price info not available")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Section 2: Creating the ReAct Agent
# ---------------------------------------------------------------------------

def create_agent_with_tools(verbose: bool = True) -> object:
    """Build a ReAct agent using ChatAnthropic (Claude) with our restaurant tools.

    This mirrors the project's production implementation in:
        src/agent/react_agent.py → RestaurantAgent class

    The production version uses:
        from langgraph.prebuilt import create_react_agent
        from langchain_anthropic import ChatAnthropic

    Key configuration choices:
    - model: Claude (via langchain_anthropic) — strong reasoning and tool-use
    - recursion_limit: caps the Thought→Action→Observation loops to prevent runaway costs
    - system prompt: instructs the LLM to reason step-by-step before acting
    """
    # Initialize the LLM — ChatAnthropic wraps the Anthropic Messages API
    # with LangChain's BaseLanguageModel interface
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("⚠️  ANTHROPIC_API_KEY not set. Agent calls will fail.")
        print("   Set it in your .env file or: export ANTHROPIC_API_KEY=your-key")
        print()

    llm = ChatAnthropic(
        model="claude-sonnet-4-20250514",
        temperature=0.3,  # Lower temp for more deterministic tool selection
        anthropic_api_key=api_key,
    )

    # Collect all tools — the agent can call any of these
    tools = [location_search, cuisine_filter, review_summary, price_compare]

    # System prompt guiding ReAct-style behavior.
    # The LLM is instructed to reason about what information is needed,
    # then select tools to gather that information, then synthesize.
    system_prompt = (
        "You are a restaurant recommendation assistant. "
        "Think step by step about what information the user needs. "
        "Use the available tools to gather data — search by location, "
        "filter by cuisine, read reviews, or compare prices. "
        "After gathering enough information, provide a clear recommendation "
        "with your reasoning."
    )

    # create_react_agent from langgraph.prebuilt builds a graph that:
    # 1. Sends the user message + system prompt to the LLM
    # 2. If the LLM emits tool_calls → executes them and feeds observations back
    # 3. Loops until the LLM produces a final text response (no tool_calls)
    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=system_prompt,
    )

    return agent


# ---------------------------------------------------------------------------
# Section 3: Running the Agent & Extracting Reasoning Traces
# ---------------------------------------------------------------------------

def extract_reasoning_trace(messages: list) -> List[dict]:
    """Parse the message history to extract the ReAct reasoning trace.

    The agent's message history follows this pattern:
        HumanMessage → AIMessage(tool_calls=[...]) → ToolMessage → AIMessage → ...

    Each AIMessage with tool_calls represents a reasoning step:
    - The AIMessage.content contains the "Thought" (why this tool was chosen)
    - The tool_call contains the "Action" (which tool) and "Action Input" (arguments)
    - The subsequent ToolMessage contains the "Observation" (tool result)

    This function extracts these into a structured trace identical to what
    src/agent/react_agent.py → RestaurantAgent._extract_reasoning_steps() produces.
    """
    steps = []
    for i, msg in enumerate(messages):
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tool_call in msg.tool_calls:
                # Find the matching ToolMessage (observation)
                observation = ""
                for subsequent in messages[i + 1:]:
                    if (
                        isinstance(subsequent, ToolMessage)
                        and subsequent.tool_call_id == tool_call["id"]
                    ):
                        observation = subsequent.content
                        break

                steps.append({
                    "thought": msg.content or "(implicit reasoning)",
                    "tool": tool_call["name"],
                    "tool_input": tool_call["args"],
                    "observation": observation,
                })
    return steps


def get_final_answer(messages: list) -> str:
    """Extract the final text answer from the message history.

    The final answer is the last AIMessage that has NO tool_calls —
    meaning the agent decided it has enough information to respond.
    """
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            return msg.content
    return "(No final answer produced)"


def run_agent_with_trace(agent, query: str) -> dict:
    """Invoke the agent and return structured results with reasoning trace.

    This demonstrates the ReAct loop:
        Query → Thought → Action → Observation → ... → Final Answer

    The explicit reasoning traces (Thoughts) before each tool invocation
    are what distinguish ReAct from blind tool-calling.
    """
    print(f"\n{'─' * 70}")
    print(f"  USER QUERY: {query}")
    print(f"{'─' * 70}")

    # Invoke the agent graph
    result = agent.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"recursion_limit": 15},  # Max 7 tool calls (each needs 2 steps)
    )

    messages = result.get("messages", [])
    trace = extract_reasoning_trace(messages)
    answer = get_final_answer(messages)

    # Display the ReAct trace
    print(f"\n  📋 REASONING TRACE ({len(trace)} tool invocations):\n")
    for i, step in enumerate(trace, 1):
        print(f"  ┌─ Step {i}")
        thought = step["thought"]
        if thought and thought != "(implicit reasoning)":
            # Truncate long thoughts for display
            display_thought = thought[:200] + "..." if len(thought) > 200 else thought
            print(f"  │ 💭 Thought: {display_thought}")
        print(f"  │ 🔧 Action:  {step['tool']}({step['tool_input']})")
        obs_preview = step["observation"][:150] + "..." if len(step["observation"]) > 150 else step["observation"]
        print(f"  │ 👁️ Observation: {obs_preview}")
        print(f"  └{'─' * 50}")

    print(f"\n  ✅ FINAL ANSWER:")
    # Wrap long answers
    for line in answer.split("\n"):
        print(f"     {line}")

    return {
        "query": query,
        "answer": answer,
        "reasoning_steps": trace,
        "total_tool_calls": len(trace),
    }


# ---------------------------------------------------------------------------
# Section 4: Demonstrating Multi-Tool Reasoning Chains
# ---------------------------------------------------------------------------

def demonstrate_multi_tool_reasoning(agent):
    """Run queries that require the agent to chain multiple tools.

    These queries are designed to force multi-step reasoning:
    - Query 1: Location + reviews → requires location_search then review_summary
    - Query 2: Cuisine + price → requires cuisine_filter then price_compare
    - Query 3: Complex multi-constraint → may use 3+ tools
    """
    print("\n" + "=" * 70)
    print("SECTION 4: Multi-Tool Reasoning Chains")
    print("=" * 70)
    print("\nThese queries require the agent to reason about WHICH tools to use")
    print("and in WHAT ORDER — demonstrating the ReAct pattern in action.\n")

    queries = [
        # Forces: location_search → review_summary
        "What's the best-reviewed restaurant downtown?",
        # Forces: cuisine_filter → price_compare
        "Compare prices of Japanese and French restaurants",
        # Complex: may use location_search, cuisine_filter, price_compare
        "I want affordable food in Downtown or East Side — what are my options?",
    ]

    results = []
    for query in queries:
        result = run_agent_with_trace(agent, query)
        results.append(result)

    # Summary statistics
    print("\n" + "=" * 70)
    print("TRACE SUMMARY")
    print("=" * 70)
    for r in results:
        tools_used = [s["tool"] for s in r["reasoning_steps"]]
        print(f"\n  Query: '{r['query'][:50]}...'")
        print(f"  Tools used: {' → '.join(tools_used)}")
        print(f"  Total tool calls: {r['total_tool_calls']}")

    return results


# ---------------------------------------------------------------------------
# Section 5: Connecting to the Production Agent (src/agent/)
# ---------------------------------------------------------------------------

def explain_production_architecture():
    """Walk through how this exercise maps to the production implementation.

    No execution here — this is a guided reading of the project's src/agent/ code.
    """
    print("\n" + "=" * 70)
    print("SECTION 5: Production Architecture (src/agent/)")
    print("=" * 70)

    print("""
    This exercise simplified the agent for learning. Here's how the production
    code in src/agent/ differs and extends what you've seen:

    ┌─────────────────────────────────────────────────────────────────────┐
    │  EXERCISE (this file)          →  PRODUCTION (src/agent/)           │
    ├─────────────────────────────────────────────────────────────────────┤
    │  In-memory RESTAURANT_DB       →  ChromaDB vector store             │
    │  Simple string matching         →  Embedding similarity search      │
    │  @tool with static data         →  @tool backed by RAG pipeline     │
    │  print() for traces             →  LangSmith tracing (automatic)    │
    │  No guardrails                  →  Input/output guardrails layer     │
    │  Direct agent.invoke()          →  FastAPI endpoint orchestration    │
    └─────────────────────────────────────────────────────────────────────┘

    Production files to review:

    src/agent/react_agent.py
    ├── RestaurantAgent class
    │   ├── __init__: builds ChatAnthropic + create_react_agent
    │   ├── invoke(): runs agent, extracts reasoning steps
    │   ├── _extract_reasoning_steps(): same logic as our extract_reasoning_trace()
    │   └── _extract_final_answer(): same logic as our get_final_answer()
    └── create_restaurant_agent(): factory function wiring all tools

    src/agent/tools/
    ├── location_search.py  — uses RetrievalPipeline with metadata filters
    ├── cuisine_filter.py   — vector search + cuisine metadata filter
    ├── review_summary.py   — retrieves reviews, then uses Claude to summarize
    └── price_compare.py    — retrieves price metadata, sorts, formats

    Key architectural decisions in production:
    1. Tools use the RAG pipeline (src/rag/pipeline.py) for retrieval
    2. review_summary makes a NESTED LLM call (tool calls LLM for summarization)
    3. LangSmith tracing captures the full message history automatically
    4. The agent is wrapped behind guardrails before the API serves it

    To see the production agent in action:
        from src.agent.react_agent import create_restaurant_agent
        from src.config import Settings

        settings = Settings()  # loads from .env
        agent = create_restaurant_agent(settings)
        result = agent.invoke("Best sushi downtown?")
        print(result["reasoning_steps"])  # same structure as our trace
    """)


# ---------------------------------------------------------------------------
# Section 6: Analyzing Agent Behavior Patterns
# ---------------------------------------------------------------------------

def analyze_agent_behavior(results: List[dict]):
    """Analyze the agent's tool-use patterns across multiple queries.

    This section examines:
    - Which tools the agent prefers for different query types
    - How many reasoning steps different query complexities require
    - Whether the agent's tool ordering is logical
    """
    print("\n" + "=" * 70)
    print("SECTION 6: Agent Behavior Analysis")
    print("=" * 70)

    # Tool usage frequency
    tool_counts = {}
    for result in results:
        for step in result["reasoning_steps"]:
            tool_name = step["tool"]
            tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1

    print("\n  Tool Usage Frequency:")
    for tool_name, count in sorted(tool_counts.items(), key=lambda x: -x[1]):
        bar = "█" * count
        print(f"    {tool_name:<20} {bar} ({count})")

    # Reasoning depth
    print("\n  Reasoning Depth (tool calls per query):")
    depths = [r["total_tool_calls"] for r in results]
    print(f"    Min: {min(depths)}, Max: {max(depths)}, Avg: {sum(depths)/len(depths):.1f}")

    # Tool chaining patterns
    print("\n  Tool Chaining Patterns Observed:")
    for result in results:
        tools = [s["tool"] for s in result["reasoning_steps"]]
        if len(tools) > 1:
            chain = " → ".join(tools)
            print(f"    {chain}")

    print("""
    Key observations about ReAct agent behavior:
    • The agent reasons about WHAT information it needs before selecting a tool
    • Multi-step queries naturally produce longer reasoning chains
    • The agent can decide to call the same tool multiple times with different inputs
    • Tool ordering reflects logical information dependencies
    • The "Thought" content shows WHY a tool was selected (traceability)
    """)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run all exercise sections.

    Sections 1-2 are structural (no API calls).
    Sections 3-4 require ANTHROPIC_API_KEY to run the agent.
    Sections 5-6 are explanatory analysis.
    """
    print("\n🤖 Agentic AI & ReAct Pattern — Exercise\n")
    print("This exercise builds a LangChain agent with tools and demonstrates")
    print("the ReAct pattern through explicit reasoning traces.\n")

    # --- Section 1: Tool Definitions ---
    print("=" * 70)
    print("SECTION 1: Tool Definitions")
    print("=" * 70)
    print("""
    Four tools have been defined above using the @tool decorator:
      • location_search(location) — find restaurants in a neighborhood
      • cuisine_filter(cuisine_type) — filter by cuisine category
      • review_summary(restaurant_name) — get customer reviews
      • price_compare(restaurant_names) — compare prices across restaurants

    Each tool has:
      - Type-annotated parameters → auto-generates JSON schema for the LLM
      - Descriptive docstring → the LLM reads this to decide when to use the tool
      - String return type → observation fed back into the reasoning loop
    """)

    # Show tool schemas the LLM sees
    print("  Tool schemas (what the LLM receives):\n")
    tools = [location_search, cuisine_filter, review_summary, price_compare]
    for t in tools:
        print(f"    {t.name}: {t.description}")
        print(f"      args: {t.args}")
        print()

    # --- Section 2: Agent Creation ---
    print("=" * 70)
    print("SECTION 2: Creating the ReAct Agent")
    print("=" * 70)
    print("""
    The agent is built with:
      • LLM: ChatAnthropic (Claude) — strong reasoning + native tool_use support
      • Framework: langgraph.prebuilt.create_react_agent
      • Loop: LLM reasons → emits tool_call → runtime executes → feeds back → repeat

    create_react_agent builds a state graph:
      ┌──────────┐    tool_calls    ┌────────────┐
      │   LLM    │ ───────────────→ │   Tools    │
      │  (Think) │ ←─────────────── │  (Execute) │
      └──────────┘   observations   └────────────┘
           │
           │ no tool_calls (Final Answer)
           ▼
      ┌──────────┐
      │   END    │
      └──────────┘
    """)

    # Check for API key before proceeding to live sections
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        print("\n  ⚠️  ANTHROPIC_API_KEY not found in environment.")
        print("  Sections 3-4 require a valid API key to run the agent.")
        print("  Set it: export ANTHROPIC_API_KEY=your-key-here")
        print("\n  Skipping to Section 5 (architecture walkthrough)...\n")
        explain_production_architecture()
        print("\n" + "=" * 70)
        print("EXERCISE COMPLETE (partial — set ANTHROPIC_API_KEY for full run)")
        print("=" * 70)
        return

    # --- Section 3: Running the Agent ---
    print("\n" + "=" * 70)
    print("SECTION 3: Running the Agent with Reasoning Traces")
    print("=" * 70)
    print("\n  Running a single query to demonstrate the full ReAct loop...")

    agent = create_agent_with_tools()

    # Simple query to demonstrate the basic loop
    single_result = run_agent_with_trace(
        agent, "Find me a good Japanese restaurant and tell me about the reviews"
    )

    # --- Section 4: Multi-Tool Chains ---
    results = demonstrate_multi_tool_reasoning(agent)
    results.insert(0, single_result)

    # --- Section 5: Production Architecture ---
    explain_production_architecture()

    # --- Section 6: Behavior Analysis ---
    analyze_agent_behavior(results)

    print("\n" + "=" * 70)
    print("EXERCISE COMPLETE")
    print("=" * 70)
    print("""
    Key takeaways:
    1. The ReAct pattern makes agent reasoning EXPLICIT and debuggable
    2. Tool descriptions are critical — the LLM uses them to select tools
    3. The reasoning trace (Thought → Action → Observation) prevents blind tool-calling
    4. Multi-step queries naturally decompose into tool chains
    5. Production agents add RAG retrieval, guardrails, and observability on top

    Next steps:
    • Review src/agent/react_agent.py to see the production implementation
    • Add a new tool (e.g., hours_of_operation) and observe how the agent adapts
    • Enable LangSmith tracing to visualize the full execution graph
    • Try queries that the agent CANNOT answer — observe its fallback behavior
    • Move to Module 04 (LangChain Agents & Tools) for deeper tool patterns
    """)


if __name__ == "__main__":
    main()
