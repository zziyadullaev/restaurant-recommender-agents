# Module 3: Agentic AI Systems and the ReAct Pattern

## 1. What Are AI Agents?

An AI agent is an autonomous system that perceives its environment, reasons about what to do, and takes actions to achieve a goal. Unlike a simple LLM call (prompt → response), an agent operates in a loop:

```
Observe → Reason → Act → Observe → Reason → Act → ... → Done
```

The key distinction from a static chain:

| Static Chain | Agent |
|---|---|
| Fixed sequence of steps | Dynamic step selection |
| Predetermined tool order | Tool choice based on reasoning |
| Single LLM call (or fixed N) | Variable number of LLM calls |
| No feedback loop | Observation feeds back into reasoning |

An agent has three core capabilities:

1. **Perception** — ingesting information from the environment (tool outputs, user input, memory)
2. **Reasoning** — deciding what to do next based on the current state and goal
3. **Action** — executing a tool call, retrieving data, or producing a final answer

The LLM serves as the reasoning engine. Tools extend the agent's ability to interact with the world beyond text generation.

## 2. Agent Architectures

### Single Agent

One LLM instance with access to a set of tools. It reasons, picks tools, observes results, and loops until it has enough information to answer.

```
User Query → [LLM + Tools] → Response
                  ↕
             Tool Outputs
```

Best for: well-scoped tasks where one reasoning thread suffices. This is what most LangChain agents are.

### Multi-Agent (Collaborative)

Multiple specialized agents that communicate. Each agent has its own tools and prompt. A router or orchestrator dispatches subtasks.

```
User Query → Router Agent
                ├── Research Agent (search tools)
                ├── Analysis Agent (computation tools)
                └── Writing Agent (formatting tools)
             → Merged Response
```

Best for: complex workflows requiring different expertise domains. Frameworks: LangGraph, CrewAI, AutoGen.

### Hierarchical (Manager–Worker)

A manager agent decomposes a task into subtasks and delegates to worker agents. Workers report back, and the manager synthesizes.

```
Manager Agent
   ├── Worker 1: "Find Italian restaurants downtown"
   ├── Worker 2: "Compare prices for top 3"
   └── Worker 3: "Summarize reviews"
   → Manager synthesizes final recommendation
```

Best for: tasks that decompose cleanly into parallel subtasks with a clear aggregation step.

## 3. Tool-Use Patterns

Tools give agents grounding — the ability to access real data instead of hallucinating. Three patterns for tool integration:

### Function Calling (Structured Output)

Modern LLMs support native function calling. You define a tool schema (name, description, parameters with types), and the LLM outputs a structured JSON object selecting a tool and filling its arguments.

```python
# Tool schema (what the LLM sees)
{
    "name": "location_search",
    "description": "Search for restaurants near a specific location.",
    "parameters": {
        "type": "object",
        "properties": {
            "location": {"type": "string", "description": "Area to search"},
            "radius_km": {"type": "number", "description": "Search radius"}
        },
        "required": ["location"]
    }
}
```

The LLM doesn't execute the tool — it emits a structured request. Your runtime parses it, calls the actual function, and feeds the result back.

### Tool Schemas and the @tool Decorator

LangChain abstracts tool definition with decorators that auto-generate schemas from type hints and docstrings:

```python
from langchain_core.tools import tool

@tool
def cuisine_filter(cuisine_type: str, preferences: str = "") -> str:
    """Filter restaurants by cuisine type with optional dietary preferences.

    Args:
        cuisine_type: The cuisine category (e.g., "Italian", "Japanese").
        preferences: Optional dietary filters (e.g., "vegetarian").
    """
    # Implementation...
```

The decorator extracts:
- **Name** from the function name
- **Description** from the docstring (first line)
- **Parameters** from type annotations and `Args:` section
- **Required vs optional** from default values

### Tool Selection Strategy

The agent decides which tool to use based on:
1. The tool's description (semantic match to the current need)
2. The parameter schema (does the agent have the right inputs?)
3. Previous observations (has this tool already been tried?)

A well-written tool description is critical. The LLM uses it as the primary signal for selection.

## 4. The ReAct Pattern (Reasoning + Acting)

ReAct (Yao et al., 2022) interleaves reasoning traces with actions. Instead of the LLM silently deciding what tool to call, it explicitly generates a thought explaining its rationale.

### The Loop

```
Thought: I need to find Italian restaurants near downtown.
Action: location_search
Action Input: {"location": "Downtown"}
Observation: Found 3 restaurants: Bella Italia, Trattoria Roma, Pasta House

Thought: Now I should check their price levels to find affordable options.
Action: price_compare
Action Input: {"restaurant_names": ["Bella Italia", "Trattoria Roma", "Pasta House"]}
Observation: Bella Italia: $$, Trattoria Roma: $$$, Pasta House: $

Thought: Pasta House is the most affordable. Let me get review details.
Action: review_summary
Action Input: {"restaurant_name": "Pasta House"}
Observation: Customers love the homemade pasta. Average wait: 15 min. 4.2/5 rating.

Thought: I have enough information to make a recommendation.
Final Answer: I recommend Pasta House — affordable Italian food downtown with great reviews (4.2/5).
```

### Why ReAct Works

1. **Grounding** — Actions retrieve real data, preventing hallucination
2. **Traceability** — Thoughts expose the reasoning chain for debugging
3. **Composability** — The loop naturally chains multiple tool calls
4. **Self-correction** — If an observation is unexpected, the next thought can adjust

### The Prompt Template

The ReAct prompt forces the LLM into a structured output format:

```
You have access to the following tools:
{tools}

Use the following format:
Thought: reason about what to do next
Action: the tool to use, one of [{tool_names}]
Action Input: the input to the action
Observation: the result (filled by the system)
... (repeat as needed)
Thought: I now have enough information
Final Answer: the final response
```

The system parses the LLM output, extracts the Action/Action Input, executes the tool, appends the Observation, and re-prompts the LLM with the full trace so far.

## 5. Reasoning Loops and When to Stop

An agent loop needs termination conditions. Without them, you get infinite loops or excessive API costs.

### Stopping Conditions

| Condition | Mechanism |
|---|---|
| Final Answer produced | LLM outputs "Final Answer:" prefix |
| Max iterations reached | Hard limit (e.g., 5 iterations) |
| Token budget exhausted | Cumulative token count exceeds threshold |
| Time limit | Wall-clock timeout |
| Repeated action | Same tool + input called twice → force stop |

### LangChain's `AgentExecutor` Stopping Logic

```python
AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=5,          # Hard cap on reasoning loops
    max_execution_time=30.0,   # Timeout in seconds
    early_stopping_method="generate",  # Ask LLM to summarize if cut off
    handle_parsing_errors=True,        # Recover from malformed LLM output
)
```

When `max_iterations` is hit, the `early_stopping_method` determines behavior:
- `"force"` — return whatever the last observation was
- `"generate"` — prompt the LLM one more time to synthesize a final answer from the partial trace

## 6. Comparison: ReAct vs Plan-and-Execute vs Reflexion

### ReAct (Reason + Act)

- **Strategy**: Interleave thinking and acting step-by-step
- **Strengths**: Simple, traceable, good for well-defined tool tasks
- **Weaknesses**: Greedy (decides one step at a time), no global planning
- **Use when**: You have clear tools and the task can be solved incrementally

### Plan-and-Execute

- **Strategy**: First generate a full plan (list of steps), then execute each step
- **Strengths**: Global view of the task, can parallelize steps, avoids myopic decisions
- **Weaknesses**: Plan may become stale if observations invalidate assumptions
- **Use when**: Tasks have clear decomposition and steps are mostly independent

```
Plan: 1) Search location  2) Filter cuisine  3) Compare prices  4) Summarize
Execute: [Step 1] → [Step 2] → [Step 3] → [Step 4]
Replan if needed
```

### Reflexion

- **Strategy**: Execute, then reflect on failures, then retry with lessons learned
- **Strengths**: Self-improving, handles complex tasks where first attempts often fail
- **Weaknesses**: Expensive (multiple full attempts), requires evaluatable outcomes
- **Use when**: Tasks have verifiable success criteria and benefit from retry

```
Attempt 1 → Evaluate → Reflect on what went wrong → Attempt 2 (with reflection context)
```

### Decision Matrix

| Factor | ReAct | Plan-and-Execute | Reflexion |
|---|---|---|---|
| Latency | Low (streaming) | Medium (plan phase) | High (retries) |
| Cost | Medium | Medium | High |
| Traceability | Excellent | Good | Good |
| Complex tasks | Moderate | Strong | Strong |
| Self-correction | Within loop | Replan step | Full reflection |
| Implementation | Simple | Moderate | Complex |

## 7. Challenges in Agentic Systems

### Hallucination in Tool Use

The LLM may:
- Invent tool names that don't exist
- Pass invalid arguments (wrong types, non-existent entities)
- Misinterpret observations and draw false conclusions

**Mitigations**:
- Validate tool names against registered set before execution
- Schema validation on tool inputs
- Include examples in the system prompt showing correct tool usage

### Infinite Loops

The agent may:
- Repeatedly call the same tool with the same input
- Alternate between two tools without converging
- Never produce a Final Answer

**Mitigations**:
- `max_iterations` hard cap
- Track (tool, input) pairs and break on repetition
- Time-based circuit breaker
- Escalation: after N iterations, force the LLM to answer with what it has

### Tool Misuse

The agent may:
- Use a tool for the wrong purpose (calling `review_summary` when it needs `location_search`)
- Chain tools in an order that doesn't make logical sense
- Ignore relevant observations and call unnecessary tools

**Mitigations**:
- Write precise, unambiguous tool descriptions
- Provide few-shot examples in the agent prompt
- Limit the tool set to what's relevant for the current task
- Use structured output (function calling) instead of free-text action parsing

### Cost and Latency

Each reasoning step is an LLM call. A 5-step ReAct trace = 5 API calls + tool execution time.

**Mitigations**:
- Cache tool results for identical inputs
- Set aggressive `max_iterations` (3-5 for most tasks)
- Use smaller/faster models for simple tool-selection steps
- Parallelize independent tool calls where possible

---

## Summary

| Concept | Key Takeaway |
|---|---|
| AI Agent | Observe → Reason → Act loop, LLM as reasoning engine |
| Architectures | Single, multi-agent, hierarchical — pick based on task complexity |
| Tool-use | Schema-defined functions; LLM selects, runtime executes |
| ReAct | Explicit Thought → Action → Observation traces |
| Stopping | Max iterations, timeout, repetition detection |
| Tradeoffs | ReAct is simple/traceable; Plan-and-Execute for complex tasks; Reflexion for self-improvement |
| Challenges | Hallucination, loops, misuse, cost — all addressable with guardrails |

## References

- Yao, S. et al. (2022). "ReAct: Synergizing Reasoning and Acting in Language Models"
- LangChain Agents Documentation: https://python.langchain.com/docs/how_to/#agents
- Shinn, N. et al. (2023). "Reflexion: Language Agents with Verbal Reinforcement Learning"
- Wang, L. et al. (2023). "Plan-and-Solve Prompting"
