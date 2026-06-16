"""LangChain ReAct agent for restaurant recommendations.

Uses the modern langchain.agents.create_agent API with ChatAnthropic (Claude)
as the LLM, wiring all four restaurant tools into a ReAct-style agent that
reasons before acting.
"""

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.tools import BaseTool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from typing import List

from src.config import Settings
from src.agent.tools.location_search import location_search
from src.agent.tools.cuisine_filter import cuisine_filter
from src.agent.tools.review_summary import review_summary
from src.agent.tools.price_compare import price_compare


SYSTEM_PROMPT = (
    "You are a restaurant recommendation assistant. "
    "Use the available tools to find the best restaurant recommendations "
    "based on user preferences. Think step by step about what information "
    "is needed, use tools to gather data, then provide a structured "
    "restaurant recommendation."
)


class RestaurantAgent:
    """ReAct agent that uses tools to provide restaurant recommendations.

    Uses Claude via ChatAnthropic and the modern LangChain create_agent API
    with a system prompt guiding ReAct-style reasoning.
    """

    def __init__(self, settings: Settings, tools: List[BaseTool]):
        self.llm = ChatAnthropic(
            model=settings.anthropic_model,
            temperature=settings.temperature,
            anthropic_api_key=settings.anthropic_api_key,
        )
        self.tools = tools
        self.agent = create_agent(
            model=self.llm,
            tools=tools,
            system_prompt=SYSTEM_PROMPT,
        )
        self._max_iterations = 3

    def invoke(self, query: str) -> dict:
        """Run the agent on a user query and return structured results.

        Args:
            query: Natural language restaurant query from the user.

        Returns:
            Dictionary with 'answer' and 'reasoning_steps' keys.
        """
        result = self.agent.invoke(
            {"messages": [HumanMessage(content=query)]},
            config={"recursion_limit": self._max_iterations * 2 + 1},
        )

        messages = result.get("messages", [])
        reasoning_steps = self._extract_reasoning_steps(messages)
        answer = self._extract_final_answer(messages)

        return {
            "answer": answer,
            "reasoning_steps": reasoning_steps,
        }

    def _extract_reasoning_steps(self, messages: list) -> list:
        """Extract tool call reasoning steps from the message history."""
        steps = []
        # Look for AI messages with tool calls followed by tool messages
        for i, msg in enumerate(messages):
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tool_call in msg.tool_calls:
                    # Find matching tool response
                    observation = ""
                    for subsequent in messages[i + 1 :]:
                        if (
                            isinstance(subsequent, ToolMessage)
                            and subsequent.tool_call_id == tool_call["id"]
                        ):
                            observation = subsequent.content
                            break

                    steps.append(
                        {
                            "thought": msg.content or "",
                            "tool": tool_call["name"],
                            "tool_input": tool_call["args"],
                            "observation": observation,
                        }
                    )
        return steps

    def _extract_final_answer(self, messages: list) -> str:
        """Extract the final text answer from the message history."""
        # The last AI message without tool calls is the final answer
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                return msg.content
        # Fallback: return content of the last AI message
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                return msg.content
        return ""


def create_restaurant_agent(settings: Settings) -> RestaurantAgent:
    """Factory function that collects all tools and returns a ready-to-use agent.

    Args:
        settings: Application settings with API keys and configuration.

    Returns:
        A fully configured RestaurantAgent instance with all four tools wired in.
    """
    tools: List[BaseTool] = [
        location_search,
        cuisine_filter,
        review_summary,
        price_compare,
    ]
    return RestaurantAgent(settings=settings, tools=tools)
