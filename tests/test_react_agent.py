"""Unit tests for the ReAct agent module.

Tests verify the agent is wired correctly by mocking the LLM
and checking tool configuration, agent setup, and invoke output structure.
"""

from unittest.mock import patch, MagicMock
import pytest

from src.config import Settings
from src.agent.react_agent import (
    RestaurantAgent,
    create_restaurant_agent,
    SYSTEM_PROMPT,
)
from src.agent.tools.location_search import location_search
from src.agent.tools.cuisine_filter import cuisine_filter
from src.agent.tools.review_summary import review_summary
from src.agent.tools.price_compare import price_compare


@pytest.fixture
def mock_settings():
    """Create mock settings with test values."""
    return Settings(
        anthropic_api_key="test-api-key",
        anthropic_model="claude-sonnet-4-20250514",
        temperature=0.7,
        langchain_api_key="test-langchain-key",
    )


@pytest.fixture
def all_tools():
    """Return the list of all four agent tools."""
    return [location_search, cuisine_filter, review_summary, price_compare]


class TestRestaurantAgent:
    """Tests for RestaurantAgent class initialization and configuration."""

    @patch("src.agent.react_agent.create_agent")
    @patch("src.agent.react_agent.ChatAnthropic")
    def test_agent_initializes_llm_with_settings(
        self, mock_chat_cls, mock_create_agent, mock_settings, all_tools
    ):
        """The agent should initialize ChatAnthropic with settings values."""
        mock_create_agent.return_value = MagicMock()

        RestaurantAgent(settings=mock_settings, tools=all_tools)

        mock_chat_cls.assert_called_once_with(
            model="claude-sonnet-4-20250514",
            temperature=0.7,
            anthropic_api_key="test-api-key",
        )

    @patch("src.agent.react_agent.create_agent")
    @patch("src.agent.react_agent.ChatAnthropic")
    def test_agent_creates_agent_with_tools_and_prompt(
        self, mock_chat_cls, mock_create_agent, mock_settings, all_tools
    ):
        """The agent should call create_agent with LLM, tools, and system prompt."""
        mock_llm = MagicMock()
        mock_chat_cls.return_value = mock_llm
        mock_create_agent.return_value = MagicMock()

        RestaurantAgent(settings=mock_settings, tools=all_tools)

        mock_create_agent.assert_called_once_with(
            model=mock_llm,
            tools=all_tools,
            system_prompt=SYSTEM_PROMPT,
        )

    @patch("src.agent.react_agent.create_agent")
    @patch("src.agent.react_agent.ChatAnthropic")
    def test_agent_stores_tools(
        self, mock_chat_cls, mock_create_agent, mock_settings, all_tools
    ):
        """The agent should store all four tools."""
        mock_create_agent.return_value = MagicMock()

        agent = RestaurantAgent(settings=mock_settings, tools=all_tools)

        tool_names = [t.name for t in agent.tools]
        assert "location_search" in tool_names
        assert "cuisine_filter" in tool_names
        assert "review_summary" in tool_names
        assert "price_compare" in tool_names
        assert len(agent.tools) == 4

    @patch("src.agent.react_agent.create_agent")
    @patch("src.agent.react_agent.ChatAnthropic")
    def test_agent_has_max_iterations_set(
        self, mock_chat_cls, mock_create_agent, mock_settings, all_tools
    ):
        """The agent should have max_iterations=5."""
        mock_create_agent.return_value = MagicMock()

        agent = RestaurantAgent(settings=mock_settings, tools=all_tools)

        assert agent._max_iterations == 5

    @patch("src.agent.react_agent.create_agent")
    @patch("src.agent.react_agent.ChatAnthropic")
    def test_invoke_returns_structured_output(
        self, mock_chat_cls, mock_create_agent, mock_settings, all_tools
    ):
        """invoke() should return a dict with 'answer' and 'reasoning_steps'."""
        from langchain_core.messages import AIMessage, ToolMessage

        mock_create_agent.return_value = MagicMock()
        agent = RestaurantAgent(settings=mock_settings, tools=all_tools)

        # Mock the compiled graph's invoke method
        ai_msg_with_tool = AIMessage(
            content="I need to search for Italian restaurants",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "cuisine_filter",
                    "args": {"cuisine_type": "Italian"},
                }
            ],
        )
        tool_response = ToolMessage(
            content="Italian restaurants: Trattoria Roma",
            tool_call_id="call_1",
        )
        final_answer = AIMessage(content="I recommend Trattoria Roma.")

        agent.agent = MagicMock()
        agent.agent.invoke.return_value = {
            "messages": [ai_msg_with_tool, tool_response, final_answer]
        }

        result = agent.invoke("Find Italian restaurants")

        assert "answer" in result
        assert result["answer"] == "I recommend Trattoria Roma."
        assert "reasoning_steps" in result
        assert len(result["reasoning_steps"]) == 1

        step = result["reasoning_steps"][0]
        assert step["thought"] == "I need to search for Italian restaurants"
        assert step["tool"] == "cuisine_filter"
        assert step["tool_input"] == {"cuisine_type": "Italian"}
        assert step["observation"] == "Italian restaurants: Trattoria Roma"

    @patch("src.agent.react_agent.create_agent")
    @patch("src.agent.react_agent.ChatAnthropic")
    def test_invoke_handles_no_tool_calls(
        self, mock_chat_cls, mock_create_agent, mock_settings, all_tools
    ):
        """invoke() should handle responses with no tool calls gracefully."""
        from langchain_core.messages import HumanMessage, AIMessage

        mock_create_agent.return_value = MagicMock()
        agent = RestaurantAgent(settings=mock_settings, tools=all_tools)

        agent.agent = MagicMock()
        agent.agent.invoke.return_value = {
            "messages": [
                HumanMessage(content="Hello"),
                AIMessage(content="Hello! How can I help you find a restaurant?"),
            ]
        }

        result = agent.invoke("Hello")

        assert result["answer"] == "Hello! How can I help you find a restaurant?"
        assert result["reasoning_steps"] == []

    @patch("src.agent.react_agent.create_agent")
    @patch("src.agent.react_agent.ChatAnthropic")
    def test_invoke_handles_multiple_tool_calls(
        self, mock_chat_cls, mock_create_agent, mock_settings, all_tools
    ):
        """invoke() should handle multiple tool calls in sequence."""
        from langchain_core.messages import AIMessage, ToolMessage

        mock_create_agent.return_value = MagicMock()
        agent = RestaurantAgent(settings=mock_settings, tools=all_tools)

        # Simulate multi-step reasoning
        ai_msg_1 = AIMessage(
            content="Let me search by location first",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "location_search",
                    "args": {"location": "Downtown"},
                }
            ],
        )
        tool_resp_1 = ToolMessage(
            content="Found: Roma, Sakura",
            tool_call_id="call_1",
        )
        ai_msg_2 = AIMessage(
            content="Now let me compare prices",
            tool_calls=[
                {
                    "id": "call_2",
                    "name": "price_compare",
                    "args": {"restaurant_names": "Roma, Sakura"},
                }
            ],
        )
        tool_resp_2 = ToolMessage(
            content="Roma: $$ | Sakura: $$$",
            tool_call_id="call_2",
        )
        final = AIMessage(content="Based on my research, Roma is the best value.")

        agent.agent = MagicMock()
        agent.agent.invoke.return_value = {
            "messages": [ai_msg_1, tool_resp_1, ai_msg_2, tool_resp_2, final]
        }

        result = agent.invoke("Find affordable downtown restaurants")

        assert result["answer"] == "Based on my research, Roma is the best value."
        assert len(result["reasoning_steps"]) == 2
        assert result["reasoning_steps"][0]["tool"] == "location_search"
        assert result["reasoning_steps"][1]["tool"] == "price_compare"


class TestCreateRestaurantAgent:
    """Tests for the create_restaurant_agent factory function."""

    @patch("src.agent.react_agent.create_agent")
    @patch("src.agent.react_agent.ChatAnthropic")
    def test_factory_returns_restaurant_agent(
        self, mock_chat_cls, mock_create_agent, mock_settings
    ):
        """The factory should return a RestaurantAgent instance."""
        mock_create_agent.return_value = MagicMock()

        agent = create_restaurant_agent(mock_settings)

        assert isinstance(agent, RestaurantAgent)

    @patch("src.agent.react_agent.create_agent")
    @patch("src.agent.react_agent.ChatAnthropic")
    def test_factory_wires_all_four_tools(
        self, mock_chat_cls, mock_create_agent, mock_settings
    ):
        """The factory should wire all four tools into the agent."""
        mock_create_agent.return_value = MagicMock()

        agent = create_restaurant_agent(mock_settings)

        tool_names = [t.name for t in agent.tools]
        assert "location_search" in tool_names
        assert "cuisine_filter" in tool_names
        assert "review_summary" in tool_names
        assert "price_compare" in tool_names


class TestSystemPrompt:
    """Tests for the system prompt configuration."""

    def test_prompt_contains_restaurant_context(self):
        """The system prompt should mention restaurant recommendations."""
        assert "restaurant" in SYSTEM_PROMPT.lower()

    def test_prompt_contains_tool_usage_guidance(self):
        """The system prompt should guide the agent to use tools."""
        assert "tool" in SYSTEM_PROMPT.lower()

    def test_prompt_is_non_empty_string(self):
        """The system prompt should be a non-empty string."""
        assert isinstance(SYSTEM_PROMPT, str)
        assert len(SYSTEM_PROMPT) > 0
