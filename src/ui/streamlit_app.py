"""Streamlit UI for the Restaurant Recommender.

A polished web interface that accepts natural language queries
and displays structured restaurant recommendations with agent reasoning.
"""

import os
import time

import streamlit as st
import requests

# --- Page Configuration ---
st.set_page_config(
    page_title="Restaurant Recommender",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS ---
st.markdown("""
<style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .restaurant-card {
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        background: linear-gradient(135deg, #667eea00, #764ba200);
    }
    .metric-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .price-badge { background-color: #e8f5e9; color: #2e7d32; }
    .rating-badge { background-color: #fff3e0; color: #e65100; }
    .location-badge { background-color: #e3f2fd; color: #1565c0; }
    div[data-testid="stExpander"] details summary p {
        font-size: 1.1rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# --- API Configuration ---
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
API_URL = f"{API_BASE_URL}/api/v1/recommend"

# --- Sidebar ---
with st.sidebar:
    st.image("https://img.icons8.com/3d-fluency/94/restaurant.png", width=80)
    st.title("About")
    st.markdown("""
    **AI-powered restaurant recommendations** using:
    - 🧠 Claude (LLM reasoning)
    - 🔍 RAG (vector search)
    - 🛠️ ReAct agent (tool use)
    - 🛡️ Guardrails (safety)
    """)

    st.divider()
    st.subheader("💡 Example Queries")
    example_queries = [
        "Italian restaurants in Downtown",
        "Cheap spicy food",
        "Best sushi for a special occasion",
        "Vegetarian-friendly options",
        "Compare prices of Bella Napoli and Sakura Omakase",
        "Romantic dinner in West Village",
    ]
    for eq in example_queries:
        if st.button(eq, key=eq, use_container_width=True):
            st.session_state["query_input"] = eq

    st.divider()
    st.caption("Built with LangChain • Claude • ChromaDB • FastAPI")

# --- Main Content ---
st.title("🍽️ Restaurant Recommender")
st.markdown("*Ask me anything about restaurants — cuisine, location, price, ambiance, or dietary needs.*")

# --- Query Input ---
col_input, col_btn = st.columns([5, 1])
with col_input:
    query = st.text_input(
        "What are you looking for?",
        placeholder="e.g., Best sushi near downtown under $30",
        key="query_input",
        label_visibility="collapsed",
    )
with col_btn:
    search_clicked = st.button("🔍 Search", use_container_width=True, type="primary")

# --- Results ---
if search_clicked and query:
    start_time = time.time()

    with st.status("🤖 Agent is thinking...", expanded=True) as status:
        st.write("Analyzing your query...")
        st.write("Searching restaurants...")

        try:
            response = requests.post(
                API_URL,
                json={"query": query},
                timeout=120,
            )
            elapsed = time.time() - start_time
            response.raise_for_status()
            data = response.json()

            status.update(label=f"✅ Done in {elapsed:.1f}s", state="complete", expanded=False)

        except requests.ConnectionError:
            status.update(label="❌ Connection Error", state="error")
            st.error(
                f"Could not connect to the API server at `{API_BASE_URL}`. "
                "Make sure the FastAPI backend is running."
            )
            st.stop()
        except requests.Timeout:
            status.update(label="⏱️ Timeout", state="error")
            st.warning(
                "The agent is taking too long. This can happen with complex queries. "
                "Try a simpler query like 'Italian restaurants'."
            )
            st.stop()
        except Exception as e:
            status.update(label="❌ Error", state="error")
            st.error(f"An error occurred: {str(e)}")
            st.stop()

    # --- Display Results ---
    if data.get("is_fallback"):
        st.warning(f"⚠️ {data['reasoning']}")
        if data.get("suggestions"):
            st.info("**Try instead:**\n" + "\n".join(f"- {s}" for s in data["suggestions"]))
    else:
        # Reasoning summary
        reasoning = data.get("reasoning", "")
        if reasoning:
            st.markdown(f"### 💬 Response")
            st.markdown(reasoning)

        # Restaurant cards
        recommendations = data.get("recommendations", [])
        if recommendations:
            st.markdown(f"### 🍴 Restaurants ({len(recommendations)} found)")

            for restaurant in recommendations:
                with st.container():
                    col1, col2, col3 = st.columns([3, 1, 1])
                    with col1:
                        st.markdown(f"#### {restaurant['name']}")
                        st.caption(f"📍 {restaurant['location']} • {restaurant['cuisine']}")
                    with col2:
                        st.metric("Rating", f"{'⭐' * int(restaurant['rating'])} {restaurant['rating']}")
                    with col3:
                        st.metric("Price", f"{'$' * restaurant['price_level']}")

                    if restaurant.get("summary"):
                        st.markdown(f"> {restaurant['summary']}")

                    st.divider()

        # Agent reasoning trace
        reasoning_steps = data.get("reasoning_steps", [])
        if reasoning_steps:
            with st.expander(f"🧠 Agent Reasoning Trace ({len(reasoning_steps)} steps)", expanded=False):
                for i, step in enumerate(reasoning_steps, 1):
                    col_step, col_detail = st.columns([1, 4])
                    with col_step:
                        st.markdown(f"**Step {i}**")
                    with col_detail:
                        if step.get("thought"):
                            st.markdown(f"💭 *{step['thought'][:200]}*")
                        st.code(f"{step.get('tool', '?')}({step.get('tool_input', '')})", language="python")
                        with st.container():
                            obs = step.get("observation", "")
                            if len(obs) > 300:
                                st.text(obs[:300] + "...")
                            else:
                                st.text(obs)
                    st.divider()

        # Footer metrics
        st.markdown("---")
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            st.metric("Response Time", f"{elapsed:.1f}s")
        with col_m2:
            st.metric("Tool Calls", len(reasoning_steps))
        with col_m3:
            st.metric("Results", len(recommendations))
