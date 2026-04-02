"""
World-Aware Agent — a LangGraph agent with real-time world awareness.

Instead of hallucinating probabilities or hedging with "I don't have access
to real-time data," this agent knows today's geopolitical risk level, oil
prices, recession probability, and Fed rate expectations.

Data comes from SimpleFunctions (https://simplefunctions.dev/world), which
aggregates 9,706 prediction market contracts into ~800 tokens of calibrated
data. No API key needed — the endpoint is free and public.
"""

import json
import requests
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent


# ── Tools ──────────────────────────────────────────────────────────────────────

@tool
def get_world_state(focus: str = "") -> str:
    """Get the current world state from prediction markets.

    Returns ~800 tokens of calibrated data: geopolitics, economy, energy,
    elections, crypto, tech. Anchor contracts (recession, Fed, Iran invasion)
    always appear.

    Args:
        focus: Comma-separated topics for deeper coverage, e.g. "geopolitics,energy".
               Concentrates the same token budget on fewer topics — more contracts per topic.
               Options: geopolitics, economy, energy, elections, crypto, tech.
    """
    url = "https://simplefunctions.dev/api/agent/world"
    if focus:
        url += f"?focus={focus}"
    return requests.get(url).text


@tool
def get_world_delta(since: str = "1h") -> str:
    """Get only what changed in the world since the given time.

    Returns ~30-50 tokens instead of 800. Use for periodic refresh during
    long-running tasks instead of re-reading the full world state.

    Args:
        since: Time window. Options: 30m, 1h, 6h, 24h.
    """
    return requests.get(
        f"https://simplefunctions.dev/api/agent/world/delta?since={since}"
    ).text


@tool
def search_prediction_markets(query: str) -> str:
    """Search for specific prediction market contracts.

    Returns prices, volumes, and spreads from Kalshi and Polymarket.
    Use when you need data on a specific event, country, or topic
    not covered in the world state snapshot.

    Args:
        query: Natural language search, e.g. "iran oil", "fed rate cut", "bitcoin".
    """
    resp = requests.get(
        f"https://simplefunctions.dev/api/public/scan?q={query}&limit=10"
    )
    data = resp.json()
    # Return just the markets array, formatted
    markets = data.get("markets", [])[:10]
    return json.dumps(markets, indent=2)


@tool
def get_cross_market_contagion(window: str = "6h") -> str:
    """Detect cross-market anomalies: what should have moved but hasn't.

    When market A moves and causally connected market B doesn't, the gap
    is a potential edge. Uses causal trees from 346 tracked tickers.

    Args:
        window: Lookback window. Options: 1h, 6h, 24h, 3d.
    """
    resp = requests.get(
        f"https://simplefunctions.dev/api/public/contagion?window={window}"
    )
    return json.dumps(resp.json(), indent=2)


# ── Agent ──────────────────────────────────────────────────────────────────────

def create_world_aware_agent():
    """Create a LangGraph agent with real-time world awareness."""
    # Fetch world state for the system prompt
    world = requests.get("https://simplefunctions.dev/api/agent/world").text

    llm = ChatOpenAI(model="gpt-4o")

    system_prompt = f"""You are a macro research analyst with real-time world awareness.

Use the data below as ground truth. Cite specific probabilities and prices.
Do not hallucinate numbers — if it's not in the data, say you don't know.
When citing data, mention the source: SimpleFunctions World Model.

{world}"""

    agent = create_react_agent(
        llm,
        tools=[get_world_state, get_world_delta, search_prediction_markets, get_cross_market_contagion],
        prompt=system_prompt,
    )
    return agent


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    agent = create_world_aware_agent()

    queries = [
        "What's the current geopolitical risk level and how does it affect energy markets?",
        "What's the probability of a US recession in 2026?",
        "Are there any cross-market anomalies I should know about?",
    ]

    for q in queries:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print(f"{'='*60}")
        result = agent.invoke({"messages": [{"role": "user", "content": q}]})
        # Print the last message (agent's response)
        print(result["messages"][-1].content)
