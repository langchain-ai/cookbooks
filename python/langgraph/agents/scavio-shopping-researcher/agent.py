"""
Multi-platform shopping researcher that compares products across Amazon and
Walmart using LangGraph.

Searches both platforms in parallel, fetches detailed product info for the top
candidates, then synthesizes a cross-platform comparison with a final
recommendation.

Usage:
    python agent.py "wireless earbuds under $50"
    python agent.py  # interactive mode
"""

from __future__ import annotations

import json
import operator
import sys
from typing import Annotated, Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_scavio import (
    ScavioAmazonProduct,
    ScavioAmazonSearch,
    ScavioWalmartProduct,
    ScavioWalmartSearch,
)
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

load_dotenv(override=True)


class ResearchState(TypedDict):
    query: str
    amazon_results: list[dict[str, Any]]
    walmart_results: list[dict[str, Any]]
    amazon_details: list[dict[str, Any]]
    walmart_details: list[dict[str, Any]]
    comparison: str


amazon_search = ScavioAmazonSearch(max_results=5)
amazon_product = ScavioAmazonProduct()
walmart_search = ScavioWalmartSearch(max_results=5)
walmart_product = ScavioWalmartProduct()
model = ChatOpenAI(model="gpt-4.1-mini", temperature=0)


def search_amazon(state: ResearchState) -> dict:
    """Search Amazon for the user's query."""
    result = amazon_search.invoke({"query": state["query"]})
    items = result.get("data", {}).get("results", []) if isinstance(result, dict) else []
    return {"amazon_results": items}


def search_walmart(state: ResearchState) -> dict:
    """Search Walmart for the user's query."""
    result = walmart_search.invoke({"query": state["query"]})
    items = result.get("data", {}).get("organic_results", []) if isinstance(result, dict) else []
    return {"walmart_results": items}


def get_amazon_details(state: ResearchState) -> dict:
    """Fetch full details for the top 3 Amazon results."""
    details = []
    for item in state["amazon_results"][:3]:
        asin = item.get("asin")
        if not asin:
            continue
        try:
            result = amazon_product.invoke({"query": asin})
            if isinstance(result, dict) and "data" in result:
                details.append(result["data"])
        except Exception:
            continue
    return {"amazon_details": details}


def get_walmart_details(state: ResearchState) -> dict:
    """Fetch full details for the top 3 Walmart results."""
    details = []
    for item in state["walmart_results"][:3]:
        product_id = item.get("id") or item.get("product_id")
        if not product_id:
            continue
        try:
            result = walmart_product.invoke({"product_id": str(product_id)})
            if isinstance(result, dict) and "data" in result:
                details.append(result["data"])
        except Exception:
            continue
    return {"walmart_details": details}


COMPARE_PROMPT = """You are a shopping research analyst. The user asked: "{query}"

You have product data from Amazon and Walmart. Compare them and give a
recommendation.

Amazon products:
{amazon_data}

Walmart products:
{walmart_data}

Instructions:
- Match identical or similar products across platforms when possible.
- For each match, show both prices and highlight the savings.
- If a product only appears on one platform, still include it.
- End with a clear "Best Deal" recommendation citing platform, product name,
  and price.
- Keep the response under 400 words.
- Only use data provided. Do not invent prices or products.
"""


def compare_and_recommend(state: ResearchState) -> dict:
    """LLM synthesizes a cross-platform comparison."""
    amazon_data = json.dumps(state["amazon_details"], indent=2, default=str)[:4000]
    walmart_data = json.dumps(state["walmart_details"], indent=2, default=str)[:4000]

    prompt = COMPARE_PROMPT.format(
        query=state["query"],
        amazon_data=amazon_data or "(no results)",
        walmart_data=walmart_data or "(no results)",
    )
    response = model.invoke([SystemMessage(content=prompt)])
    return {"comparison": response.content}


# -- Build the graph --

builder = StateGraph(ResearchState)

builder.add_node("search_amazon", search_amazon)
builder.add_node("search_walmart", search_walmart)
builder.add_node("get_amazon_details", get_amazon_details)
builder.add_node("get_walmart_details", get_walmart_details)
builder.add_node("compare_and_recommend", compare_and_recommend)

# Fan-out: search both platforms in parallel
builder.add_edge(START, "search_amazon")
builder.add_edge(START, "search_walmart")

# After search, fetch details
builder.add_edge("search_amazon", "get_amazon_details")
builder.add_edge("search_walmart", "get_walmart_details")

# After details, compare
builder.add_edge("get_amazon_details", "compare_and_recommend")
builder.add_edge("get_walmart_details", "compare_and_recommend")

builder.add_edge("compare_and_recommend", END)

graph = builder.compile()


def run(query: str) -> str:
    result = graph.invoke({"query": query})
    return result["comparison"]


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else None
    if not q:
        q = input("What are you shopping for? ")
    print(f"\nSearching Amazon + Walmart for: {q}\n{'-' * 60}")
    print(run(q))
