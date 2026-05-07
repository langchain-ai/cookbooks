# Multi-Platform Shopping Researcher

A LangGraph agent that compares products across Amazon and Walmart in parallel, fetches detailed product data, and recommends the best deal.

## Overview

Most shopping agents search a single platform. This agent searches Amazon and Walmart simultaneously using a fan-out/fan-in pattern, then synthesizes a cross-platform comparison with pricing, ratings, and a final recommendation.

Built with [langchain-scavio](https://github.com/scavio-ai/langchain-scavio) -- 9 LangChain tools for real-time search across Google, Amazon, Walmart, YouTube, and Reddit.

## Architecture

```
          START
         /     \
search_amazon  search_walmart       (parallel fan-out)
        |           |
get_amazon_details  get_walmart_details
         \     /
   compare_and_recommend             (fan-in)
            |
           END
```

- `search_amazon` / `search_walmart` -- search both platforms in parallel
- `get_amazon_details` / `get_walmart_details` -- fetch full product specs for top 3 candidates
- `compare_and_recommend` -- LLM synthesizes cross-platform comparison with best deal

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set up environment variables:
   ```bash
   cp .env.example .env
   ```
   Add your API keys to `.env`:
   - `SCAVIO_API_KEY` -- get a free key at [dashboard.scavio.dev](https://dashboard.scavio.dev)
   - `OPENAI_API_KEY` -- from [platform.openai.com](https://platform.openai.com)

3. Run:
   ```bash
   python agent.py "wireless earbuds under $50"
   ```

## Usage

```bash
# Single query
python agent.py "air fryer under $100"

# Interactive mode
python agent.py
```

## Project Structure

- `agent.py` -- LangGraph StateGraph with parallel search, detail fetch, and comparison nodes
- `langgraph.json` -- LangGraph Studio configuration
- `requirements.txt` -- Python dependencies
- `.env.example` -- Template for API keys

## Notes

- LangGraph CLI support is included; run `langgraph dev` to inspect the graph locally.
- Each query uses 4-8 Scavio API credits (2 searches + up to 6 product detail lookups).
