# World-Aware Agent

A LangGraph agent with real-time world awareness — knows today's geopolitical risk, oil prices, recession probability, and Fed rate expectations instead of hallucinating or hedging.

## The Problem

LLMs have a knowledge cutoff. Ask "what's the probability of a US recession?" and the agent will either hallucinate a number or say "I don't have access to real-time data." Web search returns narratives ("tensions remain elevated"), not actionable numbers.

## The Solution

Inject calibrated prediction market data into the agent's system prompt. One API call returns ~800 tokens covering geopolitics, economy, energy, elections, crypto, and tech — with real probabilities backed by money at risk.

Data source: [SimpleFunctions](https://simplefunctions.dev/world) — 9,706 prediction markets from Kalshi (CFTC-regulated) and Polymarket. No API key needed.

## Installation

```bash
pip install -r requirements.txt
cp .env.example .env
# Add your OPENAI_API_KEY to .env
```

## Usage

```bash
python agent.py
```

## Architecture

```
User Query
    ↓
LangGraph ReAct Agent (system prompt includes world state)
    ↓
Tools:
  - get_world_state(focus="energy,geo")  → deeper topic coverage
  - get_world_delta(since="1h")          → only what changed (~30 tokens)
  - search_prediction_markets("iran")    → specific contracts
  - get_cross_market_contagion("6h")     → anomaly detection
    ↓
Response with calibrated probability citations
```

## What the Output Looks Like

Instead of:
> "Geopolitical tensions remain elevated. Oil prices could be affected."

You get:
> "Iran invasion probability: 53% (+5c, $225K volume). Hormuz disruption: 95%. Oil at $127/barrel (+3.2%). Geopolitical Risk Index: 85/100. Based on SimpleFunctions World Model data."

Every number is real. Every number comes from someone with money on the line.

## Tools

| Tool | Use case | Token cost |
|------|----------|------------|
| `get_world_state(focus=...)` | Deeper coverage of specific topics | ~800 |
| `get_world_delta(since=...)` | Periodic refresh for long tasks | ~30-50 |
| `search_prediction_markets(query)` | Find specific contracts | Varies |
| `get_cross_market_contagion(window)` | Detect lagging markets | Varies |
