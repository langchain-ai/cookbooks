# Cross-Session Memory with LangGraph + RetainDB

A LangGraph agent that **remembers users across sessions** using [RetainDB](https://retaindb.com) as the checkpoint backend.

By default, LangGraph's `MemorySaver` stores state in memory — it's lost when the process restarts. Swapping it for the RetainDB checkpoint adapter makes conversation history persistent: threads survive restarts, deployments, and scaling events.

## Architecture

```
User message
     │
     ▼
LangGraph StateGraph
     │
     ├─── Before invoke: checkpointer.get(thread_id) ──► RetainDB
     │         retrieves prior conversation state
     │
     ├─── Agent node: LLM call with full history
     │
     └─── After invoke: checkpointer.put(thread_id) ──► RetainDB
               persists updated state as a memory
```

The only change from a standard LangGraph app is **two lines**:

```ts
// Before (in-memory, lost on restart):
const checkpointer = new MemorySaver();

// After (persistent across sessions):
const client = new RetainDBClient({ apiKey: process.env.RETAINDB_API_KEY });
const checkpointer = createLangGraphCheckpointAdapter(client);
```

## Prerequisites

- Node.js 18+
- A RetainDB API key — get one free at [retaindb.com](https://retaindb.com)
- An OpenAI API key

## Setup

```bash
npm install
cp .env.example .env
# Add your RETAINDB_API_KEY and OPENAI_API_KEY to .env
```

## Run the demo

```bash
npm run demo
```

The demo simulates two separate sessions. In Session 2, the agent recalls what was discussed in Session 1 — even though it runs in the same process, the state was read from RetainDB, not from in-process memory.

**Example output:**

```
=== Session 1 ===
You: Hi! I'm Alex. I'm building a SaaS product in TypeScript.
AI:  Hi Alex! That's great — TypeScript is a solid choice for SaaS...

You: My biggest challenge right now is reducing churn. Any quick wins?
AI:  For a TypeScript SaaS, a few high-impact churn-reduction moves...

=== Session 2 (new process — memory should persist) ===
You: Hey, what were we talking about last time?
AI:  Last time you introduced yourself as Alex, mentioned you're building
     a TypeScript SaaS, and we discussed strategies for reducing churn...

You: Remind me — what stack am I building on?
AI:  You mentioned you're building in TypeScript.
```

## Key files

| File | Purpose |
|---|---|
| `src/agent.ts` | Graph definition — swap `MemorySaver` for RetainDB adapter |
| `src/demo.ts` | Two-session demo showing memory persistence |

## Using in your own project

```ts
import { RetainDBClient, createLangGraphCheckpointAdapter } from '@retaindb/sdk';
import { StateGraph, MessagesAnnotation } from '@langchain/langgraph';

const client = new RetainDBClient({ apiKey: process.env.RETAINDB_API_KEY });
const checkpointer = createLangGraphCheckpointAdapter(client);

const graph = new StateGraph(MessagesAnnotation)
  .addNode('agent', myAgentNode)
  .addEdge('__start__', 'agent')
  .compile({ checkpointer }); // ← persistent memory

// thread_id scopes memory to a single user / conversation
const result = await graph.invoke(
  { messages: [new HumanMessage(input)] },
  { configurable: { thread_id: userId } },
);
```

## Learn more

- [RetainDB docs](https://retaindb.com/docs)
- [LangGraph persistence docs](https://langchain-ai.github.io/langgraphjs/concepts/persistence/)
- [LangGraph checkpointer API](https://langchain-ai.github.io/langgraphjs/reference/interfaces/checkpoint.BaseCheckpointSaver.html)
