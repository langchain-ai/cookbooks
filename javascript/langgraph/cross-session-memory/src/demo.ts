/**
 * Demo: cross-session memory with LangGraph + RetainDB
 *
 * Run twice to see memory persist across sessions:
 *   npx tsx src/demo.ts
 */

import { HumanMessage } from '@langchain/core/messages';
import { buildMemoryAgent } from './agent.js';

const agent = buildMemoryAgent();

// Each thread_id maps to one user / one conversation thread
const config = { configurable: { thread_id: 'demo-user-1' } };

async function chat(userMessage: string): Promise<string> {
  console.log(`\nYou: ${userMessage}`);
  const result = await agent.invoke(
    { messages: [new HumanMessage(userMessage)] },
    config,
  );
  const reply = result.messages.at(-1)?.content as string;
  console.log(`AI:  ${reply}`);
  return reply;
}

// ── Session 1 — introduce yourself ───────────────────────────────────────
console.log('\n=== Session 1 ===');
await chat("Hi! I'm Alex. I'm building a SaaS product in TypeScript.");
await chat("My biggest challenge right now is reducing churn. Any quick wins?");

// ── Simulate a new process / tab / session restart ────────────────────────
console.log('\n\n=== Session 2 (new process — memory should persist) ===');
await chat("Hey, what were we talking about last time?");
await chat("Remind me — what stack am I building on?");
