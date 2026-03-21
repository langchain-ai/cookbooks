import { ChatOpenAI } from '@langchain/openai';
import { StateGraph, MessagesAnnotation, MemorySaver } from '@langchain/langgraph';
import { SystemMessage } from '@langchain/core/messages';
import { RetainDBClient, createLangGraphCheckpointAdapter } from '@retaindb/sdk';

/**
 * Build a LangGraph chat agent with persistent cross-session memory.
 *
 * - Each `threadId` maps to one conversation thread (e.g. one user).
 * - The RetainDB checkpoint adapter stores graph state as memories, so
 *   threads survive process restarts and can be recalled semantically.
 *
 * @param apiKey RetainDB API key (defaults to RETAINDB_API_KEY env var)
 */
export function buildMemoryAgent(apiKey?: string) {
  const client = new RetainDBClient({
    apiKey: apiKey ?? process.env.RETAINDB_API_KEY ?? '',
  });

  // Swap MemorySaver (in-process) for the RetainDB adapter (persistent)
  const checkpointer = createLangGraphCheckpointAdapter(client);

  const llm = new ChatOpenAI({ model: 'gpt-4o-mini' });

  // ── Graph definition ─────────────────────────────────────────────────────

  async function callModel(state: typeof MessagesAnnotation.State) {
    const systemMsg = new SystemMessage(
      'You are a helpful personal assistant. ' +
      'You have access to the full conversation history — ' +
      'remember details the user shares and refer back to them naturally.',
    );
    const response = await llm.invoke([systemMsg, ...state.messages]);
    return { messages: [response] };
  }

  const graph = new StateGraph(MessagesAnnotation)
    .addNode('agent', callModel)
    .addEdge('__start__', 'agent')
    .addEdge('agent', '__end__')
    .compile({ checkpointer });

  return graph;
}
