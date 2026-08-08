# Conversation and Memory Architecture

## Product invariants

1. One conversation is one `thread_id`; raw messages, checkpoints, and thread-scoped memories never cross that boundary.
2. Importance is not scope. A high-scoring case detail remains thread-local unless it is explicitly promoted to user scope.
3. Cross-thread memory is user-owned, inspectable, editable, pinnable, and deletable.
4. User profile and memory are personalization context. They cannot override system policy, the current user request, or retrieved evidence.
5. Memory failure is non-fatal. Chat answers remain available if extraction, embedding, or memory storage is degraded.
6. V1 chat and the V2 workbench remain compatibility APIs. The primary chat workspace uses one unified agent entrypoint and delegates durable work without exposing project operations.

## Memory layers

| Layer | Scope | Source of truth | Recall policy |
|---|---|---|---|
| Active context | Current Thread | Recent `chat_messages` and LangGraph checkpoint | Always current Thread only |
| Short-term memory | Current Thread | `turn_memories(memory_scope=thread)` | Semantic/lexical relevance plus recency and importance |
| Long-term memory | Current user | `turn_memories(memory_scope=global)` | Explicit promotion or explicit “remember” request; relevance/top-of-mind ranking |
| User profile | Current user | `user_profiles` | Compact personalization context when memory is enabled |

This follows the separation used by managed agent-memory systems: raw session events provide short-term continuity, while extracted structured records provide long-term memory. Scope is checked before similarity ranking, rather than relying on the model to enforce isolation.

## Write path

```text
user message
  -> Thread message persistence
  -> execution-depth router
       -> narrow turn: conversational Agent / tools / grounded synthesis
       -> corpus synthesis: hidden Project + auto-approved durable Run
            -> progress events projected into the same assistant message
            -> verified report delivered idempotently into the Thread
  -> answer event
  -> non-fatal memory extraction
       -> default: thread scope
       -> explicit durable preference: global scope
  -> assistant message persistence and final event
```

Automatic memories default to `thread`. An automatic memory becomes `global` only when the user explicitly asks the system to remember a preference across conversations. Users can also create or promote a memory from the Memory panel. `ephemeral` memories can never be global.

## Recall path

```text
authenticated user_id + current thread_id
  -> load compact user profile
  -> search current Thread candidates
  -> optionally search global candidates for the same user
  -> rank by relevance + importance + recency + reuse + pin
  -> memory router selects a small set
  -> planner/synthesizer receive provenance and scope
```

The database authorization predicate always includes the authenticated `user_id`. Legacy records with `user_id IS NULL` are not exposed to authenticated users.

## User controls and deletion semantics

- `memory_enabled`: disables profile injection, recall, and automatic writes.
- `cross_thread_enabled`: retains memories but disables global recall.
- `auto_memory_enabled`: disables automatic extraction while preserving manually managed memories.
- Deleting a Thread deletes its thread-scoped memory.
- Saved global memories are separate from chat history and are retained unless the user selects “forget saved memories too”.
- Individual memories can be edited, promoted/demoted, pinned/unpinned, or forgotten.

## API surface

- `GET/PATCH /v1/profile`
- `GET/POST /v1/memories`
- `PATCH/DELETE /v1/memories/{memory_id}`
- `GET /v1/threads/{thread_id}/context`
- `PATCH /v1/threads/{thread_id}`

## Scale-up path

The current store keeps embeddings in the relational record and bounds candidate loading per scope. The production scale-up path is:

1. asynchronous extraction and consolidation in the durable worker;
2. a vector index partitioned by tenant/user namespace;
3. memory version history and restoration;
4. retention/TTL policies and a Temporary Thread mode;
5. distributed per-Thread execution locks (deep-research turn idempotency is already persisted);
6. offline recall-quality, privacy-isolation, and prompt-injection evaluation.

## Industry references

- OpenAI documents separate saved memories from chat-history reference and exposes per-memory controls: <https://help.openai.com/en/articles/8590148-memory-faq>
- AWS AgentCore separates raw session events from extracted long-term records and supports semantic, summarization, preference, episodic, and custom strategies: <https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-types.html>
- Google Vertex AI Memory Bank retrieves only within an exact immutable scope before applying similarity search: <https://cloud.google.com/vertex-ai/generative-ai/docs/agent-engine/memory-bank/fetch-memories>
