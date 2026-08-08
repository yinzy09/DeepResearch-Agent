# DeepResearch Target Architecture

## Product outcome

The product is a conversation-first academic research agent. The user works only in Threads; the agent decides whether a turn needs the low-latency graph or a durable research workflow. Projects, plans, approvals, Runs, checkpoints, and reports remain internal control-plane and audit objects. A deep-research answer is complete only when its material claims remain traceable to stable evidence.

## Required planes

1. **Experience and orchestration plane**: Thread, message, execution-depth routing, idempotent turn ID, progress projection, result delivery, profile, and scoped memory.
2. **Control plane**: hidden project context, versioned plan, durable run, per-Run scope snapshot, budget, automatic approval, cancellation, retry, resume, and event stream.
3. **Discovery plane**: provider-neutral connectors, canonical identity, deduplication, fusion, screening, citation expansion, and ranking.
4. **Document plane**: authorized acquisition, immutable artifacts, parser provenance, page/section-aware extraction, and hybrid indexing.
5. **Evidence plane**: evidence matrix, claim-to-evidence links, contradiction tracking, coverage checks, and source-quality metadata.
6. **Synthesis plane**: claim-first drafting, citation rendering, verification, report versioning, and export.
7. **Trust and operations plane**: structured traces, latency/cost metrics, connector health, access control, security boundaries, and deployment health.

## Architectural invariants

- Module boundaries exchange validated domain objects, never formatted tool output that must be parsed with regular expressions.
- Provider-specific logic stays inside connectors. Ranking and screening use general features and policy configuration, not query- or benchmark-specific branches.
- Every side-effecting workflow step is idempotent and checkpointed.
- The primary UI never asks the user to create a research project, approve a plan, or submit execution. Those are automatic internal transitions; the legacy workbench remains compatibility-only.
- A disconnected client never cancels a durable Run. Terminal results are reconciled by the worker and delivered to the originating Thread with a deterministic assistant-message ID.
- Research scope and execution budgets are validated contracts; every external fan-out has a category-neutral ceiling.
- Full-text evidence carries a document ID and stable page or character locator. Abstract evidence is labeled as abstract evidence.
- A supported report claim has at least one citation binding. Unsupported or conflicting claims cannot silently enter the final report.

## Completion gates

- Product unit, contract, integration, and container tests pass from a clean checkout.
- The v2 path contains no legacy text-output parser.
- A killed worker resumes from its last successful durable step.
- The report UI navigates from a claim to the cited evidence location.
- Deployment starts API, durable worker, database, migration controller and proxy; health checks cover each dependency.
- Schema changes are serialized before API/worker startup; application containers run non-root with read-only roots.
- CI repeats product tests on supported Python versions and verifies the container topology.

Implementation status and run-specific measurements are intentionally excluded from this target document and must be verified against the current code and runtime.
