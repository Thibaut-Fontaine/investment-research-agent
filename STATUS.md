# Build status — Investment Research Agent MVP

Updated: 2026-12-11
Branch: `feat/mvp` (worktree `../investment_agent-wt`)

## Wave plan

| Wave | Deliverable | Status |
|---|---|---|
| 0 | Repo, rules, compose skeleton, config | in progress |
| 1 | DB models, auth/RBAC, document library API | pending |
| 2 | PDF ingestion, tables, embeddings, hybrid retrieval | pending |
| 3 | Typed tools + unit tests | pending |
| 4 | LangGraph multi-agent workflow | pending |
| 5 | Evaluation dataset + runner | pending |
| 6 | React UI | pending |
| 7 | Real CAC40 corpus, demo scenarios, review, merge | pending |

## Decisions

- LLM: DeepSeek OpenAI-compatible API (`deepseek-flash`) via env vars; fake
  deterministic client for tests/offline.
- Embeddings: `fastembed` (BAAI/bge-small-en-v1.5, 384 dims) for local CPU;
  deterministic hash embeddings for tests.
- PostgreSQL 16 + pgvector on host port **5434** (5432/5433 already used).
- Backend port 8000, frontend 3000.
- RBAC: API-key users, roles equity/esg/credit/admin, document allowed_roles
  enforced in the retrieval SQL join.
