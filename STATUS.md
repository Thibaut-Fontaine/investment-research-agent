# Build status — Investment Research Agent MVP

Updated: 2026-12-11
Branch: `feat/lightrag-graph` (worktree `../investment_agent-lightrag-graph`,
stacked on `fix/correctness-followup`)

## Wave plan

| Wave | Deliverable | Status |
|---|---|---|
| 0 | Repo, rules, compose skeleton, config | done |
| 1 | DB models, auth/RBAC, document library API | done |
| 2 | PDF ingestion, tables, embeddings, hybrid retrieval | done |
| 3 | Typed tools + unit tests | done |
| 4 | LangGraph multi-agent workflow | done |
| 5 | Evaluation dataset + runner | runner done, dataset in progress |
| 6 | React UI | done (builds) |
| 7 | Real CAC40 corpus, demo scenarios, review, merge | corpus downloading/ingesting |
| 8 | Optional LightRAG adapter, source map, index CLI, `lightrag_query` tool | done on `feat/lightrag` |
| 9 | LightRAG graph routing + cited graph evidence in the LangGraph run | done on `feat/lightrag-graph` |

## Decisions

- LLM: DeepSeek OpenAI-compatible API (`deepseek-flash`) via env vars; fake
  deterministic client for tests/offline.
- Embeddings: local `fastembed` with
  `sentence-transformers/all-MiniLM-L6-v2` (384 dims, 6 ONNX threads);
  deterministic hash embeddings for tests. MiniLM was ~3.4× faster than
  bge-small at the same dimension.
- PostgreSQL 16 + pgvector on host port **5434** (5432/5433 already used).
- Backend port 8000, frontend 3000.
- RBAC: API-key users, roles equity/esg/credit/admin, document allowed_roles
  enforced in the retrieval SQL join.
- Table pre-extraction and dense embeddings are limited to Sanofi (focal
  company); all documents are full-text indexed and other documents use text +
  grounded LLM extraction. `DENSE_EMBEDDING_COMPANIES=[]` enables dense vectors
  for every company. Keeps 15.8k-page ingestion tractable on a shared CPU.
- Corpus: 36 public PDFs, 10 CAC40 companies, FY2022–FY2024, plus Sanofi ESG
  and results presentations. BNP FY2024 restricted to credit/admin for RBAC
  demo.
- Worktree used for the build; squash merge to `main` after review.

## Notes

- 181 unit/integration tests pass (hash embeddings, no LLM key; 1 opt-in
  LightRAG adapter test skipped).
- Frontend production build passes.
- Full corpus ingestion is running; evaluation dataset and final metrics
  follow.
- fix/evidence-grounding (2026-12-11): table citations quote stored table/page text; headline and narrative citations validated; 94 tests pass.
- feat/lightrag (2026-12-11): optional graph layer added, disabled by default. `lightrag-hku==1.5.7` installed (tenacity 9.2.1→9.1.4, within pin); 150 tests pass + 1 opt-in integration test skipped. Real adapter executed once with hash embeddings and a fake extraction LLM (no API cost): insert→`aquery_data`→source-map→page mapping verified. LangGraph routing intentionally unchanged on that branch.
- feat/lightrag-graph (2026-12-11): qualitative/ESG questions now route through a `graph_research` node when `LIGHTRAG_ENABLED=true`; graph passages are merged into the evidence store as page-level citations, deduplicated, RBAC re-checked and non-fatal when degraded. Financial/contradiction routing unchanged. Period-variance unit normalization fixed (41,635 vs 41.6 billion). 181 tests pass + 1 skipped; no real indexing run, nothing pushed.
