# Build status — Investment Research Agent MVP

Updated: 2026-12-13

Local `main` = `e46fe36` (build tree: `/home/thibaut/investment_agent`) plus this
docs update, to be published to `origin/main`. One worktree is registered: this
one on `main`. `chore/security-ops`, `fix/table-hardening` and
`feat/lightrag-quality` are merged (preserved commits); no other worktrees.

## Wave plan

| Wave | Deliverable | Status |
|---|---|---|
| 0 | Repo, rules, compose skeleton, config | done |
| 1 | DB models, auth/RBAC, document library API | done |
| 2 | PDF ingestion, tables, embeddings, hybrid retrieval | done |
| 3 | Typed tools + unit tests | done |
| 4 | LangGraph multi-agent workflow | done |
| 5 | Evaluation dataset + runner | done (32-question dataset) |
| 6 | React UI | done (production build passes) |
| 7 | Real CAC40 corpus, demo scenarios, review, merge | manifest verified (36 PDFs); ingest and demo run locally |
| 8 | Optional LightRAG adapter, source map, index CLI, `lightrag_query` tool | done, merged to `main` |
| 9 | LightRAG graph routing + cited graph evidence in the LangGraph run | done, merged to `main` |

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
- LightRAG: optional, disabled by default (`LIGHTRAG_ENABLED=false`), focused
  Sanofi index capped by `LIGHTRAG_MAX_CHUNKS`, file-backed workspace plus
  `source_map.json`, pinned `lightrag-hku==1.5.7` (Python 3.10).

## Notes

- 363 unit/integration tests pass (hash embeddings, no LLM key; 1 opt-in
  LightRAG integration test skipped); `ruff check app scripts tests` clean.
- LightRAG graph retrieval is merged to `main`: `graph_research` node, typed
  `lightrag_query` tool, source-map grounding to real chunks/pages, RBAC
  re-check and degraded mode.
- Final evaluation published (2026-12-13, run
  `f737e257-b0b9-4864-b1c5-327d0e1c4ece`, commit `e46fe36`, `deepseek-flash`,
  32 questions, 478 s): **25/32 passed, pass_rate 0.7812**, recall@5 0.7941,
  precision@5 0.2235, answer accuracy 0.8666, faithfulness 0.9937, citation
  correctness 0.9927, unsupported claims 0.0, routing accuracy 0.9655, tool
  selection 1.0, missing-info handling 1.0, contradiction detection 0.5,
  permission enforcement 1.0, mean latency 14,943.1 ms. Report:
  `reports/eval_full_final3.md` (gitignored).
- Failure mix (7): retrieval recall@5 = 0 with correct answers (`fin09`,
  `fin10`, `ret02`); unexpected refusal (`qua02`); expected content missing
  (`qua09`, no Dupixent mention); routing label `esg` instead of `qualitative`
  with a correct answer (`ret03`); missed contradiction after an empty
  contradiction LLM response (`con02`). No wrong-number failures, no harness
  failures.
- Post-merge pass rate is 25/32, down from 28/32 on `2e95430`. The delta is
  reported honestly and is not from wrong numbers.
- Recall recovered from 0.5392 to 0.7941 after dense retrieval moved to
  normalized embedding input and an employee-headcount plausibility guard
  rejected the implausible `employees = 420` extraction.
- Remaining limitations: precision@5 is structurally low (one expected page vs
  k=5); a merged regional table still yields one false 30,688 contradiction in
  an unmerged extraction experiment; Sanofi FY2022–FY2023 as-reported figures
  are not like-for-like with the FY2024 Opella-excluded perimeter; the LightRAG
  layer was validated on a 28-chunk Sanofi ESG index, not a corpus-wide one; no
  UI screenshots.
- Frontend production build passes.
- Correctness hardening merged to `main` (2026-12-11, `fix/agent-robustness`):
  deterministic retrieval ordering (dense + lexical, HNSW tie-break), fixed
  numeric parsing and transposed/ambiguous table headers, citations restricted
  to their own cited evidence (stored table/page text), headline and narrative
  claims require citations, contradiction units/footnotes normalized, RBAC and
  company-filter scope checked, and confidence drops when no facts verify.
- `fix/evidence-grounding` (2026-12-11): table citations quote stored table/page
  text; headline and narrative citations validated.
- `feat/lightrag` (2026-12-11): optional graph layer added, disabled by
  default. Real adapter executed once with hash embeddings and a fake extraction
  LLM (no API cost): insert → `aquery_data` → source-map → page mapping
  verified.
- `feat/lightrag-graph` (2026-12-11): qualitative/ESG questions route through a
  `graph_research` node when `LIGHTRAG_ENABLED=true`; graph passages merge into
  the evidence store as page-level citations, deduplicated, RBAC re-checked and
  non-fatal when degraded. Financial/contradiction routing unchanged.
  Period-variance unit normalization fixed (41,635 vs 41.6 billion).
- 2026-12-13: LightRAG graph retrieval and unit normalization merged to `main`
  (`fix/unit-normalization`).
- 2026-12-13: evaluation remediation merged to `main`
  (`fix/eval-remediation`, rebased onto `bb9874a`): lexical fallback ranked by
  term coverage, fiscal-year term normalization, unverified facts ignored,
  derived LLM claims flagged as calculations, citation quoting, scientific
  notation parsing.
- 2026-12-13: integration merge of `chore/security-ops`, `fix/table-hardening`
  and `feat/lightrag-quality` (preserved commits, no squash). Adds a
  tracked-secret scanner plus rotation runbook, table-extraction hardening and
  the targeted LightRAG indexer. Validated Sanofi ESG index (28 chunks) copied
  to the ignored `data/lightrag/sanofi_esg_2024/` workspace; it is runtime data,
  not committed.

