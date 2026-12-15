# Verity — Evidence-Based Investment Research Agent

A production-oriented MVP of an AI research assistant for equity and ESG
analysts. It ingests real CAC40 annual reports, sustainability reports and
results presentations, retrieves page-level evidence, and runs a LangGraph
multi-agent workflow that **verifies claims, surfaces contradictions and refuses
to speculate**.

> Research tool, not an investment recommendation system.

## What it does

- **Multi-period financial analysis** — compares revenue, net income, margins,
  emissions and other indicators across FY2022–FY2024, with absolute and
  percentage changes.
- **PDF ingestion with page references** — text and ruled-table extraction per
  page, page-aware chunks, local embeddings and PostgreSQL full-text indexing.
- **Page-level citations** — every factual claim maps to a document and page;
  click a citation in the UI to inspect the retrieved excerpt and the PDF page.
- **Evidence verification** — numeric claims are checked against the cited
  passage; unsupported statements are removed or explicitly flagged.
- **Contradiction detection** — compares values across sources (for example,
  FY2023 net sales before and after the Opella scope change) and reports both
  sides instead of silently picking one.
- **Missing-evidence refusal** — if the corpus lacks the disclosure, the
  assistant says so and does not fabricate a number.
- **Role-based retrieval** — permissions are applied in SQL before chunks reach
  the agents, with four API-key roles (equity, ESG, credit, administrator) and a
  visible demonstration for equity vs. credit analysts.
- **Optional graph retrieval (LightRAG)** — a bounded, file-backed entity/relation
  index adds qualitative context for ESG and narrative questions, and every graph
  hit is mapped back to a real chunk and page before it can be cited.
- **Reproducible evaluation** — a 32-question benchmark covering retrieval,
  faithfulness, routing, tool use, contradictions, missing evidence and RBAC.

## Demo corpus

36 public PDFs (~15,800 pages), downloaded at setup time:

| Company | Annual reports | Extra |
|---|---|---|
| LVMH, Hermès, L'Oréal, TotalEnergies, Sanofi, Schneider Electric, Airbus, BNP Paribas, AXA, Safran | FY2022, FY2023, FY2024 | 30 annual / universal registration documents |
| Sanofi | — | 3 ESG reports + 3 Q4 results presentations |

Sanofi is the focal multi-document company. BNP Paribas' FY2024 report is
restricted to credit analysts and administrators for the RBAC demo. Source URLs
and verification notes are in [`corpus/manifest.json`](corpus/manifest.json),
and the seven end-to-end scenarios (with expected values and API calls) are in
[`docs/DEMO.md`](docs/DEMO.md).

## Architecture

```mermaid
flowchart TB
    subgraph UI["Frontend"]
        WEB[React + TypeScript UI]
    end

    subgraph API["FastAPI API"]
        ROUTES[Routes]
        AUTH[API-key auth + RBAC]
        SERVICES[Services]
    end

    subgraph WORKFLOW["LangGraph workflow"]
        RESEARCH[research]
        FIN[financial]
        GRAPHR[graph_research<br/>LightRAG]
        VERIFY[verify]
        REPORT[report]
    end

    subgraph TOOLS["Typed tools"]
        SD[search_documents]
        RE[retrieve_evidence]
        ET[extract_tables]
        CF[compare_financial_periods]
        CV[calculate_variance]
        VC[verify_claim]
        CP[check_document_permissions]
        LQ[lightrag_query]
    end

    subgraph DATA["Storage"]
        PG[(PostgreSQL 16 + pgvector<br/>dense HNSW + full-text)]
        LRDATA[(LightRAG file store<br/>graph index + source_map)]
        PDFS[Public PDF corpus]
    end

    LLM[DeepSeek / OpenAI-compatible LLM]
    EMB[Local fastembed MiniLM]
    LS[LangSmith optional]
    EVAL[Evaluation harness + DB]

    WEB --> ROUTES
    ROUTES --> AUTH
    AUTH --> SERVICES
    SERVICES --> RESEARCH
    RESEARCH -->|out of scope / no evidence| REPORT
    RESEARCH -->|needs_financial| FIN
    RESEARCH -->|qualitative / ESG + LightRAG| GRAPHR
    RESEARCH -->|otherwise| VERIFY
    FIN --> VERIFY
    GRAPHR --> VERIFY
    VERIFY --> REPORT

    WORKFLOW --> TOOLS
    TOOLS --> PG
    LQ --> LRDATA
    TOOLS --> PDFS
    PG --- EMB
    WORKFLOW --> LLM
    WORKFLOW -. traces .-> LS
    SERVICES --> EVAL
    EVAL --> PG
```

- **Retrieval**: hybrid search — dense embeddings (`fastembed`,
  all-MiniLM-L6-v2) + PostgreSQL full-text search, fused with reciprocal rank
  fusion. All 36 documents are full-text indexed; dense vectors are built for
  the focal Sanofi corpus by default (set `DENSE_EMBEDDING_COMPANIES=[]` to
  embed every company).
- **Agents**: conditional LangGraph routing over five nodes (`research`,
  `financial`, `graph_research`, `verify`, `report`); see the routing table
  below.
- **Tools**: `search_documents`, `retrieve_evidence`, `extract_tables`,
  `compare_financial_periods`, `calculate_variance`, `verify_claim`,
  `check_document_permissions`, `lightrag_query` — all with Pydantic
  input/output schemas.
- **LLM**: any OpenAI-compatible endpoint; defaults to DeepSeek
  (`deepseek-flash`). A deterministic fallback runs the full pipeline without a
  key, which powers tests and offline demos.
- **Observability**: structured JSON logs + optional LangSmith traces.

Full design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

### Routing after the research node

| Condition | Next node | Behavior |
|---|---|---|
| Out-of-scope company, or no evidence retrieved | `report` | Grounded refusal; no financial or graph extraction runs |
| Financial question with company, metric and periods (`needs_financial`) | `financial` | Deterministic numeric comparison path |
| Qualitative or ESG intent, company known, and `LIGHTRAG_ENABLED=true` | `graph_research` | `lightrag_query` passages merged as page-level evidence, then verified |
| Anything else | `verify` | Standard evidence verification and reconciliation |

Financial and contradiction questions never take the graph route: a knowledge
graph adds qualitative context, not verifiable figures. Every route ends in
`verify → report` (except the refusal path, which goes straight to reporting).

## Quick start (Docker)

```bash
cp .env.example .env
# Optional but recommended: set LLM_API_KEY (DeepSeek or any OpenAI-compatible key)
docker compose up -d --build

# Download and index the public corpus inside the API container (~30-60 min,
# ~480 MB PDFs, local CPU embeddings)
docker compose exec api python scripts/download_corpus.py
docker compose exec api python scripts/ingest_corpus.py
```

Open:

- UI: <http://localhost:3000>
- API docs: <http://localhost:8000/docs>
- Health: <http://localhost:8000/health>

Demo identities (seed keys in `.env`, demo mode only):

| Role | Key | Sees |
|---|---|---|
| Equity analyst | `equity-demo-key` | Public reports, not the restricted BNP FY2024 document |
| ESG analyst | `esg-demo-key` | Public reports |
| Credit analyst | `credit-demo-key` | Public reports + restricted BNP FY2024 |
| Administrator | `admin-demo-key` | Everything + upload + evaluation |

## Local development

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
docker compose up -d db
cp .env.example .env
.venv/bin/python scripts/init_db.py
.venv/bin/python scripts/seed_users.py
.venv/bin/uvicorn app.main:app --reload --port 8000

cd frontend && npm install && npm run dev
```

The database is exposed on host port **5434** to avoid collisions with other
local PostgreSQL instances.

## LightRAG graph retrieval (optional)

The retrieval pipeline is unchanged by default. An optional graph layer adds
entity/relation context and a typed `lightrag_query` tool; it is **disabled**
(`LIGHTRAG_ENABLED=false`) unless enabled explicitly. Even with the flag on, the
graph layer only activates when an index exists under
`data/lightrag/<workspace>/source_map.json`; building that index requires an LLM
key.

Build a bounded, focused index — Sanofi's public reports only, not the full
~65k-chunk corpus:

```bash
cp .env.example .env          # set LLM_API_KEY, LIGHTRAG_ENABLED=true
.venv/bin/python scripts/index_lightrag.py --company Sanofi --limit 50
.venv/bin/python scripts/index_lightrag.py --dry-run   # selection + cost estimate
.venv/bin/python scripts/index_lightrag.py --reindex   # rebuild from scratch
```

Target a specific report and section without broad re-indexing:

```bash
# 28 public Sanofi FY2024 ESG chunks: climate/energy pages, water pages,
# then biodiversity pages. The budget is split round-robin across ranges.
LIGHTRAG_WORKSPACE=sanofi_esg_2024 LIGHTRAG_MAX_ASYNC=1 \
  .venv/bin/python scripts/index_lightrag.py --dry-run \
  --company Sanofi --doc-type esg_report \
  --keyword climate --keyword emissions --keyword energy \
  --keyword water --keyword biodiversity \
  --page-range 28-31 --page-range 44-47 --page-range 48-51 --limit 28
```

`--doc-type` is repeatable; `--keyword` (alias `--keywords`) accepts repeated
or comma-separated terms; `--page-range START-END` is repeatable and only
selects inclusive pages. Selection remains deterministic and public-only.

| Variable | Default | Purpose |
|---|---|---|
| `LIGHTRAG_ENABLED` | `false` | Master switch; off means no node, no import, no graph code |
| `LIGHTRAG_DIR` | `./data/lightrag` | Root directory for the file-backed workspace |
| `LIGHTRAG_WORKSPACE` | `investment_research` | Subdirectory holding the index and its `source_map.json` |
| `LIGHTRAG_MODE` | `hybrid` | LightRAG query mode (`local`, `global`, `hybrid`, `naive`, `mix`) |
| `LIGHTRAG_MAX_CHUNKS` | `250` | Hard cap on indexed chunks (cost bound) |
| `LIGHTRAG_COMPANIES` | `["Sanofi"]` | Companies eligible for indexing |

How it works and what it costs:

- **Focused, bounded index.** Only publicly readable chunks of
  `LIGHTRAG_COMPANIES` are indexed, capped by `LIGHTRAG_MAX_CHUNKS`; the demo
  build uses a few dozen Sanofi pages rather than the whole 15.8k-page corpus.
  `--include-restricted` exists but must not be used in a shared workspace.
- **Validated Sanofi ESG demo.** `LIGHTRAG_WORKSPACE=sanofi_esg_2024` with the
  command above indexed 28 public FY2024 ESG chunks from pages 28–30 (climate
  targets, emissions, energy), 44–45 (water/wastewater) and 48–49
  (biodiversity). At `LIGHTRAG_MAX_ASYNC=1` it took ~10 minutes and an
  estimated **$0.05** (dry-run: 28 calls, 70k input tokens, 25.2k output
  tokens). Hybrid queries for climate targets and water/biodiversity returned
  eight page-cited sources each in ~3–4 s, every citation resolved to a real
  `chunk_id`/page, RBAC filtering kept only public documents and neither query
  entered degraded mode.
- **File-backed storage.** `JsonKVStorage`, `NanoVectorDBStorage` and
  `NetworkXStorage` live under `data/lightrag/investment_research/`; generated
  index data is gitignored and never committed.
- **Source-map grounding.** One LightRAG document per stored page chunk
  (`ids=[chunk_id]`, `file_path=sanofi/2024/annual_report/<doc>_p042_c03.txt`).
  LightRAG keeps only the basename, so the filename carries document identity;
  `source_map.json` resolves both the full path and the basename back to
  `(chunk_id, document_id, page)` and is written atomically.
  `chunk_token_size=3000` guarantees no re-chunking.
- **RBAC re-check.** Graph hits are re-checked with `can_access_document` in the
  adapter, the tool and the LangGraph node before use. Restricted documents must
  not share a workspace: entity descriptions aggregate text and cannot be
  RBAC-filtered after extraction.
- **Degraded mode.** Missing package, missing/corrupt index, embedding-model
  mismatch or a failed query returns `degraded=true` with a note; the tool never
  raises and the workflow falls back to standard retrieval evidence.
- **Cost.** Roughly **$0.4–0.9** of DeepSeek tokens for 200–250 chunks at peak
  rates with `LIGHTRAG_GLEANING=0`; `--dry-run` prints the call and token
  estimate before spending anything. Indexing is one extraction call per chunk
  and is bounded by `LIGHTRAG_MAX_CHUNKS`.
- **Hidden reasoning tokens.** DeepSeek reasoning models bill hidden reasoning
  output tokens that are not visible in the prompt/response text, so the real
  cost can exceed the dry-run estimate. Budget conservatively and keep the
  chunk cap small.
- **Single writer.** The file-backed storages are single-writer: build the index
  offline and restart the API rather than indexing while the API serves queries
  from the same workspace.
- **Python 3.10 pin.** Pinned to `lightrag-hku==1.5.7`, the last release
  supporting Python 3.10. Do not install the similarly named `lightrag`
  package.
- **Tests.** The default suite never imports the package. The opt-in adapter
  test runs against the pinned API with hash embeddings and a fake extraction
  LLM:
  `LIGHTRAG_INTEGRATION=1 .venv/bin/python -m pytest tests/test_lightrag_integration.py`.

### Routing the graph into the agent workflow

With `LIGHTRAG_ENABLED=false` the workflow is unchanged: no node is added to the
run, the package is not imported, and no graph code executes. When the flag is on
and an index exists, qualitative and ESG questions with no financial metric are
routed to the dedicated `graph_research` node:

```
research -> graph_research -> verify -> report
```

- `graph_research` calls the typed `lightrag_query` tool, maps every hit back to
  a stored `(chunk, document, page)`, and merges the passages into the same
  `EvidenceItem` store used by ordinary retrieval. The call, its latency and a
  small summary appear in `routing.tool_calls`, and `route_explanation` states
  whether the graph agent ran.
- Graph passages become **normal page-level citations**: they are cited in
  `citations` (even for qualitative answers with no verified figure) and are
  deduplicated against existing evidence by chunk id and by
  document/page/excerpt.
- Every hit is re-checked with `can_access_document` in the node before use, in
  addition to the adapter and tool filters, so graph output can never widen
  access.
- Financial and contradiction questions never take the graph route: they keep
  the deterministic numeric path. Out-of-scope questions and empty retrieval
  still go straight to refusal.
- Degraded, empty or failing graph output is non-fatal. The node appends an
  explanatory note to `missing_evidence` and the request continues with the
  standard retrieval evidence.
- `LIGHTRAG_ENABLED` is the only switch; `LIGHTRAG_DIR` /
  `LIGHTRAG_WORKSPACE` select the index location and `LIGHTRAG_MODE` the query
  mode.

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | DB, corpus and model status |
| GET | `/auth/me` | Current API-key identity and role |
| GET | `/auth/demo-users` | Demo identities (only when `DEMO_MODE=true`) |
| POST | `/documents/upload` | Upload and index a PDF (admin) |
| GET | `/documents` | List documents visible to the caller's role |
| GET | `/documents/{id}` | Document metadata and index counts |
| GET | `/documents/{id}/pages/{page}` | Page text + tables (permission checked) |
| GET | `/documents/{id}/tables` | Extracted tables for a document (permission checked) |
| GET | `/documents/{id}/file` | Download the stored PDF (permission checked) |
| GET | `/documents/facets` | Companies, years and document types |
| POST | `/research/query` | Run the agent workflow |
| GET | `/research/history` | The caller's research history |
| GET | `/research/tools` | Typed tool JSON schemas |
| GET | `/research/{id}` | One stored answer |
| POST | `/evaluation/run` | Start a benchmark run (admin) |
| GET | `/evaluation/runs` | List evaluation runs (admin) |
| GET | `/evaluation/runs/{id}` | Results and failure cases (admin) |
| GET | `/evaluation/dataset` | The benchmark dataset (admin) |

All endpoints except `/health`, `/auth/demo-users` and authentication helpers
require `X-API-Key`.

## Evaluation

The benchmark contains 32 questions with expected answers, numbers, source
document/page references, expected routing, expected tools, refusal cases,
contradiction cases and permission attempts.

```bash
# With an LLM key (recommended)
.venv/bin/python scripts/run_evaluation.py --output reports/latest.md

# Deterministic fallback, no key required
.venv/bin/python scripts/run_evaluation.py --offline --output reports/latest.md
```

Metrics: Recall@K, Precision@K, answer accuracy, faithfulness, citation
correctness, unsupported claims, routing accuracy, tool selection,
missing-info handling, contradiction detection, permission enforcement and
latency. The report is written to `reports/` and stored in PostgreSQL.

See [`docs/EVALUATION.md`](docs/EVALUATION.md).

### Evaluation snapshot

<!-- EVAL_SNAPSHOT_START -->
Final run on the demo corpus with the real LLM (32 questions, run
`607cd99b-7d8f-4b0c-b78f-8e92a5fa30c3`, dataset hash `7f8476be…`, commit
`0d3393b`, 556 s):

| Metric | Value |
|---|---|
| Questions / passed | 32 / 27 |
| Pass rate (strict) | 0.8438 |
| Recall@5 / Precision@5 | 0.7941 / 0.2235 |
| Answer accuracy | 0.9098 |
| Faithfulness | 0.9951 |
| Citation correctness | 0.9945 |
| Unsupported claims | 0.0 |
| Routing accuracy | 0.9655 |
| Tool selection accuracy | 1.0 |
| Missing-info handling | 1.0 |
| Contradiction detection | 1.0 |
| Permission enforcement | 1.0 |
| Mean latency | 17,363.8 ms |

`pass_rate` is the strict benchmark metric: a question passes only when every
applicable check passes. Breakdown of the 5 remaining failures:

- **3 retrieval recall@5 = 0** (`fin09`, `fin10`, `ret02`): the expected page
  was not in the top-5 passages; the answers themselves are correct and cited.
- **`qua09` expected answer content missing**: the on-topic R&D answer does not
  name Dupixent, so keyword coverage yields answer accuracy 0.333 for that
  question.
- **`ret03` routing mismatch**: the high5+ environmental-programme question was
  routed as `esg`, expected `qualitative`; the answer itself is correct.

`qua02` (Opella disposal) and `con02` (FY2023 Scope 1+2 restatement) now pass:
qualitative plans can no longer be refused as financial, and the flattened
FY2023 CSR table yields 450,361 vs the 2024 statement's 423,222, so the
contradiction is detected on the deterministic numeric path even if the
contradiction LLM is unavailable. There are **no wrong-number failures** and
**no harness failures**. The pass rate recovered from 25/32 on `e46fe36` to
27/32; the remaining five failures were already present before this fix and
are not numeric errors. Recall stays at 0.7941, recovered earlier from 0.5392
after dense embeddings switched to normalized input text and an
employee-headcount plausibility guard was added. Precision@5 remains
structurally low (0.2235): most questions expect a single page against
`k = 5` retrieved passages, so read recall before precision.
<!-- EVAL_SNAPSHOT_END -->

## Tests

374 tests pass against PostgreSQL with hash embeddings and no LLM key; the
opt-in LightRAG integration test is skipped by default.

```bash
docker compose up -d db
LLM_API_KEY="" EMBEDDING_BACKEND=hash .venv/bin/pytest -q
```

Coverage includes:

- financial parsing, unit normalization and variance calculations;
- page-aware chunking and table splitting;
- PDF text/table extraction;
- planner routing and company/metric/period detection;
- typed tool behavior and traces, including `lightrag_query`;
- RBAC: restricted documents are invisible and denied at the retrieval layer;
- full agent workflow with deterministic LLM fallback, including the optional
  `graph_research` route, source-map grounding and degraded graph mode;
- API integration (upload, research, history, health);
- evaluation runner and permission cases.

## Project layout

```
app/
  api/            FastAPI routes and dependencies
  agents/         LangGraph nodes, planner, LLM client
  core/           config, logging, auth, tracing, errors
  db/             SQLAlchemy models, session, schema init
  ingestion/      PDF parsing, chunking, embeddings, ingestion service
  lightrag/       optional LightRAG adapter, indexer, source map, visibility
  retrieval/      hybrid pgvector + full-text search with RBAC
  schemas/        Pydantic API/tool/evaluation contracts
  services/       research, evaluation
  tools/          typed tools and financial parsing
frontend/         React + TypeScript research UI
corpus/           manifest of public source documents
eval/             reproducible 32-question evaluation dataset
scripts/          download, ingest, seed, index_lightrag, evaluate, demo
tests/            unit + integration tests
docs/             architecture, evaluation, demo walkthrough
```

## Engineering decisions

- **PostgreSQL + pgvector** instead of a separate vector database: one
  transactional store for metadata, permissions, tables, facts and embeddings;
  RBAC and retrieval compose in a single SQL query.
- **Hybrid retrieval** because financial questions mix exact terms
  ("Scope 1+2", "net sales") with semantic paraphrases.
- **LangGraph conditional routing** instead of a fixed chain: qualitative
  questions avoid unnecessary financial extraction, and empty retrieval routes
  directly to refusal.
- **Local embeddings** to keep the demo cheap, private and reproducible.
- **DeepSeek-compatible LLM** with a deterministic fallback so tests and the UI
  remain functional without a key.
- **Verification before prose**: numeric claims are extracted with quotes,
  checked against the source, and only then used in the answer.
- **Graph retrieval as an optional, bounded layer**: a small Sanofi index adds
  entity/relation context without changing default retrieval, and every passage
  is mapped back to a real chunk and page before citation.

## Limitations

- No OCR: scanned PDFs are rejected with a clear error.
- Table detection targets ruled tables and is pre-computed only for Sanofi;
  other documents use grounded LLM extraction from text.
- The annual report corpus is English; cross-language retrieval is not a goal.
- LLM extraction can vary slightly across provider versions; citations,
  retrieval and arithmetic remain deterministic.
- The LightRAG index is optional, bounded to a few dozen Sanofi chunks and not
  committed; full-corpus graph indexing is out of scope for the demo.
- Contradiction detection over-fires in at least one known case: a merged
  regional table produces a false 30,688 report. Contradictions are surfaced for
  review, not resolved automatically.
- Sanofi FY2022–FY2023 figures are as reported, while FY2024 excludes Opella, so
  year-over-year comparisons across that boundary are not like-for-like.
- This is a demonstration benchmark over public documents, not a production
  data platform or investment advice.

## Disclaimer

Verity is a research and demonstration tool. It does not provide investment
advice, recommendations, valuations or price targets, and its answers are
limited to the public documents in the demo corpus. Always verify figures
against the original filings before using them.

## License

MIT — see [LICENSE](LICENSE). Source documents remain the property of their
respective companies.

## Next steps and axes of improvement

The phased roadmap lives in [NEXT_STEPS.md](NEXT_STEPS.md). It is sequential
and evidence-driven; the quality targets there are hypotheses to validate on an
independently verified holdout, and no new retrieval tech or infrastructure is
adopted without a measured gain.

- **Evaluation:** independent ground truth, dev/holdout splits across all 10
  companies, claim-level metrics, coverage/false-abstention, cost and latency.
- **Verification:** atomic claims, deterministic numeric checks bound to
  metric/period/unit/perimeter, calibrated semantic verification, citation
  support, auditable traces.
- **Corpus-wide retrieval:** dense embeddings for all companies, hybrid and
  cross-encoder reranking, metadata filters, financial normalization — only
  after benchmarking recall, DB size, indexing cost and latency.
- **Security/adversarial:** full RBAC matrix (documents, pages, tables, graph,
  citations, search, history), prompt-injection/poisoning tests, rate limiting,
  audit logging, removal of demo defaults.
- **Ops/observability:** migrations, durable DB-backed jobs, structured logs,
  health/readiness, model/cost/latency/verification logging, module refactors
  behind regression tests.
- **Deployment hardening:** strict CORS/upload limits, dev/prod compose,
  secrets, TLS, backups and vulnerability scanning scoped to a real target.
