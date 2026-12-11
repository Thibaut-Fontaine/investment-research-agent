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
  the agents, with a visible demonstration for equity vs. credit analysts.
- **Reproducible evaluation** — a 30+ question benchmark covering retrieval,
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
flowchart LR
    UI[React + TypeScript] --> API[FastAPI + RBAC]
    API --> SERVICES[Services]
    SERVICES --> GRAPH[LangGraph]
    GRAPH --> RES[Research]
    RES -->|financial| FIN[Financial data]
    RES -->|qualitative / contradiction| VER[Verification]
    FIN --> VER
    VER --> REP[Reporting]
    GRAPH --> TOOLS[Typed tools]
    TOOLS --> DB[(PostgreSQL + pgvector)]
    GRAPH --> LLM[DeepSeek / OpenAI-compatible]
    GRAPH -. optional .-> LS[LangSmith]
```

- **Retrieval**: hybrid search — dense embeddings (`fastembed`,
  all-MiniLM-L6-v2) + PostgreSQL full-text search, fused with reciprocal rank
  fusion. All 36 documents are full-text indexed; dense vectors are built for
  the focal Sanofi corpus by default (set `DENSE_EMBEDDING_COMPANIES=[]` to
  embed every company).
- **Agents**: conditional LangGraph routing; non-financial questions skip the
  financial agent, and questions without evidence go directly to a grounded
  refusal.
- **Tools**: `search_documents`, `retrieve_evidence`, `extract_tables`,
  `compare_financial_periods`, `calculate_variance`, `verify_claim`,
  `check_document_permissions` — all with Pydantic input/output schemas.
- **LLM**: any OpenAI-compatible endpoint; defaults to DeepSeek
  (`deepseek-flash`). A deterministic fallback runs the full pipeline without a
  key, which powers tests and offline demos.
- **Observability**: structured JSON logs + optional LangSmith traces.

Full design: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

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

## Optional knowledge-graph index (LightRAG)

The retrieval pipeline is unchanged by default. An optional graph layer adds
entity/relation context and a typed `lightrag_query` tool; it is **disabled**
unless all of the following are true: `LIGHTRAG_ENABLED=true`, an index exists
under `data/lightrag/<workspace>/source_map.json`, and the LLM key is set.

```bash
cp .env.example .env          # set LLM_API_KEY, LIGHTRAG_ENABLED=true
.venv/bin/python scripts/index_lightrag.py --dry-run          # selection + cost estimate
.venv/bin/python scripts/index_lightrag.py --limit 50         # bounded build, Sanofi only
.venv/bin/python scripts/index_lightrag.py --reindex          # rebuild from scratch
```

- Pinned to `lightrag-hku==1.5.7`, the last release supporting Python 3.10.
  Do not install the similarly named `lightrag` package.
- File-backed storages (`JsonKVStorage`, `NanoVectorDBStorage`,
  `NetworkXStorage`) under `data/lightrag/investment_research/`; generated data
  is gitignored and never committed.
- One LightRAG document per stored page chunk (`ids=[chunk_id]`,
  `file_path=sanofi/2024/annual_report/<doc>_p042_c03.txt`). LightRAG keeps only
  the basename, so the filename carries document identity; the sidecar
  `source_map.json` resolves both the full path and LightRAG's basename back to
  `(chunk_id, document_id, page)` and is written atomically.
  `chunk_token_size=3000` guarantees no re-chunking.
- Only publicly readable chunks of `LIGHTRAG_COMPANIES` (default Sanofi) are
  indexed. Restricted documents must not share a workspace: entity descriptions
  aggregate text and cannot be RBAC-filtered after extraction. Query results are
  still re-checked against `can_access_document` before being returned.
- Cost: about **$0.4–0.9** for 200 chunks with DeepSeek at peak rates
  (`LIGHTRAG_GLEANING=0`). Indexing is one extraction call per chunk and is
  bounded by `LIGHTRAG_MAX_CHUNKS=250`.
- Missing package, missing/corrupt index, embedding-model mismatch or a failed
  query returns `degraded=true` with a note; the tool never raises and the
  agents fall back to the normal retrieval tools.
- The default suite never imports the package. To run the opt-in adapter test
  against the pinned API with hash embeddings and a fake extraction LLM:
  `LIGHTRAG_INTEGRATION=1 .venv/bin/python -m pytest tests/test_lightrag_integration.py`.

### Routing the graph into the agent workflow

With `LIGHTRAG_ENABLED=false` (the default) the workflow is unchanged: no node
is added to the run and no graph code executes. When the flag is on and an
index exists, the research agent routes **qualitative and ESG questions with no
financial metric** to a dedicated `graph_research` node:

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
- `LIGHTRAG_ENABLED` is the only switch. The focused index (Sanofi only by
  default) is file-backed under `LIGHTRAG_DIR/LIGHTRAG_WORKSPACE`; storage is
  **single-writer**, so build the index offline and restart the API instead of
  indexing while the API serves queries from the same workspace.
- Cost: about **$0.4–0.9** of DeepSeek tokens for the 250-chunk default subset
  at peak rates (`LIGHTRAG_GLEANING=0`); queries mostly cost one keyword
  extraction call plus embedding CPU, and graph retrieval itself does not
  generate prose.

## API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/documents/upload` | Upload and index a PDF (admin) |
| GET | `/documents` | List documents visible to the caller's role |
| GET | `/documents/{id}` | Document metadata and index counts |
| GET | `/documents/{id}/pages/{page}` | Page text + tables (permission checked) |
| GET | `/documents/facets` | Companies, years and document types |
| POST | `/research/query` | Run the agent workflow |
| GET | `/research/history` | The caller's research history |
| GET | `/research/{id}` | One stored answer |
| GET | `/research/tools` | Typed tool JSON schemas |
| POST | `/evaluation/run` | Start a benchmark run (admin) |
| GET | `/evaluation/runs/{id}` | Results and failure cases (admin) |
| GET | `/health` | DB, corpus and model status |

All endpoints except `/health` and the demo/login helpers require
`X-API-Key`.

## Evaluation

The benchmark contains 30+ questions with expected answers, numbers, source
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
To be generated on the demo corpus. Run the command above and open
`reports/latest.md`.
<!-- EVAL_SNAPSHOT_END -->

## Tests

```bash
docker compose up -d db
LLM_API_KEY="" EMBEDDING_BACKEND=hash .venv/bin/pytest -q
```

Coverage includes:

- financial parsing and variance calculations;
- page-aware chunking and table splitting;
- PDF text/table extraction;
- planner routing and company/metric/period detection;
- typed tool behavior and traces;
- RBAC: restricted documents are invisible and denied at the retrieval layer;
- full agent workflow with deterministic LLM fallback;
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
  retrieval/      hybrid pgvector + full-text search with RBAC
  schemas/        Pydantic API/tool/evaluation contracts
  services/       research, evaluation
  tools/          typed tools and financial parsing
frontend/         React + TypeScript research UI
corpus/           manifest of public source documents
eval/             reproducible evaluation dataset
scripts/          download, ingest, seed, evaluate, demo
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

## Limitations

- No OCR: scanned PDFs are rejected with a clear error.
- Table detection targets ruled tables and is pre-computed only for Sanofi;
  other documents use grounded LLM extraction from text.
- The annual report corpus is English; cross-language retrieval is not a goal.
- LLM extraction can vary slightly across provider versions; citations,
  retrieval and arithmetic remain deterministic.
- This is a demonstration benchmark over public documents, not a production
  data platform or investment advice.

## License

MIT — see [LICENSE](LICENSE). Source documents remain the property of their
respective companies.
