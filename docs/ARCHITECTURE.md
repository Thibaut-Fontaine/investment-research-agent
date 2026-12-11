# Architecture

## System overview

```mermaid
flowchart LR
    subgraph Client
        UI[React + TypeScript]
    end
    subgraph API[FastAPI]
        R[Routes]
        AUTH[API-key auth + RBAC]
        S[Services]
    end
    subgraph Agents[LangGraph]
        RES[Research agent]
        FIN[Financial data agent]
        VER[Evidence verification agent]
        REP[Reporting agent]
    end
    subgraph Tools[Typed tools]
        SD[search_documents]
        RE[retrieve_evidence]
        ET[extract_tables]
        CF[compare_financial_periods]
        CV[calculate_variance]
        VC[verify_claim]
        CP[check_document_permissions]
    end
    subgraph Data
        PG[(PostgreSQL 16 + pgvector)]
        PDF[PDF files]
    end
    LLM[OpenAI-compatible LLM<br/>DeepSeek by default]
    LS[LangSmith optional]

    UI --> R
    R --> AUTH
    AUTH --> S
    S --> Agents
    Agents --> Tools
    Tools --> PG
    Agents --> LLM
    Agents -. traces .-> LS
    S --> PG
    S --> PDF
```

The application is deliberately layered:

| Layer | Responsibility | Location |
|---|---|---|
| API | HTTP contracts, validation, auth, errors | `app/api`, `app/main.py` |
| Services | use cases and transaction boundaries | `app/services` |
| Agents | planning, routing, extraction, verification, reporting | `app/agents` |
| Tools | typed, reusable capabilities with traces | `app/tools` |
| Retrieval | hybrid search, RBAC-aware SQL | `app/retrieval` |
| Ingestion | PDF parsing, tables, chunking, embeddings | `app/ingestion` |
| Data | SQLAlchemy models, pgvector, FTS indexes | `app/db` |

Route handlers never execute SQL or call an LLM directly. Every document or
chunk query passes through the visibility predicate in
`app/core/security.py`.

## Data model

```mermaid
erDiagram
    USERS ||--o{ RESEARCH_QUERIES : asks
    USERS ||--o{ DOCUMENTS : uploads
    DOCUMENTS ||--o{ CHUNKS : contains
    DOCUMENTS ||--o{ TABLES : contains
    DOCUMENTS ||--o{ FINANCIAL_FACTS : supports
    CHUNKS ||--o| TABLES : "retrieval chunk"
    EVALUATION_RUNS ||--o{ EVALUATION_RESULTS : contains

    USERS { uuid id string role string api_key_hash }
    DOCUMENTS { uuid id string company int fiscal_year string doc_type string[] allowed_roles int page_count }
    CHUNKS { uuid id int page_number int chunk_index text content vector embedding }
    TABLES { uuid id int page_number jsonb columns jsonb rows }
    FINANCIAL_FACTS { uuid id string metric int period float value int page_number bool verified }
    RESEARCH_QUERIES { uuid id text question jsonb answer jsonb tool_trace }
```

- Every chunk keeps its `page_number`; citations never lose page-level
  traceability.
- `documents.allowed_roles` is a PostgreSQL array. The retrieval SQL adds
  `allowed_roles @> ARRAY[role]`, so unauthorized chunks are filtered by the
  database, not after retrieval.
- Financial facts are cached with document, page, table/chunk and quote so a
  later comparison reuses verified evidence instead of re-extracting it.

## Ingestion

1. **Register**: hash the PDF, reject duplicates, store it under `data/pdfs`.
2. **Extract**: PyMuPDF text per page. Ruled-table detection
   (`page.find_tables()`) runs only on pages matching financial/ESG keywords,
   and only for the focal company by default (CPU budget).
3. **Chunk**: page-aware chunks (1,200 chars, 200 overlap) so citations remain
   exact. Tables become separate markdown chunks with the header repeated when
   split.
4. **Embed**: local `fastembed`
   (`sentence-transformers/all-MiniLM-L6-v2`, 384 dims) in batches. Dense
   vectors are built for the focal Sanofi corpus by default; every document is
   full-text indexed, and `DENSE_EMBEDDING_COMPANIES=[]` enables dense vectors
   for all companies. Tests use a deterministic hash embedder with the same
   dimension.
5. **Index**: pgvector HNSW for dense retrieval and a GIN expression index on
   `to_tsvector('english', content)` for lexical retrieval. Chunks without a
   dense vector remain searchable through the lexical branch.

The ingestion lock serializes PDFs, keeping RAM bounded on a shared machine.
Indexes are dropped during bulk loads and recreated afterwards.

## Hybrid retrieval

Dense cosine search and PostgreSQL full-text search each return up to
`RETRIEVAL_CANDIDATES` chunks. They are fused with reciprocal rank fusion:

```
score(chunk) = Σ 1 / (k + rank_i)    k = 60
```

The fused list is cut to `top_k`. Metadata filters (company, document type,
fiscal year, document IDs) and the RBAC predicate are applied inside **both**
SQL branches. `retrieve_evidence(document_ids=...)` additionally returns the
denied IDs, which powers the permission tests.

## Agent workflow

```mermaid
flowchart TD
    START([question]) --> RESEARCH[Research agent<br/>plan + retrieve]
    RESEARCH -->|out of scope / no evidence| REPORT[Reporting agent]
    RESEARCH -->|financial intent| FIN[Financial data agent]
    RESEARCH -->|qualitative / ESG / contradiction| VERIFY[Evidence verification agent]
    FIN --> VERIFY
    VERIFY --> REPORT
    REPORT --> END([structured answer])
```

With the optional graph layer enabled, qualitative and ESG questions without
financial metrics pass through an extra node:

```mermaid
flowchart LR
    RESEARCH[Research agent] -->|LIGHTRAG_ENABLED and qualitative/ESG| GRAPH[Knowledge-graph agent<br/>lightrag_query]
    GRAPH --> VERIFY[Evidence verification agent]
```

Conditional routing is explicit: non-financial questions never run the
financial agent, questions without evidence go straight to a refusal, and the
graph node is skipped entirely when `LIGHTRAG_ENABLED=false`.
Each agent calls typed tools and records name, latency, success and a small
output summary in the answer's `routing.tool_calls`.

### Research agent

- LLM planner (or deterministic fallback) extracts company, metrics, periods,
  document types and intent.
- Retrieves company-scoped evidence, then per-period evidence for financial
  questions and both annual + ESG sources for contradiction questions.
- Flags out-of-scope companies and empty retrieval.

### Financial data agent

- Calls `compare_financial_periods`, which scans stored table rows for the
  company and metric across year columns and returns candidate values with
  document/page citations.
- If tables are absent, an LLM extracts facts from retrieved passages with a
  strict contract: exact quote, evidence id, no rescaling, no guessing.
  Quotes are checked as substrings and the value must appear in the quote.
- Calls `verify_claim` on every selected value, then `calculate_variance` for
  consecutive periods. Derived figures are labelled `calculation` and carry
  the input evidence ids.

### Knowledge-graph research agent (optional)

Runs only when `LIGHTRAG_ENABLED=true`, the question is qualitative or ESG and
no financial metric applies; financial and contradiction questions keep the
deterministic numeric path.

- Calls the typed `lightrag_query` tool (LightRAG `aquery_data`, retrieval only:
  the tool never generates prose) and maps each `file_path` hit back to a
  stored `(chunk, document, page)` through `source_map.json`.
- Merges the passages into the same `EvidenceItem` store, deduplicated by chunk
  id and by document/page/excerpt, so verification and reporting treat them as
  ordinary evidence and they appear as page-level citations.
- Re-checks `can_access_document` for every hit in the node; restricted sources
  are dropped and counted, and unattributable graph text is withheld.
- Degraded (missing package, missing index, embedding mismatch, query failure)
  or empty output never fails the request: the node appends an explanatory note
  to `missing_evidence` and the workflow continues to verification with the
  standard retrieval results.
- Entity and relation text is only passed through when no source was withheld;
  it is context, never a citation, and entity descriptions aggregate text across
  chunks so restricted documents must not share a workspace.

### Evidence verification agent

- Re-checks every claim's numbers against the cited page.
- Detects cross-document numeric contradictions for the same normalized row
  label and period (1% tolerance plus a rounding floor). Scope changes and
  restatements are reported, not reconciled.
- For contradiction questions with no numeric conflict, an LLM may propose
  conflicting quotes; both quotes must be exact substrings of different
  documents or the contradiction is discarded.
- Reports unsupported claims and missing periods explicitly.

### Reporting agent

- Builds a deterministic, fully cited answer as a baseline.
- If an LLM is configured, its narrative is accepted only when every citation
  id exists and every number is grounded in cited evidence, verified facts or
  calculations. Otherwise the deterministic answer is used.
- Separates `verified_facts` from `interpretations`, surfaces contradictions and
  missing evidence, and refuses when no verified evidence exists.

## LLM and tracing

- `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` configure any OpenAI-compatible
  endpoint. Defaults target DeepSeek (`deepseek-flash`).
- If no key is configured, the full workflow still runs with deterministic
  planning, rule-based extraction and template reporting. This powers tests
  and offline demos.
- LangSmith tracing is optional (`LANGSMITH_TRACING=true` + key). The graph and
  service entry point are decorated/configured so traces appear without code
  changes.

## Security

- API-key authentication (`X-API-Key`), keys stored as SHA-256 hashes.
- Four roles: equity analyst, ESG analyst, credit analyst, administrator.
- Document-level `allowed_roles`; administrators bypass.
- Permissions are enforced in SQL, in `retrieve_evidence`, in table extraction,
  in page previews/downloads, and in the final answer's evidence set.
- The LLM receives only permitted passages.
- Prompts explicitly treat document text as untrusted data to reduce prompt
  injection risk.
- No external API keys are committed; `.env` is ignored.

## Resource design

The corpus is ~15,800 pages. Ingestion is serialized, embeddings are local and
batched, table detection is scoped, and retrieval candidate counts are bounded.
The app is designed to run on a small workstation alongside other services.

## Known limits

- Scanned PDFs are rejected (no OCR). Annual reports in the demo have text.
- Table detection covers ruled tables; narrative figures rely on grounded LLM
  extraction.
- Entity canonicalization is manifest-driven; a production system would use a
  security master.
- LLM-based extraction and narrative can vary slightly across provider
  versions. Retrieval and arithmetic are deterministic.
- The evaluation set is a demonstration benchmark over 36 public documents, not
  a statistically representative financial QA benchmark.
