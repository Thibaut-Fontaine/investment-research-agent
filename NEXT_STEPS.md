# Next steps and axes of improvement

A phased, evidence-driven roadmap for turning the MVP into a dependable research
tool. The original "production-grade" mandate is treated as a direction, not a
single-pass deliverable: each milestone must end with measured evidence, tests
and a review before the next one starts.

## Current baseline (2026-12-13, `main` 095e915)

- **Tests:** 374 passed / 1 skipped (opt-in LightRAG integration test), hash
  embeddings with no LLM key.
- **Evaluation:** 32-question benchmark, 27/32 passed (pass rate 0.8438);
  recall@5 0.7941, citation correctness 0.9945, unsupported claims 0.0,
  routing accuracy 0.9655, mean latency 17.4 s (556 s total, real LLM).
- **Dataset shape:** 22/32 questions are Sanofi, so the benchmark is
  Sanofi-heavy and not representative of the 10-company corpus.
- **Retrieval:** dense embeddings are effectively Sanofi-only
  (`DENSE_EMBEDDING_COMPANIES`), other companies rely on lexical search and
  text-only extraction.
- **Graph layer:** LightRAG is a 28-chunk Sanofi ESG demo, disabled by default
  and validated only at that scale.
- **Corpus:** 36 PDFs, ~15,800 pages, 10 CAC40 companies, FY2022–FY2024.

Known gaps: no independent ground truth, calibration or blind holdout; lexical
research verification; Sanofi-centric retrieval; partial RBAC/adversarial
coverage; demo-grade credentials, deployment and observability.

## Principles

- **Evaluation first.** No accuracy/security claim without a reproducible
  measurement; report failures and limitations alongside wins.
- **Holdout is sacred.** Never tune prompts, retrieval parameters, thresholds
  or code against holdout results.
- **Deterministic where possible.** Numbers, metrics, units, periods and
  perimeters are validated programmatically, not by an LLM.
- **No new retrieval tech without measured gain.** Benchmark before adopting;
  keep the existing stack (FastAPI, PostgreSQL/pgvector, LangGraph, React,
  SQLAlchemy, Pydantic) and backward compatibility.
- **Minimal dependencies and infrastructure.** No Redis/Celery or extra
  frameworks unless a measured bottleneck proves the need.
- **One heavy job at a time.** Respect the shared workstation limits below.

## Milestones (sequential; each ends with review by someone who did not write it)

### 0. Baseline freeze and evaluation protocol

- Deliverables: frozen commit/report of the 32Q baseline; written evaluation
  protocol (metrics, splits, prompting, temperature, model/version pinning,
  scoring rules); sealed holdout set created and access-controlled; plan for
  independent ground-truth verification (human or separate reviewer/model
  provenance); dev/holdout manifest schema.
- Tests: schema/loader tests; holdout tamper/leak check in CI.
- Measurements: reproduce baseline run and record exact configuration.
- Exit gate: protocol reviewed and approved; holdout sealed and never used for
  tuning.

### 1. Evaluation V2

- Deliverables: dev + holdout splits across all 10 companies and categories
  (facts, calculations, ESG/qualitative, tables, restatements/perimeters,
  contradictions, cross-company, missing info, adversarial/security);
  claim-level metrics; coverage and false-abstention rates; MRR/nDCG;
  Recall@5/10; cost/latency; reproducible reports with per-company/category
  breakdowns, failure lists and confidence caveats.
- Ground truth: expected answers, atomic claims, values/units/periods,
  exact document/page evidence — independently verified, not LLM-generated
  and accepted blindly. Scale in stages; do not treat 150–200 questions as a
  quick code task.
- Tests: metric unit tests on synthetic fixtures; deterministic report output;
  regression comparison against baseline.
- Measurements: dev-set metrics for the current system; run time and API cost.
- Exit gate: verified dev set with documented limitations; holdout run only for
  reporting, not tuning.

### 2. Claim-level verification

- Deliverables: atomic claim extraction (id, type, evidence IDs, verdict);
  deterministic numeric checks bound to metric, period, unit, segment and
  perimeter (reported/restated, continuing/discontinued, organic/reported,
  constant currency, consolidated/segment, perimeter changes); semantic
  verifier calibrated against human-labelled examples, ideally using a
  separate model from the answer generator to avoid circularity; citation
  support checks; explicit acceptance/abstention policy; auditable traces.
- Tests: deterministic parser/validator edge cases; calibrated verifier
  thresholds; unsupported-material-claim rejection; contradiction disclosure.
- Measurements: false acceptance/rejection rates on labelled data; citation
  correctness; unsupported-claim and false-abstention rates on dev.
- Exit gate: measured improvement over lexical verification on dev, with no
  regression in coverage or abstention quality.

### 3. Corpus-wide retrieval

- Deliverables: dense embeddings for all 10 companies; hybrid retrieval;
  cross-encoder reranking; metadata filters; financial normalization metadata;
  benchmark harness comparing lexical, dense, hybrid and reranked configs on
  identical queries/ground truth.
- Measurements: Recall@5/10, MRR/nDCG, DB size, indexing time/cost, query
  latency; adopt a change only if it shows a measured gain within resource
  budgets.
- Tests: retrieval/RBAC regression tests; deterministic ranking; migration
  compatibility.
- Exit gate: documented benchmark table; any adopted change justified by
  measured improvement; rejected experiments recorded.

### 4. Security and adversarial testing

- Deliverables: full RBAC matrix over documents, pages, tables, graph evidence,
  citations, search results and history (roles equity/esg/credit/admin); tests
  for direct-ID access, indirect leakage, privilege escalation and cross-user
  access; prompt-injection and retrieval-poisoning tests with malicious PDFs
  and graph-extraction/verifier attempts; content treated as untrusted data;
  rate limiting and audit logging; removal of demo credentials/defaults with a
  migration plan; strict CORS/upload limits; dev/prod compose separation.
- Tests: automated RBAC and adversarial suites; no unauthorized disclosure.
- Measurements: denial rate (target 100% on the matrix), leakage findings,
  logged audit events; false-positive impact on legitimate queries.
- Exit gate: reviewed security report; all critical findings fixed or
  documented with a stop gate; no regressions in eval metrics.

### 5. Production engineering and observability

- Deliverables: database migrations; durable ingestion/evaluation jobs (prefer
  a minimal DB-backed queue; no Redis/Celery unless proven necessary);
  structured logging; health/readiness endpoints; model version, token, cost,
  latency and verification logging (local-first; LangSmith optional); split
  oversized modules (`app/agents/nodes.py`, `app/tools/financial.py`) behind
  regression tests.
- Tests: migration up/down; job retry/recovery after restart; logging schema;
  refactor regression parity.
- Measurements: job success/recovery, latency and cost per query, log coverage.
- Exit gate: reviewed runbook; all modules refactored without behavior change;
  operational gaps listed honestly.

## Quality targets (hypotheses, not commitments)

The original mandate's numbers are treated as directional hypotheses to be
validated on an independently verified holdout, not promises:

- Holdout answer correctness >= 95%.
- Claim-level citation correctness >= 98%.
- Zero unsupported material claims in the validated holdout benchmark.
- 100% deterministic numeric validation of accepted financial claims.
- Recall@10 >= 90%.
- 100% correct RBAC denials and no unauthorized disclosure.

Caveats: zero unsupported claims can be gamed by refusing to answer, so always
report coverage and false-abstention alongside it; small holdout samples need
confidence intervals and explicit small-sample caveats; targets must never
justify weakening tests or tuning on holdout. Report actual results honestly,
including failures.

## Machine and resource constraints

- Shared workstation: 8 vCPU / ~6.7 GiB RAM with Docker running another
  project. One heavy job at a time, keep ~1.5 GiB available and one vCPU free,
  and check memory/load before runs.
- Current 32-question real-LLM run takes ~9 minutes; a 150–200 question run
  takes ~45–60 minutes per configuration, and multiple configurations mean
  hours plus API cost. Budget eval runs explicitly.
- No local LLM; LLM calls use the provider API. Use batch CPU embeddings and
  serialize reranking/table extraction to fit the memory budget.
- TLS, backups and dependency/container vulnerability scanning require a real
  deployment target; do not pretend a workstation setup provides them.

## Non-goals and stop gates

- No rewrite, new vector database, extra agent framework or new infrastructure
  without measured need.
- No claiming "production deployment" from a workstation demo; deployment
  hardening is staged and scoped to an actual target environment.
- Do not automate all milestones in one pass; one milestone per task/branch
  with review.
- Stop and reassess if ground truth is not independently verified, if a change
  does not show measured improvement, if the machine budget is exceeded, or if
  security findings are left unresolved.
