# Investment Research Agent — project rules

Working mode: Full (2026-12-11)

## Objective

Production-oriented MVP of an evidence-based investment research assistant.
It ingests real public annual/ESG reports for CAC40 companies, retrieves
page-level evidence, orchestrates specialist agents with LangGraph, verifies
claims, and reports citations, contradictions and missing evidence. It is a
research tool, not an investment recommendation system.

## Scope guardrails

- Only this repository. No unrelated GitHub repositories, no VPS changes.
- No fabricated financial data. Everything in the demo corpus comes from
  publicly available PDFs with source URLs in `corpus/manifest.json`.
- Do not commit `.env`, downloaded PDFs, database dumps or API keys.
- Keep dependencies minimal and justified in the README.
- Ask before adding paid services or account-limited features.

## Working mode commitments (Full)

- One branch/worktree per task; this build uses `feat/mvp` in
  `../investment_agent-wt`.
- Structured wave plan and status in `STATUS.md`.
- A review pass by an agent/developer who did not write the code before merge.
- Squash merge into `main`, remove the worktree, leave no background jobs.
- Resource budget: this workstation is shared (8 vCPU, ~6.7 GiB RAM, Docker
  already runs another project). Run one heavy job at a time, keep >= 1.5 GiB
  available and one vCPU free.

## Commands

```bash
# local dev
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
docker compose up -d db
.venv/bin/alembic upgrade head   # or scripts/init_db.py
.venv/bin/uvicorn app.main:app --reload --port 8000
cd frontend && npm install && npm run dev

# tests (needs the test database from compose)
.venv/bin/pytest -q

# corpus
.venv/bin/python scripts/download_corpus.py
.venv/bin/python scripts/ingest_corpus.py

# evaluation
.venv/bin/python scripts/run_evaluation.py --output reports/latest.md
```

## Conventions

- Python 3.10+, full type hints, Pydantic v2 schemas at boundaries.
- API -> services -> agents/tools -> data access; no SQL in route handlers.
- All retrieval must apply RBAC in SQL before returning chunks.
- Every factual claim in an answer carries at least one evidence id that maps
  to a real chunk and page.
- Tests that need PostgreSQL are marked `integration`; unit tests must run
  without network or an LLM key.
