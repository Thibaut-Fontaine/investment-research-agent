# Investment Research Agent — developer commands

PY=.venv/bin
COMPOSE=docker compose

.PHONY: install db init seed ingest eval test lint run-api run-web up down logs clean

install:
	python3 -m venv .venv
	$(PY)/pip install -e '.[dev]'
	cd frontend && npm install

db:
	$(COMPOSE) up -d db

init:
	$(PY)/python scripts/init_db.py

seed:
	$(PY)/python scripts/seed_users.py

ingest:
	$(PY)/python scripts/ingest_corpus.py

eval:
	$(PY)/python scripts/run_evaluation.py --output reports/latest.md

test:
	LLM_API_KEY="" EMBEDDING_BACKEND=hash $(PY)/pytest -q

lint:
	$(PY)/ruff check app scripts tests

run-api:
	$(PY)/uvicorn app.main:app --reload --port 8000

run-web:
	cd frontend && npm run dev

up:
	$(COMPOSE) up -d --build

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f api

clean:
	rm -rf .pytest_cache .ruff_cache frontend/dist reports/*.json reports/*.md
