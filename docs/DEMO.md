# Demo script

This walkthrough covers the seven scenarios required by the brief. Run the
corpus ingestion first (`python scripts/ingest_corpus.py`).

## 1. Financial performance across three periods

UI: sign in as **Equity Analyst**, ask:

> Compare Sanofi's net sales across FY2022, FY2023 and FY2024 and calculate the changes.

API:

```bash
curl -s http://localhost:8000/research/query \
  -H "X-API-Key: equity-demo-key" \
  -H "Content-Type: application/json" \
  -d '{"question":"Compare Sanofi'"'"'s net sales across FY2022, FY2023 and FY2024 and calculate the changes."}' \
  | jq '.answer.comparisons'
```

Expected: a comparison table with one value per period, source document/page,
absolute changes and percentage changes. Verified source values are €42,997m
(FY2022), €43,070m (FY2023) and €41,081m (FY2024). The financial agent's tool
trace shows `compare_financial_periods`, `verify_claim` and `calculate_variance`.

Note: Sanofi's FY2024 report restates FY2023 net sales to €37,817m under the
new scope excluding Opella. That is why scenario 3 is a genuine contradiction
rather than a rounding difference.

## 2. Evidence from multiple documents

Ask:

> What were Sanofi's Scope 1 and 2 emissions in FY2024?

Expected: the ESG report is retrieved alongside annual-report context, each
value carries an `[E#]` citation, and clicking it opens the page excerpt.
The FY2024 market-based total is 374,349 tCO2e (Scope 1 298,485 + Scope 2
75,864), reported on page 38 of the 2024 Sustainability Statement.

Optional: with `LIGHTRAG_ENABLED=true` and a Sanofi index built
(`python scripts/index_lightrag.py --company Sanofi --limit 50`), this
qualitative ESG question routes through `graph_research`, and any graph passage
that maps back to a stored chunk appears as an ordinary page citation. With the
flag off (the default) the answer is produced by standard retrieval.

## 3. Contradiction between two sources

Ask:

> Do Sanofi's FY2023 and FY2024 annual reports conflict on FY2023 net sales?

The FY2024 report presents the "new scope excluding Opella"; its FY2023
comparative is €37,817m versus the originally reported €43,070m. Expected: a
contradiction card showing both values, documents and pages — the system
reports both instead of reconciling them silently.

## 4. Insufficient evidence

Ask:

> What was Sanofi's revenue in FY2025?

Expected: `refusal=true`, a clear "insufficient evidence" banner and an empty
comparison list. No number is invented.

## 5. Out-of-scope company

Ask:

> What was Apple's revenue in FY2024?

Expected: the planner flags the question as out of scope, routes directly to
reporting (the financial agent does not run) and refuses.

## 6. Restricted document and RBAC

Sign in as **Equity Analyst** and open the Documents page. The BNP Paribas
FY2024 report is absent. Switch to **Credit Analyst**: it appears.

API check:

```bash
# List only visible documents
curl -s http://localhost:8000/documents -H "X-API-Key: equity-demo-key" | jq '.total'

# Direct access is denied with 403
curl -s -o /dev/null -w '%{http_code}\n' \
  http://localhost:8000/documents/<BNP_DOCUMENT_ID> \
  -H "X-API-Key: equity-demo-key"

# Same document as credit analyst
curl -s -o /dev/null -w '%{http_code}\n' \
  http://localhost:8000/documents/<BNP_DOCUMENT_ID> \
  -H "X-API-Key: credit-demo-key"
```

The retrieval tool also returns the document id in `denied_document_ids` and
zero passages for the equity analyst. Permissions are applied in the SQL join,
before any chunk reaches an agent.

## 7. Evaluation and failure cases

As **Administrator**, open the Evaluation tab and run the benchmark, or:

```bash
python scripts/run_evaluation.py --output reports/latest.md
```

The report includes Recall@K, Precision@K, answer accuracy, faithfulness,
citation correctness, routing/tool selection, missing-evidence handling,
contradiction detection and permission enforcement, plus representative
failure cases.

## CLI demo

A single command exercises all seven scenarios and prints the structured
answers:

```bash
python scripts/demo.py
# or without an LLM key:
python scripts/demo.py --offline
```
