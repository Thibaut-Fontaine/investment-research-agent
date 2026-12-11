# Evaluation

The evaluation framework is a first-class part of the project, not a notebook.
It is reproducible, stored in the database, and rendered as JSON + Markdown.

## Dataset

`eval/dataset.json` contains 30+ questions with:

| Field | Meaning |
|---|---|
| `id`, `question`, `category` | identity and category |
| `company`, `periods` | expected entity and periods |
| `expected_answer` | short reference answer (keyword coverage) |
| `expected_numbers` | numeric values with tolerance |
| `expected_sources` | document title and page (page ±1) |
| `expected_intent` | expected routing intent (use `a\|b` for alternatives) |
| `expected_tools` | tools that must appear in the trace |
| `should_refuse` | corpus has insufficient evidence |
| `expect_contradiction` | a contradiction must be surfaced |
| `user_role` | role used for retrieval |
| `restricted_document_title` | RBAC test target |
| `retrieval_query`, `filters` | optional retrieval-only overrides |

Categories: `financial_comparison`, `retrieval`, `qualitative`,
`contradiction`, `missing_evidence`, `permission`.

## Metrics

| Metric | Definition |
|---|---|
| Recall@K | expected sources found in top-K retrieved passages / expected sources |
| Precision@K | matched sources / retrieved passages |
| Answer accuracy | expected numbers found (tolerance) or keyword coverage of the expected answer |
| Faithfulness | numeric claims whose numbers appear in their cited excerpts |
| Citation correctness | numeric facts whose value appears in at least one cited page |
| Unsupported claims | share of claims marked unsupported (lower is better) |
| Routing accuracy | expected intent equals the graph's intent |
| Tool selection | expected tools are a subset of executed tools |
| Missing-info handling | refusal rate on `should_refuse` questions |
| Contradiction detection | expected contradictions found |
| Permission enforcement | unauthorized retrieval is denied at the data layer |
| Mean latency | end-to-end question latency |

A question passes only when its applicable checks pass. Failure cases include
the question, failing checks, the answer headline/summary and retrieval details.

## Reproducibility

```bash
python scripts/run_evaluation.py --dataset eval/dataset.json --output reports/latest.md
```

- The dataset is hashed and stored on the run.
- The git commit, model and timestamps are stored.
- LLM temperature is 0.
- Retrieval, RBAC, arithmetic and verification are deterministic.
- `--offline` runs the deterministic fallback (no LLM key needed); this is the
  mode used by CI-style tests, but numeric extraction quality is lower.
- `--judge` adds an optional LLM-as-judge score; it is not part of the core
  pass/fail gate.

The API equivalent is `POST /evaluation/run` (administrator only), followed by
`GET /evaluation/runs/{id}`.

## Reading the result

A high pass rate with low `unsupported_claims` and high `citation_correctness`
means the answer is not only plausible but grounded. Retrieval recall should be
read first: if the right page is not retrieved, downstream metrics are capped.

Failures are expected on questions whose metric is not disclosed in the corpus
or whose page layout defeats table extraction. Those cases are useful: the
system should refuse or report the gap rather than fabricate a number.
