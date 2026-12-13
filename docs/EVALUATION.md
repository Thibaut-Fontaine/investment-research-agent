# Evaluation

The evaluation framework is a first-class part of the project, not a notebook.
It is reproducible, stored in the database, and rendered as JSON + Markdown.

## Dataset

`eval/dataset.json` contains 32 questions with:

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
`pass_rate` is the strict benchmark metric: every applicable check must pass.

## Final results

Run `55fe626f-1638-43ab-b84e-c2ef336de357`, 32 questions, `deepseek-flash`,
commit `2e95430`, dataset hash `7f8476bedc3aa307…`, 596 s, completed 2026-12-13.

| Metric | Value |
|---|---|
| Questions / passed | 32 / 28 |
| Pass rate | 0.875 |
| Recall@5 | 0.7941 |
| Precision@5 | 0.2235 |
| Answer accuracy | 0.9125 |
| Faithfulness | 0.9931 |
| Citation correctness | 0.9923 |
| Unsupported claims | 0.0 |
| Routing accuracy | 1.0 |
| Tool selection accuracy | 1.0 |
| Missing-info handling | 1.0 |
| Contradiction detection | 1.0 |
| Permission enforcement | 1.0 |
| Mean latency | 18,622.3 ms |

### Failure breakdown

| Question | Failing check | Notes |
|---|---|---|
| `fin09` | recall@5 = 0 | Correct, cited answer; the expected page never entered the top-5 passages |
| `fin10` | recall@5 = 0 | Correct, cited answer; expected page outside the top-5 |
| `ret02` | recall@5 = 0 | Correct document identified; expected page not in top-5 |
| `qua09` | answer content | On-topic R&D answer that does not name Dupixent; answer accuracy 0.333 |

All 4 failures are retrieval-ranking or expected-content checks. There are no
wrong-number failures and no harness failures: every numeric answer in the run
is grounded. Recall recovered from 0.5392 to 0.7941 after dense embeddings
moved to normalized input text and an employee-headcount plausibility guard
stopped the implausible `employees = 420` extraction.

### Caveats

- **Recall@5 is 0.7941, not near 1.0.** Three questions still miss the expected
  page in the top-5 while producing correct answers, so the metric
  under-reports answer quality.
- **Precision@5 is structurally low (0.2235).** Most questions expect one
  source page against five retrieved passages, so the ceiling is roughly 0.2
  per question. Read recall before precision.
- **One known false contradiction.** A merged regional table produces a
  spurious 30,688 report in an unmerged extraction experiment. The system
  surfaces contradictions for review; it does not decide between them.
- **Sanofi perimeter change.** FY2022–FY2023 are as reported, FY2024 excludes
  Opella, so multi-year comparisons across that boundary are not like-for-like.
- **LightRAG is validated, not benchmarked at scale.** The graph layer was
  exercised on a 5-chunk validation index; no large index was built, so the
  32-question benchmark runs on standard hybrid retrieval.
- **No screenshots.** UI behaviour is described in [`DEMO.md`](DEMO.md), not
  captured as images.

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
