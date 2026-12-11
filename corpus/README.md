# Demo corpus

`manifest.json` lists the public source documents used by the demo. All files
are public annual reports, universal registration documents, sustainability
reports and results presentations. They are downloaded locally and are **not**
committed to this repository.

## Coverage

- 10 CAC40 companies: LVMH, Hermès, L'Oréal, TotalEnergies, Sanofi,
  Schneider Electric, Airbus, BNP Paribas, AXA, Safran.
- Annual reports / universal registration documents for FY2022, FY2023 and
  FY2024 (30 documents).
- Sanofi ESG reports for FY2022, FY2023 and FY2024 (3 documents).
- Sanofi Q4 results presentations for FY2022, FY2023 and FY2024 (3 documents).
- Total: 36 PDFs, ~15,800 pages.

Sanofi is the focal company for multi-document comparison because it has
annual reports, standalone ESG reports and results presentations for the same
three periods. That enables contradictions such as the FY2023 net sales scope
change introduced with the Opella disposal in the 2024 presentation.

BNP Paribas' FY2024 report is annotated as **credit / administrator only** to
demonstrate that access control is enforced during retrieval, not only in the
final answer.

## Download and ingest

```bash
python scripts/download_corpus.py
python scripts/ingest_corpus.py
```

URLs were verified on 2026-12-11 with HTTP range requests and PDF signature
checks. Some corporate servers (se.com, totalenergies.com) apply bot
protection; the downloader uses browser headers and mirrors where necessary.
Table pre-extraction is limited to Sanofi by default because ruled-table
detection is CPU-heavy on 15k+ pages. Other documents retain full text and are
queried with the on-demand `extract_tables` tool or grounded LLM extraction.

## Legal

The documents remain the property of their respective companies and are used
here solely to demonstrate a research workflow. This repository is not
affiliated with any of the companies and does not provide investment advice.
