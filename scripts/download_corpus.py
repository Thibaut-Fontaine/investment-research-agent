#!/usr/bin/env python
"""Download the public corpus listed in corpus/manifest.json.

Only public PDFs are downloaded. Files are verified for the %PDF signature and
stored under data/corpus/<company>/<year>_<doctype>.pdf.
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "corpus" / "manifest.json"
DATA_DIR = ROOT / "data" / "corpus"


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")[:60]


def target_path(company: str, year: int, doc_type: str) -> Path:
    return DATA_DIR / slug(company) / f"{year}_{doc_type}.pdf"


def _referer_for(url: str) -> str:
    if "se.com" in url:
        return "https://www.se.com/ww/en/about-us/investor-relations/"
    if "airbus.com" in url:
        return "https://www.airbus.com/en/investors/financial-results-and-annual-reports"
    if "totalenergies.com" in url:
        return "https://totalenergies.com/investors/publications-and-regulated-information/reports-and-publications"
    if "sanofi.com" in url:
        return "https://www.sanofi.com/en/investors/reports-and-publications"
    if "annualreports.com" in url:
        return "https://www.annualreports.com/Company/lvmh"
    return url.rsplit("/", 1)[0]


def download(client: httpx.Client, url: str, dest: Path, force: bool = False) -> bool:
    if dest.exists() and dest.stat().st_size > 100_000 and not force:
        with open(dest, "rb") as fh:
            if fh.read(5) == b"%PDF-":
                print(f"  skip {dest.name} (already downloaded)")
                return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    try:
        with client.stream("GET", url, headers={"Referer": _referer_for(url)}) as response:
            response.raise_for_status()
            total = 0
            with open(tmp, "wb") as fh:
                for chunk in response.iter_bytes(chunk_size=1024 * 256):
                    fh.write(chunk)
                    total += len(chunk)
        with open(tmp, "rb") as fh:
            if fh.read(5) != b"%PDF-":
                raise ValueError("response is not a PDF")
        if total < 50_000:
            raise ValueError(f"PDF is suspiciously small ({total} bytes)")
        tmp.replace(dest)
        print(f"  saved {dest.name} ({total / 1_048_576:.1f} MB)")
        return True
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        print(f"  FAILED {url}: {exc}", file=sys.stderr)
        return False


def iter_reports(manifest: dict, company_filter: str | None, year_filter: int | None):
    for company in manifest.get("companies", []):
        if company_filter and company_filter.lower() not in company["company"].lower():
            continue
        for report in company.get("reports", []):
            if year_filter and int(report["fiscal_year"]) != year_filter:
                continue
            if not report.get("url"):
                continue
            yield company, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--company")
    parser.add_argument("--year", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    reports = list(iter_reports(manifest, args.company, args.year))
    if args.limit:
        reports = reports[: args.limit]
    print(f"Downloading {len(reports)} PDFs into {DATA_DIR}")
    ok = 0
    with httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(300.0, connect=30.0),
        headers={
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            ),
            "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
            "Referer": "https://www.se.com/ww/en/about-us/investor-relations/",
        },
    ) as client:
        for company, report in reports:
            dest = target_path(company["company"], int(report["fiscal_year"]), report["doc_type"])
            print(f"- {company['company']} FY{report['fiscal_year']} {report['doc_type']}")
            if download(client, report["url"], dest, force=args.force):
                ok += 1
    print(f"Done: {ok}/{len(reports)} downloaded.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
