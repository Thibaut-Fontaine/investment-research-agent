#!/usr/bin/env python
"""Ingest downloaded corpus PDFs with metadata, roles and page-level tables."""

import argparse
import json
import logging
import sys
from pathlib import Path

from download_corpus import target_path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.models import DocumentType, User, UserRole
from app.db.session import get_session_factory
from app.ingestion.service import ingest_pdf, sha256_file

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "corpus" / "manifest.json"
logging.getLogger("httpx").setLevel(logging.WARNING)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--company")
    parser.add_argument("--year", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reingest", action="store_true")
    args = parser.parse_args()
    configure_logging()
    settings = get_settings()
    manifest = json.loads(Path(args.manifest).read_text())
    session = get_session_factory()()
    admin = session.query(User).filter(User.role == UserRole.ADMINISTRATOR).first()
    done = skipped = failed = 0
    try:
        for company in manifest.get("companies", []):
            if args.company and args.company.lower() not in company["company"].lower():
                continue
            for report in company.get("reports", []):
                year = int(report["fiscal_year"])
                if args.year and year != args.year:
                    continue
                if args.limit and done + skipped >= args.limit:
                    break
                path = target_path(company["company"], year, report["doc_type"])
                if not path.exists():
                    print(f"missing file, skipping: {path}")
                    skipped += 1
                    continue
                title = report.get("title") or f"{company['company']} {report['doc_type']} FY{year}"
                print(f"ingesting {company['company']} FY{year} {report['doc_type']} …")
                try:
                    document = ingest_pdf(
                        session,
                        pdf_path=path,
                        title=title,
                        company=company["company"],
                        ticker=company.get("ticker"),
                        doc_type=DocumentType(report["doc_type"]),
                        fiscal_year=year,
                        source_url=report.get("url"),
                        language=report.get("language", "en"),
                        allowed_roles=report.get("allowed_roles"),
                        uploaded_by=admin,
                        metadata_extra={"manifest_title": report.get("title")},
                        reingest=args.reingest,
                        settings=settings,
                    )
                    if document.status.value == "ready":
                        done += 1
                        print(
                            f"  ready: {document.page_count} pages, "
                            f"{document.metadata_json.get('chunk_count', 0)} chunks, "
                            f"hash {sha256_file(path)[:12]}"
                        )
                    else:
                        failed += 1
                        print(f"  not ready: {document.status} {document.error}", file=sys.stderr)
                except Exception as exc:
                    session.rollback()
                    failed += 1
                    print(f"  FAILED: {exc}", file=sys.stderr)
        print(f"Done: {done} ingested, {skipped} skipped, {failed} failed.")
    finally:
        session.close()


if __name__ == "__main__":
    main()
