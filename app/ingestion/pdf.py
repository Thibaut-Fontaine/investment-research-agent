import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz

from app.core.exceptions import IngestionError


@dataclass
class ParsedTable:
    page_number: int
    table_index: int
    columns: list[str]
    rows: list[list[str]]
    markdown: str
    caption: str | None = None


@dataclass
class ParsedPage:
    number: int
    text: str
    tables: list[ParsedTable] = field(default_factory=list)
    has_text: bool = True


@dataclass
class ParsedDocument:
    pages: list[ParsedPage]
    page_count: int
    metadata: dict[str, Any]
    warnings: list[str] = field(default_factory=list)


def _clean_cell(value: Any, max_len: int = 500) -> str:
    if value is None:
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text[:max_len]


def _rows_to_markdown(columns: list[str], rows: list[list[str]]) -> str:
    def esc(cell: str) -> str:
        return cell.replace("|", "\\|") or " "

    header = columns or [f"col_{i + 1}" for i in range(max((len(r) for r in rows), default=0))]
    lines = ["| " + " | ".join(esc(c) for c in header) + " |"]
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        padded = row + [""] * (len(header) - len(row))
        lines.append("| " + " | ".join(esc(c) for c in padded[: len(header)]) + " |")
    return "\n".join(lines)


def _extract_table(page: fitz.Page, table: Any, index: int) -> ParsedTable | None:
    try:
        raw_rows = table.extract()
    except Exception:
        return None
    cleaned: list[list[str]] = []
    for raw in raw_rows or []:
        row = [_clean_cell(c) for c in raw]
        if any(cell for cell in row):
            cleaned.append(row)
    if len(cleaned) < 2:
        return None
    width = max(len(r) for r in cleaned)
    if width < 2:
        return None
    # Drop empty trailing columns.
    keep = [i for i in range(width) if any(r[i].strip() for r in cleaned if i < len(r))]
    if len(keep) < 2:
        return None
    cleaned = [[r[i] if i < len(r) else "" for i in keep] for r in cleaned]
    columns = cleaned[0]
    body = cleaned[1:]
    if not body:
        return None
    markdown = _rows_to_markdown(columns, body)
    return ParsedTable(
        page_number=page.number + 1,
        table_index=index,
        columns=columns,
        rows=body[:300],
        markdown=markdown,
    )


def _caption_for(page: fitz.Page, bbox: fitz.Rect | None) -> str | None:
    if bbox is None:
        return None
    try:
        above = fitz.Rect(0, max(0, bbox.y0 - 45), page.rect.width, bbox.y0)
        text = page.get_text("text", clip=above).strip().splitlines()
        if text:
            return re.sub(r"\s+", " ", text[-1]).strip()[:300]
    except Exception:
        return None
    return None


def parse_pdf(
    path: str | Path,
    *,
    extract_tables: bool = True,
    table_keywords: list[str] | None = None,
    max_pages: int | None = None,
) -> ParsedDocument:
    """Extract page text and ruled tables from a PDF.

    Table extraction is limited to pages whose text matches financial/ESG
    keywords, which keeps ingestion fast and avoids parsing every layout.
    """
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise IngestionError(f"PDF not found: {pdf_path}")
    warnings: list[str] = []
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:  # pragma: no cover - depends on corrupt input
        raise IngestionError(f"Cannot open PDF: {exc}") from exc

    keywords = [k.lower() for k in (table_keywords or [])]
    keyword_re = re.compile("|".join(re.escape(k) for k in keywords), re.I) if keywords else None
    pages: list[ParsedPage] = []
    try:
        page_limit = min(doc.page_count, max_pages) if max_pages else doc.page_count
        for page_index in range(page_limit):
            page = doc.load_page(page_index)
            try:
                # Natural reading order is dramatically faster than sort=True
                # on design-heavy annual reports (~37x in benchmarks) and is
                # sufficient for page-level retrieval.
                text = page.get_text("text") or ""
            except Exception:
                text = ""
            has_text = len(text.strip()) >= 20
            if not has_text:
                warnings.append(f"page {page_index + 1}: little or no extractable text")
            tables: list[ParsedTable] = []
            if extract_tables and has_text and (keyword_re is None or keyword_re.search(text)):
                try:
                    finder = page.find_tables()
                    for t_index, table in enumerate(finder.tables):
                        parsed = _extract_table(page, table, t_index)
                        if parsed is not None:
                            parsed.caption = _caption_for(page, getattr(table, "bbox", None))
                            tables.append(parsed)
                except Exception as exc:  # pragma: no cover - malformed layouts
                    warnings.append(f"page {page_index + 1}: table extraction failed ({exc})")
            pages.append(
                ParsedPage(
                    number=page_index + 1,
                    text=re.sub(r"[ \t]+\n", "\n", text).strip(),
                    tables=tables,
                    has_text=has_text,
                )
            )
        metadata: dict[str, Any] = dict(doc.metadata or {})
        page_count = doc.page_count
    finally:
        doc.close()

    if not any(p.has_text for p in pages):
        raise IngestionError(
            "The PDF contains no extractable text (likely a scanned document). OCR is not enabled."
        )
    metadata["pages_processed"] = len(pages)
    return ParsedDocument(pages=pages, page_count=page_count, metadata=metadata, warnings=warnings)
