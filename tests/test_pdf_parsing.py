from pathlib import Path

import fitz

from app.ingestion.pdf import parse_pdf


def _make_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Consolidated key figures", fontsize=16)
    page.insert_text((72, 120), "Revenue 41,635 million euros", fontsize=11)
    # Draw a ruled table so PyMuPDF can detect it.
    x0, y0, x1, y1 = 72, 160, 500, 240
    for y in (y0, y0 + 40, y1):
        page.draw_line((x0, y), (x1, y))
    for x in (x0, x0 + 80, x0 + 200, x0 + 340, x1):
        page.draw_line((x, y0), (x, y1))
    page.insert_text((x0 + 5, y0 + 25), "Metric", fontsize=9)
    page.insert_text((x0 + 205, y0 + 25), "2024", fontsize=9)
    page.insert_text((x0 + 345, y0 + 25), "2023", fontsize=9)
    page.insert_text((x0 + 5, y0 + 65), "Revenue", fontsize=9)
    page.insert_text((x0 + 205, y0 + 65), "48,200", fontsize=9)
    page.insert_text((x0 + 345, y0 + 65), "45,000", fontsize=9)
    doc.save(path)
    doc.close()


def test_parse_pdf_extracts_text_and_tables(tmp_path):
    path = tmp_path / "report.pdf"
    _make_pdf(path)
    parsed = parse_pdf(path, extract_tables=True, table_keywords=["revenue", "consolidated"])
    assert parsed.page_count == 1
    assert parsed.pages[0].has_text
    assert "41,635" in parsed.pages[0].text
    assert len(parsed.pages[0].tables) >= 1
    table = parsed.pages[0].tables[0]
    assert table.page_number == 1
    assert "Revenue" in table.markdown
    assert any("48,200" in row for row in table.rows)


def test_parse_pdf_rejects_missing_file(tmp_path):
    from app.core.exceptions import IngestionError

    try:
        parse_pdf(tmp_path / "missing.pdf")
    except IngestionError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected IngestionError")
