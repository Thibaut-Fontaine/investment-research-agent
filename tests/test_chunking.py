from app.ingestion.embeddings import chunk_table_markdown, chunk_text


def test_chunk_text_preserves_page_and_size():
    text = "\n\n".join(f"Paragraph {i} " + ("word " * 80) for i in range(10))
    chunks = chunk_text(text, page_number=4, size=500, overlap=50)
    assert chunks
    assert all(c.page_number == 4 for c in chunks)
    assert all(len(c.content) <= 600 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunk_text_handles_very_long_paragraph():
    text = "A" * 2500
    chunks = chunk_text(text, page_number=1, size=400, overlap=50)
    assert len(chunks) >= 6
    assert all(len(c.content) <= 420 for c in chunks)


def test_chunk_table_repeats_header_when_split():
    rows = "\n".join(f"| Revenue line {i} | {i} | {i + 1} |" for i in range(80))
    markdown = "| Label | 2024 | 2023 |\n|---|---|---|\n" + rows
    chunks = chunk_table_markdown(markdown, page_number=7, start_index=0, max_chars=600)
    assert len(chunks) > 1
    assert all("| Label | 2024 | 2023 |" in c.content for c in chunks)
    assert all(c.page_number == 7 for c in chunks)
    assert all(c.kind == "table" for c in chunks)
