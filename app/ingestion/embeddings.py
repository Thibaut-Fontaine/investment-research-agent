import hashlib
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np

from app.core.config import EMBEDDING_DIM, Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    page_number: int
    chunk_index: int
    kind: str
    content: str
    table_key: tuple[int, int] | None = None


def _split_paragraphs(text: str) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    *,
    page_number: int,
    start_index: int = 0,
    size: int = 1200,
    overlap: int = 200,
    kind: str = "text",
    prefix: str = "",
) -> list[TextChunk]:
    """Split one page's text on paragraph boundaries with character overlap.

    Chunks never cross page boundaries, preserving exact page citations.
    """
    paragraphs = _split_paragraphs(text)
    chunks: list[str] = []
    current = ""
    step = max(1, size - overlap)
    for para in paragraphs:
        if len(para) > size:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            windows: list[str] = []
            while start < len(para):
                end = min(start + size, len(para))
                windows.append(para[start:end])
                if end == len(para):
                    break
                start += step
            chunks.extend(windows[:-1])
            current = windows[-1]
            continue
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap:] if overlap and current else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
    if current:
        chunks.append(current)
    result: list[TextChunk] = []
    for i, content in enumerate(chunks):
        body = f"{prefix}\n\n{content}" if prefix else content
        result.append(
            TextChunk(
                page_number=page_number,
                chunk_index=start_index + i,
                kind=kind,
                content=body.strip(),
            )
        )
    return result


def chunk_table_markdown(
    markdown: str,
    *,
    page_number: int,
    start_index: int,
    max_chars: int = 2200,
    table_label: str = "",
    table_key: tuple[int, int] | None = None,
) -> list[TextChunk]:
    """Split large markdown tables by rows, repeating the header."""
    lines = markdown.splitlines()
    header = lines[:2]
    rows = lines[2:]
    prefix = f"{table_label}\n\n" if table_label else ""
    if len(markdown) + len(prefix) <= max_chars:
        return [
            TextChunk(
                page_number=page_number,
                chunk_index=start_index,
                kind="table",
                content=(prefix + markdown).strip(),
                table_key=table_key,
            )
        ]
    chunks: list[TextChunk] = []
    group: list[str] = []
    for row in rows:
        candidate = "\n".join(header + group + [row])
        if len(candidate) + len(prefix) > max_chars and group:
            chunks.append(
                TextChunk(
                    page_number=page_number,
                    chunk_index=start_index + len(chunks),
                    kind="table",
                    content=(prefix + "\n".join(header + group)).strip(),
                    table_key=table_key,
                )
            )
            group = []
        group.append(row)
    if group:
        chunks.append(
            TextChunk(
                page_number=page_number,
                chunk_index=start_index + len(chunks),
                kind="table",
                content=(prefix + "\n".join(header + group)).strip(),
                table_key=table_key,
            )
        )
    return chunks


class Embedder(Protocol):
    backend: str
    model: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0:
        return vec
    return vec / norm


class HashEmbedder:
    """Deterministic offline embedding for tests and air-gapped demos.

    Hashes word unigrams and bigrams into a fixed-size signed vector. It is not
    a semantic model; hybrid lexical retrieval compensates in offline mode.
    """

    backend = "hash"
    dim = EMBEDDING_DIM

    def __init__(self, model: str = "hash-v1") -> None:
        self.model = model

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9&.'-]*|\d[\d.,]*", text.lower())
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        for tok in features:
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        return _normalize(vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FastEmbedder:
    backend = "fastembed"
    dim = EMBEDDING_DIM

    def __init__(self, model: str, threads: int = 6) -> None:
        from fastembed import TextEmbedding

        self.model = model
        self._model = TextEmbedding(model_name=model, threads=threads)
        logger.info("fastembed model loaded", extra={"model": model, "threads": threads})

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = [np.asarray(v, dtype=np.float32) for v in self._model.embed(texts)]
        return [_normalize(v).tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        vector = next(iter(self._model.embed([text])))
        return _normalize(np.asarray(vector, dtype=np.float32)).tolist()


@lru_cache(maxsize=4)
def _build_embedder(backend: str, model: str, threads: int) -> Embedder:
    if backend == "hash":
        return HashEmbedder(model=f"hash-{EMBEDDING_DIM}")
    return FastEmbedder(model=model, threads=threads)


def get_embedder(settings: Settings | None = None) -> Embedder:
    cfg = settings or get_settings()
    return _build_embedder(cfg.embedding_backend, cfg.embedding_model, cfg.embedding_threads)
