"""Split documents into overlapping chunks that respect paragraph and sentence boundaries."""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _split_long(paragraph: str, chunk_size: int) -> list[str]:
    """Break a paragraph longer than chunk_size at sentence boundaries (or hard-cut)."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(paragraph):
        while len(sentence) > chunk_size:  # a single huge "sentence"
            pieces.append(sentence[:chunk_size])
            sentence = sentence[chunk_size:]
        if current and len(current) + 1 + len(sentence) > chunk_size:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Greedy paragraph packing with a character overlap between consecutive chunks.

    Markdown headings are carried into the next chunk so each chunk keeps its
    section context (e.g. "## Fees" stays attached to the fee paragraph).
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    paragraphs: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) > chunk_size:
            paragraphs.extend(_split_long(para, chunk_size))
        else:
            paragraphs.append(para)

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + 2 + len(para) > chunk_size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            # start the overlap on a word boundary
            if " " in tail:
                tail = tail[tail.index(" ") + 1:]
            current = f"{tail}\n\n{para}" if tail else para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks
