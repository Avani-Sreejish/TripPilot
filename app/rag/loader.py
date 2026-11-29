"""Load visa / travel-policy documents (PDF, Markdown, plain text) into pages with metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}

_FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass
class Page:
    text: str
    metadata: dict = field(default_factory=dict)


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Split simple `key: value` YAML-style front matter from the body."""
    match = _FRONTMATTER.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip('"')
    return meta, text[match.end():]


def _guess_country(path: Path) -> str:
    # "japan_visa_rules.pdf" -> "japan"
    return path.stem.split("_")[0].lower()


def load_file(path: Path) -> list[Page]:
    base = {"source": path.name, "country": _guess_country(path), "title": path.stem}

    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for number, pdf_page in enumerate(reader.pages, start=1):
            text = (pdf_page.extract_text() or "").strip()
            if text:
                pages.append(Page(text=text, metadata={**base, "page": number}))
        return pages

    raw = path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    merged = {**base, **{k: v for k, v in meta.items() if v}}
    merged["country"] = merged["country"].lower()
    return [Page(text=body.strip(), metadata={**merged, "page": 1})]


def load_directory(directory: Path) -> list[Page]:
    pages: list[Page] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            pages.extend(load_file(path))
    return pages
