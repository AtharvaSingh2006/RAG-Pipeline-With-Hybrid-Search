"""Text extraction and overlap-aware chunking for common office formats."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable

from docx import Document as WordDocument
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".md", ".html", ".htm", ".csv"}


class UnsupportedDocumentError(ValueError):
    pass


class NoTextFoundError(ValueError):
    pass


@dataclass(frozen=True)
class TextSection:
    locator: str
    text: str


@dataclass(frozen=True)
class TextChunk:
    locator: str
    index: int
    text: str


class _VisibleHTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"}:
            self.hidden_depth += 1
        elif not self.hidden_depth and tag.lower() in {"p", "div", "br", "li", "tr", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript", "svg"} and self.hidden_depth:
            self.hidden_depth -= 1
        elif not self.hidden_depth and tag.lower() in {"p", "div", "li", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden_depth:
            self.parts.append(data)


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_sections(filename: str, data: bytes) -> list[TextSection]:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(f"Unsupported file type: {suffix or '(no extension)'}")

    sections: list[TextSection] = []
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        for page_number, page in enumerate(reader.pages, start=1):
            text = _clean_text(page.extract_text() or "")
            if text:
                sections.append(TextSection(f"Page {page_number}", text))
    elif suffix == ".docx":
        document = WordDocument(io.BytesIO(data))
        blocks = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        for table_index, table in enumerate(document.tables, start=1):
            for row_index, row in enumerate(table.rows, start=1):
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    blocks.append(f"Table {table_index}, row {row_index}: " + " | ".join(cells))
        if blocks:
            sections.append(TextSection("Document", _clean_text("\n\n".join(blocks))))
    elif suffix == ".pptx":
        presentation = Presentation(io.BytesIO(data))
        for slide_number, slide in enumerate(presentation.slides, start=1):
            blocks = []
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text.strip():
                    blocks.append(shape.text)
                elif getattr(shape, "has_table", False):
                    for row in shape.table.rows:
                        values = [cell.text.strip() for cell in row.cells]
                        if any(values):
                            blocks.append(" | ".join(values))
            if blocks:
                sections.append(TextSection(f"Slide {slide_number}", _clean_text("\n".join(blocks))))
    elif suffix == ".xlsx":
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        try:
            for sheet in workbook.worksheets:
                for row_number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                    values = [str(value).strip() if value is not None else "" for value in row]
                    if any(values):
                        sections.append(TextSection(f"Sheet {sheet.title}, row {row_number}", " | ".join(values)))
        finally:
            workbook.close()
    elif suffix == ".csv":
        decoded = data.decode("utf-8-sig", errors="replace")
        rows = csv.reader(io.StringIO(decoded))
        sections = [TextSection(f"Row {row_number}", " | ".join(cell.strip() for cell in row))
                    for row_number, row in enumerate(rows, start=1) if any(cell.strip() for cell in row)]
    elif suffix in {".html", ".htm"}:
        parser = _VisibleHTML()
        parser.feed(data.decode("utf-8-sig", errors="replace"))
        text = _clean_text("".join(parser.parts))
        if text:
            sections.append(TextSection("Document", text))
    else:
        text = _clean_text(data.decode("utf-8-sig", errors="replace"))
        if text:
            sections.append(TextSection("Document", text))

    sections = [TextSection(section.locator, _clean_text(section.text)) for section in sections]
    sections = [section for section in sections if section.text]
    if not sections:
        raise NoTextFoundError("No readable text was found. Scanned PDFs need OCR before upload.")
    return sections


def _split_section(text: str, size: int, overlap: int) -> Iterable[str]:
    start = 0
    length = len(text)
    while start < length:
        hard_end = min(start + size, length)
        end = hard_end
        if hard_end < length:
            minimum = start + int(size * 0.6)
            candidates = [text.rfind("\n\n", minimum, hard_end), text.rfind("\n", minimum, hard_end)]
            sentence = max(text.rfind(mark, minimum, hard_end) for mark in (". ", "? ", "! "))
            candidates.append(sentence + 1 if sentence >= 0 else -1)
            boundary = max(candidates)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            yield piece
        if end >= length:
            break
        start = max(end - overlap, start + 1)


def chunk_sections(sections: list[TextSection], size: int, overlap: int) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for section in sections:
        for part in _split_section(section.text, size, overlap):
            chunks.append(TextChunk(section.locator, len(chunks), part))
    return chunks
