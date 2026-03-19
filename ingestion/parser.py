"""
ingestion/parser.py
Multi-format document parser. Handles PDF, DOCX, TXT, JSON (Slack exports).
Returns a list of ParsedChunk objects ready for embedding + extraction.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pdfplumber
from docx import Document as DocxDocument
from loguru import logger


@dataclass
class ParsedChunk:
    """A single parseable unit from a document."""
    text: str
    source_file: str
    page: int = 0
    section: str = ""
    author: str = ""
    timestamp: str = ""
    element_type: str = "NarrativeText"   # NarrativeText | Table | Header | ListItem
    metadata: dict = field(default_factory=dict)

    @property
    def doc_name(self) -> str:
        return Path(self.source_file).stem

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "source_file": self.source_file,
            "page": self.page,
            "section": self.section,
            "author": self.author,
            "timestamp": self.timestamp,
            "element_type": self.element_type,
            **self.metadata,
        }


class DocumentParser:
    """Parses various document formats into ParsedChunk lists."""

    SUPPORTED = {".pdf", ".docx", ".txt", ".json", ".md"}

    def parse(self, file_path: str | Path) -> list[ParsedChunk]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() not in self.SUPPORTED:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        logger.info("Parsing: {}", path.name)
        dispatch = {
            ".pdf":  self._parse_pdf,
            ".docx": self._parse_docx,
            ".txt":  self._parse_txt,
            ".md":   self._parse_txt,
            ".json": self._parse_json_slack,
        }
        chunks = list(dispatch[path.suffix.lower()](path))
        logger.info("  → {} chunks from {}", len(chunks), path.name)
        return chunks

    # ─── PDF ──────────────────────────────────────────────────────────────────

    def _parse_pdf(self, path: Path) -> Iterator[ParsedChunk]:
        """Extract text and tables from PDF, preserving page numbers."""
        current_section = ""
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                # Extract narrative text
                text = page.extract_text(x_tolerance=3, y_tolerance=3)
                if text:
                    # Detect section headers (ALL CAPS lines or numbered headings)
                    lines = text.split("\n")
                    for line in lines:
                        stripped = line.strip()
                        if self._is_header(stripped):
                            current_section = stripped
                    # Yield the page as a chunk
                    yield ParsedChunk(
                        text=text.strip(),
                        source_file=str(path),
                        page=page_num,
                        section=current_section,
                        element_type="NarrativeText",
                    )

                # Extract tables as structured text
                tables = page.extract_tables()
                for table in tables:
                    if not table:
                        continue
                    table_text = self._table_to_text(table)
                    if table_text.strip():
                        yield ParsedChunk(
                            text=table_text,
                            source_file=str(path),
                            page=page_num,
                            section=current_section,
                            element_type="Table",
                        )

    def _is_header(self, line: str) -> bool:
        if not line or len(line) > 120:
            return False
        # Numbered heading: "1.", "1.1", "Article 7"
        if re.match(r"^(\d+\.|\d+\.\d+|Article\s+\d+|Section\s+\d+)", line, re.IGNORECASE):
            return True
        # Short all-caps line
        if line.isupper() and 3 < len(line) < 80:
            return True
        return False

    def _table_to_text(self, table: list[list]) -> str:
        """Convert pdfplumber table (list of rows) to readable text."""
        rows = []
        for row in table:
            cells = [str(c).strip() if c else "" for c in row]
            rows.append(" | ".join(cells))
        return "\n".join(rows)

    # ─── DOCX ─────────────────────────────────────────────────────────────────

    def _parse_docx(self, path: Path) -> Iterator[ParsedChunk]:
        """Extract paragraphs and tables from Word documents."""
        doc = DocxDocument(path)
        current_section = ""
        buffer = []

        for elem in doc.element.body:
            tag = elem.tag.split("}")[-1]

            if tag == "p":
                # Find matching paragraph object
                para_text = elem.text_content().strip() if hasattr(elem, "text_content") else ""
                # Use python-docx paragraph API instead
                pass

        # Use python-docx paragraph iteration
        current_section = ""
        para_buffer = []

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue

            style_name = para.style.name if para.style else ""
            if "Heading" in style_name or para.runs and para.runs[0].bold and len(text) < 100:
                # Flush buffer
                if para_buffer:
                    yield ParsedChunk(
                        text="\n".join(para_buffer),
                        source_file=str(path),
                        section=current_section,
                        element_type="NarrativeText",
                    )
                    para_buffer = []
                current_section = text
            else:
                para_buffer.append(text)

        if para_buffer:
            yield ParsedChunk(
                text="\n".join(para_buffer),
                source_file=str(path),
                section=current_section,
                element_type="NarrativeText",
            )

        # Tables
        for table in doc.tables:
            rows = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                rows.append(" | ".join(cells))
            table_text = "\n".join(rows)
            if table_text.strip():
                yield ParsedChunk(
                    text=table_text,
                    source_file=str(path),
                    element_type="Table",
                )

    # ─── TXT / MD ─────────────────────────────────────────────────────────────

    def _parse_txt(self, path: Path) -> Iterator[ParsedChunk]:
        text = path.read_text(encoding="utf-8", errors="ignore")
        # Split on double newlines (paragraphs)
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        current_section = ""
        for para in paragraphs:
            first_line = para.split("\n")[0].strip()
            if self._is_header(first_line):
                current_section = first_line
            yield ParsedChunk(
                text=para,
                source_file=str(path),
                section=current_section,
                element_type="NarrativeText",
            )

    # ─── JSON / Slack Export ──────────────────────────────────────────────────

    def _parse_json_slack(self, path: Path) -> Iterator[ParsedChunk]:
        """
        Parse Slack export JSON.
        Expected format: list of message objects with {user, text, ts} fields.
        """
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            # Single channel export wrapper
            messages = data.get("messages", [data])
        elif isinstance(data, list):
            messages = data
        else:
            return

        for msg in messages:
            text = msg.get("text", "").strip()
            if not text or len(text) < 10:
                continue
            yield ParsedChunk(
                text=text,
                source_file=str(path),
                author=msg.get("user", msg.get("username", "")),
                timestamp=msg.get("ts", msg.get("timestamp", "")),
                element_type="SlackMessage",
                metadata={"channel": msg.get("channel", ""), "thread_ts": msg.get("thread_ts", "")},
            )


# Singleton
parser = DocumentParser()
