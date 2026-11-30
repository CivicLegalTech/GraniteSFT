"""Retrieval index for the local 2026 Florida statutes corpus."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path


_TOKEN = re.compile(r"\b[\w]+(?:['.-][\w]+)*\b", re.UNICODE)
_SECTION = re.compile(r"^([0-9]+(?:\.[0-9]+)+)")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "the", "to", "that", "this",
    "what", "when", "where", "which", "who", "with",
}


@dataclass(frozen=True)
class StatuteChunk:
    year: int
    chapter: str
    section: str
    title: str
    file_name: str
    chunk_index: int
    text: str

    @property
    def citation(self) -> str:
        return f"Florida Statutes § {self.section} (2026)"


def chunk_text(text: str, max_chars: int = 6000, overlap_chars: int = 500) -> list[str]:
    normalized = " ".join(text.split())
    if len(normalized) <= max_chars:
        return [normalized] if normalized else []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + max_chars, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


def build_statute_index(
    directory: Path,
    index_path: Path,
    year: int = 2026,
    max_chars: int = 6000,
) -> int:
    if not directory.is_dir():
        raise FileNotFoundError(f"Florida statutes directory not found: {directory}")

    markdown_files = sorted(directory.rglob("*.md"), key=lambda path: str(path).casefold())
    if not markdown_files:
        raise ValueError(f"No Markdown statute files found under: {directory}")

    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = index_path.with_suffix(index_path.suffix + ".tmp")
    count = 0
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
            for markdown_path in markdown_files:
                text = markdown_path.read_text(encoding="utf-8", errors="replace").strip()
                if not text:
                    continue
                first_line = text.splitlines()[0].strip()
                section_match = _SECTION.match(first_line)
                section = section_match.group(1) if section_match else markdown_path.stem.split("_")[0]
                section = section.replace("Section ", "").strip()
                chapter = markdown_path.parent.name.replace("Chapter_", "")
                title = first_line[:180]
                chunks = chunk_text(text, max_chars=max_chars)
                for chunk_index, chunk in enumerate(chunks):
                    record = StatuteChunk(
                        year=year,
                        chapter=chapter,
                        section=section,
                        title=title,
                        file_name=str(markdown_path.relative_to(directory)),
                        chunk_index=chunk_index,
                        text=chunk,
                    )
                    output.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                    count += 1
        temporary_path.replace(index_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return count


def load_statute_index(index_path: Path) -> list[StatuteChunk]:
    if not index_path.is_file():
        raise FileNotFoundError(f"Statute index not found: {index_path}")
    chunks: list[StatuteChunk] = []
    with index_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                chunks.append(StatuteChunk(**json.loads(line)))
            except (json.JSONDecodeError, TypeError) as exc:
                raise ValueError(
                    f"Invalid statute index entry on line {line_number}"
                ) from exc
    if not chunks:
        raise ValueError(f"Statute index is empty: {index_path}")
    return chunks


def search_statutes(
    query: str,
    chunks: list[StatuteChunk],
    top_k: int = 5,
) -> list[tuple[StatuteChunk, float]]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    query_terms = [
        token.casefold()
        for token in _TOKEN.findall(query)
        if token.casefold() not in _STOP_WORDS
    ]
    if not query_terms:
        return []

    referenced_sections = set(
        re.findall(r"\b\d{1,3}\.\d{1,4}(?:\.\d+)?\b", query)
    )
    if referenced_sections:
        matched_chunks = [
            chunk for chunk in chunks
            if chunk.section in referenced_sections
        ]
        if matched_chunks:
            chunks = matched_chunks

    query_frequency = Counter(query_terms)
    document_terms = [
        [
            token.casefold()
            for token in _TOKEN.findall(f"{chunk.section} {chunk.title} {chunk.text}")
            if token.casefold() not in _STOP_WORDS
        ]
        for chunk in chunks
    ]
    document_frequency: Counter[str] = Counter()
    for terms in document_terms:
        document_frequency.update(set(terms))
    average_length = sum(map(len, document_terms)) / len(document_terms)

    scored: list[tuple[StatuteChunk, float]] = []
    document_count = len(chunks)
    k1 = 1.5
    b = 0.75
    for chunk, terms in zip(chunks, document_terms):
        frequencies = Counter(terms)
        score = 0.0
        for term, query_count in query_frequency.items():
            frequency = frequencies[term]
            if not frequency:
                continue
            df = document_frequency[term]
            inverse_frequency = math.log(
                1 + (document_count - df + 0.5) / (df + 0.5)
            )
            denominator = frequency + k1 * (
                1 - b + b * len(terms) / max(average_length, 1)
            )
            score += query_count * inverse_frequency * (
                frequency * (k1 + 1) / denominator
            )
        if score > 0:
            scored.append((chunk, score))

    scored.sort(
        key=lambda item: (
            -item[1],
            item[0].section,
            item[0].chunk_index,
        )
    )
    return scored[:top_k]
