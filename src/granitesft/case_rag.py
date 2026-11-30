"""Retrieval index for downloaded police civil-cases opinions."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


_TOKEN = re.compile(r"\b[\w]+(?:['.-][\w]+)*\b", re.UNICODE)
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "the", "to", "that", "this",
    "what", "when", "where", "which", "who", "with",
}


@dataclass(frozen=True)
class CaseChunk:
    cluster_id: int
    title: str
    court: str
    decision_date: str
    source: str
    file_name: str
    chunk_index: int
    text: str
    reviewed: bool

    @property
    def citation(self) -> str:
        date = f", decided {self.decision_date}" if self.decision_date else ""
        return f'{self.title}, {self.court}{date} (CourtListener {self.cluster_id})'


def chunk_text(text: str, max_chars: int = 1800, overlap_chars: int = 250) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be non-negative and smaller than max_chars")

    normalized = " ".join(text.split())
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


def load_manifest(path: Path) -> dict[str, dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(f"Case manifest not found: {path}")
    records: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid manifest JSON at line {line_number}") from exc
            file_name = str(record.get("file", "")).strip()
            if not file_name:
                raise ValueError(f"Manifest line {line_number} has no file name")
            records[file_name] = record
    return records


def build_case_index(
    directory: Path,
    manifest_path: Path,
    index_path: Path,
    max_chars: int = 1800,
    overlap_chars: int = 250,
) -> int:
    if not directory.is_dir():
        raise FileNotFoundError(f"Case directory not found: {directory}")
    manifest = load_manifest(manifest_path)

    text_files = sorted(directory.glob("*.txt"), key=lambda path: path.name.casefold())
    if not text_files:
        raise ValueError(f"No case text files found under: {directory}")

    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = index_path.with_suffix(index_path.suffix + ".tmp")
    count = 0
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as output:
            for text_path in text_files:
                metadata = manifest.get(text_path.name)
                if metadata is None:
                    continue
                text = text_path.read_text(encoding="utf-8", errors="replace").strip()
                if not text:
                    continue
                for chunk_index, chunk in enumerate(
                    chunk_text(text, max_chars=max_chars, overlap_chars=overlap_chars)
                ):
                    record = CaseChunk(
                        cluster_id=int(metadata.get("cluster_id", 0)),
                        title=str(metadata.get("title", text_path.stem)).strip(),
                        court=str(metadata.get("court", "")).strip(),
                        decision_date=str(metadata.get("date", "")).strip(),
                        source=str(metadata.get("source", "")).strip(),
                        file_name=text_path.name,
                        chunk_index=chunk_index,
                        text=chunk,
                        reviewed=bool(metadata.get("reviewed", False)),
                    )
                    output.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                    count += 1
        temporary_path.replace(index_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return count


def load_case_index(index_path: Path) -> list[CaseChunk]:
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Case index not found: {index_path}. Build it with scripts/index_cases.py."
        )
    chunks: list[CaseChunk] = []
    with index_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                chunks.append(CaseChunk(**json.loads(line)))
            except (json.JSONDecodeError, TypeError) as exc:
                raise ValueError(
                    f"Invalid case index entry on line {line_number}"
                ) from exc
    if not chunks:
        raise ValueError(f"Case index is empty: {index_path}")
    return chunks


def search_cases(query: str, chunks: list[CaseChunk], top_k: int = 5) -> list[tuple[CaseChunk, float]]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    query_terms = [
        token.casefold()
        for token in _TOKEN.findall(query)
        if token.casefold() not in _STOP_WORDS
    ]
    if not query_terms:
        return []

    query_frequency = Counter(query_terms)
    document_terms = [
        [
            token.casefold()
            for token in _TOKEN.findall(
                f"{chunk.title} {chunk.court} {chunk.text}"
            )
            if token.casefold() not in _STOP_WORDS
        ]
        for chunk in chunks
    ]
    document_frequency: Counter[str] = Counter()
    for terms in document_terms:
        document_frequency.update(set(terms))

    average_length = sum(map(len, document_terms)) / len(document_terms)
    scored: list[tuple[CaseChunk, float]] = []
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
            item[0].decision_date,
            item[0].title.casefold(),
            item[0].chunk_index,
        )
    )
    return scored[:top_k]


def format_case_analysis(
    query: str,
    results: list[tuple[CaseChunk, float]],
) -> str:
    if not results:
        return (
            "No matching case passages were found. "
            "This is not a legal conclusion."
        )

    evidence = []
    for chunk, score in results:
        status = "reviewed" if chunk.reviewed else "unreviewed candidate"
        evidence.append(
            f"- {chunk.text}\n"
            f"  Source: {chunk.citation}\n"
            f"  CourtListener: {chunk.source}\n"
            f"  Corpus status: {status}\n"
            f"  Retrieval score: {score:.3f}"
        )

    return (
        "Civil-cases research evidence (verbatim excerpts; not legal advice):\n\n"
        + "\n\n".join(evidence)
        + "\n\nUse the original opinions and verify subsequent treatment, "
        "jurisdiction, procedural posture, and current law."
    )
