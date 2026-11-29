"""Local PDF retrieval and grounded-answer helpers for policy documents."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


_POLICY_HEADER = re.compile(
    r"Policy(?: and Procedure)?\s*:\s*(\d{4}\.\d+)\s*,\s*([^\r\n]+)",
    re.IGNORECASE,
)
_FILENAME_HEADER = re.compile(r"^(\d{4}\.\d+)-(.+?)(?:-\d+)?$")
_TOKEN = re.compile(r"\b[\w]+(?:\.[\w]+)*\b", re.UNICODE)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_STOP_WORDS = {
    "a", "an", "and", "are", "about", "at", "be", "can", "do", "does",
    "each", "for", "from", "how", "in", "is", "it", "me", "of", "on",
    "or", "policy", "should", "tell", "the", "to", "what", "when",
    "where", "which", "who", "with",
}
_TERM_ALIASES = {
    "beginning": "start",
    "inspected": "inspect",
    "inspecting": "inspect",
    "inspection": "inspect",
    "inspections": "inspect",
}
_INSPECTION_TERMS = {
    "battery", "batteries", "check", "checks", "electrode", "electrodes", "pad", "pads",
}


@dataclass(frozen=True)
class PolicyChunk:
    source_file: str
    policy_number: str
    title: str
    page: int
    chunk_index: int
    text: str

    @property
    def citation(self) -> str:
        return f'Policy {self.policy_number}, "{self.title}", p. {self.page}'


def _policy_metadata(filename: str, first_page: str) -> tuple[str, str]:
    match = _POLICY_HEADER.search(first_page)
    if match:
        return match.group(1).strip(), match.group(2).strip(" \t-")

    match = _FILENAME_HEADER.match(Path(filename).stem)
    if match:
        title = match.group(2).replace("-", " ").strip().title()
        return match.group(1), title

    return Path(filename).stem, Path(filename).stem.replace("-", " ").title()


def chunk_text(text: str, max_chars: int = 1800, overlap_chars: int = 250) -> list[str]:
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be non-negative and smaller than max_chars.")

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


def extract_policy_chunks(
    source_dir: Path,
    max_chars: int = 1800,
    overlap_chars: int = 250,
) -> list[PolicyChunk]:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Policy PDF directory does not exist: {source_dir}")

    pdf_paths = sorted(
        (path for path in source_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: str(path).casefold(),
    )
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found under: {source_dir}")

    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF ingestion requires pypdf. Install project requirements first.") from exc

    chunks: list[PolicyChunk] = []
    for pdf_path in pdf_paths:
        reader = PdfReader(str(pdf_path))
        page_texts = [(page.extract_text() or "").strip() for page in reader.pages]
        first_page_text = next((text for text in page_texts if text), "")
        if not first_page_text:
            raise ValueError(
                f"No extractable text found in {pdf_path.name}; this PDF may require OCR."
            )
        policy_number, title = _policy_metadata(pdf_path.name, first_page_text)
        chunk_index = 0
        for page_number, page_text in enumerate(page_texts, start=1):
            for text in chunk_text(page_text, max_chars, overlap_chars):
                chunks.append(
                    PolicyChunk(
                        source_file=pdf_path.name,
                        policy_number=policy_number,
                        title=title,
                        page=page_number,
                        chunk_index=chunk_index,
                        text=text,
                    )
                )
                chunk_index += 1

    if not chunks:
        raise ValueError(f"No text chunks could be extracted from PDFs under: {source_dir}")
    return chunks


def save_index(chunks: Iterable[PolicyChunk], index_path: Path) -> int:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = index_path.with_suffix(index_path.suffix + ".tmp")
    count = 0
    try:
        with temporary_path.open("w", encoding="utf-8", newline="\n") as index_file:
            for chunk in chunks:
                index_file.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
                count += 1
        temporary_path.replace(index_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return count


def load_index(index_path: Path) -> list[PolicyChunk]:
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Policy index not found: {index_path}. Build it with the 'index' command first."
        )

    chunks: list[PolicyChunk] = []
    with index_path.open("r", encoding="utf-8") as index_file:
        for line_number, line in enumerate(index_file, start=1):
            try:
                record = json.loads(line)
                chunks.append(PolicyChunk(**record))
            except (json.JSONDecodeError, TypeError, KeyError) as exc:
                raise ValueError(
                    f"Invalid policy index entry on line {line_number} of {index_path}."
                ) from exc
    if not chunks:
        raise ValueError(f"Policy index is empty: {index_path}")
    return chunks


def _query_terms(text: str) -> list[str]:
    return [
        _TERM_ALIASES.get(token.casefold(), token.casefold())
        for token in _TOKEN.findall(text)
        if token.casefold() not in _STOP_WORDS
    ]


def search_policy_chunks(
    query: str,
    chunks: list[PolicyChunk],
    top_k: int = 5,
) -> list[tuple[PolicyChunk, float]]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    query_terms = _query_terms(query)
    if not query_terms or not chunks:
        return []

    referenced_policies = set(re.findall(r"\b\d{4}\.\d+\b", query))
    if referenced_policies:
        chunks = [
            chunk for chunk in chunks
            if chunk.policy_number in referenced_policies
        ]
        if not chunks:
            return []

    tokenized_docs = [
        _query_terms(f"{chunk.policy_number} {chunk.title} {chunk.text}")
        for chunk in chunks
    ]
    document_frequencies: Counter[str] = Counter()
    for tokens in tokenized_docs:
        document_frequencies.update(set(tokens))

    average_length = sum(map(len, tokenized_docs)) / len(tokenized_docs)
    query_frequency = Counter(query_terms)
    scored: list[tuple[PolicyChunk, float]] = []
    document_count = len(chunks)
    k1 = 1.5
    b = 0.75

    for chunk, tokens in zip(chunks, tokenized_docs):
        frequencies = Counter(tokens)
        document_length = len(tokens)
        score = 0.0
        for term, query_count in query_frequency.items():
            term_frequency = frequencies[term]
            if not term_frequency:
                continue
            doc_frequency = document_frequencies[term]
            inverse_frequency = math.log(
                1 + (document_count - doc_frequency + 0.5) / (doc_frequency + 0.5)
            )
            denominator = term_frequency + k1 * (
                1 - b + b * document_length / max(average_length, 1)
            )
            score += query_count * inverse_frequency * (
                term_frequency * (k1 + 1) / denominator
            )
        if score > 0:
            scored.append((chunk, score))

    scored.sort(key=lambda result: (-result[1], result[0].source_file.casefold(),
                                    result[0].page, result[0].chunk_index))
    return scored[:top_k]


def extract_relevant_sentences(
    question: str,
    results: list[tuple[PolicyChunk, float]],
    max_sentences: int = 3,
) -> list[tuple[PolicyChunk, str]]:
    if max_sentences <= 0:
        raise ValueError("max_sentences must be greater than zero.")

    question_terms = {
        term for term in _query_terms(question)
        if not term[0].isdigit() and term not in {"require", "requires", "say", "says"}
    }
    if not question_terms:
        return []
    if "inspect" in question_terms:
        question_terms.update(_INSPECTION_TERMS)
    minimum_overlap = min(2, len(question_terms))

    matches: dict[tuple[str, int, str], tuple[PolicyChunk, str, float]] = {}
    for chunk, chunk_score in results:
        for sentence in _SENTENCE_BOUNDARY.split(chunk.text):
            sentence = sentence.strip()
            sentence_terms = set(_query_terms(sentence))
            overlap = question_terms & sentence_terms
            if len(overlap) < minimum_overlap:
                continue
            score = len(overlap) + 0.25 * len(overlap) / len(question_terms)
            key = (chunk.source_file, chunk.page, sentence.casefold())
            existing = matches.get(key)
            if existing is None or score + chunk_score * 0.01 > existing[2]:
                matches[key] = (chunk, sentence, score + chunk_score * 0.01)

    ordered = sorted(
        matches.values(),
        key=lambda item: (-item[2], item[0].source_file.casefold(),
                          item[0].page, item[1].casefold()),
    )
    return [(chunk, sentence) for chunk, sentence, _score in ordered[:max_sentences]]


def format_evidence_answer(
    question: str,
    results: list[tuple[PolicyChunk, float]],
) -> str:
    sentences = extract_relevant_sentences(question, results)
    if not sentences:
        return (
            "I couldn't find a directly matching sentence in the retrieved policy text. "
            "Use the search command to inspect the full passages."
        )

    evidence = "\n".join(
        f'- "{sentence}"\n  Source: {chunk.citation}'
        for chunk, sentence in sentences
    )
    return (
        "Relevant policy text (quoted verbatim; not a model-generated interpretation):\n\n"
        f"{evidence}\n\n"
        "Verify the current official policy before relying on it."
    )
