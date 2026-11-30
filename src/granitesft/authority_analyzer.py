"""Unified retrieval analysis across policies, statutes, and civil cases."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from granitesft.case_rag import CaseChunk
from granitesft.policy_rag import PolicyChunk
from granitesft.statute_rag import StatuteChunk


_STATUTE_TERMS = {
    "statute", "law", "florida", "section", "chapter", "felony",
    "misdemeanor", "arrest", "search", "seizure", "warrant",
    "probable", "cause", "domestic", "child", "traffic",
}
_CASE_TERMS = {
    "case", "court", "ruling", "holding", "qualified immunity",
    "circuit", "appellate", "precedent", "sued", "lawsuit",
    "liability", "excessive force", "constitutional",
}
_POLICY_TERMS = {
    "opd", "department policy", "policy", "procedure", "sop",
    "officer", "aed", "naloxone", "equipment", "shift",
}
_WORD = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class AuthorityEvidence:
    authority: str
    citation: str
    source: str
    text: str
    score: float
    status: str = ""


def route_authorities(query: str) -> list[str]:
    terms = {match.casefold() for match in _WORD.findall(query)}
    normalized = query.casefold()
    routes: list[str] = []
    if terms & _STATUTE_TERMS or re.search(r"\b\d{1,3}\.\d+\b", normalized):
        routes.append("statutes")
    if terms & _CASE_TERMS or " v " in normalized:
        routes.append("cases")
    if terms & _POLICY_TERMS:
        routes.append("policies")
    if not routes:
        routes = ["statutes", "cases", "policies"]
    return routes


def collect_evidence(
    query: str,
    policy_results: Iterable[tuple[PolicyChunk, float]] = (),
    statute_results: Iterable[tuple[StatuteChunk, float]] = (),
    case_results: Iterable[tuple[CaseChunk, float]] = (),
) -> list[AuthorityEvidence]:
    evidence: list[AuthorityEvidence] = []
    referenced_sections = set(re.findall(r"\b\d{1,3}\.\d{1,4}(?:\.\d+)?\b", query))
    referenced_policies = set(re.findall(r"\b\d{4}\.\d+\b", query))
    for chunk, score in policy_results:
        evidence.append(
            AuthorityEvidence(
                "OPD policy",
                chunk.citation,
                chunk.source_file,
                chunk.text,
                score,
                "policy text",
            )
        )
    for chunk, score in statute_results:
        evidence.append(
            AuthorityEvidence(
                "Florida statute",
                chunk.citation,
                chunk.file_name,
                chunk.text,
                score,
                "2026 statute corpus",
            )
        )
    for chunk, score in case_results:
        evidence.append(
            AuthorityEvidence(
                "Federal civil case",
                chunk.citation,
                chunk.source,
                chunk.text,
                score,
                "reviewed" if chunk.reviewed else "unreviewed candidate",
            )
        )
    ranked: list[AuthorityEvidence] = []
    for item in evidence:
        adjusted_score = item.score
        if referenced_sections and item.authority == "Florida statute":
            if any(section in item.citation for section in referenced_sections):
                adjusted_score += 10000
        if referenced_policies and item.authority == "OPD policy":
            if any(policy in item.citation for policy in referenced_policies):
                adjusted_score += 10000
        ranked.append(
            AuthorityEvidence(
                authority=item.authority,
                citation=item.citation,
                source=item.source,
                text=item.text,
                score=adjusted_score,
                status=item.status,
            )
        )
    ranked.sort(key=lambda item: (-item.score, item.authority, item.citation))
    return ranked


def format_authority_report(
    query: str,
    routes: list[str],
    evidence: list[AuthorityEvidence],
) -> str:
    route_label = ", ".join(routes)
    if not evidence:
        return (
            f"Question: {query}\n"
            f"Searched: {route_label}\n\n"
            "No directly matching evidence was found. "
            "Do not infer an answer from this result."
        )

    lines = [
        f"Question: {query}",
        f"Authorities searched: {route_label}",
        "",
        "Evidence:",
    ]
    for index, item in enumerate(evidence, start=1):
        lines.extend(
            [
                f"{index}. [{item.authority}] {item.citation}",
                f"   Source: {item.source}",
                f"   Status: {item.status}",
                f'   Text: "{item.text}"',
                f"   Retrieval score: {item.score:.3f}",
                "",
            ]
        )
    lines.extend(
        [
            "Analysis rule:",
            "- Use only these excerpts.",
            "- Distinguish statutes, OPD policy, and case precedent.",
            "- Do not treat an unreviewed civil-case candidate as controlling.",
            "- Verify current text, effective dates, jurisdiction, and subsequent treatment.",
            "- If evidence is insufficient, say that explicitly.",
        ]
    )
    return "\n".join(lines)
