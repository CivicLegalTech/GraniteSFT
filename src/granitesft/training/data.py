"""Utilities for preparing supervised fine-tuning data."""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


def prepare_chat_examples(
    chunks_file: Path,
    train_file: Path,
    validation_file: Path,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[int, int]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if not chunks_file.is_file():
        raise FileNotFoundError(f"Policy chunk file not found: {chunks_file}")

    grouped: dict[str, list[dict[str, object]]] = {}
    with chunks_file.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {chunks_file} at line {line_number}"
                ) from exc

            policy_number = str(chunk["policy_number"]).strip()
            title = str(chunk["title"]).strip()
            page = chunk["page"]
            text = str(chunk["text"]).strip()
            if not policy_number or not title or not text:
                raise ValueError(
                    f"Policy chunk at line {line_number} is missing required fields"
                )

            grouped.setdefault(policy_number, []).append(
                {
                    "policy_number": policy_number,
                    "title": title,
                    "page": page,
                    "text": text,
                }
            )

    policy_numbers = sorted(grouped)
    if len(policy_numbers) < 2:
        raise ValueError("At least two policies are required for grouped splitting")

    randomizer = random.Random(seed)
    randomizer.shuffle(policy_numbers)
    validation_policy_count = max(1, round(len(policy_numbers) * validation_fraction))
    validation_policy_count = min(validation_policy_count, len(policy_numbers) - 1)
    validation_policies = set(policy_numbers[:validation_policy_count])

    train_policies = [
        policy_number
        for policy_number in policy_numbers
        if policy_number not in validation_policies
    ]

    rows: list[dict[str, object]] = []
    validation_rows: list[dict[str, object]] = []
    for policy_number in policy_numbers:
        target = (
            validation_rows
            if policy_number in validation_policies
            else rows
        )
        for chunk in grouped[policy_number]:
            title = str(chunk["title"])
            page = chunk["page"]
            text = str(chunk["text"])
            citation = f'Policy {policy_number}, "{title}", p. {page}'
            questions = [
                f'According to the retrieved context, what does Policy {policy_number}, "{title}", say on page {page}?',
                f'Summarize the policy passage below from Policy {policy_number}, "{title}", page {page}.',
            ]
            for question in questions:
                target.append(
                    {
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Answer only from the retrieved policy context. "
                                    "Use the provided citation. If the context does "
                                    "not support an answer, say that it is not available."
                                ),
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"{question}\n\n"
                                    f"Retrieved context:\n{text}\n\n"
                                    f"Source: {citation}"
                                ),
                            },
                            {
                                "role": "assistant",
                                "content": f"{text}\n\nSource: {citation}",
                            },
                        ]
                    }
                )

    if len(validation_rows) == 0:
        raise ValueError("Grouped split produced no validation examples")

    if len(rows) < 2:
        raise ValueError("At least two policy chunks are required")

    train_rows = list(rows)
    randomizer.shuffle(train_rows)
    randomizer.shuffle(validation_rows)

    train_file.parent.mkdir(parents=True, exist_ok=True)
    validation_file.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(train_file, train_rows)
    _write_jsonl(validation_file, validation_rows)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(chunks_file),
        "train_file": str(train_file),
        "validation_file": str(validation_file),
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "validation_fraction": validation_fraction,
        "seed": seed,
        "rights_status": "unreviewed",
        "expert_review_status": "not_reviewed",
        "policy_accuracy_status": "not_verified",
        "automatic_examples": True,
    }
    manifest_path = chunks_file.parent / "training_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return len(train_rows), len(validation_rows)


def prepare_grounded_corpus(
    statute_index: Path,
    policy_index: Path,
    train_file: Path,
    validation_file: Path,
    validation_fraction: float = 0.2,
    seed: int = 42,
    statute_limit: int = 5000,
) -> tuple[int, int]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if statute_limit <= 0:
        raise ValueError("statute_limit must be greater than zero")

    rows: list[dict[str, object]] = []
    if statute_index.is_file():
        statute_count = 0
        with statute_index.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                if statute_count >= statute_limit:
                    break
                record = json.loads(line)
                text = str(record["text"]).strip()
                section = str(record["section"]).strip()
                year = record["year"]
                if not text or not section:
                    continue
                citation = f"Florida Statutes § {section} ({year})"
                rows.append(
                    _grounded_row(
                        f"What does Florida Statutes § {section} provide?",
                        text,
                        citation,
                        "statute",
                        f"{section}",
                    )
                )
                statute_count += 1
    else:
        raise FileNotFoundError(f"Florida statute index not found: {statute_index}")

    if policy_index.is_file():
        policy_rows: list[dict[str, object]] = []
        with policy_index.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                text = str(record["text"]).strip()
                policy_number = str(record["policy_number"]).strip()
                title = str(record["title"]).strip()
                page = record["page"]
                if not text or not policy_number or not title:
                    continue
                citation = f'Policy {policy_number}, "{title}", p. {page}'
                policy_rows.append(
                    _grounded_row(
                        f"What does {citation} state?",
                        text,
                        citation,
                        "policy",
                        policy_number,
                    )
                )
        rows.extend(policy_rows)
    else:
        raise FileNotFoundError(f"OPD policy index not found: {policy_index}")

    if len(rows) < 2:
        raise ValueError("At least two grounded corpus entries are required")

    # Split by corpus/key instead of by individual chunks.
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        source = str(row["_source"])
        key = str(row["_group"])
        grouped.setdefault(f"{source}:{key}", []).append(row)

    randomizer = random.Random(seed)
    groups = sorted(grouped)
    randomizer.shuffle(groups)
    validation_count = max(1, round(len(groups) * validation_fraction))
    validation_count = min(validation_count, len(groups) - 1)
    validation_keys = set(groups[:validation_count])
    train_rows: list[dict[str, object]] = []
    validation_rows: list[dict[str, object]] = []
    for key in groups:
        target = validation_rows if key in validation_keys else train_rows
        for row in grouped[key]:
            row.pop("_source", None)
            row.pop("_group", None)
            target.append(row)

    randomizer.shuffle(train_rows)
    randomizer.shuffle(validation_rows)
    train_file.parent.mkdir(parents=True, exist_ok=True)
    validation_file.parent.mkdir(parents=True, exist_ok=True)
    _write_jsonl(train_file, train_rows)
    _write_jsonl(validation_file, validation_rows)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_indexes": [str(statute_index), str(policy_index)],
        "train_file": str(train_file),
        "validation_file": str(validation_file),
        "train_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "validation_fraction": validation_fraction,
        "seed": seed,
        "statute_limit": statute_limit,
        "split_strategy": "policy_document_and_statute_section",
        "civil_cases_included": False,
        "rights_status": "unreviewed",
        "expert_review_status": "not_reviewed",
        "policy_accuracy_status": "not_verified",
        "automatic_examples": True,
    }
    (train_file.parent / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return len(train_rows), len(validation_rows)


def _grounded_row(
    question: str,
    text: str,
    citation: str,
    source: str,
    group: str,
) -> dict[str, object]:
    context_text = " ".join(text.split())
    if len(context_text) > 1000:
        context_text = context_text[:997].rsplit(" ", 1)[0] + "..."
    target_text = context_text
    return {
        "_source": source,
        "_group": group,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer only from the provided authoritative context. "
                    "Do not add facts, legal conclusions, or holdings that are "
                    "not supported by the context. Preserve the source citation."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{question}\n\nRetrieved context:\n{context_text}\n\n"
                    f"Source: {citation}"
                ),
            },
            {
                "role": "assistant",
                "content": f"{target_text}\n\nSource: {citation}",
            },
        ],
    }


def _write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
