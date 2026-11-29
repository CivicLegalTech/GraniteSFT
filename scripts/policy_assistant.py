"""Build a local OPD policy index, inspect passages, or retrieve cited text."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from granitesft.policy_rag import (  # noqa: E402
    extract_policy_chunks,
    format_evidence_answer,
    load_index,
    save_index,
    search_policy_chunks,
)


def _project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a YAML mapping: {config_path}")
    for section in ("documents", "index", "chunking", "retrieval"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Config is missing the '{section}' mapping: {config_path}")
    return config


def _index_path(config: dict[str, Any]) -> Path:
    return _project_path(str(config["index"]["file"]))


def _build_index(config: dict[str, Any]) -> None:
    source_dir = _project_path(
        os.environ.get("OPD_POLICY_DIR", str(config["documents"]["directory"]))
    )
    chunks = extract_policy_chunks(
        source_dir,
        max_chars=int(config["chunking"]["max_chars"]),
        overlap_chars=int(config["chunking"]["overlap_chars"]),
    )
    index_path = _index_path(config)
    count = save_index(chunks, index_path)
    policy_count = len({chunk.source_file for chunk in chunks})
    print(f"Indexed {count} text chunks from {policy_count} PDFs.")
    print(f"Index saved to: {index_path}")


def _search(question: str, config: dict[str, Any]) -> list[tuple[Any, float]]:
    chunks = load_index(_index_path(config))
    return search_policy_chunks(
        question,
        chunks,
        top_k=int(config["retrieval"]["top_k"]),
    )


def _print_search_results(results: list[tuple[Any, float]]) -> None:
    if not results:
        print("No matching policy passages found.")
        return
    for chunk, score in results:
        print(f"[{score:.3f}] {chunk.citation} ({chunk.source_file})")
        print(chunk.text)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "policy_rag.yaml",
        help="Path to the policy RAG YAML config.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("index", help="Extract text from policy PDFs and rebuild the index.")
    for command in ("search", "ask"):
        command_parser = subparsers.add_parser(
            command,
            help="Search policy passages." if command == "search" else "Return verbatim policy sentences with citations.",
        )
        command_parser.add_argument("question", help="Question to search or ask.")
    args = parser.parse_args()
    config = _load_config(args.config.resolve())

    if args.command == "index":
        _build_index(config)
    elif args.command == "search":
        _print_search_results(_search(args.question, config))
    else:
        print(format_evidence_answer(args.question, _search(args.question, config)))


if __name__ == "__main__":
    main()
