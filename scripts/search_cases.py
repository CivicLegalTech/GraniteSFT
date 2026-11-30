"""Search the local police-civil-cases retrieval index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from granitesft.case_rag import load_case_index, search_cases  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "policy_rag.yaml",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    cases = config["cases"]
    index_path = PROJECT_ROOT / str(cases["index"])
    top_k = int(config["retrieval"]["top_k"])
    results = search_cases(args.query, load_case_index(index_path), top_k)
    if not results:
        print("No matching civil-cases passages found.")
        return
    for chunk, score in results:
        status = "reviewed" if chunk.reviewed else "unreviewed candidate"
        print(f"[{score:.3f}] {chunk.citation}")
        print(f"Source: {chunk.source}")
        print(f"Status: {status}")
        print(chunk.text)
        print()


if __name__ == "__main__":
    main()
