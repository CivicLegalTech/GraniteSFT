"""Search the local Florida 2026 statutes index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from granitesft.statute_rag import load_statute_index, search_statutes  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "policy_rag.yaml",
    )
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    statutes = config["statutes"]
    top_k = args.top_k if args.top_k is not None else int(config["retrieval"]["top_k"])
    results = search_statutes(
        args.query,
        load_statute_index(PROJECT_ROOT / str(statutes["index"])),
        top_k=top_k,
    )
    if not results:
        print("No matching Florida statute passages found.")
        return
    for chunk, score in results:
        print(f"[{score:.3f}] {chunk.citation}")
        print(chunk.text)
        print()


if __name__ == "__main__":
    main()
