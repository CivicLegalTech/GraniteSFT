"""Analyze police civil-cases by returning ranked, cited source excerpts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from granitesft.case_rag import (  # noqa: E402
    format_case_analysis,
    load_case_index,
    search_cases,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Civil-cases research question or topic.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "policy_rag.yaml",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of passages to show.",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    cases = config["cases"]
    top_k = args.top_k if args.top_k is not None else int(config["retrieval"]["top_k"])
    if top_k <= 0:
        parser.error("--top-k must be greater than zero")

    index_path = PROJECT_ROOT / str(cases["index"])
    results = search_cases(
        args.question,
        load_case_index(index_path),
        top_k=top_k,
    )
    print(format_case_analysis(args.question, results))


if __name__ == "__main__":
    main()
