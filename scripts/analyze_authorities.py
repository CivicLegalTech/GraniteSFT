"""Unified cited research across OPD, Florida statutes, and civil cases."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from granitesft.authority_analyzer import (  # noqa: E402
    collect_evidence,
    format_authority_report,
    route_authorities,
)
from granitesft.case_rag import load_case_index, search_cases  # noqa: E402
from granitesft.policy_rag import load_index, search_policy_chunks  # noqa: E402
from granitesft.statute_rag import load_statute_index, search_statutes  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--authorities",
        choices=("auto", "policies", "statutes", "cases", "all"),
        default="auto",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "policy_rag.yaml",
    )
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero")

    with args.config.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    routes = (
        ["statutes", "cases", "policies"]
        if args.authorities == "all"
        else (
            [args.authorities]
            if args.authorities != "auto"
            else route_authorities(args.question)
        )
    )

    policy_results = ()
    statute_results = ()
    case_results = ()
    if "policies" in routes:
        policy_index = PROJECT_ROOT / str(config["index"]["file"])
        policy_results = search_policy_chunks(
            args.question,
            load_index(policy_index),
            top_k=args.top_k,
        )
    if "statutes" in routes:
        statute_index = PROJECT_ROOT / str(config["statutes"]["index"])
        statute_results = search_statutes(
            args.question,
            load_statute_index(statute_index),
            top_k=args.top_k,
        )
    if "cases" in routes:
        case_index = PROJECT_ROOT / str(config["cases"]["index"])
        case_results = search_cases(
            args.question,
            load_case_index(case_index),
            top_k=args.top_k,
        )

    evidence = collect_evidence(
        args.question,
        policy_results=policy_results,
        statute_results=statute_results,
        case_results=case_results,
    )
    print(format_authority_report(args.question, routes, evidence))


if __name__ == "__main__":
    main()
