"""Prepare grounded Florida-statute and OPD-policy chat training data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from granitesft.training.data import prepare_grounded_corpus  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--statutes",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "florida_statutes_2026.jsonl",
    )
    parser.add_argument(
        "--policies",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "opd_policy_chunks.jsonl",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "train.jsonl",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "validation.jsonl",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--statute-limit", type=int, default=1000)
    args = parser.parse_args()

    train_count, validation_count = prepare_grounded_corpus(
        args.statutes,
        args.policies,
        args.train,
        args.validation,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        statute_limit=args.statute_limit,
    )
    print(f"Wrote {train_count} grounded training examples to {args.train}")
    print(
        f"Wrote {validation_count} grounded validation examples to {args.validation}"
    )


if __name__ == "__main__":
    main()
