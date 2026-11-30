"""Build the local Florida 2026 statutes retrieval index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from granitesft.statute_rag import build_statute_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "policy_rag.yaml",
    )
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    statutes = config["statutes"]
    count = build_statute_index(
        Path(statutes["directory"]),
        PROJECT_ROOT / str(statutes["index"]),
        year=int(statutes["year"]),
    )
    print(f"Indexed {count} Florida statutes text chunks.")
    print(f"Index saved to: {PROJECT_ROOT / str(statutes['index'])}")


if __name__ == "__main__":
    main()
