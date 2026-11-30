"""Build the local police-civil-cases retrieval index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from granitesft.case_rag import build_case_index  # noqa: E402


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
    cases = config["cases"]
    count = build_case_index(
        Path(cases["directory"]),
        Path(cases["manifest"]),
        PROJECT_ROOT / str(cases["index"]),
    )
    print(f"Indexed {count} civil-cases text chunks.")
    print(f"Index saved to: {PROJECT_ROOT / str(cases['index'])}")


if __name__ == "__main__":
    main()
