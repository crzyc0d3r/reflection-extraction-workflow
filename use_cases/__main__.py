"""CLI entrypoint for `python -m use_cases`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import USE_CASE_MODULES, run_all_use_cases


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="use_cases",
        description="Run offline practical use cases for reflection-extraction-workflow.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON payload to stdout.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for synthetic workloads and jittered backoff (default: 42).",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        choices=[mod.SLUG for mod in USE_CASE_MODULES],
        help="Optional slug to execute a single use case.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute all practical use cases and emit either JSON or ASCII summary output."""
    args = _parse_args(argv)
    entries = run_all_use_cases(seed=args.seed, only=args.only)

    if args.json:
        print(json.dumps({"use_cases": entries}, indent=2, ensure_ascii=True))
        return 0

    print("=" * 76)
    print(f"PRACTICAL USE CASES (seed={args.seed}, count={len(entries)})")
    print("=" * 76)
    for entry in entries:
        print(f"\n[{entry['slug']}] {entry['title']}")
        print(f"  Summary: {entry['summary']}")
        print("  Metrics:")
        for key, val in entry["metrics"].items():
            print(f"    - {key}: {val}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
