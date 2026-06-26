"""Run the full Phase 4 validation suite.

Exit code 0 if every subsystem passes, else 1. Designed for CI and demos.

Usage:
    python -m scripts.validate_phase4
    python -m scripts.validate_phase4 --json   # machine-readable output
"""
from __future__ import annotations

import argparse
import json
import sys

from agent.validation.healthcheck import run_all, to_dict


def _green(s: str) -> str:
    return f"\033[92m{s}\033[0m"


def _red(s: str) -> str:
    return f"\033[91m{s}\033[0m"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4 final validation")
    p.add_argument("--json", action="store_true", help="Emit JSON instead of pretty output")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    results = run_all()
    summary = to_dict(results)

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0 if summary["ok"] else 1

    width = max(len(r.name) for r in results) + 2
    use_color = sys.stdout.isatty()
    for r in results:
        tag = "PASS" if r.ok else "FAIL"
        if use_color:
            tag = _green(tag) if r.ok else _red(tag)
        line = f"  [{tag}] {r.name:<{width}} {r.message}"
        print(line)
        if not r.ok and r.suggestion:
            # ASCII arrow — Windows default console (cp1252) can't encode "→".
            print(f"          -> suggestion: {r.suggestion}")
    print()
    total = len(results)
    passed = sum(1 for r in results if r.ok)
    print(f"  {passed}/{total} subsystem(s) healthy.")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
