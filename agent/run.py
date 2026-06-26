"""CLI: run a single agent pass and print the result.

Usage:
    python -m agent.run
    python -m agent.run --priority high --no-llm
    python -m agent.run --apply        # actually patch Kubernetes annotations
"""
from __future__ import annotations

import argparse
import json

from agent.workflows.scheduler_graph import run_once


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the Phase 3 scheduling agent once")
    p.add_argument("--id", default="demo-workload-1", help="Workload identifier")
    p.add_argument("--priority", choices=["low", "normal", "high"], default="normal")
    p.add_argument("--cpu", type=float, default=0.2, help="Estimated CPU request (cores)")
    p.add_argument("--mem-mb", type=int, default=128, help="Estimated memory request (MiB)")
    p.add_argument("--runtime-min", type=int, default=10, help="Estimated runtime (minutes)")
    p.add_argument("--no-llm", action="store_true", help="Skip the Ollama node (rule-only)")
    p.add_argument("--apply", action="store_true",
                   help="Apply the decision to Kubernetes (default: dry-run)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    workload = {
        "id": args.id,
        "priority": args.priority,
        "est_cpu": args.cpu,
        "est_mem_mb": args.mem_mb,
        "est_runtime_minutes": args.runtime_min,
    }
    result = run_once(
        workload=workload,
        use_llm=not args.no_llm,
        dry_run=not args.apply,
    )
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
