"""Programmatic subsystem health checks used by `/health` and validate_phase4.py."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CheckResult:
    name: str
    ok: bool
    message: str
    suggestion: str | None = None


def check_ollama() -> CheckResult:
    from agent.tools.ollama_client import OllamaClient

    c = OllamaClient()
    healthy = c.health()
    if not healthy:
        return CheckResult(
            "ollama", False,
            f"unreachable at {c.base_url}",
            "run `ollama serve` in a separate shell",
        )
    if not c.has_model():
        return CheckResult(
            "ollama", False,
            f"server up, but model {c.model!r} not pulled",
            f"run `ollama pull {c.model}`",
        )
    return CheckResult("ollama", True, f"reachable, model {c.model!r} loaded")


def check_prometheus() -> CheckResult:
    from agent.tools.prometheus_tool import PrometheusTool

    p = PrometheusTool()
    if not p.health():
        return CheckResult(
            "prometheus", False,
            f"server unreachable at {p.base_url}",
            "`docker compose up -d prometheus`",
        )
    snap = p.snapshot()
    if snap.source == "fallback":
        return CheckResult(
            "prometheus", False,
            "server up but all metrics are zero (probably no port-forwards)",
            "start the two `kubectl port-forward` shells (workload + KSM)",
        )
    return CheckResult("prometheus", True,
                       f"cpu={snap.cpu_utilization:.2f} pods_running={snap.pods_running}")


def check_kubernetes() -> CheckResult:
    from agent.tools.k8s_tool import KubernetesTool

    k = KubernetesTool()
    if not k.reachable:
        return CheckResult(
            "kubernetes", False, "client not initialised",
            "`minikube start` and ensure ~/.kube/config exists",
        )
    h = k.health()
    if h.nodes_ready < 1 or h.pods_running < 1:
        return CheckResult(
            "kubernetes", False,
            f"nodes_ready={h.nodes_ready}, pods_running={h.pods_running}",
            "`kubectl -n sustaincloud get all`, then `kubectl apply -f kubernetes/`",
        )
    return CheckResult(
        "kubernetes", True,
        f"nodes_ready={h.nodes_ready}/{h.nodes_total} pods_running={h.pods_running}",
    )


def check_forecast() -> CheckResult:
    try:
        from agent.tools.forecast_tool import ForecastTool

        ft = ForecastTool()
        out = ft.predict().to_dict()
        return CheckResult(
            "forecast", True,
            f"model={out['model_name']} value={out['predicted_intensity_gco2_per_kwh']:.1f}",
        )
    except FileNotFoundError as exc:
        return CheckResult("forecast", False, str(exc),
                           "run `python -m models.train` (Phase 2) first")
    except Exception as exc:
        return CheckResult("forecast", False, str(exc),
                           "check that scalers + checkpoints exist in models/artifacts/")


def check_langgraph() -> CheckResult:
    try:
        from agent.workflows.scheduler_graph import build_graph

        build_graph()
        return CheckResult("langgraph", True, "graph compiles")
    except Exception as exc:
        return CheckResult("langgraph", False, str(exc),
                           "check `pip show langgraph` and the imports in scheduler_graph.py")


def check_memory() -> CheckResult:
    try:
        from agent.memory.store import MemoryStore

        counts = MemoryStore().counts()
        return CheckResult("memory", True, f"sqlite ok, counts={counts}")
    except Exception as exc:
        return CheckResult("memory", False, str(exc), "delete `agent/logs/agent_memory.sqlite` and retry")


def check_exporter() -> CheckResult:
    try:
        from agent.exporter.sustainability_exporter import get_exporter

        body, ct = get_exporter().render()
        if b"sustaincloud_" not in body:
            return CheckResult("exporter", False, "no sustaincloud_* metrics emitted",
                               "ensure the exporter is initialised before /metrics is called")
        return CheckResult("exporter", True, f"ok ({len(body)} bytes, content-type={ct})")
    except Exception as exc:
        return CheckResult("exporter", False, str(exc), None)


CHECKS = [
    check_forecast,
    check_prometheus,
    check_kubernetes,
    check_ollama,
    check_langgraph,
    check_memory,
    check_exporter,
]


def run_all() -> list[CheckResult]:
    return [chk() for chk in CHECKS]


def to_dict(results: list[CheckResult]) -> dict:
    return {
        "ok": all(r.ok for r in results),
        "checks": [
            {"name": r.name, "ok": r.ok, "message": r.message, "suggestion": r.suggestion}
            for r in results
        ],
    }
