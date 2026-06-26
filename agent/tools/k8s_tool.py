"""Kubernetes tool — uses the official `kubernetes` Python client.

Purposefully small: list pods / nodes / deployments in our namespace, and a
handful of mutating helpers (scale, annotate, restart) used by the decision
engine. Everything is Minikube-friendly and works with the default kubeconfig
that Phase 1 already produced.

Mutating operations are wrapped so the same call path also works in a
`--dry-run` simulation mode — see `apply_decision`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from agent.utils.config import KUBE_NAMESPACE
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.k8s")


# ---------------------------------------------------------------------------
# Lazy import — keeps the agent importable when the kubernetes package is
# unavailable (e.g. in offline simulation tests).
#
# Robustness note: this project also has a top-level `kubernetes/` directory
# holding the YAML manifests. When the agent runs from the project root,
# Python's implicit-namespace-package logic (PEP 420) would otherwise treat
# that directory as the `kubernetes` package and shadow the pip-installed SDK
# (yielding `cannot import name 'client' from 'kubernetes'`). We detect that
# case and remove the shadowing entry from sys.path before importing.
# ---------------------------------------------------------------------------
def _load_client():
    import importlib
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parent.parent.parent
    manifests_dir = project_root / "kubernetes"

    # If the partially-loaded namespace package is in sys.modules, drop it so
    # `import kubernetes` re-resolves to the installed SDK on disk.
    pkg = sys.modules.get("kubernetes")
    if pkg is not None:
        pkg_file = getattr(pkg, "__file__", None)
        if pkg_file is None:  # namespace package (no __init__.py) — bogus
            sys.modules.pop("kubernetes", None)
            for sub in [m for m in sys.modules if m.startswith("kubernetes.")]:
                sys.modules.pop(sub, None)

    # Temporarily strip the project root from sys.path so the manifest dir
    # cannot be picked up as a namespace package during this import.
    saved_path = list(sys.path)
    sys.path = [p for p in sys.path if Path(p).resolve() != project_root]
    try:
        kubernetes = importlib.import_module("kubernetes")
        client = importlib.import_module("kubernetes.client")
        config = importlib.import_module("kubernetes.config")
    finally:
        sys.path = saved_path

    try:
        # Inside a pod
        config.load_incluster_config()
        logger.info("Loaded in-cluster kubeconfig")
    except config.ConfigException:
        config.load_kube_config()
        logger.info("Loaded local ~/.kube/config")
    return client


@dataclass
class ClusterHealth:
    nodes_total: int
    nodes_ready: int
    pods_total: int
    pods_running: int
    pods_pending: int
    pods_failed: int
    deployments: list[dict] = field(default_factory=list)
    reachable: bool = True
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "nodes_total": self.nodes_total,
            "nodes_ready": self.nodes_ready,
            "pods_total": self.pods_total,
            "pods_running": self.pods_running,
            "pods_pending": self.pods_pending,
            "pods_failed": self.pods_failed,
            "deployments": self.deployments,
            "reachable": self.reachable,
            "error": self.error,
        }


class KubernetesTool:
    def __init__(self, namespace: str = KUBE_NAMESPACE):
        self.namespace = namespace
        try:
            self.client = _load_client()
            self.core = self.client.CoreV1Api()
            self.apps = self.client.AppsV1Api()
            self.reachable = True
        except Exception as exc:  # broad — any config / network failure
            logger.warning("Kubernetes client unavailable: %s", exc)
            self.client = None
            self.core = None
            self.apps = None
            self.reachable = False
            self._init_error = str(exc)

    # ------------------------------------------------------------------
    # Read-only
    # ------------------------------------------------------------------
    def health(self) -> ClusterHealth:
        if not self.reachable:
            return ClusterHealth(0, 0, 0, 0, 0, 0, reachable=False, error=self._init_error)
        try:
            nodes = self.core.list_node().items
            ready = sum(
                1
                for n in nodes
                if any(c.type == "Ready" and c.status == "True" for c in (n.status.conditions or []))
            )
            pods = self.core.list_namespaced_pod(self.namespace).items
            phase_counts = {"Running": 0, "Pending": 0, "Failed": 0}
            for p in pods:
                phase_counts[p.status.phase] = phase_counts.get(p.status.phase, 0) + 1

            deployments = []
            for d in self.apps.list_namespaced_deployment(self.namespace).items:
                deployments.append(
                    {
                        "name": d.metadata.name,
                        "replicas": d.spec.replicas or 0,
                        "available": d.status.available_replicas or 0,
                        "ready": d.status.ready_replicas or 0,
                    }
                )

            return ClusterHealth(
                nodes_total=len(nodes),
                nodes_ready=ready,
                pods_total=len(pods),
                pods_running=phase_counts["Running"],
                pods_pending=phase_counts["Pending"],
                pods_failed=phase_counts["Failed"],
                deployments=deployments,
            )
        except Exception as exc:
            logger.warning("Kubernetes query failed: %s", exc)
            return ClusterHealth(0, 0, 0, 0, 0, 0, reachable=False, error=str(exc))

    # ------------------------------------------------------------------
    # Mutations — wrapped so we can dry-run in simulation
    # ------------------------------------------------------------------
    def scale_deployment(self, name: str, replicas: int, dry_run: bool = True) -> dict:
        """Scale a deployment. Dry-run by default to keep simulation safe."""
        if not self.reachable:
            return {"ok": False, "dry_run": dry_run, "error": "k8s unreachable"}
        try:
            body = {"spec": {"replicas": int(replicas)}}
            if dry_run:
                return {"ok": True, "dry_run": True, "name": name, "replicas": replicas}
            self.apps.patch_namespaced_deployment_scale(name, self.namespace, body)
            return {"ok": True, "dry_run": False, "name": name, "replicas": replicas}
        except Exception as exc:
            return {"ok": False, "dry_run": dry_run, "error": str(exc)}

    def annotate_decision(
        self, deployment: str, decision: dict, dry_run: bool = True
    ) -> dict:
        """Stamp the latest agent decision onto the deployment as annotations.

        Useful for `kubectl describe` traceability and for the Grafana decision
        history dashboard (KSM exposes annotations as labels in some setups).
        """
        if not self.reachable:
            return {"ok": False, "dry_run": dry_run, "error": "k8s unreachable"}
        annotations = {
            "sustaincloud/last-action": str(decision.get("action", "unknown")),
            "sustaincloud/last-target": str(decision.get("target_cluster", "current")),
            "sustaincloud/last-rationale": str(decision.get("rationale", ""))[:240],
        }
        body = {"metadata": {"annotations": annotations}}
        if dry_run:
            return {"ok": True, "dry_run": True, "patch": annotations}
        try:
            self.apps.patch_namespaced_deployment(deployment, self.namespace, body)
            return {"ok": True, "dry_run": False, "patch": annotations}
        except Exception as exc:
            return {"ok": False, "dry_run": dry_run, "error": str(exc)}


def run_health() -> dict:
    return KubernetesTool().health().to_dict()


if __name__ == "__main__":
    import json

    print(json.dumps(run_health(), indent=2))
