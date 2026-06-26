"""Turn an agent decision into a concrete Kubernetes action.

For the Phase 4 single-node Minikube setup, "migrate to secondary cluster" is
simulated using a deployment annotation (`sustaincloud/pool=secondary`) — it
gives the rest of the stack something to display without requiring a second
cluster.

Every method returns a structured `DeploymentResult` so the FastAPI layer and
the Prometheus exporter can render outcomes consistently.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from agent.tools.k8s_tool import KubernetesTool
from agent.utils.config import KUBE_NAMESPACE
from agent.utils.logging_setup import get_logger

logger = get_logger("agent.deploy")

DEFAULT_DEPLOYMENT = "carbon-workload"


@dataclass
class DeploymentResult:
    action: str
    outcome: str           # "success" | "failure" | "dry_run" | "skipped"
    details: dict
    deployment: str
    dry_run: bool

    def to_dict(self) -> dict:
        return asdict(self)


class DeploymentOrchestrator:
    def __init__(
        self,
        k8s_tool: KubernetesTool | None = None,
        deployment: str = DEFAULT_DEPLOYMENT,
        namespace: str = KUBE_NAMESPACE,
    ):
        self.k8s = k8s_tool or KubernetesTool(namespace=namespace)
        self.deployment = deployment
        self.namespace = namespace

    # ------------------------------------------------------------------
    # Public entrypoint — what agent/main.py and the API call
    # ------------------------------------------------------------------
    def apply(self, decision: dict, dry_run: bool = True) -> DeploymentResult:
        action = str(decision.get("action", "")).lower()
        logger.info("applying action=%s dry_run=%s", action, dry_run)
        handler = {
            "deploy": self._handle_deploy,
            "delay": self._handle_delay,
            "migrate": self._handle_migrate,
            "rebalance": self._handle_rebalance,
        }.get(action)
        if handler is None:
            return DeploymentResult(
                action=action, outcome="failure",
                details={"error": f"unknown action {action!r}"},
                deployment=self.deployment, dry_run=dry_run,
            )
        return handler(decision, dry_run=dry_run)

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------
    def _handle_deploy(self, decision: dict, dry_run: bool) -> DeploymentResult:
        """Ensure the workload has at least the target replica count."""
        target_replicas = int(decision.get("replicas", 2))
        # Annotate first so the rationale shows up in `kubectl describe`.
        ann = self.k8s.annotate_decision(self.deployment, decision, dry_run=dry_run)
        sc = self.k8s.scale_deployment(self.deployment, target_replicas, dry_run=dry_run)
        ok = ann.get("ok") and sc.get("ok")
        return DeploymentResult(
            action="deploy",
            outcome=("dry_run" if dry_run else ("success" if ok else "failure")),
            details={"annotate": ann, "scale": sc, "target_replicas": target_replicas},
            deployment=self.deployment, dry_run=dry_run,
        )

    def _handle_delay(self, decision: dict, dry_run: bool) -> DeploymentResult:
        """Don't touch the cluster — just persist the rationale."""
        ann = self.k8s.annotate_decision(self.deployment, decision, dry_run=dry_run)
        return DeploymentResult(
            action="delay",
            outcome=("dry_run" if dry_run else ("success" if ann.get("ok") else "failure")),
            details={"annotate": ann, "note": "no scaling — waiting for cleaner carbon window"},
            deployment=self.deployment, dry_run=dry_run,
        )

    def _handle_migrate(self, decision: dict, dry_run: bool) -> DeploymentResult:
        """Single-node simulation: label the deployment as 'secondary pool'."""
        target = str(decision.get("target_cluster", "secondary"))
        extra = {
            "sustaincloud/pool": target,
            "sustaincloud/last-action": "migrate",
            "sustaincloud/last-rationale": str(decision.get("rationale", ""))[:240],
        }
        if dry_run:
            return DeploymentResult(
                action="migrate", outcome="dry_run",
                details={"patch": extra, "target": target},
                deployment=self.deployment, dry_run=True,
            )
        if not self.k8s.reachable:
            return DeploymentResult(
                action="migrate", outcome="failure",
                details={"error": "k8s unreachable", "patch": extra},
                deployment=self.deployment, dry_run=False,
            )
        try:
            self.k8s.apps.patch_namespaced_deployment(
                self.deployment, self.namespace, {"metadata": {"annotations": extra}}
            )
            return DeploymentResult(
                action="migrate", outcome="success",
                details={"patch": extra, "target": target},
                deployment=self.deployment, dry_run=False,
            )
        except Exception as exc:  # pragma: no cover — best-effort branch
            return DeploymentResult(
                action="migrate", outcome="failure",
                details={"error": str(exc)}, deployment=self.deployment, dry_run=False,
            )

    def _handle_rebalance(self, decision: dict, dry_run: bool) -> DeploymentResult:
        """Trigger a rolling restart by bumping a deployment annotation."""
        from datetime import datetime, timezone
        stamp = datetime.now(timezone.utc).isoformat()
        body = {
            "spec": {
                "template": {
                    "metadata": {
                        "annotations": {
                            "sustaincloud/restartedAt": stamp,
                            "sustaincloud/last-action": "rebalance",
                            "sustaincloud/last-rationale": str(decision.get("rationale", ""))[:240],
                        }
                    }
                }
            }
        }
        if dry_run:
            return DeploymentResult(
                action="rebalance", outcome="dry_run",
                details={"patch": body}, deployment=self.deployment, dry_run=True,
            )
        if not self.k8s.reachable:
            return DeploymentResult(
                action="rebalance", outcome="failure",
                details={"error": "k8s unreachable", "patch": body},
                deployment=self.deployment, dry_run=False,
            )
        try:
            self.k8s.apps.patch_namespaced_deployment(self.deployment, self.namespace, body)
            return DeploymentResult(
                action="rebalance", outcome="success",
                details={"patch": body}, deployment=self.deployment, dry_run=False,
            )
        except Exception as exc:  # pragma: no cover
            return DeploymentResult(
                action="rebalance", outcome="failure",
                details={"error": str(exc)}, deployment=self.deployment, dry_run=False,
            )
