import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from time import monotonic
from typing import Any

type EventSink = Callable[[str, dict, dict], Awaitable[None]]
_ZERO_RESIDUAL = {
    "text": "0",
    "latex": "0",
    "ast": {"op": "rational", "numerator": "0", "denominator": "1"},
}


def fingerprint(value: Any) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _expression_identity(expression: dict) -> dict | str:
    return expression["ast"] or expression["text"]


@dataclass
class ResearchState:
    emit: EventSink
    analysis: dict = field(default_factory=dict)
    hypotheses: dict[str, dict] = field(default_factory=dict)
    candidates: dict[str, dict] = field(default_factory=dict)
    solutions: dict[str, dict] = field(default_factory=dict)
    tool_calls: int = 0
    agent_steps: int = 0
    tokens: int = 0
    model: str | None = None
    report_narrative: dict = field(default_factory=dict)
    hypothesis_coverage: dict = field(default_factory=dict)

    metrics: dict = field(
        default_factory=lambda: {
            "cas_seconds": 0.0,
            "llm_seconds": 0.0,
            "duplicates_prevented": 0,
            "timeouts": 0,
            "profiling": {},
            "verified_discoveries": [],
        }
    )
    started: float = field(default_factory=monotonic)
    priorities: dict[str, int] = field(default_factory=dict)
    previews: dict[str, dict] = field(default_factory=dict)
    resumed_from: str | None = None
    relationships: list[dict] = field(default_factory=list)

    def restore(self, checkpoint: dict) -> None:
        self.analysis = checkpoint.get("analysis", {})
        for item in checkpoint.get("hypotheses", []):
            item = dict(item)
            candidates = item.get("result", {}).get("candidates", [])
            for summary, candidate in zip(
                item.get("candidates", []), candidates, strict=False
            ):
                identity = summary["id"]
                self.candidates[identity] = {
                    **candidate,
                    "id": identity,
                    "hypothesis_id": item["id"],
                }
            if item.get("branch_status") == "pending":
                status = (
                    "interrupted"
                    if item["status"] in {"running", "interrupted", "cancelled"}
                    else "timeout"
                )
                item.update(status=status, branch_status=status)
            self.hypotheses[item["id"]] = item
        self.solutions = {item["id"]: item for item in checkpoint.get("solutions", [])}
        self.candidates.update(self.solutions)
        self.priorities = dict(checkpoint.get("priorities", {}))
        self.previews = dict(checkpoint.get("previews", {}))
        self.resumed_from = checkpoint.get("resumed_from")
        self.metrics["inherited_hypotheses"] = list(self.hypotheses)
        self.relationships = list(checkpoint.get("solution_relationships", []))

    def record_interrupted_operation(self) -> None:
        for item in self.hypotheses.values():
            if item["status"] == "running":
                item.update(status="timeout", branch_status="timeout")
                self.metrics["timeouts"] += 1

    def snapshot(self) -> dict:
        return {
            "analysis": self.analysis,
            "metrics": {**self.metrics, "wall_seconds": monotonic() - self.started},
            "priorities": self.priorities,
            "previews": self.previews,
            "solution_relationships": self.relationships,
            **({"resumed_from": self.resumed_from} if self.resumed_from else {}),
            "hypotheses": list(self.hypotheses.values()),
            "solutions": list(self.solutions.values()),
            **(
                {"hypothesis_coverage": self.hypothesis_coverage}
                if self.hypothesis_coverage
                else {}
            ),
            **(
                {"report_narrative": self.report_narrative}
                if self.report_narrative
                else {}
            ),
            "usage": {
                "tool_calls": self.tool_calls,
                "agent_steps": self.agent_steps,
                "tokens": self.tokens,
                "model": self.model,
            },
        }

    async def event(self, kind: str, **payload: Any) -> None:
        await self.emit(kind, payload, self.snapshot())

    def store_candidates(self, hypothesis_id: str, result: dict) -> list[dict]:
        candidates = result.get("candidates", [])
        proofs = [
            item["verification"]
            for item in candidates
            if item["verification"]["status"] == "verified"
        ]
        if (result["status"] == "verified") != bool(proofs) or any(
            proof["residual"] != _ZERO_RESIDUAL for proof in proofs
        ):
            raise ValueError("The worker returned an inconsistent verification result")
        summary = []
        for candidate in candidates:
            verification = candidate["verification"]
            comparison = candidate.get("solution_identity")
            if comparison is None:
                comparison = {
                    "profile": (
                        candidate.get("canonical_profile") or candidate["profile"]
                    )["ast"]
                    or candidate["profile"]["text"],
                    "interval": candidate.get("interval"),
                    "exclusions": sorted(
                        item["text"]
                        for item in candidate.get("coordinate_exclusions", [])
                    ),
                    "relations": candidate["parameter_relations"],
                    "conditions": sorted(
                        item["text"] for item in verification["conditions"]
                    ),
                }
            else:
                comparison = {
                    "profile": _expression_identity(comparison["profile"]),
                    "interval": comparison["interval"],
                    **{
                        group: sorted(
                            fingerprint(_expression_identity(expr))
                            for expr in comparison[group]
                        )
                        for group in ("exclusions", "relations", "conditions")
                    },
                }
            if candidate.get("implicit_auxiliary"):
                comparison["implicit_auxiliary"] = candidate["implicit_auxiliary"]
            identity = fingerprint(comparison)[:24]
            status = verification["status"]
            item = {"id": identity, "hypothesis_id": hypothesis_id, **candidate}
            if identity not in self.solutions:
                self.candidates[identity] = item
            if status == "verified":
                if identity not in self.solutions:
                    self.metrics["verified_discoveries"].append(
                        {
                            "id": identity,
                            "wall_seconds": monotonic() - self.started,
                            "cas_seconds": self.metrics["cas_seconds"],
                        }
                    )
                self.solutions.setdefault(identity, item)
            summary.append(
                {
                    "id": identity,
                    "reference": {"kind": "candidate", "id": identity},
                    "status": status,
                    "branch_status": {
                        "verified": "verified",
                        "rejected": "inconsistent",
                        "inconclusive": "unresolved",
                    }[status],
                    "type": candidate["type"],
                }
            )
        return summary
