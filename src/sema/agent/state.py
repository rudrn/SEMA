import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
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

    def snapshot(self) -> dict:
        return {
            "analysis": self.analysis,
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
            identity = fingerprint(comparison)[:24]
            status = verification["status"]
            item = {"id": identity, "hypothesis_id": hypothesis_id, **candidate}
            if identity not in self.solutions:
                self.candidates[identity] = item
            if status == "verified":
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
