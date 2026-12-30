"""Offline sufficient matches to three challenge witnesses, never imported by search."""

import argparse
import json
from collections import Counter
from pathlib import Path

import sympy as sp

from sema.mathematics.simplest_equations.elliptic import QuarticQ
from sema.utils.serialization import decode


def matches(case: str, candidate: dict) -> bool:
    """Check a concrete regular specialization. Failure does not exclude other matches."""
    proof = candidate["verification"]
    fields = [
        candidate["profile"],
        *proof["conditions"],
        *proof["witness"],
        *candidate["coordinate_exclusions"],
    ]
    if not all(x.get("ast") for x in fields):
        return False
    y, *rest = decode({"op": "Tuple", "args": [x["ast"] for x in fields]})
    n = len(proof["conditions"])
    guards = rest[:n]
    values = {e.lhs: e.rhs for e in rest[n : n + len(proof["witness"])]}
    exclusions = rest[n + len(proof["witness"]) :]
    x, t, z, z0 = sp.symbols("x t z z0", real=True)
    if case == "modified_kawahara":
        if not y.has(sp.tanh) or exclusions:
            return False
        values[sp.Symbol("k", real=True)] = 1 / sp.sqrt(20)
    elif case == "quintic_front":
        if not y.has(QuarticQ) or exclusions:
            return False
        values[sp.Symbol("q_init", real=True)] = sp.S.Half
    if not all(g.subs(values) is sp.true for g in guards):
        return False
    y = y.subs(values)
    if case == "modified_kawahara":
        target = (
            3 * (1 - sp.tanh((x - 4 * t / 25) / sp.sqrt(20) - z0) ** 2) / sp.sqrt(10)
        )
        return sp.expand(y - target) == 0
    laws = y.atoms(QuarticQ)
    if len(laws) != 1:
        return False
    law = next(iter(laws))
    s, *coeffs, q0, v0 = law.args
    q = sp.Dummy("q", real=True)
    h = sum(c * q**i for i, c in enumerate(coeffs))
    f = y.xreplace({law: q})
    if case == "quintic_front":
        # At phase zero Q=1/2 and Q'=-1/4 identify the decreasing logistic branch.
        return (
            sp.expand(s - 2 * x / sp.sqrt(3) + 8 * t / 3 + z0) == 0
            and sp.expand(h - (q**2 - q) ** 2) == 0
            and q0 == sp.S.Half
            and v0 == -sp.Rational(1, 4)
            and f == sp.sqrt(q)
        )
    if case == "variable_inertia":
        # Equality of the energy law, with an admissible regular initial point.
        if sp.expand(s - z + z0) != 0 or f.free_symbols != {q}:
            return False
        if not all(
            e.subs(values).xreplace({law: q0}).is_zero is False for e in exclusions
        ):
            return False
        return sp.cancel(f.diff(q) ** 2 * h - (2 * f**4 - 2 * f**2 + 1)) == 0
    return False


def stage_summary(report: dict) -> dict:
    """Audit the switch to discovery and count only profiles with a new identity."""
    run = report["research"]
    events = report["events"]
    switches = [
        i for i, e in enumerate(events) if e["kind"] == "heuristic_stage_finished"
    ]
    if len(switches) != 1 or any(
        e["kind"] == "agent_turn" for e in events[: switches[0]]
    ):
        raise ValueError("missing or misplaced heuristic boundary")
    stage = run["metrics"]["heuristic_stage"]
    base = set(stage["solution_ids"])
    if base != set(events[switches[0]]["payload"]["solution_ids"]):
        raise ValueError("heuristic snapshot changed")
    owners = {h["id"]: h for h in run["hypotheses"]}
    by_id = {s["id"]: owners[s["hypothesis_id"]] for s in run["solutions"]}
    if base != {key for key, h in by_id.items() if h["selector"] == "heuristic"}:
        raise ValueError("heuristic profiles lost or reassigned")
    extra = [h for h in owners.values() if h["selector"] == "discovery"]
    trees = [h for h in extra if h["trial"].get("expression") is not None]
    new = [h for key, h in by_id.items() if key not in base]
    feedback = [e["payload"] for e in events if e["kind"] == "discovery_feedback"]
    return {
        "base_profiles": len(base),
        "added_profiles": len(new),
        "added_via_expression": sum(
            h["trial"].get("expression") is not None for h in new
        ),
        "turns": run["usage"]["agent_steps"],
        "invalid_proposals": sum(t["status"] == "invalid_proposal" for t in feedback),
        "expression_proposals": sum(
            t.get("trial", {}).get("expression") is not None for t in feedback
        ),
        "executed": len(extra),
        "expression_outcomes": dict(Counter(h["branch_status"] for h in trees)),
        "base_cas": round(stage["cas_seconds"], 2),
        "extra_cas": round(run["metrics"]["cas_seconds"] - stage["cas_seconds"], 2),
        "llm_seconds": round(run["metrics"]["llm_seconds"], 2),
    }


def assess(path: Path) -> None:
    report = json.loads(path.read_bytes())
    case = path.parents[1].name
    expected = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "benchmarks"
            / "challenges"
            / f"{case}.json"
        ).read_bytes()
    )["equation"]
    if any(report["input"]["equation"][k] != v for k, v in expected.items()):
        raise ValueError("archive does not match the challenge")
    run = report["research"]
    metrics = run["metrics"]
    if run.get("resumed_from") or report["status"] not in (
        "completed",
        "budget_exhausted",
    ):
        raise ValueError("expected an independent search")
    owners = {h["id"]: h["selector"] for h in run["hypotheses"]}
    sources = set()
    for c in run["solutions"]:
        if (
            c["verification"]["status"] != "verified"
            or c["verification"]["residual"]["text"] != "0"
        ):
            raise ValueError("unverified profile")
        if matches(case, c):
            sources.add(owners[c["hypothesis_id"]])
    print(
        case,
        metrics["effective_mode"],
        len(run["solutions"]),
        metrics["canonical_families"],
        metrics["new_hypotheses_executed"],
        round(metrics["cas_seconds"], 2),
        round(metrics["wall_seconds"], 2),
        run["usage"]["tokens"],
        ",".join(sorted(sources)) or "not established",
    )

    if report["input"]["mode"] == "heuristic_then_agent":
        print(json.dumps(stage_summary(report)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print("case mode profiles groups attempts CAS_s wall_s tokens witness_sources")
    for path in sorted(parser.parse_args().directory.glob("*/run-reports/*.json")):
        assess(path)
