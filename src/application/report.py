"""Build a research report from a run snapshot and its events."""

from collections import Counter
from fractions import Fraction

from sema.agent.families import collect_families
from sema.tools.catalog import pending_hypotheses

from .protocol import report_protocol


def build_report(row: dict, events: list[dict]) -> dict:
    source = next(
        (
            event["payload"].get("source")
            for event in events
            if event["kind"] == "run_started"
        ),
        None,
    )
    research = row["research"]
    hypotheses = research.get("hypotheses", [])
    solutions = research.get("solutions", [])
    families = collect_families(
        {hypothesis["id"]: hypothesis for hypothesis in hypotheses},
        {solution["id"]: solution for solution in solutions},
        research.get("solution_relationships"),
    )
    results = [
        part
        for hypothesis in hypotheses
        for result in [hypothesis.get("result", {})]
        for part in result.get("components", [result])
    ]
    analysis = research.get("analysis", {})
    unresolved = sum(part.get("unresolved_branches", 0) for part in results)
    statuses, skipped = _coverage(row, analysis, hypotheses)
    metrics = _metrics(row, events, families, results, unresolved)
    return {
        **row,
        "execution_status": row["status"],
        "search_coverage": {
            "trials": statuses,
            "excluded_balances": analysis.get("excluded_balances", []),
            "fractional_pole_orders": analysis.get("fractional_pole_orders", []),
            **research.get("hypothesis_coverage", {}),
        },
        "algebraic_completeness": "unresolved"
        if unresolved
        or any(part.get("algebraic_completeness") == "unresolved" for part in results)
        or any(item["status"] not in {"verified", "inconsistent"} for item in statuses)
        else "resolved_within_tested_systems"
        if statuses
        else "not_evaluated",
        "unresolved_branches": unresolved,
        "skipped_hypotheses": skipped,
        "research": {**research, "solution_families": families, "metrics": metrics},
        "events": events,
        "protocol": report_protocol(events),
        "source": source,
    }


def _coverage(
    row: dict, analysis: dict, hypotheses: list[dict]
) -> tuple[list[dict], list[dict]]:
    skipped = [
        {
            "weight": degree,
            "status": "skipped",
            "reason": "above_configured_maximum",
        }
        for degree in analysis.get("pole_orders", [])
        if degree > row["limits"]["max_degree"]
    ]
    statuses = [
        {
            "id": trial["id"],
            "auxiliary": trial["auxiliary"],
            "family": trial.get("family", "polynomial"),
            "weight": trial["degree"],
            "status": trial.get("branch_status", trial["status"]),
            **{
                key: trial[key]
                for key in ("root_degree", "integrate", "coefficients", "basis")
                if key in trial
            },
        }
        for trial in hypotheses
    ]
    for trial in pending_hypotheses(analysis, hypotheses):
        skipped.append(
            {
                **trial,
                "status": "skipped",
                "reason": "execution_ended"
                if row["status"] != "completed"
                else "reduction_unavailable"
                if analysis.get("status") == "reduction_required"
                else "outside_selected_strategy",
            }
        )
    skipped.extend(
        {
            "weight": item["pole_order"]["text"],
            "status": "unsupported",
            "reason": "no_eligible_power_substitution",
        }
        for item in analysis.get("fractional_pole_orders", [])
        if not any(
            trial.get("root_degree")
            and Fraction(trial["weight"], trial["root_degree"])
            == Fraction(item["pole_order"]["text"])
            for trial in [*analysis.get("admissible_hypotheses", []), *statuses]
        )
    )
    return statuses, skipped


def _metrics(
    row: dict,
    events: list[dict],
    families: list[dict],
    results: list[dict],
    unresolved: int,
) -> dict:
    research = row["research"]
    hypotheses = research.get("hypotheses", [])
    solutions = research.get("solutions", [])
    metrics = research.get("metrics", {})
    discoveries = {item["id"]: item for item in metrics.get("verified_discoveries", [])}
    family_discoveries = []
    for family in families:
        results_for_family = [
            discoveries[item["id"]]
            for item in family["realizations"]
            if item["id"] in discoveries
        ]
        if results_for_family:
            first = min(results_for_family, key=lambda item: item["wall_seconds"])
            family_discoveries.append({**first, "family_id": family["id"]})
    inherited = set(metrics.get("inherited_hypotheses", []))
    current = [h for h in hypotheses if h["id"] not in inherited]
    fresh = [
        f
        for f in families
        if not f["specialization_of"]
        and not any(p["hypothesis_id"] in inherited for p in f["provenance"])
    ]
    selectors = {h["id"]: h.get("selector", "unknown") for h in hypotheses}
    owners = {s["id"]: s["hypothesis_id"] for s in solutions}
    fresh_ids = {f["id"] for f in fresh}
    for item in family_discoveries:
        item["new_canonical_family"] = item["family_id"] in fresh_ids
        item["selector"] = selectors.get(owners[item["id"]], "unknown")
    executed = [h for h in current if "cas_seconds" in h]
    mode = row["input"].get("mode", "deterministic")
    model_participated = any(
        h.get("selector") in {"agent", "agent_batch", "llm_extension", "discovery"}
        for h in executed
    )
    failure = next(
        (
            e["payload"]["reason"]
            for e in events
            if e["kind"] == "agent_provider_unavailable"
        ),
        None,
    )
    effective_mode = mode
    if mode in {"agent", "llm_extension", "discovery", "heuristic_then_agent"} and (
        failure or not model_participated
    ):
        effective_mode = mode + "_with_fallback"
    return {
        **metrics,
        "effective_mode": effective_mode,
        "provider_failure": failure,
        "model_participated": model_participated,
        "model_responded": any(e["kind"] == "agent_turn" for e in events),
        "hypotheses_started_by": dict(
            Counter(h.get("selector", "unknown") for h in current)
        ),
        "hypotheses_executed_by": dict(
            Counter(h.get("selector", "unknown") for h in executed)
        ),
        "new_families_by": dict(
            Counter(selectors[f["provenance"][0]["hypothesis_id"]] for f in fresh)
        ),
        "new_canonical_families": len(fresh),
        "new_nondegenerate_families": sum(
            "degenerate_pde" not in f["classification"] for f in fresh
        ),
        "new_verified_profiles": len(discoveries),
        "new_hypotheses_executed": len(executed),
        "new_solved_systems": sum(
            part.get("status") == "verified"
            for h in executed
            for result in [h["result"]]
            for part in result.get("components", [result])
        ),
        "attempted_hypotheses": len({item.get("trial_key") for item in hypotheses}),
        "coefficient_systems": sum("coefficient_system" in part for part in results),
        "solved_coefficient_systems": sum(
            part.get("status") == "verified" for part in results
        ),
        "unresolved_branches": unresolved,
        "family_discoveries": family_discoveries,
        "catalog_results_reused": sum(
            len(item.get("catalog_reuses", [])) for item in hypotheses
        ),
        "canonical_families": sum(
            not family["specialization_of"] for family in families
        ),
        "verified_realizations": sum(
            len(family["realizations"]) for family in families
        ),
        "time_to_first_verified_seconds": next(
            (item["wall_seconds"] for item in metrics.get("verified_discoveries", [])),
            None,
        ),
    }
