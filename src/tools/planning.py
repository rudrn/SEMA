"""Shared queue ranking for coverage and model-delegated searches."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from typing import TYPE_CHECKING

from sema.application.trial import SolveArgs

if TYPE_CHECKING:
    from .executor import ToolExecutor


def trial_group(trial: SolveArgs) -> str:
    if trial.root_degree:
        return "power_substitution"
    if trial.integrate:
        return "first_integral"
    if trial.coefficients:
        return f"parametric_{trial.auxiliary}"
    if trial.jacobi_form:
        return "jacobi_forms"
    return trial.family if trial.family in {"mixed", "laurent"} else "base"


def next_trial(tools: ToolExecutor, pending: list[SolveArgs]) -> SolveArgs:
    if tools.request.mode == "baseline" or not tools.optimized:
        if tools.request.mode == "baseline":
            return pending[0]
        orders = set(tools.state.analysis.get("pole_orders", []))
        matching = (trial for trial in pending if trial.degree in orders)
        return next(matching, pending[0])
    analysis = tools.state.analysis
    orders = {Fraction(order) for order in analysis.get("pole_orders", [])} | {
        Fraction(item["pole_order"]["text"])
        for item in analysis.get("fractional_pole_orders", [])
    }
    attempted = Counter()
    auxiliary_attempts = Counter()
    discoveries = Counter()
    for item in tools.state.hypotheses.values():
        if "group" not in item:
            continue
        group = item["group"]
        attempted[group] += 1
        if item["degree"]:
            auxiliary_attempts[item["auxiliary"]] += 1
        discoveries[group] += item.get("new_profiles", 0)

    def priority(trial: SolveArgs) -> tuple:
        group = trial_group(trial)
        samples = attempted[group]
        symbolic = sum(item.mode != "fixed" for item in trial.coefficients.values())
        size = tools.complexity(trial)["score"]
        override = tools.state.priorities.get(tools.trial_key(trial), 0)
        balanced = (
            Fraction(trial.degree, trial.root_degree or 1) in orders or not orders
        )
        seed = group == "base" and trial.family == "polynomial"
        uncovered = not auxiliary_attempts[trial.auxiliary]
        preferred = trial.auxiliary in tools.request.auxiliary_equations
        return (
            not balanced,
            not uncovered,
            uncovered and not seed,
            uncovered and not preferred,
            samples > 0 and override <= 0,
            samples // 2 - override,
            # In a new group, try the joint search before fixed-coefficient
            # slices. All modes share the same operation ceiling.
            bool(trial.coefficients)
            and any(value.mode == "fixed" for value in trial.coefficients.values())
            and not samples,
            Fraction(size * (samples + 1), samples + 1 + min(2, discoveries[group])),
            -symbolic,
        )

    return min(pending, key=priority)
