"""Resolve a candidate's substitutions and auxiliary branch."""

from dataclasses import replace

from sem_core.domain import CandidateSolution, substitute_auxiliary
from sem_core.domain.conditions import specialize_conditions
from sem_core.simplest import solution_branches


def _specialize_branch(branch, values):
    if branch is None or not values:
        return branch

    def apply(value):
        return value.subs(values, simultaneous=True) if value is not None else None

    parameter = branch.parametrization
    if parameter:
        parameter = replace(parameter, profile=apply(parameter.profile), rate=apply(parameter.rate),
                            interval=apply(parameter.interval), reference=apply(parameter.reference),
                            shift=apply(parameter.shift), coordinate=apply(parameter.coordinate),
                            conditions=specialize_conditions(parameter.conditions, values))
    return replace(branch, expression=apply(branch.expression), stationary=apply(branch.stationary),
                   conditions=specialize_conditions(branch.conditions, values), domain=apply(branch.domain),
                   initial=tuple(map(apply, branch.initial)) if branch.initial else None,
                   velocity=apply(branch.velocity), elliptic=tuple(map(apply, branch.elliptic)),
                   parametrization=parameter)


def materialize(candidate: CandidateSolution):
    values = candidate.substitutions
    auxiliary = substitute_auxiliary(candidate.auxiliary, values)
    expression = candidate.ansatz.expression.subs(values, simultaneous=True)
    branch = _specialize_branch(candidate.branch, values)
    if branch is None:
        branches = solution_branches(auxiliary, include_stationary=False)
        branch = next((item for item in branches if item.availability == "explicit"), None)
        if branch is None:
            branch = next(iter(branches), None)
    return auxiliary, expression, branch
