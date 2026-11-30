from collections import deque
from dataclasses import dataclass, field, replace
from functools import lru_cache
from time import monotonic
from typing import Literal

import sympy as sp

from .conditions import contradicts, denominators
from .equation import Conditions, conditions_unique, specialize
from .profiling import Profile
from .reduction import bounded

MAX_BRANCHES = 192
type BranchStatus = Literal[
    "verified", "inconsistent", "unresolved", "timeout", "unsupported"
]


@dataclass(frozen=True)
class EliminationStep:
    kind: Literal["factor", "linear", "zero_pivot", "nonlinear", "leading", "groebner"]
    equation: sp.Expr | None
    relations: Conditions


@dataclass
class Branch:
    equations: tuple[sp.Expr, ...]
    unknowns: tuple[sp.Symbol, ...]
    conditions: Conditions
    values: dict[sp.Symbol, sp.Expr] = field(default_factory=dict)
    steps: tuple[EliminationStep, ...] = ()

    def assign(
        self,
        updates: dict[sp.Symbol, sp.Expr],
        conditions: Conditions = (),
        *,
        source: sp.Expr | None = None,
    ) -> "Branch":
        step = EliminationStep(
            "linear" if source is not None else "nonlinear",
            source,
            (
                *conditions,
                *(sp.Eq(key, value, evaluate=False) for key, value in updates.items()),
            ),
        )
        conditions = conditions_unique(
            specialize(self.conditions, updates),
            conditions,
            *(denominators(value) for value in updates.values()),
            tuple(sp.Eq(sp.im(value), 0) for value in updates.values()),
        )
        values = {
            key: value.subs(updates, simultaneous=True)
            for key, value in self.values.items()
        }
        values.update(updates)
        equations = tuple(
            expression.subs(updates, simultaneous=True) for expression in self.equations
        )
        return Branch(
            equations,
            tuple(key for key in self.unknowns if key not in updates),
            conditions,
            values,
            (*self.steps, step),
        )


@dataclass
class AlgebraResult:
    branches: list[Branch] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    unresolved: list[dict] = field(default_factory=list)

    def failure(self, status: BranchStatus, reason: str, count: int = 1) -> None:
        if count:
            self.failures.append({"status": status, "reason": reason, "count": count})

    def preserve(self, branch: Branch, reason: str) -> None:
        self.failure("unresolved", reason)
        self.unresolved.append(
            {
                "status": "unresolved",
                "reason": reason,
                "equations": branch.equations,
                "unknowns": branch.unknowns,
                "conditions": branch.conditions,
                "relations": tuple(
                    sp.Eq(key, value, evaluate=False)
                    for key, value in branch.values.items()
                ),
            }
        )


def _normalize_expression(expression: sp.Expr) -> tuple[sp.Expr, Conditions]:
    bounded(expression)
    guards = denominators(expression)
    numerator = (
        expression
        if expression.is_polynomial()
        else sp.cancel(expression).as_numer_denom()[0]
    )
    return sp.factor(numerator), guards


def _normalize(branch: Branch, normalize_expression=_normalize_expression) -> Branch:
    equations = []
    conditions = branch.conditions
    for expression in branch.equations:
        expression, guards = normalize_expression(expression)
        conditions = conditions_unique(conditions, guards)
        _, expression = (
            expression.as_coeff_Mul() if expression != 0 else (None, expression)
        )
        if expression == 0:
            continue
        if expression.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            conditions = conditions_unique(conditions, (sp.S.false,))
        elif not expression.free_symbols.intersection(branch.unknowns):
            conditions = conditions_unique(conditions, (sp.Eq(expression, 0),))
        else:
            equations.append(expression)
    return Branch(
        tuple(dict.fromkeys(equations)),
        branch.unknowns,
        conditions,
        branch.values,
        branch.steps,
    )


def _factor_branch(branch: Branch) -> list[Branch]:
    for equation in sorted(branch.equations, key=sp.count_ops):
        factors = tuple(
            dict.fromkeys(
                term.base if isinstance(term, sp.Pow) and term.exp.is_Integer else term
                for term in sp.Mul.make_args(equation)
                if term.is_zero is not False
            )
        )
        if not factors or factors == (equation,):
            continue
        rest = tuple(value for value in branch.equations if value != equation)
        return [
            Branch(
                (*rest, factor),
                branch.unknowns,
                branch.conditions,
                branch.values,
                (
                    *branch.steps,
                    EliminationStep("factor", equation, (sp.Eq(factor, 0),)),
                ),
            )
            for factor in factors
        ]
    return []


def _linear_branch(branch: Branch) -> list[Branch]:
    pairs = sorted(
        (
            (equation, unknown)
            for equation in branch.equations
            for unknown in branch.unknowns
            if equation.has(unknown)
        ),
        key=lambda pair: (sp.count_ops(pair[0]), sp.default_sort_key(pair[1])),
    )
    symbolic = None
    for equation, unknown in pairs:
        polynomial = sp.Poly(equation, unknown)
        if polynomial.degree() != 1:
            continue
        pivot, offset = polynomial.all_coeffs()
        if pivot.is_zero is False:
            return [branch.assign({unknown: -offset / pivot}, source=equation)]
        if symbolic is None:
            symbolic = equation, unknown, pivot, offset
    if symbolic is None:
        return []
    equation, unknown, pivot, offset = symbolic
    rest = tuple(value for value in branch.equations if value != equation)
    return [
        branch.assign({unknown: -offset / pivot}, (sp.Ne(pivot, 0),), source=equation),
        Branch(
            (*rest, pivot, offset),
            branch.unknowns,
            branch.conditions,
            branch.values,
            (
                *branch.steps,
                EliminationStep(
                    "zero_pivot",
                    equation,
                    conditions_unique((sp.Eq(pivot, 0), sp.Eq(offset, 0))),
                ),
            ),
        ),
    ]


def _split_nonlinear_leading(branch: Branch) -> list[Branch]:
    for equation in branch.equations:
        for unknown in branch.unknowns:
            if not equation.has(unknown):
                continue
            polynomial = sp.Poly(equation, unknown)
            pivot = sp.factor(polynomial.LC())
            if (
                polynomial.degree() < 2
                or pivot.is_zero is not None
                or pivot.has(*branch.unknowns)
            ):
                continue
            # Overall numeric factors do not change a zero or nonzero condition.
            _, pivot = pivot.as_coeff_Mul()
            nonzero = sp.Ne(pivot, 0)
            zero = sp.Eq(pivot, 0)
            if nonzero in branch.conditions:
                continue
            rest = tuple(value for value in branch.equations if value != equation)
            lower = equation - polynomial.LC() * unknown ** polynomial.degree()
            degenerate = Branch(
                (*rest, lower),
                branch.unknowns,
                conditions_unique(branch.conditions, (zero,)),
                branch.values,
                (*branch.steps, EliminationStep("leading", equation, (zero,))),
            )
            if zero in branch.conditions:
                return [degenerate]
            regular = Branch(
                branch.equations,
                branch.unknowns,
                conditions_unique(branch.conditions, (nonzero,)),
                branch.values,
                (*branch.steps, EliminationStep("leading", equation, (nonzero,))),
            )
            return [degenerate, regular]
    return []


def _compact_rational_system(branch: Branch) -> Branch:
    if not (3 <= len(branch.unknowns) <= 5 and 7 <= len(branch.equations) <= 24):
        return branch
    try:
        polynomials = [
            sp.Poly(expression, *branch.unknowns, domain=sp.QQ)
            for expression in branch.equations
        ]
    except (sp.PolynomialError, sp.CoercionFailed):
        return branch
    if max(polynomial.total_degree() for polynomial in polynomials) > 4:
        return branch
    basis = tuple(sp.groebner(polynomials, *branch.unknowns, domain=sp.QQ).exprs)
    if sum(map(sp.count_ops, basis)) >= sum(map(sp.count_ops, branch.equations)):
        return branch
    return Branch(
        basis,
        branch.unknowns,
        branch.conditions,
        branch.values,
        (EliminationStep("groebner", None, tuple(sp.Eq(item, 0) for item in basis)),),
    )


def _exact_univariate(branch: Branch) -> list[dict[sp.Symbol, sp.Expr]] | None:
    symbols = set().union(*(item.free_symbols for item in branch.equations))
    if len(symbols) != 1 or not symbols.issubset(branch.unknowns):
        return None
    (symbol,) = symbols
    try:
        polynomials = [sp.Poly(item, symbol, domain=sp.QQ) for item in branch.equations]
    except (sp.PolynomialError, sp.CoercionFailed):
        return None
    if max(poly.degree() for poly in polynomials) > 16:
        return None
    common = polynomials[0]
    for polynomial in polynomials[1:]:
        common = common.gcd(polynomial)
    return [{symbol: root} for root, _ in common.real_roots(multiple=False)]


def _eliminate_rational_system(branch: Branch) -> Branch | None:
    """Retry small rational systems with a lexicographic elimination basis."""
    if any(step.kind == "groebner" for step in branch.steps):
        return None
    symbols = set().union(*(item.free_symbols for item in branch.equations))
    if not (2 <= len(symbols) <= 5 and 1 <= len(branch.equations) <= 12):
        return None
    variables = tuple(symbol for symbol in branch.unknowns if symbol in symbols)
    if len(variables) != len(symbols):
        return None
    try:
        polys = [sp.Poly(item, *variables, domain=sp.QQ) for item in branch.equations]
        if max(poly.total_degree() for poly in polys) > 4:
            return None
        basis = tuple(sp.groebner(polys, *variables, order="lex").exprs)
    except (sp.PolynomialError, sp.CoercionFailed, ValueError):
        return None
    if set(basis) == set(branch.equations):
        return None
    step = EliminationStep("groebner", None, tuple(sp.Eq(item, 0) for item in basis))
    return replace(branch, equations=basis, steps=(*branch.steps, step))


def solve(
    equations: tuple[sp.Expr, ...],
    unknowns: tuple[sp.Symbol, ...],
    conditions: Conditions,
    *,
    prefer_groebner: bool = False,
    profile: Profile | None = None,
    branch_seconds: float | None = None,
    remaining: tuple[Branch, ...] = (),
) -> AlgebraResult:
    """Eliminate linear equations with both pivot branches, then attempt nonlinear solving."""
    profile = profile or Profile()
    normalized = lru_cache(maxsize=512)(_normalize_expression)
    deadline = monotonic() + branch_seconds if branch_seconds is not None else None
    if remaining:
        queue = deque(remaining)
    else:
        with profile.measure("simplification"):
            initial = _normalize(Branch(equations, unknowns, conditions), normalized)
        with profile.measure("elimination"):
            queue = deque([_compact_rational_system(initial)])
    result = AlgebraResult()
    for _ in range(MAX_BRANCHES):
        if not queue or (deadline is not None and monotonic() >= deadline):
            break
        with profile.measure("simplification"):
            branch = _normalize(queue.popleft(), normalized)
        if contradicts(branch.conditions):
            result.failure("inconsistent", "incompatible algebraic conditions")
            continue
        if not branch.equations:
            result.branches.append(branch)
            continue
        with profile.measure("elimination"):
            linear = _linear_branch(branch)
        with profile.measure("branching"):
            alternatives = (
                linear if len(linear) == 1 else _factor_branch(branch) or linear
            )
            alternatives = alternatives or _split_nonlinear_leading(branch)
        if alternatives:
            queue.extend(alternatives)
            continue
        with profile.measure("nonlinear"):
            exact = _exact_univariate(branch)
        if exact is not None:
            if not exact:
                result.failure(
                    "inconsistent", "polynomial system has no common real root"
                )
            queue.extend(
                replace(branch, equations=()).assign(assignment) for assignment in exact
            )
            continue
        if prefer_groebner:
            with profile.measure("elimination"):
                eliminated = _eliminate_rational_system(branch)
            if eliminated is not None:
                queue.append(eliminated)
                continue
        try:
            with profile.measure("nonlinear"):
                assignments = sp.solve(branch.equations, branch.unknowns, dict=True)
        except (NotImplementedError, ValueError):
            assignments = []
        if not assignments:
            with profile.measure("elimination"):
                eliminated = _eliminate_rational_system(branch)
            if eliminated is not None:
                queue.append(eliminated)
                continue
        # SymPy's generic nonlinear result can omit exceptional parameter fibers.
        result.preserve(
            branch, "nonlinear solver did not establish exhaustive coverage"
        )
        for assignment in assignments[:MAX_BRANCHES]:
            if not assignment or any(
                value.has(*assignment) for value in assignment.values()
            ):
                continue
            queue.append(branch.assign(assignment))
    expired = deadline is not None and monotonic() >= deadline
    for pending in queue:
        result.preserve(
            pending, "algebraic time budget" if expired else "algebraic branch limit"
        )
    return result
