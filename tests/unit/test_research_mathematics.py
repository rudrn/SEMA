import sympy as sp

from sema.agent.families import collect_families
from sema.mathematics.algebraic_solver import solve
from sema.mathematics.balance import dominant_balances
from sema.mathematics.conditions import contradicts, normalize_constraints, zero_under
from sema.mathematics.parser import parse_equation
from sema.mathematics.search import solve_ansatz
from sema.mathematics.simplest_equations import REGISTRY, Q
from sema.mathematics.solution_identity import solution_identity
from sema.utils.serialization import decode, encode, math_json


def test_pivot_branches_and_denominator_guards():
    a, b, x = sp.symbols("a b x", real=True)
    result = solve((a * x - b,), (x,), ())
    assert len(result.branches) == 2
    regular = next(branch for branch in result.branches if x in branch.values)
    singular = next(branch for branch in result.branches if x not in branch.values)
    assert regular.values[x] == b / a and sp.Ne(a, 0) in regular.conditions
    assert {sp.Eq(a, 0), sp.Eq(b, 0)} <= set(singular.conditions)
    guarded = solve(((x - 1) / (x - 2),), (x,), ())
    assert [branch.values[x] for branch in guarded.branches] == [1]
    assert not solve(((x - 1) ** 2 / (x - 1),), (x,), (sp.Ne(x, 1),)).branches


def test_zero_factor_is_propagated_without_losing_denominator_guards():
    a, b, x, y = sp.symbols("a b x y", real=True)
    # The last equation fixes a free parameter even though it occurs late.
    result = solve((a * x / b, a * y, x + a * y - 2, a), (x, y), ())
    assert not result.unresolved
    assert len(result.branches) == 1
    branch = result.branches[0]
    assert branch.values == {x: 2}
    assert branch.unknowns == (y,)
    assert {sp.Eq(a, 0), sp.Ne(b, 0)} <= set(branch.conditions)
    assert not solve((a * x / b, a, b), (x,), ()).branches


def test_free_parameter_is_not_fixed_across_sibling_branches():
    a, x = sp.symbols("a x", real=True)
    result = solve((a * (x - 3),), (x,), ())
    assert any(sp.Eq(a, 0) in b.conditions and x in b.unknowns for b in result.branches)
    assert any(b.values == {x: 3} and not b.conditions for b in result.branches)


def test_exact_univariate_subsystem_back_substitutes_every_root(monkeypatch):
    x, y, free = sp.symbols("x y free", real=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("This triangular system needs no general solver")

    monkeypatch.setattr(sp, "solve", forbidden)
    result = solve((x**2 - 2, x**2 + y**2 - 3), (x, y, free), ())
    assert not result.unresolved
    assert {(item.values[x], item.values[y]) for item in result.branches} == {
        (x_value, y_value)
        for x_value in (-sp.sqrt(2), sp.sqrt(2))
        for y_value in (-1, 1)
    }
    assert all(item.unknowns == (free,) for item in result.branches)


def test_timed_out_branch_retains_trace_and_verified_sibling(monkeypatch):
    x, parameter = sp.symbols("x parameter", real=True)

    def time_out(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(sp, "solve", time_out)
    result = solve(((x - 1) * (x**2 + parameter),), (x,), ())
    assert [item.values[x] for item in result.branches] == [1]
    assert len(result.unresolved) == 1
    branch = result.unresolved[0]
    assert branch["reason"] == "algebraic operation timed out"
    assert branch["equations"] == (parameter + x**2,)
    assert branch["elimination_steps"][0]["kind"] == "factor"


def test_algebraic_root_round_trip_and_inconsistency():
    x = sp.Symbol("x", real=True)
    polynomial = x**5 - x - 1
    result = solve((polynomial,), (x,), ())
    (branch,) = result.branches
    root = branch.values[x]
    assert isinstance(root, sp.CRootOf)
    assert decode(encode(root)) == root
    assert zero_under(polynomial.subs(x, root), ())
    impossible = solve((x**2 + 1,), (x,), ())
    assert not impossible.branches
    assert {item["status"] for item in impossible.failures} == {"inconsistent"}


def test_solver_exception_preserves_coupled_equations(monkeypatch):
    a, x, y = sp.symbols("a x y", real=True)
    original = (x**3 + y**2 - a, y**3 + x**2 - a)

    def fail(*args, **kwargs):
        raise NotImplementedError

    monkeypatch.setattr(sp, "solve", fail)
    result = solve(original, (x, y), (a > 0,))
    assert not result.branches
    (pending,) = result.unresolved
    assert pending["status"] == "unresolved"
    assert all(
        any(
            sp.expand(item - eq) == 0 or sp.expand(item + eq) == 0
            for item in pending["equations"]
        )
        for eq in original
    )
    assert (a > 0) in pending["conditions"]


def test_constraint_normalization_preserves_undefined_points():
    k, a = sp.symbols("k a", real=True)
    assert normalize_constraints((k > 0, sp.Ne(12 * k**2, 0), sp.Ne(24 * k**2, 0))) == (
        k > 0,
    )
    assert normalize_constraints((sp.Ne(a, 0), sp.Ne(a**2, 0), sp.Ne(108 * a, 0))) == (
        sp.Ne(a, 0),
    )
    guard = sp.Ne((a + 1) / (a - 1), 0)
    assert set(normalize_constraints((guard,))) == {guard, sp.Ne(a - 1, 0)}
    assert contradicts(normalize_constraints((sp.Eq(a, 0), sp.Ne(a**2, 0))))


def test_complex_and_fractional_dominant_balances():
    equation = parse_equation("y2 + y**3", "y", ["z"], [], [], None)
    balances = dominant_balances(equation)
    assert {(item.pole_order, item.amplitude) for item in balances} == {
        (1, sp.I * sp.sqrt(2)),
        (1, -sp.I * sp.sqrt(2)),
    }
    fractional = parse_equation("y2 + y**5", "y", ["z"], [], [], None)
    assert {item.pole_order for item in dominant_balances(fractional)} == {sp.S.Half}


def test_mixed_hyperbolic_identity_carries_its_pole():
    z, k, a0 = sp.symbols("z k a0", real=True)
    auxiliary = REGISTRY["riccati"]
    basis = set(auxiliary.basis(2, "mixed"))
    assert set(auxiliary.basis(2, "polynomial")) <= basis
    assert set(auxiliary.basis(2, "log_derivative")) <= basis
    q = sp.tanh(z)
    data = {
        "verification": {"conditions": ()},
        "interval": None,
        "parameter_relations": [],
    }
    left = solution_identity(
        {
            **data,
            "profile": a0 - 12 * k**2 * (q.diff(z) / q) ** 2,
            "coordinate_exclusions": [q],
        },
        z,
        z,
        "riccati",
    )
    other = a0 - 48 * k**2 * (sp.coth(2 * z) ** 2 - 1)
    right = solution_identity(
        {**data, "profile": other, "coordinate_exclusions": [z]}, z, z, "riccati"
    )
    assert left == right
    assert right != solution_identity(
        {**data, "profile": other, "coordinate_exclusions": []}, z, z, "riccati"
    )


def test_first_integral_detects_nonzero_constant_and_verifies_original():
    equation = parse_equation("ut + uxx - 2*u*ux", "u", ["x", "t"], [], [], ("1", "3"))
    result = solve_ansatz(equation, REGISTRY["logistic"], 1, [], integrate_profile=True)
    (candidate,) = [
        item
        for item in result["candidates"]
        if sp.expand(item["polynomial"] - Q - 1) == 0
    ]
    x, t = equation.coordinates
    u = candidate["profile"]
    assert (
        sp.cancel((u.diff(t) + u.diff(x, 2) - 2 * u * u.diff(x)).rewrite(sp.exp)) == 0
    )
    assert candidate["verification"]["status"] == "verified"
    constant = result["first_integral"]["constant"]
    assert sp.Eq(constant, 2) in candidate["parameter_relations"]


def test_family_subsumption_preserves_separate_realizations_and_provenance():
    k, z, beta = sp.symbols("k z beta", real=True)
    common = {
        "polynomial": Q,
        "phase_definition": z,
        "parameter_relations": [],
        "profile": sp.tanh(z),
    }
    hypotheses, solutions = {}, {}
    for name, conditions in (
        ("generic", (k > 0,)),
        ("special", (k > 0, sp.Eq(beta, 0))),
    ):
        candidate = math_json({**common, "verification": {"conditions": conditions}})
        solutions[name] = {"id": name, **candidate}
        hypotheses[name] = {
            "id": name,
            "candidates": [{"id": name, "status": "verified"}],
            "result": {"candidates": [candidate]},
        }
    general, specialized = collect_families(hypotheses, solutions)
    assert specialized["specialization_of"] == [general["id"]]
    assert general["specialization_of"] == []
    assert specialized["provenance"] == [
        {"hypothesis_id": "special", "candidate_id": "special"}
    ]


def test_exact_linear_conditions_survive_nonpolynomial_reality_guards():
    from sema.mathematics.conditions import real_witness

    x, p, a = sp.symbols("x p a", real=True)
    guard = sp.Eq(sp.im(sp.sqrt(-a)), 0)
    conditions = (sp.Eq(3 * p + 2, 0), guard, sp.Ne(a, 0))
    assert zero_under(x * (3 * p + 2) / sp.sqrt(-a), conditions)
    assert not zero_under(x * (3 * p + 1) / sp.sqrt(-a), conditions)
    assert not zero_under(x * (3 * p + 2), (sp.Eq(a * (3 * p + 2), 0), guard))
    point = real_witness(conditions)
    assert point is not None and point[p] == -sp.Rational(2, 3)
    assert all(c.subs(point) == sp.S.true for c in conditions)
    assert real_witness((*conditions, sp.Eq(p, 0))) is None
    assert real_witness((*conditions, sp.Eq(a, 1))) is None
    assert not zero_under(p / a, (sp.Eq(p, 0), sp.Eq(a, 0)))
