"""Numerical evaluation on a selected real auxiliary branch."""

from __future__ import annotations

import math

import mpmath
import sympy as sp

from sem_core.domain import ProfileResult, SEMError
from sem_core.domain.conditions import denominator_conditions, specialize_conditions, unique_conditions
from sem_core.simplest import verify_auxiliary
from sem_core.simplest.parametric import parameter_derivative
from .candidates import materialize


def _real(number):
    value = complex(number)
    if value.imag != 0 or not math.isfinite(value.real):
        raise SEMError("profile left the finite real branch")
    return value.real


def _inside(domain, value):
    if domain.contains(value) != sp.S.true:
        raise SEMError("grid point is outside the declared real domain")


def _check_conditions(conditions, substitutions):
    for condition in specialize_conditions(conditions, substitutions):
        if condition == sp.S.false or condition.free_symbols:
            raise SEMError(f"unmet or unresolved domain condition: {condition}")
        if isinstance(condition, sp.assumptions.assume.AppliedPredicate):
            satisfied = sp.ask(condition)
        else:
            satisfied = sp.simplify(condition) == sp.S.true
        if satisfied is not True:
            raise SEMError(f"invalid domain condition: {condition}")


def _ivp(auxiliary, branch, grid):
    import numpy as np
    from scipy.integrate import solve_ivp

    if branch.initial is None:
        raise SEMError("numerical evaluation requires initial data and a branch")
    w, p = auxiliary.w, auxiliary.polynomial
    origin, value = map(_real, branch.initial)
    polynomial = sp.lambdify(w, p, "numpy")
    if auxiliary.squared and branch.velocity is None:
        # Advancing w and v together lets v change sign at a smooth turning point.
        acceleration = sp.lambdify(w, p.diff(w)/2, "numpy")
        radicand = _real(polynomial(value))
        if radicand < 0:
            raise SEMError("negative initial radicand")
        initial = (value, branch.sign*math.sqrt(radicand))

        def rhs(_coordinate, state):
            return (state[1], acceleration(state[0]))

        def pair(state):
            return tuple(state)
    else:
        velocity = sp.lambdify(w, p if branch.velocity is None else branch.velocity, "numpy")
        initial = (value,)

        def rhs(_coordinate, state):
            return (velocity(state[0]),)

        def pair(state):
            return state[0], velocity(state[0])

    trajectories = {}
    for direction in (-1, 1):
        targets = [point for point in grid if direction*(point-origin) > 0]
        if targets:
            end = max(targets, key=lambda point: abs(point-origin))
            with np.errstate(all="ignore"):
                solve = solve_ivp(rhs, (origin, end), initial, dense_output=True, rtol=1e-10, atol=1e-12)
            if not solve.success:
                raise SEMError("trajectory cannot reach the grid within the smooth real branch")
            trajectories[direction] = solve.sol
    for point in grid:
        state = initial if point == origin else trajectories[1 if point > origin else -1](point)
        position, speed = map(_real, pair(state))
        if auxiliary.squared and not math.isclose(speed**2, _real(polynomial(position)),
                                                  rel_tol=1e-7, abs_tol=1e-8):
            raise SEMError("trajectory lost the first-order auxiliary identity")
        yield position, speed, {}


def _parameter_domain(parameter):
    xi = parameter.xi
    conditions = unique_conditions(parameter.conditions, denominator_conditions(parameter.profile),
                                   denominator_conditions(parameter.rate), (sp.Ne(parameter.rate, 0),))
    domain = parameter.interval
    for condition in conditions:
        if not condition.has(xi):
            _check_conditions((condition,), {})
        elif isinstance(condition, sp.Unequality) and condition.rhs == 0:
            nonzero = condition.lhs
            if nonzero.is_zero is not False:
                zeros = sp.solveset(nonzero, xi, domain=domain)
                if zeros.has(sp.ConditionSet):
                    raise SEMError("cannot certify the nonzero rate or denominator on the parameter interval")
                domain -= zeros
        else:
            if condition == sp.S.true:
                continue
            try:
                allowed = sp.solve_univariate_inequality(condition, xi, relational=False, domain=domain)
            except (NotImplementedError, ValueError) as exc:
                raise SEMError("cannot certify the real parameter interval") from exc
            domain = sp.Intersection(domain, allowed)
    components = domain.args if isinstance(domain, sp.Union) else (domain,)
    # Keep the component anchored at the reference point so inversion cannot cross a singularity.
    selected = next((item for item in components if item.contains(parameter.reference) == sp.S.true), None)
    if not isinstance(selected, sp.Interval):
        raise SEMError("reference must lie in a connected non-singular parameter interval")
    return selected


def _inverse(parameter, domain, point):
    from scipy.integrate import quad
    from scipy.optimize import brentq

    xi = parameter.xi
    rate = sp.lambdify(xi, parameter.rate, "mpmath")
    origin, shift = _real(parameter.reference), _real(parameter.shift)
    direction = math.copysign(1, _real(rate(origin)))
    if parameter.coordinate is not None:
        coordinate = sp.lambdify(xi, parameter.coordinate, "mpmath")

        def physical(at):
            return _real(coordinate(at))
    else:
        def physical(at):
            integral, error = quad(lambda q: 1/_real(rate(q)), origin, at, epsabs=1e-11, epsrel=1e-11)
            if not math.isfinite(error) or error > 1e-8 * max(1, abs(integral)):
                raise SEMError("parameter quadrature did not converge")
            return shift+integral
    if point == shift:
        return origin
    side = direction if point > shift else -direction
    endpoint = domain.end if side > 0 else domain.start
    finite = endpoint.is_finite
    edge = _real(endpoint) if finite else side*math.inf
    for step in range(45):
        at = origin+side*2.0**step
        if finite and (at-edge)*side >= 0:
            if domain.contains(endpoint) == sp.S.true:
                at = edge
            else:
                at = edge+(origin-edge)*2.0**(-step-1)
        residual = physical(at)-point
        if residual == 0:
            return at
        if residual*(point-shift) > 0:
            lo, hi = sorted((origin, at))
            return brentq(lambda q: physical(q)-point, lo, hi, xtol=1e-12)
        if at == edge and domain.contains(endpoint) == sp.S.true:
            break
    raise SEMError("grid point is outside the image of the monotone parametrization")


def _branch_values(auxiliary, branch, grid):
    z = auxiliary.z
    if branch.parametrization:
        parameter = branch.parametrization
        xi = parameter.xi
        symbols = parameter.profile.free_symbols | parameter.rate.free_symbols
        for value in (parameter.coordinate, parameter.reference, parameter.shift, parameter.interval):
            if value is not None:
                symbols |= value.free_symbols
        if symbols - {xi}:
            raise SEMError("set all free parameter values before numerical evaluation")
        domain = _parameter_domain(parameter)
        profile = sp.lambdify(xi, parameter.profile, "mpmath")
        derivative = sp.lambdify(xi, parameter_derivative(parameter.profile, parameter, 1), "mpmath")
        for point in grid:
            at = _inverse(parameter, domain, point)
            yield profile(at), derivative(at), {xi: sp.Float(at, 30)}
    elif branch.elliptic:
        sn2, expression, rate, modulus_squared, shift = branch.elliptic
        profile = sp.lambdify(sn2, expression, "mpmath")
        derivative = sp.lambdify(sn2, expression.diff(sn2), "mpmath")
        k, m, center = map(_real, (rate, modulus_squared, shift))
        for point in grid:
            arg = k*(point-center)
            sn = mpmath.ellipfun("sn", arg, m)
            cn = mpmath.ellipfun("cn", arg, m)
            dn = mpmath.ellipfun("dn", arg, m)
            yield profile(sn**2), derivative(sn**2)*2*k*sn*cn*dn, {sn2: sp.Float(sn**2, 30)}
    elif branch.stationary is not None:
        for _ in grid:
            yield _real(branch.stationary), 0, {}
    elif branch.expression is not None:
        if branch.expression.free_symbols - {z}:
            raise SEMError("set all free branch constants before numerical evaluation")
        profile = sp.lambdify(z, branch.expression, "mpmath")
        derivative = sp.lambdify(z, branch.expression.diff(z), "mpmath")
        for point in grid:
            yield profile(point), derivative(point), {}
    else:
        yield from _ivp(auxiliary, branch, grid)


def evaluate_profile(candidate, grid):
    try:
        grid = tuple(_real(point) for point in grid)
    except (TypeError, ValueError, OverflowError) as exc:
        return ProfileResult("rejected", (), diagnostics=(str(exc),))
    try:
        auxiliary, expression, branch = materialize(candidate)
        if branch is None:
            return ProfileResult("unsupported", grid, diagnostics=("select an auxiliary branch",))
        w, v, z = auxiliary.w, auxiliary.v, auxiliary.z
        if (expression.free_symbols - {w, v, z} or auxiliary.polynomial.free_symbols - {w}):
            raise SEMError("set all free coefficients and auxiliary parameters before numerical evaluation")
        verification = verify_auxiliary(auxiliary, branch)
        if verification.status not in {"exact_verified", "conditional_exact"}:
            return ProfileResult("rejected", grid, diagnostics=("auxiliary branch failed verification",))
        conditions = unique_conditions(specialize_conditions(
            (*candidate.conditions, *candidate.ansatz.conditions), candidate.substitutions),
            verification.conditions, denominator_conditions(expression))
        domain = sp.Intersection(candidate.domain.subs(candidate.substitutions), branch.domain)
        for point in grid:
            _inside(domain, sp.Float(point, 30))
        if branch.initial and branch.expression is None:
            _check_conditions(tuple(condition for condition in conditions if not condition.has(w, v, z)), {})
        formula = sp.lambdify((w, v, z), expression, "mpmath")
        results = []
        with mpmath.workdps(35):
            for point, (position, velocity, bindings) in zip(grid, _branch_values(auxiliary, branch, grid)):
                _check_conditions(conditions, {w: sp.Float(_real(position), 30), v: sp.Float(_real(velocity), 30),
                                               z: sp.Float(point, 30), **bindings})
                results.append(_real(formula(position, velocity, point)))
        return ProfileResult("evaluated", grid, tuple(results))
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, NotImplementedError) as exc:
        return ProfileResult("rejected", grid, diagnostics=(str(exc),))
