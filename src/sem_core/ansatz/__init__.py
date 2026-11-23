"""Source ansatz bases and their linear normalizations."""

from __future__ import annotations

import sympy as sp

from sem_core.domain import AnsatzSpec, LimitError, Limits, SEMError, UnsupportedError
from sem_core.domain.conditions import denominator_conditions, radical_conditions, unique_conditions
from sem_core.symbolic import normal_form


def _polynomial_basis(w, count):
    return tuple(w**index for index in range(max(0, count)))


def _basis(auxiliary, family, order):
    w, v = auxiliary.w, auxiliary.v
    if family == "polynomial":
        return _polynomial_basis(w, order+1)
    if family == "affine":
        if order != 1:
            raise SEMError("the affine ansatz has degree one")
        return (sp.S.One, w)
    if family == "square_root":
        if order != 1:
            raise SEMError("the square-root ansatz requires order one")
        return (sp.sqrt(w),)
    if family == "riccati_extended" and auxiliary.id == "riccati":
        return (*_polynomial_basis(w, order+1), *((v/w)**j for j in range(1, order+1)))
    if family == "jacobi_extended" and auxiliary.id == "jacobi_quartic":
        return (*_polynomial_basis(w, order+1), *(v*base for base in _polynomial_basis(w, order-1)),
                *((v/w)**j for j in range(1, order+1)))
    if family == "weierstrass_extended" and auxiliary.id == "weierstrass_cubic":
        return (*_polynomial_basis(w, order//2+1), *(v*base for base in _polynomial_basis(w, (order-1)//2)),
                *((v/w)**j for j in range(1, order+1)))
    if family == "derivative_polynomial":
        poles = auxiliary.singularity_orders()
        if not poles:
            raise UnsupportedError("the auxiliary equation has no finite pole order")
        pole = poles[0]
        return (*_polynomial_basis(w, int(sp.floor(order/pole))+1),
                *(v*base for base in _polynomial_basis(w, int(sp.floor((order-1)/pole)))))
    raise UnsupportedError(f"ansatz {family!r} is unavailable for {auxiliary.id}")


def _linear_identity(basis, reduced, w, v):
    denominator = sp.prod(value.as_numer_denom()[1] for value in set(reduced))
    polynomials = [sp.Poly(sp.cancel(value*denominator), w, v) for value in reduced]
    monomials = sorted(set().union(*(set(poly.monoms()) for poly in polynomials)))
    matrix = sp.Matrix([[poly.coeff_monomial(term) for poly in polynomials] for term in monomials])
    # Pivot columns select independent basis functions. The row reduction gives
    # the coordinates of each original column in that basis.
    rref, pivots = matrix.rref()
    original_coefficients = sp.symbols(f"b0:{len(basis)}", real=True)
    projection = tuple(sum(rref[row, index]*original_coefficients[index] for index in range(len(basis)))
                       for row in range(len(pivots)))
    return pivots, projection


def build_ansatz(auxiliary, family, order, *, limits: Limits = Limits()) -> AnsatzSpec:
    if type(order) is not int or order < 0:
        raise SEMError("ansatz order must be a nonnegative integer")
    if order > limits.max_basis:
        raise LimitError("ansatz order exceeds the basis limit")
    basis = _basis(auxiliary, family, order)
    if len(basis) > limits.max_basis:
        raise LimitError("ansatz basis exceeds the basis limit")
    forms = [normal_form(term, auxiliary, limits=limits) for term in basis]
    reduced = tuple(form.expression for form in forms)
    if family != "square_root":
        pivots, projection = _linear_identity(basis, reduced, auxiliary.w, auxiliary.v)
    else:
        pivots, projection = (0,), (sp.Symbol("b0", real=True),)
    effective = tuple(reduced[index] for index in pivots)
    coefficients = sp.symbols(f"a0:{len(effective)}", real=True)
    if set(coefficients).intersection(auxiliary.polynomial.free_symbols):
        coefficients = tuple(sp.Dummy(f"a{index}", real=True) for index in range(len(effective)))
    expression = sum((coef*term for coef, term in zip(coefficients, effective)), sp.S.Zero)
    conditions = unique_conditions(*(form.conditions for form in forms),
                                   *(denominator_conditions(item) for item in projection),
                                   radical_conditions(expression))
    return AnsatzSpec(expression, coefficients, conditions, order, family, basis, effective, projection)
