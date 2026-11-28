"""Exact expressions for explaining the transformations in a research report."""

import sympy as sp

from .equation import Equation, MultiIndex


def jet_latex(dependent: str, coordinates: list[str], orders: MultiIndex) -> str:
    name = sp.latex(sp.Symbol(dependent))
    if not any(orders):
        return name
    if len(coordinates) == 1:
        return rf"{name}_{{({orders[0]})}}"
    indices = [
        sp.latex(sp.Symbol(coordinate))
        for coordinate, order in zip(coordinates, orders, strict=True)
        for _ in range(order)
    ]
    return rf"{name}_{{{''.join(indices)}}}"


def equation_evidence(
    equation: Equation, dependent: str, residual: sp.Expr, jets: tuple[sp.Symbol, ...]
) -> dict:
    coordinates = [item.name for item in equation.coordinates]
    source_names = {
        jet: jet_latex(dependent, coordinates, orders)
        for jet, orders in equation.jets.items()
    }
    reduced_names = {jet: rf"Y_{{{index}}}" for index, jet in enumerate(jets)}
    scales = [equation.phase.diff(coordinate) for coordinate in equation.coordinates]
    reductions = [
        {
            "jet": source_names[jet],
            "value": sp.latex(
                jets[sum(orders)]
                * sp.prod(
                    scale**order for scale, order in zip(scales, orders, strict=True)
                ),
                symbol_names=reduced_names,
            ),
        }
        for jet, orders in sorted(
            equation.jets.items(), key=lambda item: (sum(item[1]), item[1])
        )
        if any(orders)
    ]
    monomials = sp.Poly(residual, *jets).terms()
    terms = []
    for powers, coefficient in monomials:
        if coefficient == 0:
            continue
        monomial = coefficient * sp.prod(
            jet**power for jet, power in zip(jets, powers, strict=True)
        )
        if sp.count_ops(monomial) > 50:
            continue
        terms.append(
            {
                "monomial": sp.latex(monomial, symbol_names=reduced_names),
                "degree": sum(powers),
                "weight": sum(i * power for i, power in enumerate(powers)),
            }
        )
    return {
        "original_latex": sp.latex(equation.expression, symbol_names=source_names),
        "reduced_latex": sp.latex(residual, symbol_names=reduced_names),
        "shift_latex": sp.latex(equation.shift),
        "reductions": reductions,
        "balance_terms": terms[:20],
        "omitted_balance_terms": max(0, len(monomials) - min(20, len(terms)))
        if residual != 0
        else 0,
    }
