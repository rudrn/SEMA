"""Exact expressions for explaining the transformations in a research report."""

import sympy as sp

from .equation import Equation, MultiIndex
from .reduction import jet_substitutions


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


def _source_names(equation: Equation, dependent: str) -> dict[sp.Symbol, str]:
    coordinates = [item.name for item in equation.coordinates]
    return {
        jet: jet_latex(dependent, coordinates, orders)
        for jet, orders in equation.jets.items()
    }


def original_latex(equation: Equation, dependent: str) -> str:
    return sp.latex(
        equation.expression, symbol_names=_source_names(equation, dependent)
    )


def equation_evidence(
    equation: Equation,
    dependent: str,
    residual: sp.Expr,
    jets: tuple[sp.Symbol, ...],
    solve_for: list[str],
) -> dict:
    coordinates = [item.name for item in equation.coordinates]
    source_names = _source_names(equation, dependent)
    reduced_names = {jet: rf"Y_{{{index}}}" for index, jet in enumerate(jets)}
    scales = tuple(
        equation.profile_phase().diff(coordinate) for coordinate in equation.coordinates
    )
    actual = jet_substitutions(equation, jets, scales)
    wave = {}
    formal = {}
    if len(scales) == 2:
        used_names = {
            dependent,
            *coordinates,
            *(s.name for s in equation.expression.free_symbols),
        }
        phase_symbols = set().union(*(scale.free_symbols for scale in scales))
        names = []
        for name, scale in zip(("k", "omega"), scales, strict=True):
            reserved = used_names | {
                symbol.name for symbol in phase_symbols if symbol != scale
            }
            while name in reserved:
                name += "_w"
            names.append(name)
            used_names.add(name)
        multipliers = tuple(sp.Dummy(name) for name in names)
        formal = jet_substitutions(equation, jets, multipliers)
        wave = {
            "generic_phase_latex": " + ".join(
                f"{sp.latex(multiplier)} {sp.latex(coordinate)}"
                for multiplier, coordinate in zip(
                    multipliers, equation.coordinates, strict=True
                )
            ),
            "generic_reduced_latex": sp.latex(
                equation.expression.xreplace(formal), symbol_names=reduced_names
            ),
            "phase_coefficients": [
                {
                    "name_latex": sp.latex(multiplier),
                    "value_latex": sp.latex(scale),
                    "solve_for": [
                        name
                        for name in solve_for
                        if equation.parameters[name] in scale.free_symbols
                    ],
                }
                for multiplier, scale in zip(multipliers, scales, strict=True)
            ],
        }
    reductions = [
        {
            "jet": source_names[jet],
            "value": sp.latex(actual[jet], symbol_names=reduced_names),
            "chain_rule": sp.latex(formal[jet], symbol_names=reduced_names)
            if formal
            else None,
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
        **wave,
        "original_latex": sp.latex(equation.expression, symbol_names=source_names),
        "reduced_latex": sp.latex(residual, symbol_names=reduced_names),
        "shift_latex": sp.latex(equation.shift),
        "reductions": reductions,
        "balance_terms": terms[:20],
        "omitted_balance_terms": max(0, len(monomials) - min(20, len(terms)))
        if residual != 0
        else 0,
    }
