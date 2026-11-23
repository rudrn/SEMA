"""Closed catalog of source-backed auxiliary equations."""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from sem_core.domain import AuxiliarySpec, Availability, SEMError, Source, V, W, Z

DOI_2005 = "10.1016/j.chaos.2004.09.109"
DOI_2012 = "10.1016/j.cnsns.2011.10.016"
DOI_OPTIK = "10.1016/j.ijleo.2022.169163"

a, b, c, d, g, k, mu, beta, alpha, C, A, e = sp.symbols(
    "a b c d g k mu beta alpha C A e", real=True)
OPTIK_TERMS = (A*W**2, a*W**4/2, b*W**6/3, c*W**8/4, d*W**10/5, e*W**12/6)

@dataclass(frozen=True)
class AuxiliaryDefinition:
    parameters: tuple[sp.Symbol, ...]
    polynomial: sp.Expr
    squared: bool
    availability: Availability
    source: Source


_CATALOG = {
    "riccati": AuxiliaryDefinition((a, b, c), a*W**2 + b*W + c, False, "explicit",
                Source(DOI_2005, "(2.3)", "1218", "a=-1, b=a_paper, c=b_paper",
                       "Real parameters for real branches; retain linear and repeated-root cases.")),
    "logistic": AuxiliaryDefinition((k,), k*(W**2-W), False, "explicit",
                 Source(DOI_2012, "(1.1)–(1.3)", "2248–2249", "Q=1/(1+exp(k(z-z0))); paper k=1",
                        "Real k and shift; k=0 gives constants.")),
    "jacobi_quartic": AuxiliaryDefinition((a, b, c, d, g), a*W**4+b*W**3+c*W**2+d*W+g, True, "numerical_only",
                       Source(DOI_2005, "(2.4), (2.6)–(2.12)", "1218", "a=1 in the paper; m=k² in mpmath",
                              "Bounded explicit real branches require four ordered simple real roots.")),
    "weierstrass_cubic": AuxiliaryDefinition((a, b, c, d), a*W**3+b*W**2+c*W+d, True, "numerical_only",
                          Source(DOI_2005, "(2.5), (2.13)–(2.14)", "1218–1219",
                                 "a=4 in the paper; canonical P=4w³−g2·w−g3",
                                 "Handle the vanishing cubic coefficient separately.")),
    "quartic_solitary": AuxiliaryDefinition((mu, beta, alpha), mu*W**2-beta*W**3-alpha*W**4, True, "explicit",
                         Source(DOI_OPTIK, "(70)–(71)", "8", "R=4μE/(E²+2βE+β²+4αμ)",
                                "μ>0 for the exponential branch; exclude denominator zeros.")),
}
for family, degree, formula, page in (("optik_8", 8, "(39)", "5"), ("optik_10", 10, "(59)", "7"),
                                      ("optik_12", 12, "(81)", "9")):
    count = degree//2
    _CATALOG[family] = AuxiliaryDefinition(
        (C, A, a, b, c, d, e)[:count+1], C-sum(OPTIK_TERMS[:count]), True, "numerical_only",
        Source(DOI_OPTIK, formula, page, f"C=C{count+2}, A=ω−k²",
               "Analytic parametric branch requires C=0 and the source coefficient identities."))


def auxiliary_definition(family: str) -> AuxiliaryDefinition:
    try:
        return _CATALOG[family]
    except KeyError as exc:
        raise SEMError(f"unknown auxiliary family: {family}") from exc


def get_auxiliary(family: str, parameters=None, *, z=Z) -> AuxiliarySpec:
    definition = auxiliary_definition(family)
    if not isinstance(z, sp.Symbol) or z in {W, V}:
        raise SEMError("auxiliary coordinate must be a distinct symbol")
    parameters = dict(parameters or {})
    expected = {str(symbol) for symbol in definition.parameters}
    if unknown := set(parameters) - expected:
        raise SEMError(f"unknown {family} parameters: {sorted(map(str, unknown))}")
    values = {symbol: sp.sympify(parameters.get(str(symbol), symbol)) for symbol in definition.parameters}
    if any(not isinstance(value, sp.Expr) or value.has(sp.Float, W, z, V,
                                                      sp.oo, -sp.oo, sp.zoo, sp.nan)
           or value.is_real is False for value in values.values()):
        raise SEMError("auxiliary parameters must be exact real constants")
    return AuxiliarySpec(family, {str(key): value for key, value in values.items()},
                         sp.expand(definition.polynomial.subs(values, simultaneous=True)),
                         definition.squared, definition.source, definition.availability, z=z)


def list_auxiliary_equations() -> list[AuxiliarySpec]:
    return [get_auxiliary(family) for family in _CATALOG]
