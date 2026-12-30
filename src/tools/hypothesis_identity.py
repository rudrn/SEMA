"""Exact identities for supported ansatz spaces, prior to calling the CAS."""

import re
from fractions import Fraction
from functools import lru_cache

from sema.application.trial import FixedCoefficient, SolveArgs


@lru_cache(maxsize=128)
def rational(text: str) -> Fraction | None:
    if not re.fullmatch(r"[+-]?(?:0|[1-9][0-9]{0,17})(?:/[1-9][0-9]{0,17})?", text):
        return None
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def _effective_coefficients(trial: SolveArgs, configured: dict[str, str]) -> dict:
    values = {
        key: parsed if (parsed := rational(value)) is not None else ("raw", value)
        for key, value in configured.items()
    }
    for key, coefficient in trial.coefficients.items():
        if isinstance(coefficient, FixedCoefficient):
            value = rational(str(coefficient.value))
            values[key] = (
                value if value is not None else ("raw", str(coefficient.value))
            )
        else:
            values[key] = ("auxiliary_symbol", coefficient.mode)
    return values


def canonical_law(
    trial: SolveArgs, configured: dict[str, str], *, rescale_phase: bool
) -> tuple[tuple, str]:
    values = _effective_coefficients(trial, configured)
    if trial.auxiliary == "riccati":
        for key, value in (("a", -1), ("b", 0), ("c", 1)):
            values.setdefault(key, Fraction(value))
        a, b, c = (values[key] for key in ("a", "b", "c"))
        if (
            trial.family == "polynomial"
            and not trial.root_degree
            and not trial.denominator_degree
            and trial.profile_power == 1
            and trial.expression is None
            and not trial.basis
            and all(isinstance(value, Fraction) for value in (a, b, c))
            and a
        ):
            # R=a*Q+b/2 gives R'=R²-(b²-4ac)/4, with unchanged phase.
            # A positive scale can normalize |Δ| only when arbitrary affine phase
            # coefficients can both be reparameterized. The real branches are preserved.
            delta = b**2 - 4 * a * c
            if rescale_phase:
                delta = (delta > 0) - (delta < 0)
            return ("riccati_normal_form", str(delta)), "affine Riccati normal form"
    normalized = [
        (key, str(value) if isinstance(value, Fraction) else value)
        for key, value in sorted(values.items())
    ]
    form = trial.jacobi_form
    if trial.auxiliary == "jacobi" and form == "sn" and set(configured) <= {"m"}:
        # Without a quartic or a cn/dn override, the worker already uses sn.
        form = None
    return (trial.auxiliary, normalized, form), "identical law and basis"


def affine_transport(
    source: SolveArgs, target: SolveArgs, configured: dict[str, str]
) -> dict:
    values = []
    for trial in (source, target):
        coefficients = _effective_coefficients(trial, configured)
        a, b, c = (
            coefficients.get(key, Fraction(default))
            for key, default in (("a", -1), ("b", 0), ("c", 1))
        )
        values.append((a, b, b**2 - 4 * a * c))
    (a_source, b_source, delta_source), (a_target, b_target, delta_target) = values
    ratio = delta_target / delta_source if delta_source else Fraction(1)
    return {
        "kind": "real_affine_riccati",
        "source_a": str(a_source),
        "source_b": str(b_source),
        "target_a": str(a_target),
        "target_b": str(b_target),
        "phase_scale_squared": str(ratio),
        "phase_scale_sign": "positive",
        "auxiliary_map": "Q_target = (scale*(a_source*Q_source + b_source/2) - b_target/2)/a_target",
        "profile_map": "Y_target(Q_target) = Y_source((a_target*Q_target+b_target/2)/(scale*a_source)-b_source/(2*a_source))",
        "phase_map": "xi_target = xi_source/scale; (k, omega, z0)_target = (k, omega, z0)_source/scale",
    }
