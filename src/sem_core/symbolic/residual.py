"""Simplification and status classification of symbolic residuals."""

import sympy as sp

from sem_core.domain import VerificationResult
from sem_core.domain.conditions import conflicts


def residual_status(residual, conditions=(), *, independent=(), diagnostics=()):
    if conflicts(conditions):
        return VerificationResult("rejected", residual, conditions, (*diagnostics, "inconsistent conditions"))
    if residual.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return VerificationResult("rejected", residual, conditions, (*diagnostics, "non-finite residual"))
    if residual == 0:
        status = "conditional_exact" if conditions else "exact_verified"
    elif not residual.free_symbols and residual.is_zero is False:
        status = "rejected"
    elif residual.free_symbols <= set(independent) and residual.is_zero is False:
        status = "rejected"
    else:
        status = "inconclusive"
    return VerificationResult(status, residual, conditions, diagnostics)


def simplify_residual(expression):
    value = sp.cancel(sp.together(expression))
    if value == 0:
        return value
    return sp.simplify(value)
