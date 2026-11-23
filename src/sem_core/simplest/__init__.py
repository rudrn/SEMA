"""Source-backed auxiliary equations and their branches."""

from .branches import singularity_orders, solution_branches, validate, verify_auxiliary, weierstrass_invariants
from .catalog import DOI_2005, DOI_2012, DOI_OPTIK, get_auxiliary, list_auxiliary_equations
from .parametric import compose_parametrization, optik_auxiliary, optik_branch, square_root_parametrization

__all__ = [
    "DOI_2005", "DOI_2012", "DOI_OPTIK",
    "get_auxiliary", "list_auxiliary_equations", "validate", "singularity_orders",
    "solution_branches", "verify_auxiliary", "weierstrass_invariants",
    "compose_parametrization", "square_root_parametrization", "optik_auxiliary", "optik_branch",
]
