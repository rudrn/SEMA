from .base import AuxiliaryEquation, Q
from .logistic import Logistic

REGISTRY: dict[str, AuxiliaryEquation] = {"logistic": Logistic()}

__all__ = ["Q", "REGISTRY", "AuxiliaryEquation"]
