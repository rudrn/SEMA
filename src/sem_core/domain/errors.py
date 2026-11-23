"""Errors for mathematical inputs and computation constraints."""


class SEMError(ValueError):
    """Invalid input or a mathematical precondition that failed."""


class LimitError(SEMError):
    """The requested operation exceeds a configured structural limit."""


class UnsupportedError(SEMError):
    """The operation has no implementation for the specified input."""
