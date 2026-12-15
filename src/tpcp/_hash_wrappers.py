"""Explicit opt-in for wrappers that preserve computational behavior."""

from __future__ import annotations

from functools import wraps
from types import FunctionType
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

_F = TypeVar("_F", bound="Callable")
_MARKER = "__tpcp_hash_wrapper__"


def hash_transparent_wraps(wrapped: Callable | type, method_name: str | None = None) -> Callable[[_F], _F]:
    """Copy function metadata and let :func:`~tpcp.misc.custom_hash` look through this wrapper.

    Use this in place of :func:`functools.wraps` for instrumentation such as
    recording call counts outside the algorithm. Each wrapper opts in separately.
    An ordinary outer decorator still participates in hashing. Importable
    classes keep their usual module and qualified name identity. For local
    classes, tpcp hashes the original method or omits an inherited method
    that the wrapper temporarily added to the class dictionary.

    Parameters
    ----------
    wrapped
        The Python function being wrapped. When installing a wrapper on a class
        at runtime, pass the class and the method name instead.
    method_name
        Name of the instance method on the class. Call this helper before replacing
        the method so that it can distinguish inherited and locally defined methods.

    Returns
    -------
    decorator
        A decorator for the replacement function. Assign it to the same method
        name on the class when using the two-argument form.

    .. warning::
       Only use this when the same inputs still produce the same results and
       exceptions. A wrapper that changes behavior can cause stale cache hits or
       hide changes from safety checks. Other class and instance attributes remain
       part of the usual hash. This helper only affects tpcp hashing.

    See :ref:`hash_transparent_decorators` for method and class decorator examples.
    """
    if isinstance(wrapped, type):
        if method_name is None:
            raise TypeError("Pass a method name when wrapping a class method.")
        inherited = method_name not in vars(wrapped)
        original = getattr(wrapped, method_name)
    else:
        if method_name is not None:
            raise TypeError("Pass a class when specifying a method name.")
        original = wrapped
        inherited = False
    if not isinstance(original, FunctionType):
        raise TypeError("Expected a Python function or an instance method on a class.")

    def decorate(wrapper: _F) -> _F:
        if wrapper is original:
            raise ValueError("The wrapper must be a separate function.")
        wraps(original)(wrapper)
        _mark_hash_transparent(wrapper, original, inherited=inherited)
        return wrapper

    return decorate


def _mark_hash_transparent(wrapper: Callable, original: Callable, *, inherited: bool) -> None:
    setattr(wrapper, _MARKER, (original, inherited))


def _hash_target(function: FunctionType) -> tuple[FunctionType, bool]:
    """Follow consecutive opt-ins, stopping at an ordinary decorator."""
    inherited = False
    while marker := vars(function).get(_MARKER):
        original, from_base = marker
        # functools.wraps copies the inner marker onto ordinary outer wrappers.
        if original is not vars(function).get("__wrapped__"):
            break
        inherited |= from_base
        function = original
    return function, inherited
