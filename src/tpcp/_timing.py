"""Opt-in timing of algorithm actions."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from datetime import datetime
from functools import wraps
from time import perf_counter
from typing import TYPE_CHECKING, ParamSpec, TypeVar, overload
from weakref import WeakSet

from tpcp._algorithm import Algorithm, AlgorithmT
from tpcp._algorithm_utils import get_action_methods_names
from tpcp.parallel import _register_tpcp_parallel_side_channel

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

P = ParamSpec("P")
T = TypeVar("T")
_TIMED_METHOD = "__tpcp_timed__"
_CLASS_TIMING = "__tpcp_action_timing__"
_PROPAGATED_CLASSES: WeakSet[type[Algorithm]] = WeakSet()


def timed_action_method(method: Callable[P, T]) -> Callable[P, T]:
    """Record the duration of a successful action on the algorithm instance.

    Apply this decorator to an instance method in the class definition. Each successful
    call replaces ``self.perf_`` with a dictionary. Use ``perf_["runtime_s"]`` for the
    elapsed time in seconds measured with a monotonic clock. The dictionary also
    contains ``start_datetime`` and ``end_datetime`` as local ISO 8601 strings and
    ``start_datetime_utc_timestamp`` and ``end_datetime_utc_timestamp`` as Unix timestamps.

    The return value and exceptions pass through unchanged. To time an existing
    algorithm class, see :func:`~tpcp.timed_action_methods`.

    Examples
    --------
    >>> from tpcp import Algorithm, timed_action_method
    >>> class Detector(Algorithm):
    ...     _action_methods = "detect"
    ...
    ...     @timed_action_method
    ...     def detect(self, data):
    ...         self.peak_ = max(data)
    ...         return self
    >>> detector = Detector().detect([2, 1, 3])
    >>> detector.perf_["runtime_s"] >= 0
    True
    """
    if getattr(method, _TIMED_METHOD, False):
        return method

    @wraps(method)
    def timed(*args: P.args, **kwargs: P.kwargs) -> T:
        start = datetime.now().astimezone()
        before = perf_counter()
        result = method(*args, **kwargs)
        elapsed = perf_counter() - before
        end = datetime.now().astimezone()
        perf = {
            "runtime_s": elapsed,
            "start_datetime": start.isoformat(),
            "start_datetime_utc_timestamp": start.timestamp(),
            "end_datetime": end.isoformat(),
            "end_datetime_utc_timestamp": end.timestamp(),
        }
        setattr(args[0], "perf_", perf)
        return result

    setattr(timed, _TIMED_METHOD, True)
    return timed


@overload
def timed_action_methods(cls: type[AlgorithmT], *, restore_in_parallel_process: bool = True) -> type[AlgorithmT]: ...


@overload
def timed_action_methods(
    cls: None = None, *, restore_in_parallel_process: bool = True
) -> Callable[[type[AlgorithmT]], type[AlgorithmT]]: ...


def timed_action_methods(
    cls: type[AlgorithmT] | None = None, *, restore_in_parallel_process: bool = True
) -> type[AlgorithmT] | Callable[[type[AlgorithmT]], type[AlgorithmT]]:
    """Time every action declared by an algorithm class.

    Use as a class decorator or call it on an existing class. This modifies the class
    in place, affecting existing and future instances, including clones. Each action
    updates the same ``perf_`` result described by :func:`~tpcp.timed_action_method`.
    For nested calls such as ``safe_run`` calling ``run``, the outer action finishes last.

    Parameters
    ----------
    cls
        Algorithm class whose actions to time. Use :func:`~tpcp.remove_action_timing`
        to undo the class-level decoration.
    restore_in_parallel_process
        When True, :func:`~tpcp.parallel.delayed` also applies runtime decoration of
        importable classes inside each joblib worker task. Use it with either
        :class:`~tpcp.parallel.Parallel` or ``joblib.Parallel``. Plain ``joblib.delayed``
        does not propagate runtime changes. A decorator in the class definition
        still runs when the worker imports that module, regardless of this setting.

    Returns
    -------
    type or callable
        The decorated class, or a class decorator when called without a class.

    Examples
    --------
    >>> from tpcp import Algorithm, timed_action_methods, remove_action_timing
    >>> class Detector(Algorithm):
    ...     _action_methods = "detect"
    ...
    ...     def detect(self, data):
    ...         self.peak_ = max(data)
    ...         return self
    >>> timed_action_methods(Detector) is Detector
    True
    >>> Detector().detect([1, 3]).perf_["runtime_s"] >= 0
    True
    >>> remove_action_timing(Detector)
    """

    def decorate(algorithm: type[AlgorithmT]) -> type[AlgorithmT]:
        if not isinstance(algorithm, type) or not issubclass(algorithm, Algorithm):
            raise TypeError("Pass an Algorithm class to timed_action_methods.")
        if _CLASS_TIMING in vars(algorithm):
            return algorithm
        methods = {name: getattr(algorithm, name) for name in get_action_methods_names(algorithm)}
        installed = {}
        for name, method in methods.items():
            wrapper = timed_action_method(method)
            # Bind inherited wrappers locally so removing timing on a base leaves this class timed.
            if wrapper is not method or name not in vars(algorithm):
                installed[name] = (wrapper, vars(algorithm).get(name))
                setattr(algorithm, name, wrapper)
        setattr(algorithm, _CLASS_TIMING, installed)
        # Cloudpickle transfers local and script-defined classes by value with their wrappers.
        # Avoid serializing them into unrelated tasks.
        if (
            restore_in_parallel_process
            and "<locals>" not in algorithm.__qualname__
            and algorithm.__module__ != "__main__"
        ):
            _PROPAGATED_CLASSES.add(algorithm)
        return algorithm

    return decorate if cls is None else decorate(cls)


def remove_action_timing(cls: type[Algorithm]) -> None:
    """Undo :func:`~tpcp.timed_action_methods` on a class, keeping explicitly timed methods and existing results."""
    _PROPAGATED_CLASSES.discard(cls)
    installed = vars(cls).get(_CLASS_TIMING)
    if installed is None:
        return
    for name, (wrapper, original) in installed.items():
        if vars(cls).get(name) is not wrapper:
            continue
        if original is None:
            delattr(cls, name)
        else:
            setattr(cls, name, original)
    delattr(cls, _CLASS_TIMING)


def _capture_timing() -> tuple[type[Algorithm], ...] | None:
    return tuple(_PROPAGATED_CLASSES) or None


@contextmanager
def _restore_timing(classes: tuple[type[Algorithm], ...]) -> Iterator[Callable[[], None]]:
    # A worker can process a later task from a caller that never enabled timing.
    with ExitStack() as stack:
        for cls in classes:
            if _CLASS_TIMING not in vars(cls):
                timed_action_methods(cls, restore_in_parallel_process=False)
                stack.callback(remove_action_timing, cls)
        yield lambda: None


def _discard_worker_timing(_data: None) -> None:
    """Keep timings on the returned algorithm."""


_register_tpcp_parallel_side_channel("action_timing", _capture_timing, _restore_timing, _discard_worker_timing)
