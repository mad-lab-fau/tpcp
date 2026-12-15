"""Block and action timing."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from threading import RLock
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4

from tpcp._algorithm import Algorithm
from tpcp._algorithm_utils import get_action_methods_names
from tpcp._hash_wrappers import _hash_target, _mark_hash_transparent
from tpcp.misc import MeasureTimeResults, measure_time
from tpcp.misc._warning_error_context import _render_context_stack
from tpcp.parallel import _register_tpcp_parallel_side_channel

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


class ActionTiming(MeasureTimeResults):
    """One action invocation, including whether the method returned normally."""

    class_name: str
    method_name: str
    success: bool
    context: str


class _Scope(NamedTuple):
    id: str
    classes: tuple[type[Algorithm], ...]
    calls: list[ActionTiming]
    instrumented: tuple[type[Algorithm], ...]

    def matches(self, instance: Algorithm, name: str, method: Callable) -> bool:
        # A nested scope may also wrap a parent implementation invoked via super().
        return any(
            isinstance(instance, cls) and getattr(vars(cls).get(name), "__wrapped__", None) is method
            for cls in self.instrumented
        )


_scopes: ContextVar[tuple[_Scope, ...]] = ContextVar("action_timing", default=())
_lock = RLock()
_TIMER = "__tpcp_timer__"


# Class attributes are shared by overlapping contexts, even across threads.
@dataclass
class _Instrumentation:
    originals: dict[str, Callable | None]
    users: int = 0


_active: dict[type[Algorithm], _Instrumentation] = {}


def _invoke(method: Callable, name: str, instance: Algorithm, /, *args, **kwargs):
    targets = [scope.calls for scope in _scopes.get() if scope.matches(instance, name, method)]
    if not targets:
        return method(instance, *args, **kwargs)
    context = _render_context_stack()
    success = False
    timing: MeasureTimeResults | None = None
    try:
        with measure_time() as timing:
            result = method(instance, *args, **kwargs)
            success = True
            return result
    finally:
        if timing is not None:
            for calls in targets:
                calls.append(
                    ActionTiming(
                        **timing, class_name=type(instance).__name__, method_name=name, success=success, context=context
                    )
                )


def _is_timer(method: Callable | None) -> bool:
    # functools.wraps copies marker attributes onto unrelated outer decorators.
    original = getattr(method, _TIMER, None)
    return original is not None and original is getattr(method, "__wrapped__", None)


def _wrap(method: Callable, name: str, *, inherited: bool) -> Callable:
    @wraps(method)
    def measured(self, *args, **kwargs):
        return _invoke(method, name, self, *args, **kwargs)

    setattr(measured, _TIMER, method)
    _mark_hash_transparent(measured, method, inherited=inherited)
    return measured


@contextmanager
def _instrument(cls: type[Algorithm]) -> Iterator[None]:
    with _lock:
        if cls not in _active:
            methods = {}
            for name in get_action_methods_names(cls):
                method = getattr(cls, name)
                inherited = name not in vars(cls)
                if _is_timer(method):
                    # Cloudpickle copies temporary wrappers into the worker's class dictionary.
                    inherited = inherited or _hash_target(method)[1]
                    method = method.__wrapped__
                methods[name] = _wrap(method, name, inherited=inherited)
            originals = {name: vars(cls).get(name) for name in methods}
            for name, wrapper in methods.items():
                setattr(cls, name, wrapper)
            _active[cls] = _Instrumentation(originals)
        state = _active[cls]
        state.users += 1
    try:
        yield
    finally:
        with _lock:
            state.users -= 1
            if not state.users:
                del _active[cls]
                for name, original in state.originals.items():
                    # Cloudpickle can replace a local class's wrapper with a copy.
                    current = vars(cls).get(name)
                    if not _is_timer(current):
                        continue
                    if original is None:
                        delattr(cls, name)
                    else:
                        setattr(cls, name, original)


def _algorithm_classes(roots: tuple[type[Algorithm], ...]) -> Iterator[type[Algorithm]]:
    pending = list(roots)
    seen = set()
    while pending:
        cls = pending.pop()
        if cls in seen:
            continue
        seen.add(cls)
        pending.extend(cls.__subclasses__())
        # Intermediate bases may leave the action declaration to their subclasses.
        if hasattr(cls, "_action_methods"):
            yield cls


@contextmanager
def time_action_methods(cls: type[Algorithm], *classes: type[Algorithm]) -> Iterator[list[ActionTiming]]:
    """Collect calls to the declared actions of one or more algorithm classes.

    Pass classes as positional arguments. The context yields a list of dictionaries
    with the fields of :class:`~tpcp.misc.MeasureTimeResults` plus ``class_name``,
    ``method_name`` and ``success``. Exceptions propagate after recording the call.
    ``context`` captures the rendered :func:`~tpcp.misc.warning_error_context` stack
    at method entry, or an empty string when no context is active.
    All subclasses loaded at context entry are included, even when they override
    actions or declare additional ones. ``class_name`` identifies the concrete
    instance class. Existing instances and clones keep their usual results.

    Nested calls appear in completion order. For example, ``safe_run`` includes the
    time spent in ``run``. An override calling a timed parent implementation via
    ``super()`` produces two calls with the same concrete class name.
    Each enclosing context collects its own matching calls.
    Apply caching before entering the context and remove it after leaving.

    For worker calls use :class:`~tpcp.parallel.Parallel` with :func:`~tpcp.parallel.delayed`
    and consume results inside the context. Records from successful tasks are merged
    in result order. Plain joblib does not return worker records.

    See the :ref:`algorithm runtime example <algorithm_runtime>`.
    """
    selected = (cls, *classes)
    if any(not isinstance(c, type) or not issubclass(c, Algorithm) for c in selected):
        raise TypeError("Pass Algorithm classes to time_action_methods.")
    with ExitStack() as stack:
        instrumented = tuple(_algorithm_classes(selected))
        for algorithm in instrumented:
            stack.enter_context(_instrument(algorithm))
        scope = _Scope(uuid4().hex, selected, [], instrumented)
        token = _scopes.set((*_scopes.get(), scope))
        try:
            yield scope.calls
        finally:
            _scopes.reset(token)


_Captured = tuple[tuple[str, tuple[type[Algorithm], ...]], ...]
_Records = dict[str, list[ActionTiming]]


def _capture_timing() -> _Captured | None:
    return tuple((scope.id, scope.classes) for scope in _scopes.get()) or None


@contextmanager
def _restore_timing(captured: _Captured) -> Iterator[Callable[[], _Records]]:
    with ExitStack() as stack:
        # Even sequential jobs can run inside the submitting context.
        stack.callback(_scopes.reset, _scopes.set(()))
        records = {key: stack.enter_context(time_action_methods(classes[0], *classes[1:])) for key, classes in captured}
        yield lambda: records


def _merge_timing(records: _Records) -> None:
    for scope in _scopes.get():
        scope.calls.extend(records.get(scope.id, ()))


_register_tpcp_parallel_side_channel("action_timing", _capture_timing, _restore_timing, _merge_timing)
