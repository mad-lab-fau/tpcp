"""TPCP runtime configuration for the current execution context."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from tpcp.parallel import _register_tpcp_parallel_side_channel

_runtime_safety_checks: ContextVar[bool] = ContextVar("tpcp_runtime_safety_checks", default=True)


def get_config() -> dict[str, bool]:
    """Return a copy of the runtime settings for the current execution context.

    Returns
    -------
    dict
        Current settings. ``runtime_safety_checks`` defaults to True.

    """
    return {"runtime_safety_checks": _runtime_safety_checks.get()}


def set_config(*, runtime_safety_checks: bool | None = None) -> None:
    """Set runtime configuration for the current execution context.

    Parameters
    ----------
    runtime_safety_checks
        If False, disable runtime inference safety checks:

        - Skips all checks performed by :func:`~tpcp.make_action_safe` and :meth:`~tpcp.Pipeline.safe_run`
          (parameter mutation, return-type, and result checks, plus action-registration warnings).
        - Switches :meth:`~tpcp.BaseTpcpObject.reset` and :func:`~tpcp.reset` from deep cloning to fast shallow
          copying (stripping results and non-parameter attributes without deep-copying non-tpcp parameter objects).

        Explicit :meth:`~tpcp.BaseTpcpObject.clone` / :func:`~tpcp.clone` calls and optimization checks
        (:func:`~tpcp.make_optimize_safe`, ``Optimize(safe_optimize=True)``) are unaffected.
        None leaves the current setting unchanged. Use :func:`config_context` for scoped changes.

    """
    if runtime_safety_checks is not None:
        _runtime_safety_checks.set(runtime_safety_checks)


@contextmanager
def config_context(*, runtime_safety_checks: bool | None = None) -> Iterator[None]:
    """Temporarily change runtime settings, restoring them even if the scope raises.

    Parameters
    ----------
    runtime_safety_checks
        Override whether runtime safety checks and deep cloning on :meth:`~tpcp.BaseTpcpObject.reset` run.
        None retains the current setting. See :func:`set_config` for the affected behavior.

    Notes
    -----
    Settings are local to the current thread and asynchronous execution context. Nested scopes restore the previous
    setting. Use TPCP's parallel helpers to propagate settings to worker tasks.

    """
    value = _runtime_safety_checks.get() if runtime_safety_checks is None else runtime_safety_checks
    token = _runtime_safety_checks.set(value)
    try:
        yield
    finally:
        _runtime_safety_checks.reset(token)


@contextmanager
def _restore_config(config: dict[str, bool]) -> Iterator[Callable[[], None]]:
    with config_context(**config):
        yield lambda: None


def _discard_worker_config(_data: None) -> None:
    """Keep worker-local configuration changes out of the parent context."""


_register_tpcp_parallel_side_channel("config", get_config, _restore_config, _discard_worker_config)
