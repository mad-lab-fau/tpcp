import warnings
from contextlib import contextmanager
from typing import Any

import pytest

from tpcp import BaseTpcpObject, config_context
from tpcp._base import _BaseTpcpObject

_SAFETY_CHECK_TEST_FILES = frozenset(
    {
        "test_base.py",
        "test_config.py",
        "test_hash_tensorflow.py",
        "test_hash_torch.py",
        "test_safe_decorator.py",
        "test_scorer.py",
    }
)


@pytest.fixture(autouse=True)
def _disable_runtime_safety_checks_in_unrelated_tests(request: pytest.FixtureRequest):
    """Disable runtime safety checks in tests that do not directly validate safety-check behavior."""
    if request.path.name in _SAFETY_CHECK_TEST_FILES:
        yield
        return
    with config_context(runtime_safety_checks=False):
        yield


def _get_params_without_nested_class(instance: BaseTpcpObject) -> dict[str, Any]:
    return {k: v for k, v in instance.get_params().items() if not isinstance(v, _BaseTpcpObject)}


@contextmanager
def warns_or_none(expected_warning):
    if expected_warning is None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield caught
    else:
        with pytest.warns(expected_warning) as caught:
            yield caught
