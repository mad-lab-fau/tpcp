# ruff: noqa: D400
r"""
.. _action_safety:

Action safety checks
====================

An action method must leave the algorithm's parameters unchanged, return the
algorithm instance, and store results in attributes ending in ``_``.
The :func:`~tpcp.make_action_safe` decorator checks these conventions at
runtime. Pipelines can also use :meth:`~tpcp.Pipeline.safe_run` to check
their ``run`` method.

Checking an action
------------------
This detector returns the positions of values above a threshold. It stores its
result in ``positions_`` and leaves the ``threshold`` parameter unchanged.
"""

from tpcp import (
    Algorithm,
    config_context,
    get_config,
    make_action_safe,
    set_config,
)
from tpcp.parallel import Parallel, delayed


class ThresholdDetector(Algorithm):
    _action_methods = "detect"

    def __init__(self, threshold=1.0):
        self.threshold = threshold

    @make_action_safe
    def detect(self, data):
        self.positions_ = [
            i for i, value in enumerate(data) if value > self.threshold
        ]
        return self


data = [0.5, 1.5, 0.8, 2.0]
detector = ThresholdDetector().detect(data)
print(detector.positions_)

# %%
# Detecting parameter changes
# ---------------------------
# Changing a parameter inside the action makes subsequent runs depend on earlier
# inputs. Here, the decorator reports the mistake after the action finishes.


class ParameterChangingDetector(ThresholdDetector):
    @make_action_safe
    def detect(self, data):
        self.threshold = max(data)
        self.positions_ = [
            i for i, value in enumerate(data) if value > self.threshold
        ]
        return self


try:
    ParameterChangingDetector().detect(data)
except ValueError as error:
    print(error)

# %%
# The checks compare hashes of ``get_params(deep=False)`` before and after the
# action. Each parameter object's serialized nested state is included, including
# fitted sklearn model state and results on nested tpcp objects. The action's
# own results are excluded. Call :meth:`~tpcp.BaseTpcpObject.reset` on a nested
# algorithm before running it if it is a parameter of the outer algorithm.
#
# Custom serializers must include all state relevant to mutation detection;
# parameters omitted by serialization are not checked separately. For local and
# non-importable classes, annotation metadata and tpcp validation caches are
# excluded from hashing. Store hash-relevant settings as ordinary parameter
# state.

# %%
# Resetting instances for inference
# ---------------------------------
# When running an algorithm or nested algorithm repeatedly for inference, use
# :meth:`~tpcp.BaseTpcpObject.reset` instead of :meth:`~tpcp.BaseTpcpObject.clone`.
# Using ``reset()`` in inference paths enables massive performance improvements
# when you are confident that your code does not unintentionally modify
# parameters and disable ``runtime_safety_checks``, because large parameters
# (such as trained models or arrays) are no longer deep-copied on every run.
# ``reset()`` always returns a fresh instance with all results and stray
# non-parameter attributes removed.
#
# - By default (``runtime_safety_checks=True``), ``reset()`` performs a full
#   deep ``clone()`` so accidental parameter mutations cannot leak across runs.
# - When ``runtime_safety_checks=False``, ``reset()`` returns a **shallow
#   copy** (nested tpcp objects are still recreated without results, while
#   non-tpcp parameter objects such as trained models or arrays are kept by
#   reference without deep-copying).
#
# Keep using :meth:`~tpcp.BaseTpcpObject.clone` whenever parameters will be
# modified (for example before ``set_params`` or ``self_optimize``).
shared_weights = [1.0, 2.0, 3.0]


class WeightedDetector(Algorithm):
    _action_methods = "detect"

    def __init__(self, weights):
        self.weights = weights

    @make_action_safe
    def detect(self, data):
        self.scores_ = [v * self.weights[0] for v in data]
        return self


weighted = WeightedDetector(weights=shared_weights).detect(data)
# With runtime_safety_checks=True (default), reset() deep-clones parameters:
print("deep copy:", weighted.reset().weights is not shared_weights)

# %%
# Configuring checks
# ------------------
# Runtime safety checks are enabled by default. Hashing or deep-cloning large
# model parameters on every datapoint can add significant overhead.
#
# **Recommended workflow:** Keep ``runtime_safety_checks=True`` during
# development, unit tests, and initial smoke tests. Once you are confident that
# your algorithms and pipelines do not unintentionally modify parameters,
# disable checks for performance-critical runs (large-scale evaluations,
# cross-validation, grid search, or deep-learning inference) using
# :func:`~tpcp.config_context` to limit the change to a block.
print(get_config())
with config_context(runtime_safety_checks=False):
    detector = ThresholdDetector().detect(data)
    print(detector.positions_)
    # reset() now returns a shallow copy without deep-copying non-tpcp params:
    fresh_weighted = weighted.reset()
    print("shallow copy:", fresh_weighted.weights is shared_weights)
    print("results removed:", not hasattr(fresh_weighted, "scores_"))
print(get_config())

# %%
# Setting ``runtime_safety_checks=False`` skips all checks from
# ``make_action_safe`` and ``Pipeline.safe_run`` (parameter mutation,
# return-type and result checks, and action-registration warnings) and switches
# :meth:`~tpcp.BaseTpcpObject.reset` (used internally by
# :class:`~tpcp.validate.Scorer`, :func:`~tpcp.validate.validate`, and
# :class:`~tpcp.optimize.GridSearch`) to shallow copying. The action still runs
# normally, including any exceptions it raises. Explicit ``clone()`` calls and
# optimization checks are unaffected. Nested contexts restore the previous
# setting, including when the block raises an exception.
#
# For a persistent setting, use :func:`~tpcp.set_config`. Here we restore the
# previous value so that running the example leaves the configuration unchanged.
previous_config = get_config()
try:
    set_config(runtime_safety_checks=False)
    print(get_config())
finally:
    set_config(**previous_config)

# %%
# Parallel tasks
# --------------
# Settings apply to the current thread and asynchronous execution context; new
# threads start with defaults. Pair :class:`tpcp.parallel.Parallel` with
# :func:`tpcp.parallel.delayed` to propagate settings to serial, process, and
# thread tasks. Each delayed task captures the setting when it is created.
# Workers restore their previous configuration after each task, including on
# failure.


def run_parallel_example():
    """Run process tasks without making workers import this gallery module."""

    def check_in_worker():
        return get_config()["runtime_safety_checks"]

    with config_context(runtime_safety_checks=False):
        return Parallel(n_jobs=2)(delayed(check_in_worker)() for _ in range(2))


print(run_parallel_example())

# %%
# ``joblib.Parallel`` also propagates settings to process workers when paired
# with ``tpcp.parallel.delayed``. Use both tpcp helpers for serial and thread
# execution as well.
