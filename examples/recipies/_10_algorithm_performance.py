# ruff: noqa: D400
r"""
.. _algorithm_performance:

Measuring algorithm performance
===============================

How much time does a detector spend finding samples above a threshold?
We can compare two implementations on the same signal without changing
their action methods or adding timing data to their results.
"""

import numpy as np
import pandas as pd
from tpcp import Algorithm, time_action_methods
from tpcp.misc import measure_time, warning_error_context


class LoopDetector(Algorithm):
    _action_methods = "detect"

    def detect(self, data):
        self.positions_ = np.array(
            [i for i, value in enumerate(data) if value > 1]
        )
        return self


class ArrayDetector(Algorithm):
    _action_methods = "detect"

    def detect(self, data):
        self.positions_ = np.flatnonzero(data > 1)
        return self


# %%
# Time a block
# ------------
# :func:`~tpcp.misc.measure_time` measures an arbitrary block of code. Use
# this first run to warm up both implementations and check their results.

signal = np.random.default_rng(42).standard_normal(50_000)
with measure_time() as warmup:
    loop = LoopDetector().detect(signal)
    array = ArrayDetector().detect(signal)

np.testing.assert_array_equal(loop.positions_, array.positions_)
print(f"Both detectors together took {warmup['runtime_s'] * 1000:.2f} ms.")

# %%
# Identify individual calls
# -------------------------
# :func:`~tpcp.time_action_methods` collects one record per action. Label
# each repetition with :func:`~tpcp.misc.warning_error_context` so we can
# trace a slow call back to its iteration. No warning needs to occur.
# The same context also covers fresh instances and clones.
# Passing a base class includes its loaded subclasses. The class_name
# column identifies the concrete detector that handled each call.

with time_action_methods(LoopDetector, ArrayDetector) as calls:
    for repeat in range(10):
        with warning_error_context("trial", {"repeat": repeat}):
            loop.detect(signal)
            array.detect(signal)

results = pd.DataFrame(calls)
results["runtime_ms"] = results["runtime_s"] * 1000
results[["context", "class_name", "method_name", "runtime_ms"]].head()

# %%
# Compare typical runtimes
# ------------------------
# Use the median to reduce the influence of occasional slow calls. These
# timings depend on the machine and input size. For very short actions,
# time a batch with ``measure_time()`` to reduce measurement overhead.

results.groupby(["class_name", "method_name"])["runtime_ms"].agg(
    ["count", "median"]
)

# %%
# Find the slowest call for each detector. The context column identifies
# which repetition to investigate. For nested actions such as a pipeline's
# ``safe_run`` calling ``run``, the outer duration includes the inner one,
# so adding both would count the inner work twice.

slowest = results.groupby("class_name")["runtime_ms"].idxmax()
results.loc[slowest, ["class_name", "context", "runtime_ms"]]
