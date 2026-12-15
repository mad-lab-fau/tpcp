# ruff: noqa: D400
r"""
.. _algorithm_performance:

Measuring algorithm performance
===============================

We want to replace a Python loop with a NumPy operation. Both detectors
should return the positions of every sample greater than one. We'll check
that they agree on the same signal, then compare their runtimes without
changing either detector.

The loop checks one sample at a time. In ``ArrayDetector``,
``np.flatnonzero`` finds the positions where the comparison is true.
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
# We run each detector once to warm it up. If the assertion passes, the
# two arrays contain exactly the same positions in the same order.
# :func:`~tpcp.misc.measure_time` gives us one elapsed time for the whole
# block, including construction of both detectors.

signal = np.random.default_rng(42).standard_normal(50_000)
with measure_time() as warmup:
    loop = LoopDetector().detect(signal)
    array = ArrayDetector().detect(signal)

np.testing.assert_array_equal(loop.positions_, array.positions_)
print(f"Both detectors together took {warmup['runtime_s'] * 1000:.2f} ms.")

# %%
# Identify individual calls
# -------------------------
# The combined time leaves us guessing how much each detector contributed.
# Pass the two classes to :func:`~tpcp.time_action_methods` to get one
# record for each call to ``detect``. This also covers new instances and
# clones. We'll try a subclass in the last section.
#
# Look at the first two rows. They should share the same ``context``
# and have different values in ``class_name``. We use
# :func:`~tpcp.misc.warning_error_context` to label each pair of calls
# with its repetition number, even when neither call emits a warning.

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
# Check ``count`` first. Each detector should have ten timed calls.
# The warm-up happened outside the recording context. Compare the
# ``median`` values in milliseconds to see which implementation usually
# finished sooner on this signal. A single slow call has little influence
# on the median.

results.groupby(["class_name", "method_name"])["runtime_ms"].agg(
    ["count", "median"]
)

# %%
# Trace a slow call
# -----------------
# Compare each detector's longest runtime with its median. If one call
# stands out, use its ``context`` to find the other detector's time in
# the same repetition. A slowdown in both calls could reflect other
# activity on the machine.

slowest = results.groupby("class_name")["runtime_ms"].idxmax()
results.loc[slowest, ["class_name", "context", "runtime_ms"]]

# %%
# We can put both times side by side for the trials we just identified.
# If both detectors had their slowest call in the same trial, we'll see
# just one row.

paired = results.pivot_table(
    index="context", columns="class_name", values="runtime_ms"
)
paired.loc[results.loc[slowest, "context"].unique()]

# %%
# Try changing the signal length and rerun the example. The two counts
# should stay the same, but the relative cost of the loop and the array
# operation can change. For very short actions, time a batch of calls
# with ``measure_time()`` to reduce the overhead per call.
#
# Timing subclasses
# -----------------
# Suppose a pipeline chooses a detector for us. We know it uses an
# ``ArrayDetector`` or one of its subclasses. We can pass just the base
# class to the timing context and use ``class_name`` to see which
# implementation ran.
#
# Here we define a subclass before entering the context so that tpcp
# can find it. It overrides ``detect`` with a different way of finding
# the same positions in our one-dimensional signal.


class WhereDetector(ArrayDetector):
    def detect(self, data):
        self.positions_ = np.where(data > 1)[0]
        return self


# %%
# We call three detectors. Look for two rows with the same method name
# and different class names. The unrelated ``LoopDetector`` should be
# absent even though its call happens inside the block.

with time_action_methods(ArrayDetector) as family_calls:
    loop.detect(signal)
    array.detect(signal)
    variant = WhereDetector().detect(signal)

np.testing.assert_array_equal(array.positions_, variant.positions_)
pd.DataFrame(family_calls)[["class_name", "method_name", "runtime_s"]]

# %%
# The ``WhereDetector`` row identifies the subclass even though we only
# selected ``ArrayDetector``. If an override calls ``super().detect()``,
# both methods run on the same instance and both rows carry the subclass
# name. The outer call already includes the time spent in the parent
# method. Adding the two durations would count that work twice.
