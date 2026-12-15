# ruff: noqa: D400
r"""
.. _hash_transparent_decorators:

Counting method calls without changing a hash
=============================================

We want to count how often a detector runs while we investigate cache
hits. If installing our counter changes the cache key, the first call
will miss the very entry we want to inspect.

For a class defined inside a function, :func:`~tpcp.misc.custom_hash`
examines the class dictionary. Replacing a method can therefore change
the hash of every instance. We'll use a local class so we can see the
effect. Importable classes are normally identified by module and
qualified name, so comparing their instance hashes alone would tell us
little about the decorator.
"""

from collections import Counter

from tpcp import Algorithm
from tpcp.misc import custom_hash, hash_transparent_wraps


def make_detector():
    class Detector(Algorithm):
        _action_methods = "detect"

        def __init__(self, threshold=1):
            self.threshold = threshold

        def detect(self, data):
            self.positions_ = [
                i for i, value in enumerate(data) if value > self.threshold
            ]
            return self

    return Detector


Detector = make_detector()
data = [0, 2, 1, 3]
expected = Detector().detect(data).positions_
print(expected)

# %%
# Wrap one method
# ---------------
# Only the second and fourth samples exceed the threshold. Our counter
# should leave those positions unchanged. We keep it outside the detector
# so incrementing it cannot change the detector's parameters or results.
#
# :func:`~tpcp.misc.hash_transparent_wraps` copies the method metadata
# like :func:`functools.wraps`. It also tells tpcp to hash the original
# method whenever it encounters this wrapper.

calls = Counter()


def count_calls(method):
    @hash_transparent_wraps(method)
    def counted(self, *args, **kwargs):
        calls[type(self).__name__] += 1
        return method(self, *args, **kwargs)

    return counted


before = custom_hash(Detector())
Detector.detect = count_calls(Detector.detect)
assert Detector().detect(data).positions_ == expected
print("Calls:", calls["Detector"])
print("Same hash:", custom_hash(Detector()) == before)

# %%
# Compare fresh instances on both sides. A detector that has already run
# stores ``positions_``, which is part of its state. We can also check
# that a real change to the threshold still changes the hash.

print("Different threshold, same hash:", custom_hash(Detector(2)) == before)

# %%
# Wrap an inherited method in a class decorator
# ---------------------------------------------
# Suppose we want to count calls only on one subclass. Its original
# class dictionary has no ``detect`` entry. We pass the class and method
# name before replacing the method so tpcp can preserve that absence
# when hashing the subclass.

BaseDetector = make_detector()


def count_detections(cls):
    original = cls.detect

    @hash_transparent_wraps(cls, "detect")
    def counted(self, *args, **kwargs):
        calls[type(self).__name__] += 1
        return original(self, *args, **kwargs)

    cls.detect = counted
    return cls


def make_specialized_detector():
    class SpecializedDetector(BaseDetector):
        pass

    return SpecializedDetector


SpecializedDetector = make_specialized_detector()
before_subclass = custom_hash(SpecializedDetector())
count_detections(SpecializedDetector)
assert SpecializedDetector().detect(data).positions_ == expected
assert BaseDetector().detect(data).positions_ == expected
print(calls)
print(
    "Same subclass hash:", custom_hash(SpecializedDetector()) == before_subclass
)

# %%
# The subclass has one call. The earlier ``Detector`` count stays at one
# because the new counter was installed only on the subclass.
#
# When to keep the wrapper in the hash
# ------------------------------------
# Changing ``>`` to ``>=`` would add the sample equal to one. A cache
# keyed by the original hash could silently return the old positions.
# Use an ordinary decorator for changes to inputs, outputs, exceptions
# or algorithm state. Only opt in when you can establish that the wrapper
# preserves behavior. A matching hash alone cannot establish that.
