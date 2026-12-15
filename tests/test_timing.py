import os
from inspect import signature

import joblib
import pytest

from tpcp import Algorithm, Pipeline, make_action_safe, remove_action_timing, timed_action_method, timed_action_methods
from tpcp.parallel import Parallel, delayed


class Detector(Algorithm):
    _action_methods = "detect"

    @make_action_safe
    def detect(self, data, *, offset=0):
        """Detect a value."""
        self.value_ = data + offset
        return self


class MultiDetector(Detector):
    _action_methods = ("detect", "predict")

    def predict(self, data):
        self.value_ = data
        return self


def test_method_timing():
    class TimedDetector(Detector):
        detect = timed_action_method(Detector.detect)

    detector = TimedDetector()
    assert detector.detect(4, offset=2) is detector
    assert detector.value_ == 6
    assert signature(TimedDetector.detect) == signature(Detector.detect)
    assert TimedDetector.detect.__doc__ == Detector.detect.__doc__
    assert detector.perf_["runtime_s"] >= 0
    assert detector.perf_["end_datetime_utc_timestamp"] >= detector.perf_["start_datetime_utc_timestamp"]
    assert timed_action_method(TimedDetector.detect) is TimedDetector.detect
    assert not hasattr(Detector().detect(1), "perf_")


def test_failed_action_propagates_error_and_preserves_last_success():
    class Failing(Algorithm):
        _action_methods = "run"

        @timed_action_method
        def run(self, fail):
            if fail:
                raise RuntimeError("failed")
            return self

    obj = Failing().run(False)
    previous = obj.perf_
    with pytest.raises(RuntimeError, match="failed"):
        obj.run(True)
    assert obj.perf_ is previous


def test_time_all_actions():
    @timed_action_methods
    class Timed(MultiDetector):
        pass

    obj = Timed().detect(1)
    first = obj.perf_
    assert obj.predict(2) is obj
    assert obj.perf_ is not first
    for new in (obj.reset(), obj.clone()):
        assert not hasattr(new, "perf_")
        assert new.detect(3).perf_["runtime_s"] >= 0
    assert not hasattr(MultiDetector().detect(1), "perf_")


def test_class_timing_is_reversible_and_idempotent():
    original = MultiDetector.predict
    try:
        assert timed_action_methods(MultiDetector) is MultiDetector
        wrapped = MultiDetector.predict
        timed_action_methods(MultiDetector)
        assert MultiDetector.predict is wrapped
        assert MultiDetector().detect(1).perf_["runtime_s"] >= 0
    finally:
        remove_action_timing(MultiDetector)
    assert "detect" not in vars(MultiDetector)
    assert MultiDetector.predict is original
    assert not hasattr(MultiDetector().detect(1), "perf_")


def test_class_timing_keeps_explicit_method_timing():
    @timed_action_methods
    class Mixed(MultiDetector):
        predict = timed_action_method(MultiDetector.predict)

    remove_action_timing(Mixed)
    assert Mixed().predict(1).perf_["runtime_s"] >= 0
    assert not hasattr(Mixed().detect(1), "perf_")


def test_pipeline():
    @timed_action_methods()
    class TimedPipeline(Pipeline):
        def run(self, datapoint):
            self.value_ = datapoint
            return self

    assert TimedPipeline().safe_run(2).perf_["runtime_s"] >= 0


def _worker():
    obj = MultiDetector()
    return os.getpid(), hasattr(obj.detect(1), "perf_"), hasattr(MultiDetector().predict(2), "perf_")


@pytest.mark.parametrize("parallel", [joblib.Parallel, Parallel])
@pytest.mark.parametrize("restore", [True, False])
def test_runtime_timing_in_reused_workers(parallel, restore):
    with parallel(n_jobs=2, backend="loky") as pool:
        try:
            timed_action_methods(restore_in_parallel_process=restore)(MultiDetector)
            results = pool(delayed(_worker)() for _ in range(8))
            assert all(pid != os.getpid() and a == b == restore for pid, a, b in results)
        finally:
            remove_action_timing(MultiDetector)
        after = pool(delayed(_worker)() for _ in range(8))
        assert {pid for pid, *_ in after} & {pid for pid, *_ in results}
        assert all(not a and not b for _, a, b in after)


def test_explicitly_timed_subclass_retains_timing_when_parent_timing_removed():
    try:
        timed_action_methods(Detector)
        timed_action_methods(MultiDetector)
        remove_action_timing(Detector)
        assert not hasattr(Detector().detect(1), "perf_")
        assert MultiDetector().detect(1).perf_["runtime_s"] >= 0
    finally:
        remove_action_timing(MultiDetector)
        remove_action_timing(Detector)
    assert "detect" not in vars(MultiDetector)


def _nested_worker():
    return os.getpid(), Parallel(n_jobs=2, backend="loky")([delayed(_worker)()])[0]


def test_nested_process_workers_forward_timing():
    with Parallel(n_jobs=2, backend="loky") as pool:
        try:
            timed_action_methods(MultiDetector)
            outer, (inner, detect, predict) = pool([delayed(_nested_worker)()])[0]
            assert outer != inner and detect and predict
        finally:
            remove_action_timing(MultiDetector)
        assert all(not a and not b for _, a, b in pool(delayed(_worker)() for _ in range(4)))
