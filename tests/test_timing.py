import os
from inspect import signature

import pytest

from tpcp import Algorithm, Pipeline, config_context, get_results, make_action_safe, time_action_methods
from tpcp.misc import measure_time, warning_error_context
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


def test_measure_time():
    from datetime import datetime

    with pytest.raises(RuntimeError, match="failed"), measure_time() as timing:
        raise RuntimeError("failed")
    assert timing["runtime_s"] >= 0
    for key in ("start_datetime", "end_datetime"):
        assert datetime.fromisoformat(timing[key]).timestamp() == timing[key + "_utc_timestamp"]


def test_collect_calls():
    original = Detector.detect
    obj = MultiDetector()
    with time_action_methods(Detector, MultiDetector) as calls:
        assert signature(Detector.detect) == signature(original)
        assert Detector.detect.__doc__ == original.__doc__
        assert obj.detect(1, offset=2) is obj
        assert get_results(obj) == {"value_": 3}
        obj.clone().predict(2)
        Detector().detect(3)
        obj.reset().detect(4)
    assert [(r["class_name"], r["method_name"]) for r in calls] == [
        ("MultiDetector", "detect"),
        ("MultiDetector", "predict"),
        ("Detector", "detect"),
        ("MultiDetector", "detect"),
    ]
    assert all(r["runtime_s"] >= 0 and r["success"] for r in calls)
    assert Detector.detect is original
    assert "detect" not in vars(MultiDetector)


def test_nested_contexts():
    with time_action_methods(MultiDetector) as outer:
        MultiDetector().detect(1)
        with time_action_methods(Detector, MultiDetector) as inner:
            MultiDetector().detect(2)
            Detector().detect(3)
        MultiDetector().predict(4)
    assert [r["method_name"] for r in outer] == ["detect", "detect", "predict"]
    assert [r["class_name"] for r in inner] == ["MultiDetector", "Detector"]


def test_safety_and_cleanup_after_failure():
    class Empty(Pipeline):
        def run(self, datapoint):
            return self

    original = Empty.run
    with (
        config_context(runtime_safety_checks=True),
        pytest.raises(ValueError, match="did not set any results"),
        time_action_methods(Empty) as calls,
    ):
        Empty().safe_run(1)
    assert [(r["method_name"], r["success"]) for r in calls] == [("run", True), ("safe_run", False)]
    assert Empty.run is original
    assert "safe_run" not in vars(Empty)


def test_invalid_class():
    original = Detector.detect
    with pytest.raises(TypeError, match="Algorithm"), time_action_methods(Detector, object):
        pass
    assert Detector.detect is original


def _worker():
    return os.getpid(), MultiDetector().detect(1).predict(2).value_


@pytest.mark.parametrize("backend", ["loky", "threading", "sequential"])
def test_parallel(backend):
    with Parallel(n_jobs=2, backend=backend) as pool:
        with time_action_methods(MultiDetector) as calls:
            results = pool(delayed(_worker)() for _ in range(6))
        assert all(value == 2 for _, value in results)
        assert [r["method_name"] for r in calls] == ["detect", "predict"] * 6
        pool(delayed(_worker)() for _ in range(6))
        assert len(calls) == 12


def _nested_worker():
    return os.getpid(), Parallel(n_jobs=2, backend="loky")([delayed(_worker)()])[0]


def test_nested_process_workers_forward_timing():
    with time_action_methods(MultiDetector) as calls:
        outer, (inner, value) = Parallel(n_jobs=2)([delayed(_nested_worker)()])[0]
    assert outer != inner and value == 2
    assert [r["method_name"] for r in calls] == ["detect", "predict"]


def test_context_per_iteration():
    with time_action_methods(Detector) as calls:
        Detector().detect(0)
        with warning_error_context("experiment"), warning_error_context("loop", context_provider=lambda: {"i": i}):
            for i in range(2):
                Detector().detect(i)
    assert [r["context"] for r in calls] == ["", "experiment > loop: i=0", "experiment > loop: i=1"]


def test_worker_context():
    with time_action_methods(Detector) as calls, warning_error_context("fold", {"i": 3}):
        Parallel(n_jobs=2)([delayed(_worker)()])
    assert [r["context"] for r in calls] == ["fold: i=3"] * 2


def test_nested_scopes_include_subclass_only_actions():
    with time_action_methods(Detector) as outer, time_action_methods(MultiDetector) as inner:
        MultiDetector().detect(1).predict(2)
    assert [r["method_name"] for r in outer] == ["detect", "predict"]
    assert [r["method_name"] for r in inner] == ["detect", "predict"]


def test_cache_hits_are_timed_separately():
    from tpcp.caching import global_ram_cache, remove_ram_cache

    try:
        global_ram_cache(restore_in_parallel_process=False)(Detector)
        cached = Detector.detect
        with time_action_methods(Detector) as calls:
            for i in range(2):
                with warning_error_context("trial", {"i": i}):
                    assert get_results(Detector().detect(1)) == {"value_": 1}
        assert Detector.detect is cached
        assert [r["context"] for r in calls] == ["trial: i=0", "trial: i=1"]
    finally:
        remove_ram_cache(Detector)


def test_local_algorithm_returned_from_worker():
    class Local(Algorithm):
        _action_methods = "run"

        def run(self):
            self.value_ = 1
            return self

    original = Local.run
    with time_action_methods(Local) as calls:
        (result,) = Parallel(n_jobs=2)([delayed(lambda: Local().run())()])
        result.run()
    assert Local.run is original
    assert len(calls) == 2
    assert get_results(result) == {"value_": 1}


def test_timed_local_algorithm_as_pipeline_parameter():
    class Local(Detector):
        def detect(self, data):
            self.value_ = data
            return self

    class DetectionPipeline(Pipeline):
        def __init__(self, detector):
            self.detector = detector

        def run(self, datapoint):
            self.value_ = self.detector.clone().detect(datapoint).value_
            return self

    with config_context(runtime_safety_checks=True), time_action_methods(Local) as calls:
        assert DetectionPipeline(Local()).safe_run(4).value_ == 4
    assert [r["method_name"] for r in calls] == ["detect"]


def test_base_class_includes_overrides_and_new_actions():
    class Specialized(MultiDetector):
        def detect(self, data):
            self.value_ = data * 2
            return self

    original = Specialized.detect
    with time_action_methods(Detector) as calls:
        Specialized().detect(1).predict(2)
        MultiDetector().predict(3)
    assert [(r["class_name"], r["method_name"]) for r in calls] == [
        ("Specialized", "detect"),
        ("Specialized", "predict"),
        ("MultiDetector", "predict"),
    ]
    assert Specialized.detect is original
    assert "predict" not in vars(Specialized)


def test_nested_base_scope_does_not_change_subclass_call_count():
    class Child(Detector):
        def detect(self, data):
            return super().detect(data)

    with time_action_methods(Child) as outer:
        Child().detect(1)
        with time_action_methods(Detector) as inner:
            Child().detect(2)
        Child().detect(3)
    assert [r["class_name"] for r in outer] == ["Child"] * 3
    assert [r["class_name"] for r in inner] == ["Child"] * 2


def test_timing_inherited_actions_preserves_local_pipeline_hash():
    from tpcp.misc import custom_hash

    class Inner(Pipeline):
        def run(self, datapoint):
            self.value_ = datapoint
            return self

    class Outer(Pipeline):
        def __init__(self, inner):
            self.inner = inner

        def run(self, datapoint):
            self.value_ = self.inner.clone().safe_run(datapoint).value_
            return self

    inner = Inner()
    before = custom_hash(inner)
    with config_context(runtime_safety_checks=True), time_action_methods(Inner) as calls:
        assert custom_hash(inner) == before
        assert Outer(inner).safe_run(4).value_ == 4
    assert [r["method_name"] for r in calls] == ["run", "safe_run"]


def test_timed_local_pipeline_hash_matches_process_worker():
    from tpcp.misc import custom_hash

    class LocalPipeline(Pipeline):
        def run(self, datapoint):
            self.value_ = datapoint
            return self

    def hash_in_worker(pipeline, qualname):
        # Cloudpickle drops the local class qualifier on some Python versions,
        # even without timing. Keep that input to the hash identical.
        type(pipeline).__qualname__ = qualname
        return custom_hash(pipeline)

    pipeline = LocalPipeline()
    with time_action_methods(LocalPipeline):
        expected = custom_hash(pipeline)
        (worker_hash,) = Parallel(n_jobs=2, backend="loky")(
            [delayed(hash_in_worker)(pipeline, LocalPipeline.__qualname__)]
        )
    assert worker_hash == expected
