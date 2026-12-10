import re
import warnings
from collections.abc import Sequence
from itertools import cycle
from unittest import mock
from unittest.mock import Mock

import numpy as np
import pytest
from pandas.testing import assert_frame_equal

from tests.test_pipelines.conftest import (
    DummyDataset,
    DummyOptimizablePipeline,
    dummy_multi_score_func,
    dummy_single_score_func,
)
from tpcp import Pipeline
from tpcp.exceptions import ScorerFailedError, ValidationError
from tpcp.misc import warning_error_context
from tpcp.validate import Scorer
from tpcp.validate._scorer import Aggregator, FloatAggregator, _validate_scorer, no_agg


class TestScorerCalls:
    scorer: Scorer

    def test_aggregator_repr_shows_wrapped_value_only_when_present(self):
        aggregator = no_agg("wrapped_value")

        assert repr(aggregator) == "_NoAgg()('wrapped_value')"
        assert repr(aggregator.clone()) == "_NoAgg()"

    @pytest.fixture(autouse=True)
    def create_scorer(self):
        self.scorer = Scorer(lambda x: x)

    def test_score_func_called(self):
        """Test that the score func is called once per dataset."""
        mock_score_func = Mock(return_value=1)
        scorer = Scorer(mock_score_func)
        pipe = DummyOptimizablePipeline()
        scorer(pipeline=pipe, dataset=DummyDataset())

        assert mock_score_func.call_count == len(DummyDataset())
        for call, d in zip(mock_score_func.call_args_list, DummyDataset(), strict=True):
            assert call[0][1].group_labels == d.group_labels
            assert isinstance(call[0][0], DummyOptimizablePipeline)
            # Check that the pipeline was cloned before calling
            assert id(pipe) != id(call[0][0])

    def test_scorer_calls_final_agg(self):
        """Test that the final aggregator is called once."""
        mock_score_func = Mock(return_value=1)
        mock_final_agg = Mock()
        scorer = Scorer(mock_score_func, final_aggregator=mock_final_agg)
        pipe = DummyOptimizablePipeline()
        ds = DummyDataset()
        scorer(pipeline=pipe, dataset=ds)

        assert mock_final_agg.call_count == 1
        # final aggregator gets called with the previous agg values, the single values, the pipeline and the dataset
        assert mock_final_agg.call_args[0][0] == 1
        assert mock_final_agg.call_args[0][1] == [1] * len(DummyDataset())
        assert mock_final_agg.call_args[0][2] == pipe
        assert mock_final_agg.call_args[0][3] == ds


class TestScorer:
    def test_score_return_val_single_score(self):
        scorer = Scorer(dummy_single_score_func)
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        agg, single = scorer(pipe, data)
        assert len(single) == len(data)
        # Our Dummy scorer, returns the groupname of the dataset
        assert all(np.array(single) == np.array(data.group_labels).flatten())
        assert agg == np.mean(data.group_labels)

    def test_score_return_val_multi_score(self):
        scorer = Scorer(dummy_multi_score_func)
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        agg, single = scorer(pipe, data)
        assert isinstance(single, dict)
        for k, v in single.items():
            assert len(v) == len(data)
            # Our Dummy scorer, returns the groupname of the dataset
            if k == "score_2":
                assert all(np.array(v) == np.array(data.group_labels).flatten() + 1)
            else:
                assert all(np.array(v) == np.array(data.group_labels).flatten())
        assert isinstance(agg, dict)
        for k, v in agg.items():
            if k == "score_2":
                assert v == np.mean(data.group_labels) + 1
            else:
                assert v == np.mean(data.group_labels)

    def test_bad_scorer_single(self):
        """Check that we catch cases where the scoring func returns invalid values independent of the error_score val."""
        scorer = Scorer(lambda x, y: "test")
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        with pytest.raises(ValidationError) as e:
            scorer(pipe, data)
        assert "Aggregator for score '__single__' raised an exception" in str(e.value)

    def test_bad_scorer_multiple(self):
        """Check that we catch cases where the scoring func returns invalid values independent of the error_score val."""
        scorer = Scorer(lambda x, y: {"val": "test"})
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        with pytest.raises(ValidationError) as e:
            scorer(pipe, data)
        assert "Aggregator for score 'val' raised an exception" in str(e.value)

    def test_aggregation_warning_and_error_contain_score_iteration_context(self):
        """Custom-aggregator diagnostics identify the internally iterated score."""

        def failing_aggregation(_values):
            warnings.warn("aggregation warning", UserWarning, stacklevel=1)
            raise RuntimeError("aggregation failed")

        valid_aggregator = FloatAggregator(np.mean)
        failing_aggregator = FloatAggregator(failing_aggregation)

        def score_func(_pipeline, _datapoint):
            return {
                "valid": valid_aggregator(1.0),
                "failing": failing_aggregator(2.0),
            }

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValidationError, match="Aggregator for score 'failing'") as error:
                Scorer(score_func)(DummyOptimizablePipeline(), DummyDataset())

        expected_context = "score_aggregation: i=1, score_name='failing'"
        assert str(caught[0].message) == f"aggregation warning\n[{expected_context}] aggregation warning"
        assert error.value.__notes__ == [f"Context: {expected_context}"]
        assert isinstance(error.value.__cause__, RuntimeError)

    def test_callback_called(self):
        mock_score_func = Mock(return_value=1)
        mock_callback = Mock()
        scorer = Scorer(mock_score_func, single_score_callback=mock_callback)

        pipe = DummyOptimizablePipeline()
        scorer(pipeline=pipe, dataset=DummyDataset())

        assert mock_callback.call_count == len(DummyDataset())
        for call, i in zip(mock_callback.call_args_list, range(len(DummyDataset())), strict=True):
            assert call[0] == ()
            kwargs = call[1]
            assert kwargs.pop("scorer") == scorer
            assert kwargs.pop("scores") == (1,) * (i + 1)
            assert kwargs.pop("pipeline") == pipe
            assert kwargs.pop("dataset").group_labels == DummyDataset().group_labels
            assert kwargs.pop("step") == i
            assert kwargs == {}

    def test_callback_warning_and_error_contain_result_iteration_context(self):
        """Callback diagnostics identify the internally consumed scoring result."""

        def callback(*, step, **_):
            if step == 1:
                warnings.warn("callback warning", UserWarning, stacklevel=1)
                raise RuntimeError("callback failed")

        scorer = Scorer(
            lambda _pipeline, _datapoint: 1,
            single_score_callback=callback,
            progress_bar=False,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(RuntimeError, match="callback failed") as error:
                scorer(DummyOptimizablePipeline(), DummyDataset())

        expected_context = "single_score_callback: i=1"
        assert str(caught[0].message) == f"callback warning\n[{expected_context}] callback warning"
        assert error.value.__notes__ == [f"Context: {expected_context}"]

    def test_parallel_worker_records_are_recovered(self):
        def score_func(_pipeline, datapoint):
            value = datapoint.group_label.value
            warnings.warn(f"worker warning {value}", UserWarning, stacklevel=1)
            return value

        with warnings.catch_warnings(), warning_error_context("program", record_only=True) as context:
            warnings.simplefilter("always")
            agg_score, single_scores = Scorer(score_func, n_jobs=2, progress_bar=False)(
                DummyOptimizablePipeline(), DummyDataset()
            )

        assert agg_score == np.mean(single_scores)
        assert [str(record.message) for record in context.records] == [
            f"worker warning {i}" for i in range(len(DummyDataset()))
        ]
        assert all(record.context.startswith("program > datapoint: index=") for record in context.records)

    def test_documented_callback_signature_valid(self):
        def callback(*, step: int, scores: Sequence[float], **_):
            assert isinstance(step, int)
            assert len(scores) == step + 1

        mock_score_func = Mock(return_value=1)
        scorer = Scorer(mock_score_func, single_score_callback=callback)

        pipe = DummyOptimizablePipeline()
        scorer(pipeline=pipe, dataset=DummyDataset())

    @pytest.mark.parametrize("reversed", [True, False])
    def test_non_homogeneus_return(self, reversed):
        non_homogeneous_return = [3, {"val": 3}]
        if reversed:
            non_homogeneous_return.reverse()

        return_vals = cycle(non_homogeneous_return)

        with pytest.raises(ValidationError) as e:
            scorer = Scorer(lambda x, y: next(return_vals))
            pipe = DummyOptimizablePipeline()
            data = DummyDataset()
            _ = scorer(pipe, data)

        assert "The returned score values are not homogeneous." in str(e)

    def test_inconsistent_keys(self):
        return_vals = cycle([{"val1": 3, "val2": 3}, {"val1": 3, "val3": 3}])

        with pytest.raises(ValidationError) as e:
            scorer = Scorer(lambda x, y: next(return_vals))
            pipe = DummyOptimizablePipeline()
            data = DummyDataset()
            _ = scorer(pipe, data)

        assert "same keys for each datapoint." in str(e)
        assert "missing the key 'val2'" in str(e)
        assert "are: ('val1', 'val2')" in str(e)

    def test_score_func_raises_exception(self):
        """Score-function exceptions keep datapoint context on the original error."""

        def score_func(_pipeline, _data_point):
            raise RuntimeError("test")

        scorer = Scorer(score_func)
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        with pytest.raises(
            ScorerFailedError,
            match=re.escape("Scorer failed while scoring datapoint 0 (DummyDatasetGroupLabel(value=0))."),
        ) as e:
            scorer(pipe, data)

        assert isinstance(e.value.__cause__, RuntimeError)
        assert e.value.__cause__.__notes__ == [
            "Context: datapoint: index=0, group_label=DummyDatasetGroupLabel(value=0)"
        ]

    def test_group_label_error_is_wrapped_without_reading_the_label_again(self):
        """A failing context value cannot mask the scorer's public wrapper error."""

        class BrokenGroupLabelDataset(DummyDataset):
            @property
            def group_label(self):
                raise RuntimeError("group label failed")

        scorer = Scorer(lambda _pipeline, _data_point: 1)

        with pytest.raises(
            ScorerFailedError, match=re.escape("Scorer failed while scoring datapoint 0 (<unavailable>).")
        ) as error:
            scorer(DummyOptimizablePipeline(), BrokenGroupLabelDataset()[0])

        assert isinstance(error.value.__cause__, RuntimeError)
        assert str(error.value.__cause__) == "group label failed"

    def test_unrenderable_group_label_cannot_mask_a_scoring_error(self):
        """Wrapper diagnostics tolerate labels whose string conversion fails."""

        class BrokenRenderLabel:
            def __str__(self):
                raise RuntimeError("label str failed")

            def __repr__(self):
                raise RuntimeError("label repr failed")

        class BrokenRenderLabelDataset(DummyDataset):
            @property
            def group_label(self):
                return BrokenRenderLabel()

        def score_func(_pipeline, _data_point):
            raise RuntimeError("score failed")

        with pytest.raises(
            ScorerFailedError,
            match=re.escape("Scorer failed while scoring datapoint 0 (<unrenderable BrokenRenderLabel>)."),
        ) as error:
            Scorer(score_func)(DummyOptimizablePipeline(), BrokenRenderLabelDataset()[0])

        assert isinstance(error.value.__cause__, RuntimeError)
        assert str(error.value.__cause__) == "score failed"

    def test_group_label_is_not_rendered_during_successful_scoring(self):
        """Successful datapoints do not invoke diagnostic label rendering."""
        render_calls = []

        class LabelThatMustNotBeRendered:
            def __str__(self):
                render_calls.append("str")
                return "label"

        class UnrenderedLabelDataset(DummyDataset):
            @property
            def group_label(self):
                return LabelThatMustNotBeRendered()

        aggregated, raw = Scorer(lambda _pipeline, _data_point: 1)(
            DummyOptimizablePipeline(), UnrenderedLabelDataset()[0]
        )

        assert aggregated == 1
        assert raw == [1]
        assert render_calls == []

    def test_score_func_warning_contains_datapoint_context(self):
        """Score-function warnings include the active datapoint context."""

        def score_func(_pipeline, _data_point):
            warnings.warn("scorer warning", UserWarning, stacklevel=1)
            return 1

        scorer = Scorer(score_func)
        pipe = DummyOptimizablePipeline()

        with pytest.warns(
            UserWarning,
            match=re.escape("[datapoint: index=0, group_label=DummyDatasetGroupLabel(value=0)] scorer warning"),
        ):
            scorer(pipe, DummyDataset()[0])


def _dummy_func(x):
    return x


def _dummy_func_2(x):
    return x


class TestScorerUtils:
    @pytest.mark.parametrize(
        ("scoring", "expected"),
        [
            (_dummy_func, Scorer(_dummy_func)),
            (Scorer(_dummy_func_2), Scorer(_dummy_func_2)),
        ],
    )
    def test_validate_scorer(self, scoring, expected):
        DummyOptimizablePipeline()
        out = _validate_scorer(scoring)
        assert isinstance(out, type(expected))
        assert out.score_func == expected.score_func

    def test_score_not_implemented(self):
        with pytest.raises(ValueError):
            _validate_scorer(None)

    def test_invalid_input(self):
        DummyOptimizablePipeline()
        with pytest.raises(ValueError) as e:
            _validate_scorer("something invalid")

        assert "A valid scorer must either be a instance of" in str(e)


class TestCustomAggregator:
    class MultiAgg(Aggregator):
        def aggregate(self, /, values: Sequence[float], **_) -> dict[str, float]:
            return {"mean": float(np.mean(values)), "std": float(np.std(values))}

    multi_agg = MultiAgg()

    @pytest.mark.parametrize(
        ("score_type", "scorefunc"), [("single", lambda x, y: 3), ("multi", lambda x, y: {"value": 3})]
    )
    def test_multi_agg(self, score_type, scorefunc):
        scorer = Scorer(scorefunc, default_aggregator=self.multi_agg)
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        agg, single = scorer(pipe, data)
        assert isinstance(agg, dict)
        if score_type == "multi":
            assert "value__mean" in agg
            assert "value__std" in agg
        else:
            assert "mean" in agg
            assert "std" in agg

    class DummyAgg(Aggregator):
        @classmethod
        def aggregate(cls, /, values: Sequence[float], **_) -> float:
            return 0

    dummy_agg = DummyAgg()

    @pytest.mark.parametrize(
        "scorer_return", [1, {"val": 1}, {"val": 1, "val2": 2}, {"val": 1, "val2": 2, "val3": no_agg(None)}]
    )
    @mock.patch("tests.test_pipelines.test_scorer.TestCustomAggregator.DummyAgg.aggregate", return_value=1)
    def test_default_agg_method(self, mock_aggregate, scorer_return):
        scorer = Scorer(lambda x, y: scorer_return, default_aggregator=self.dummy_agg)
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        _ = scorer(pipe, data)

        expected_called = (
            len([s for s in scorer_return.values() if not isinstance(s, type(no_agg(None)))])
            if isinstance(scorer_return, dict)
            else 1
        )

        assert mock_aggregate.call_count == expected_called

    @pytest.mark.parametrize(
        ("scorer_return", "expected_val"),
        [
            (1, 0),
            ({"val": 1}, 0),
            ({"val": 1, "val2": 2}, 0),
            ({"val": 1, "val2": 2, "val3": no_agg(None)}, 0),
            (dummy_agg(1), 1),
            ({"val": dummy_agg(1)}, 1),
            ({"val": dummy_agg(1), "val2": dummy_agg(2)}, 2),
            ({"val": dummy_agg(1), "val2": 2, "val3": no_agg(3)}, 1),
        ],
    )
    @mock.patch("tests.test_pipelines.test_scorer.TestCustomAggregator.DummyAgg.aggregate", return_value=1)
    def test_selective_agg(self, mock_aggregate, scorer_return, expected_val):
        scorer = Scorer(lambda x, y: scorer_return)
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        _ = scorer(pipe, data)
        assert mock_aggregate.call_count == expected_val

    def test_inconsistent_return_single(self):
        return_vals = cycle([self.dummy_agg(1), 3])

        with pytest.raises(ValidationError) as e:
            scorer = Scorer(lambda x, y: next(return_vals))
            pipe = DummyOptimizablePipeline()
            data = DummyDataset()
            _ = scorer(pipe, data)

        assert "Encountered multiple types of aggregators" in str(e)

    def test_inconsistent_return_multi(self):
        return_vals = cycle(
            [{"val1": self.dummy_agg(1), "val2": 3}, {"val1": self.dummy_agg(1), "val2": self.dummy_agg(5)}]
        )

        with pytest.raises(ValidationError) as e:
            scorer = Scorer(lambda x, y: next(return_vals))
            pipe = DummyOptimizablePipeline()
            data = DummyDataset()
            _ = scorer(pipe, data)

        assert "val2" in str(e)

    def test_no_agg_single_raises(self):
        with pytest.raises(ValidationError) as e:
            scorer = Scorer(lambda x, y: no_agg(None))
            pipe = DummyOptimizablePipeline()
            data = DummyDataset()
            _ = scorer(pipe, data)

        assert "Scorer returned a `no_agg` aggregator. " in str(e)

    @pytest.mark.parametrize("n_jobs", [1, 2])
    def test_score_return_val_multi_score_no_agg(self, n_jobs):
        def multi_score_func(pipeline, data_point):
            return {"score_1": data_point.group_labels[0], "no_agg_score": no_agg(str(data_point.group_labels))}

        scorer = Scorer(multi_score_func, n_jobs=n_jobs)
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        agg, single = scorer(pipe, data)
        assert isinstance(single, dict)
        for k, v in single.items():
            assert len(v) == len(data)
            # Our Dummy scorer, returns the groupname of the dataset as string in the no-agg case
            if k == "no_agg_score":
                assert all(np.array(v) == [str(d.group_labels) for d in data])
            else:
                assert all(np.array(v) == data.group_labels)
        assert isinstance(agg, dict)
        assert "score_1" in agg
        assert "no_agg_score" not in agg
        assert agg["score_1"] == np.mean(data.group_labels)

    class InvalidMultiAgg(Aggregator):
        @classmethod
        def aggregate(cls, **_):
            return {"val": "invalid"}

    class InvalidSingleAgg(Aggregator):
        @classmethod
        def aggregate(cls, **_):
            return "invalid"

    @pytest.mark.parametrize("score_func", [lambda x, y: 1, lambda x, y: {"val": 1}])
    @pytest.mark.parametrize("aggregator", [InvalidMultiAgg(), InvalidSingleAgg()])
    def test_invalid_aggregator_return_type(self, aggregator, score_func):
        scorer = Scorer(score_func, default_aggregator=aggregator)
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        with pytest.raises(ValidationError) as e:
            _ = scorer(pipe, data)
        assert "number" in str(e)

    class _TestAgg1(Aggregator):
        @classmethod
        def aggregate(cls, **_):
            return 1

    class _TestAgg2(Aggregator):
        @classmethod
        def aggregate(cls, **_):
            return 2

    def test_all_aggregators_called_correctly(self):
        def score_func(p, d):
            return {
                "agg1": self._TestAgg1()(None),
                "agg2": self._TestAgg2()(None),
                "default_agg": 3,
                "no_agg": no_agg(4),
            }

        scorer = Scorer(score_func)
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        agg_score, _ = scorer(pipe, data)

        assert agg_score["agg1"] == 1
        assert agg_score["agg2"] == 2
        assert agg_score["default_agg"] == 3
        assert "no_agg" not in agg_score

    class DatapointAgg(Aggregator):
        @classmethod
        def aggregate(cls, /, values, datapoints):
            return 1

    @pytest.mark.parametrize("score_func_type", ["single", "multi"])
    @mock.patch("tests.test_pipelines.test_scorer.TestCustomAggregator.DatapointAgg.aggregate", return_value=1)
    def test_datapoints_forwarded_to_agg(self, mock_method, score_func_type):
        if score_func_type == "single":

            def score_func(x, y):
                return self.DatapointAgg()(y)

        else:

            def score_func(x, y):
                return {"val": self.DatapointAgg()(y)}

        scorer = Scorer(score_func)
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()
        _ = scorer(pipe, data)
        assert mock_method.call_count == 1
        for v_real, d_real, d_exp in zip(
            mock_method.call_args[1]["values"], mock_method.call_args[1]["datapoints"], data, strict=True
        ):
            assert_frame_equal(d_real.index, d_exp.index)
            assert_frame_equal(v_real.index, d_exp.index)

    @pytest.mark.parametrize("n_jobs", [1, 2])
    def test_single_value_callback_called_correctly(self, n_jobs):
        """This tests that the callback is called in the main thread and not in the parallel threads."""

        def score_func(x, y):
            return y.group_label.value

        thread_local_step = []
        thread_local_scores = []

        def callback(step, scores, **_):
            thread_local_step.append(step)
            thread_local_scores.append(scores[-1])

        scorer = Scorer(score_func, n_jobs=n_jobs, single_score_callback=callback)
        pipe = DummyOptimizablePipeline()
        data = DummyDataset()

        _ = scorer(pipe, data)

        assert thread_local_step == list(range(len(data)))
        assert thread_local_scores == [d.group_label.value for d in data]


# We need to define the face scores func here, to make sure they are pickalable for multi-scoring and hashing
def _return_1(x):
    return 1


def _return_2(x):
    return 2


def _return_3(x):
    return 3


def _return_4(x):
    return 4


def _return_5(x):
    return 5


class TestWeirdScoringStuff:
    class DummyPipeline(Pipeline):
        def __init__(self, values):
            self.values = values

        def get_value(self, dp):
            return self.values[dp.group_label[0]]

    # This needs to be static to be pickable
    _funcs = [_return_1, _return_2, _return_3, _return_4, _return_5]

    def test_different_config_considered_different(self):
        def score_func(pipeline, data_point):
            return FloatAggregator(self._funcs[pipeline.get_value(data_point)])(1)

        scorer = Scorer(score_func)

        with pytest.raises(ValidationError) as e:
            _ = scorer(self.DummyPipeline(list(range(5))), DummyDataset())

        assert "Based on the first value encountered" in str(e)

    def test_same_config_considered_same(self):
        def score_func(pipeline, data_point):
            return FloatAggregator(self._funcs[3], return_raw_scores=False)(1)

        scorer = Scorer(score_func)

        agg_val, _ = scorer(self.DummyPipeline(list(range(5))), DummyDataset())

        assert agg_val == 4

    def test_with_multiprocessing(self):
        def score_func(pipeline, data_point):
            return FloatAggregator(self._funcs[3], return_raw_scores=False)(1)

        scorer = Scorer(score_func, n_jobs=2)

        agg_val, _ = scorer(self.DummyPipeline(list(range(5))), DummyDataset())

        assert agg_val == 4

    def test_respects_joblib_parallel_config_n_jobs(self):
        from unittest.mock import patch

        import joblib
        from sklearn.model_selection import ParameterGrid

        from tpcp.optimize import GridSearch
        from tpcp.parallel import Parallel as TpcpParallel

        def score_func(pipeline, data_point):
            return float(pipeline.get_value(data_point))

        scorer = Scorer(score_func, n_jobs=None)
        pipe = self.DummyPipeline(list(range(5)))
        ds = DummyDataset()

        with joblib.parallel_config(n_jobs=2, backend="threading"):
            with patch("tpcp.validate._scorer.Parallel", wraps=TpcpParallel) as spy_parallel:
                agg_val, _ = scorer(pipe, ds)
            assert spy_parallel.call_count == 1
            assert agg_val == 2.0

            gs = GridSearch(
                pipe,
                ParameterGrid({"values": [list(range(5)), list(range(1, 6))]}),
                scoring=scorer,
                n_jobs=None,
                progress_bar=False,
            )
            with patch("tpcp.optimize._optimize.Parallel", wraps=TpcpParallel) as spy_gs_parallel:
                gs.optimize(ds)
            assert spy_gs_parallel.call_count == 1
            assert gs.best_score_ == 3.0

    def test_serial_scorer_does_not_retain_scored_datapoints_or_leak_config(self):
        import weakref

        from tpcp._config import get_config, set_config

        seen_refs: list[weakref.ref] = []

        def score_func(pipeline, data_point):
            assert get_config()["runtime_safety_checks"] is True
            seen_refs.append(weakref.ref(data_point))
            set_config(runtime_safety_checks=False)
            return float(pipeline.get_value(data_point))

        assert get_config()["runtime_safety_checks"] is True
        scorer = Scorer(score_func, n_jobs=1)
        agg_val, _ = scorer(self.DummyPipeline(list(range(5))), DummyDataset())
        assert agg_val == 2.0
        assert get_config()["runtime_safety_checks"] is True
        # Earlier scored datapoints are released once scoring finishes rather than retained in a list
        assert all(ref() is None for ref in seen_refs)

    def test_scorer_and_validate_use_reset_respecting_runtime_safety_checks(self):
        from tpcp import Algorithm, config_context
        from tpcp.validate import no_agg, validate

        class UncopyableModel:
            def __deepcopy__(self, memo):
                raise AssertionError("deepcopy must not be called when runtime_safety_checks=False")

        class InnerAlgo(Algorithm):
            _action_methods = "detect"

            def __init__(self, model):
                self.model = model

            def detect(self, x):
                self.val_ = x
                return self

        class ResetPipeline(Pipeline):
            def __init__(self, algo):
                self.algo = algo

            def run(self, datapoint):
                algo = self.algo.reset()
                algo.detect(int(datapoint.index["value"].iloc[0]))
                self.out_ = algo.val_
                self.stray = "should_be_dropped"
                return self

        model = UncopyableModel()
        pipe = ResetPipeline(InnerAlgo(model))
        ds = DummyDataset()

        def score_func(p, d):
            assert not hasattr(p, "out_")
            assert not hasattr(p, "stray")
            assert p.algo.model is model
            p.safe_run(d)
            return {"val": float(p.out_), "pipe": no_agg(p)}

        with config_context(runtime_safety_checks=False):
            agg_scores, single_scores = Scorer(score_func)(pipe, ds)
            assert agg_scores["val"] == 2.0
            # Returned pipes via no_agg remain distinct instances with their own results
            returned_pipes = single_scores["pipe"]
            assert [p.out_ for p in returned_pipes] == [0, 1, 2, 3, 4]
            assert len({id(p) for p in returned_pipes}) == 5

            val_res = validate(pipe, ds, scoring=score_func, progress_bar=False)
            assert val_res["agg__val"] == 2.0

        # With runtime_safety_checks=True (default), Scorer still deep-clones the model
        with pytest.raises(ScorerFailedError) as exc_info:
            Scorer(score_func)(pipe, ds)
        assert isinstance(exc_info.value.__cause__, AssertionError)

    @pytest.mark.parametrize("runtime_safety_checks", [True, False])
    def test_pipeline_with_reset_param_or_custom_reset_method_works(self, runtime_safety_checks):
        from sklearn.model_selection import ParameterGrid

        from tpcp import config_context
        from tpcp.optimize import GridSearch
        from tpcp.validate import validate

        class PipelineWithResetParam(Pipeline):
            def __init__(self, reset=True, scale=1.0):
                self.reset = reset
                self.scale = scale

            def run(self, datapoint):
                self.val_ = float(datapoint.index["value"].iloc[0]) * self.scale + (1.0 if self.reset else 0.0)
                return self

        class PipelineWithCustomResetMethod(Pipeline):
            def __init__(self, scale=1.0):
                self.scale = scale

            def reset(self):
                raise AssertionError("custom user reset() must not be invoked by TPCP internals")

            def run(self, datapoint):
                self.val_ = float(datapoint.index["value"].iloc[0]) * self.scale
                return self

        ds = DummyDataset()
        with config_context(runtime_safety_checks=runtime_safety_checks):
            p_param = PipelineWithResetParam(reset=True, scale=2.0)
            assert validate(p_param, ds, scoring=lambda p, d: p.safe_run(d).val_, progress_bar=False)["agg__score"] == [
                5.0
            ]
            gs = GridSearch(
                p_param,
                ParameterGrid({"scale": [1.0, 2.0]}),
                scoring=lambda p, d: p.safe_run(d).val_,
                return_optimized=False,
                progress_bar=False,
            ).optimize(ds)
            assert gs.gs_results_["agg__score"].tolist() == [3.0, 5.0]

            p_method = PipelineWithCustomResetMethod(scale=2.0)
            assert validate(p_method, ds, scoring=lambda p, d: p.safe_run(d).val_, progress_bar=False)[
                "agg__score"
            ] == [4.0]
