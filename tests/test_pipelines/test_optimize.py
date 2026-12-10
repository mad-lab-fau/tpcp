import warnings
from tempfile import TemporaryDirectory
from typing import ClassVar, Union
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid, PredefinedSplit

from tests.conftest import warns_or_none
from tests.test_pipelines.conftest import (
    DummyDataset,
    DummyOptimizablePipeline,
    DummyOptimizablePipelineWithInfo,
    DummyPipeline,
    MutableCustomClass,
    MutableParaPipeline,
    create_dummy_multi_score_func,
    create_dummy_score_func,
    dummy_multi_score_func,
    dummy_single_score_func,
)
from tests.test_safe_decorator import DummyOptimizablePipelineUnsafe
from tpcp import NOTHING, HyperParameter, OptimizableParameter, OptimizablePipeline, Pipeline, clone, make_optimize_safe
from tpcp._optimize import BaseOptimize
from tpcp._utils._score import _optimize_and_score
from tpcp.exceptions import OptimizationError, PotentialUserErrorWarning, TestError
from tpcp.optimize import DummyOptimize, GridSearch, GridSearchCV, Optimize
from tpcp.testing import TestAlgorithmMixin
from tpcp.validate import Aggregator, Scorer


class CountingOptimizablePipeline(DummyOptimizablePipeline):
    optimize_calls: ClassVar[int] = 0

    def self_optimize(self, dataset, **kwargs):
        type(self).optimize_calls += 1
        self.optimized = self.para_2
        return self


class NestedOptimizablePipeline(OptimizablePipeline):
    algorithm: OptimizableParameter[OptimizablePipeline]

    def __init__(self, algorithm):
        self.algorithm = algorithm

    def self_optimize(self, dataset, **kwargs):
        self.algorithm.self_optimize(dataset, **kwargs)
        return self


class OverrideNestedAnnotationPipeline(NestedOptimizablePipeline):
    algorithm__para_1: HyperParameter[int]


class OverrideNestedSubtreePipeline(NestedOptimizablePipeline):
    algorithm__algorithm: HyperParameter[OptimizablePipeline]


class ReplacementOptimizablePipeline(DummyOptimizablePipeline):
    para_1: HyperParameter[int]

    def self_optimize(self, dataset, **kwargs):
        self.optimized = self.para_1 + self.para_2
        return self


class CompositeOptimizablePipeline(OptimizablePipeline):
    _composite_params = ("algorithms",)
    algorithms: OptimizableParameter[list]

    def __init__(self, algorithms):
        self.algorithms = algorithms

    def self_optimize(self, dataset, **kwargs):
        for _, algorithm in self.algorithms:
            algorithm.self_optimize(dataset, **kwargs)
        return self


class TrainingFromConfigPipeline(OptimizablePipeline):
    algorithm: HyperParameter[OptimizablePipeline]
    fitted: OptimizableParameter[int]

    def __init__(self, algorithm, fitted=0):
        self.algorithm = algorithm
        self.fitted = fitted

    def self_optimize(self, dataset, **kwargs):
        self.fitted = self.algorithm.para_1
        return self


class TestMetaFunctionalityGridSearch(TestAlgorithmMixin):
    __test__ = True
    ALGORITHM_CLASS = GridSearch
    ONLY_DEFAULT_PARAMS = False

    @pytest.fixture
    def after_action_instance(self) -> GridSearch:
        gs = GridSearch(DummyOptimizablePipeline(), ParameterGrid({"para_1": [1]}), scoring=dummy_single_score_func)
        gs.optimize(DummyDataset())
        return gs


class TestMetaFunctionalityGridSearchCV(TestAlgorithmMixin):
    __test__ = True
    ALGORITHM_CLASS = GridSearchCV
    ONLY_DEFAULT_PARAMS = False

    @pytest.fixture
    def after_action_instance(self) -> GridSearchCV:
        gs = GridSearchCV(
            DummyOptimizablePipelineWithInfo(), ParameterGrid({"para_1": [1]}), cv=2, scoring=dummy_single_score_func
        )
        gs.optimize(DummyDataset())
        return gs

    def test_empty_init(self):
        pytest.skip()


class CustomErrorPipeline(Pipeline):
    def __init__(self, para=None, error_para=NOTHING):
        self.para = para
        self.error_para = error_para

    def run(self, dataset):
        condition = self.error_para == self.para
        if condition:
            raise ValueError("This is an error")
        return self


class OptimizableCustomErrorPipeline(OptimizablePipeline):
    optimized: OptimizableParameter[bool]

    def __init__(self, para=None, error_para=NOTHING, error_fold=NOTHING, optimized=False):
        self.para = para
        self.error_para = error_para
        self.error_fold = error_fold
        self.optimized = optimized

    def self_optimize(self, dataset, **kwargs):
        condition = ((self.error_fold,) not in dataset.group_labels) and (self.error_para == self.para)
        if condition:
            raise ValueError("This is an error")
        self.optimized = True
        return self

    def run(self, dataset):
        return self


class TestMetaFunctionalityOptimize(TestAlgorithmMixin):
    __test__ = True
    ALGORITHM_CLASS = Optimize
    ONLY_DEFAULT_PARAMS = False

    @pytest.fixture
    def after_action_instance(self) -> Optimize:
        gs = self.ALGORITHM_CLASS(DummyOptimizablePipelineWithInfo())
        gs.optimize(DummyDataset())
        return gs

    def test_empty_init(self):
        pytest.skip()


class TestMetaFunctionalityDummyOptimize(TestAlgorithmMixin):
    __test__ = True
    ALGORITHM_CLASS = DummyOptimize
    ONLY_DEFAULT_PARAMS = False

    @pytest.fixture
    def after_action_instance(self) -> DummyOptimize:
        gs = self.ALGORITHM_CLASS(DummyPipeline())
        gs.optimize(DummyDataset())
        return gs

    def test_empty_init(self):
        pytest.skip()


class TestGridSearchCommon:
    optimizer: Union[GridSearch, GridSearchCV]

    @pytest.fixture(
        autouse=True,
        ids=["GridSearch", "GridSearchCV"],
        params=(
            GridSearch(DummyOptimizablePipeline(), parameter_grid=ParameterGrid({"para_1": [1, 2]}), scoring=NOTHING),
            GridSearchCV(DummyOptimizablePipeline(), ParameterGrid({"para_1": [1, 2]}), cv=2, scoring=NOTHING),
        ),
    )
    def gridsearch(self, request):
        self.optimizer = request.param.clone()

    @pytest.mark.parametrize("return_optimized", [True, False, "some_str", "score", "-score"])
    def test_return_optimized_single(self, return_optimized):
        gs = self.optimizer
        gs.set_params(
            return_optimized=return_optimized,
            parameter_grid=ParameterGrid({"para_1": [1, 2]}),
            scoring=create_dummy_score_func("para_1"),
        )
        warning = None
        if isinstance(return_optimized, str) and not return_optimized.endswith("score"):
            warning = UserWarning

        with warns_or_none(warning) as w:
            gs.optimize(DummyDataset())

        if isinstance(return_optimized, str) and not return_optimized.endswith("score"):
            assert "return_optimize" in str(w[0])
        else:
            assert len(w) == 0

        if return_optimized == "-score":
            assert gs.best_params_ == {"para_1": 1}
            assert gs.best_index_ == 0
            assert gs.best_score_ == 1
            assert isinstance(gs.optimized_pipeline_, DummyOptimizablePipeline)
            assert gs.optimized_pipeline_.para_1 == gs.best_params_["para_1"]
        elif return_optimized:  # True or str
            assert gs.best_params_ == {"para_1": 2}
            assert gs.best_index_ == 1
            assert gs.best_score_ == 2
            assert isinstance(gs.optimized_pipeline_, DummyOptimizablePipeline)
            assert gs.optimized_pipeline_.para_1 == gs.best_params_["para_1"]
        else:
            assert not hasattr(gs, "best_params_")
            assert not hasattr(gs, "best_index_")
            assert not hasattr(gs, "best_score_")
            assert not hasattr(gs, "optimized_pipeline_")

    @pytest.mark.parametrize("return_optimized", [False, "score_1", "score_2"])
    def test_return_optimized_multi(self, return_optimized):
        gs = self.optimizer
        gs.set_params(
            return_optimized=return_optimized,
            parameter_grid=ParameterGrid({"para_1": [1, 2], "para_2": [4, 3]}),
            scoring=create_dummy_multi_score_func(("para_1", "para_2")),
        )
        gs.optimize(DummyDataset())

        if return_optimized in ("score_1", "score_2"):
            assert (
                gs.best_params_
                == {"score_1": {"para_1": 2, "para_2": 4}, "score_2": {"para_1": 1, "para_2": 4}}[return_optimized]
            )
            assert gs.best_index_ == {"score_1": 2, "score_2": 0}[return_optimized]
            assert gs.best_score_ == {"score_1": 2, "score_2": 4}[return_optimized]
            assert isinstance(gs.optimized_pipeline_, DummyOptimizablePipeline)
            assert gs.optimized_pipeline_.para_1 == gs.best_params_["para_1"]
        else:
            assert not hasattr(gs, "best_params_")
            assert not hasattr(gs, "best_index_")
            assert not hasattr(gs, "best_score_")
            assert not hasattr(gs, "optimized_pipeline_")

    @pytest.mark.parametrize("return_optimized", [True, "some_str"])
    def test_return_optimized_multi_exception(self, return_optimized):
        gs = self.optimizer
        gs.set_params(
            return_optimized=return_optimized,
            parameter_grid=ParameterGrid({"para_1": [1, 2]}),
            scoring=dummy_multi_score_func,
        )

        with pytest.raises(ValueError):
            gs.optimize(DummyDataset())

    @pytest.mark.parametrize("best_value", [1, 2])
    def test_rank(self, best_value):
        def dummy_best_scorer(best):
            def scoring(pipe, ds):
                if pipe.para_1 == best:
                    return 1
                return 0

            return scoring

        paras = [1, 2]
        gs = self.optimizer
        gs.set_params(
            parameter_grid=ParameterGrid({"para_1": paras}),
            scoring=dummy_best_scorer(best_value),
            return_optimized=True,
        )
        gs.optimize(DummyDataset())

        assert gs.best_score_ == 1
        assert gs.best_index_ == paras.index(best_value)
        assert gs.best_params_ == {"para_1": best_value}
        expected_ranking = [2, 2]
        expected_ranking[paras.index(best_value)] = 1
        if isinstance(self.optimizer, GridSearch):
            results = gs.gs_results_["rank__agg__score"]
        else:
            results = gs.cv_results_["rank__test__agg__score"]
        assert list(results) == expected_ranking


class TestGridSearch:
    def test_single_score(self):
        gs = GridSearch(DummyOptimizablePipeline(), ParameterGrid({"para_1": [1, 2]}), scoring=dummy_single_score_func)
        gs.optimize(DummyDataset())
        results = gs.gs_results_
        results_df = pd.DataFrame(results)

        assert len(results_df) == 2  # Parameters
        assert all(
            s in results
            for s in ["data_labels", "agg__score", "rank__agg__score", "single__score", "params", "param__para_1"]
        )
        assert all(len(v) == 5 for v in results_df["single__score"])  # 5 data points
        assert all(len(v) == 5 for v in results_df["data_labels"])  # 5 data points
        assert list(results["param__para_1"]) == [1, 2]
        assert list(results["params"]) == [{"para_1": 1}, {"para_1": 2}]
        # In this case the dummy scorer returns the same mean value (2) for each para.
        # Therefore, the ranking should be the same.
        assert list(results["rank__agg__score"]) == [1, 1]
        assert list(results["agg__score"]) == [2, 2]

        assert gs.multimetric_ is False

    def test_multi_score(self):
        gs = GridSearch(
            DummyOptimizablePipeline(),
            ParameterGrid({"para_1": [1, 2]}),
            scoring=dummy_multi_score_func,
            return_optimized=False,
        )
        gs.optimize(DummyDataset())
        results = gs.gs_results_
        results_df = pd.DataFrame(results)

        assert len(results_df) == 2  # Parameters
        assert all(
            s in results
            for s in [
                "data_labels",
                "agg__score_1",
                "rank__agg__score_1",
                "single__score_1",
                "agg__score_2",
                "rank__agg__score_2",
                "single__score_2",
                "params",
                "param__para_1",
            ]
        )
        assert all(len(v) == 5 for c in ["single__score_1", "single__score_2"] for v in results_df[c])  # 5 data points
        assert all(len(v) == 5 for v in results_df["data_labels"])  # 5 data points
        assert list(results["param__para_1"]) == [1, 2]
        assert list(results["params"]) == [{"para_1": 1}, {"para_1": 2}]
        # In this case the dummy scorer returns the same mean value (2) for each para.
        # Therefore, the ranking should be the same.
        assert list(results["rank__agg__score_1"]) == [1, 1]
        assert list(results["rank__agg__score_2"]) == [1, 1]
        assert list(results["agg__score_1"]) == [2, 2]
        assert list(results["agg__score_2"]) == [3, 3]

        assert gs.multimetric_ is True

    @pytest.mark.parametrize("return_raw_scores", [False, True])
    def test_with_custom_aggregator(self, return_raw_scores):
        # This aggregator returns values with new names
        class Agg(Aggregator):
            @classmethod
            def aggregate(cls, /, values, datapoints):
                return {"new_score_name": np.mean(values)}

        agg = Agg(return_raw_scores=return_raw_scores)

        def scoring(pipeline, data_point):
            return {
                "score_1": data_point.group_labels[0][0],
                "score_2": data_point.group_labels[0][0] + 1,
                "custom_agg": agg(data_point.group_labels[0][0]),
            }

        gs = GridSearch(
            DummyPipeline(),
            ParameterGrid({"para_1": [1, 2]}),
            scoring=scoring,
            return_optimized=False,
        )
        gs.optimize(DummyDataset())
        results = gs.gs_results_
        results_df = pd.DataFrame(results)

        # We don't expect an aggregated value with the name of the aggregator, as it returned a dict
        assert "agg__custom_agg" not in results_df.columns

        # But we expect an agg value with the nested name
        assert "agg__custom_agg__new_score_name" in results_df.columns
        assert "rank__agg__custom_agg__new_score_name" in results_df.columns

        # If we have the raw values depends on the settings of the aggregator
        assert ("single__custom_agg" in results_df.columns) == return_raw_scores

        # Wo don't expect a non-aggreagted version with the name of the final agg value
        assert "single__custom_agg__new_score_name" not in results_df.columns

    @pytest.mark.parametrize("error_para", [1, 2])
    def test_custom_error_message(self, error_para):
        def simple_scorer(pipeline, data_point):
            pipeline.run(data_point)
            return data_point.group_labels[0][0]

        gs = GridSearch(
            CustomErrorPipeline(error_para=error_para), ParameterGrid({"para": [1, 2]}), scoring=simple_scorer
        )

        with pytest.raises(TestError, match="Testing failed") as e:
            gs.optimize(DummyDataset())

        assert str(e.value) == "Testing failed."
        assert e.value.__notes__[0].startswith("Context: score:")
        assert e.value.__notes__[1] == (
            f"Context: parameter_candidate: i={error_para - 1}, parameters={{'para': {error_para}}}"
        )


class TestGridSearchCV:
    def test_final_optimization_info_cleared_on_repeat(self):
        search = GridSearchCV(
            DummyOptimizablePipelineWithInfo(),
            ParameterGrid({"para_1": [1]}),
            scoring=dummy_single_score_func,
            cv=2,
            progress_bar=False,
        ).optimize(DummyDataset())
        assert search.optimization_info_ == "info"

        search.set_params(optimize_with_info=False)
        search.optimize(DummyDataset())
        assert not hasattr(search, "optimization_info_")

    @pytest.mark.parametrize(
        ("return_optimized", "optimize_with_info"),
        [(True, True), (True, False), (False, True)],
    )
    def test_final_optimization_info(self, return_optimized, optimize_with_info):
        search = GridSearchCV(
            DummyOptimizablePipelineWithInfo(),
            ParameterGrid({"para_1": [1]}),
            scoring=dummy_single_score_func,
            cv=2,
            return_optimized=return_optimized,
            optimize_with_info=optimize_with_info,
            progress_bar=False,
        ).optimize(DummyDataset())

        if return_optimized and optimize_with_info:
            assert search.optimization_info_ == "info"
        else:
            assert not hasattr(search, "optimization_info_")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"n_jobs": 5, "verbose": 1, "pre_dispatch": 5, "progress_bar": False},
            {"n_jobs": 2, "progress_bar": False},
        ],
    )
    def test_single_score(self, kwargs):
        """Test scoring when only a single performance parameter."""
        # Fixed cv iterator
        cv = PredefinedSplit(test_fold=[0, 0, 1, 1, 1])  # Test Fold 0 has len==2 and 1 has len == 3
        ds = DummyDataset()
        gs = GridSearchCV(
            DummyOptimizablePipeline(),
            ParameterGrid({"para_1": [1, 2]}),
            scoring=dummy_single_score_func,
            cv=cv,
            **kwargs,
        )
        gs.optimize(ds)
        results = gs.cv_results_
        results_df = pd.DataFrame(results)

        assert len(results_df) == 2  # Parameters
        assert set(results_df.columns) == {
            "mean__debug__optimize_time",
            "std__debug__optimize_time",
            "mean__debug__score_time",
            "std__debug__score_time",
            "split0__test__data_labels",
            "split0__train__data_labels",
            "split1__test__data_labels",
            "split1__train__data_labels",
            "param__para_1",
            "params",
            "split0__test__agg__score",
            "split1__test__agg__score",
            "mean__test__agg__score",
            "std__test__agg__score",
            "rank__test__agg__score",
            "split0__test__single__score",
            "split1__test__single__score",
        }

        assert all(len(v) == 2 for v in results_df["split0__test__single__score"])
        assert all(len(v) == 2 for v in results_df["split0__test__data_labels"])
        assert all(len(v) == 3 for v in results_df["split1__test__single__score"])
        assert all(len(v) == 3 for v in results_df["split1__test__data_labels"])
        assert list(results["param__para_1"]) == [1, 2]
        assert list(results["params"]) == [{"para_1": 1}, {"para_1": 2}]
        # fold 1 performance datapoints = [0, 1], fold 2 = [2, 3, 4].
        # The dummy scorer returns average of data points.
        # This is independent of the para.
        # Therefore, rank and score identical.
        folds = cv.split(ds)
        assert all(results["split0__test__agg__score"] == np.mean(next(folds)[1]))
        assert all(results["split1__test__agg__score"] == np.mean(next(folds)[1]))
        assert all(
            results["mean__test__agg__score"]
            == np.mean([results["split0__test__agg__score"], results["split1__test__agg__score"]])
        )
        assert all(
            results["std__test__agg__score"]
            == np.std([results["split0__test__agg__score"], results["split1__test__agg__score"]])
        )
        assert all(results["rank__test__agg__score"] == 1)
        assert gs.multimetric_ is False

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"n_jobs": 5, "verbose": 1, "pre_dispatch": 5, "progress_bar": False},
            {"n_jobs": 2, "progress_bar": False},
        ],
    )
    def test_multi_score(self, kwargs):
        """Test scoring when only a multiple performance parameter."""
        # Fixed cv iterator
        cv = PredefinedSplit(test_fold=[0, 0, 1, 1, 1])  # Test Fold 0 has len==2 and 1 has len == 3
        gs = GridSearchCV(
            DummyOptimizablePipeline(),
            ParameterGrid({"para_1": [1, 2]}),
            scoring=dummy_multi_score_func,
            return_optimized=False,
            cv=cv,
            **kwargs,
        )
        gs.optimize(DummyDataset())
        results = gs.cv_results_
        results_df = pd.DataFrame(results)

        assert len(results_df) == 2  # Parameters
        assert set(results.keys()) == {
            "mean__debug__optimize_time",
            "std__debug__optimize_time",
            "mean__debug__score_time",
            "std__debug__score_time",
            "split0__test__data_labels",
            "split0__train__data_labels",
            "split1__test__data_labels",
            "split1__train__data_labels",
            "param__para_1",
            "params",
            "split0__test__agg__score_1",
            "split1__test__agg__score_1",
            "mean__test__agg__score_1",
            "std__test__agg__score_1",
            "rank__test__agg__score_1",
            "split0__test__single__score_1",
            "split1__test__single__score_1",
            "split0__test__agg__score_2",
            "split1__test__agg__score_2",
            "mean__test__agg__score_2",
            "std__test__agg__score_2",
            "rank__test__agg__score_2",
            "split0__test__single__score_2",
            "split1__test__single__score_2",
        }

        assert all(
            len(v) == 2
            for c in ["split0__test__single__score_2", "split0__test__single__score_1"]
            for v in results_df[c]
        )
        assert all(
            len(v) == 3
            for c in ["split1__test__single__score_2", "split1__test__single__score_1"]
            for v in results_df[c]
        )
        assert all(len(v) == 2 for v in results_df["split0__test__data_labels"])
        assert all(len(v) == 3 for v in results_df["split1__test__data_labels"])
        assert list(results["param__para_1"]) == [1, 2]
        assert list(results["params"]) == [{"para_1": 1}, {"para_1": 2}]
        # In this case the dummy scorer returns the same mean value (2) for each para.
        # Therefore, the ranking should be the same.
        assert list(results["rank__test__agg__score_1"]) == [1, 1]
        assert list(results["rank__test__agg__score_2"]) == [1, 1]
        folds = list(cv.split(DummyDataset()))
        assert all(results["split0__test__agg__score_1"] == np.mean(folds[0][1]))
        assert all(results["split0__test__agg__score_2"] == np.mean(folds[0][1])) + 1
        assert all(results["split1__test__agg__score_1"] == np.mean(folds[1][1]))
        assert all(results["split1__test__agg__score_2"] == np.mean(folds[1][1])) + 1
        assert all(
            results["mean__test__agg__score_1"]
            == np.mean([results["split0__test__agg__score_1"], results["split1__test__agg__score_1"]])
        )
        assert all(
            results["std__test__agg__score_1"]
            == np.std([results["split0__test__agg__score_1"], results["split1__test__agg__score_1"]])
        )
        assert all(
            results["mean__test__agg__score_2"]
            == np.mean([results["split0__test__agg__score_2"], results["split1__test__agg__score_2"]])
        )
        assert all(
            results["std__test__agg__score_2"]
            == np.std([results["split0__test__agg__score_2"], results["split1__test__agg__score_2"]])
        )

        assert gs.multimetric_ is True

    def test_return_train_values(self):
        # Fixed cv iterator
        cv = PredefinedSplit(test_fold=[0, 0, 1, 1, 1])  # Test Fold 0 has len==2 and 1 has len == 3
        gs = GridSearchCV(
            DummyOptimizablePipeline(),
            ParameterGrid({"para_1": [1, 2]}),
            scoring=dummy_multi_score_func,
            return_optimized=False,
            return_train_score=True,
            cv=cv,
        )
        gs.optimize(DummyDataset())
        results = gs.cv_results_

        assert set(results.keys()).issuperset(
            {
                "split0__train__data_labels",
                "split1__train__data_labels",
                "split0__train__score_1",
                "split1__train__score_1",
                "mean__train__score_1",
                "std__train__score_1",
                "split0__train__single__score_1",
                "split1__train__single__score_1",
                "split0__train__score_2",
                "split1__train__score_2",
                "mean__train__score_2",
                "std__train__score_2",
                "split0__train__single__score_2",
                "split1__train__single__score_2",
            }
        )

    def test_final_optimized_trained_on_all_data(self):
        optimized_pipe = DummyOptimizablePipeline()
        optimized_pipe.optimized = True
        ds = DummyDataset()

        with patch.object(DummyOptimizablePipeline, "self_optimize", return_value=optimized_pipe) as mock:
            mock.__name__ = "self_optimize"
            DummyOptimizablePipeline.self_optimize = make_optimize_safe(DummyOptimizablePipeline.self_optimize)
            GridSearchCV(
                DummyOptimizablePipeline(),
                ParameterGrid({"para_1": [1, 2, 3]}),
                scoring=dummy_single_score_func,
                cv=2,
                return_optimized=True,
            ).optimize(ds)

        assert mock.call_count == 7  # 3 paras * 2 folds + final optimize
        # Final optimize was called with all the data.
        assert len(mock.call_args_list[-1][0][1]) == 5

    def test_train_dataset_transform_is_applied_after_each_split_and_for_final_optimization(self):
        optimized_pipe = DummyOptimizablePipeline(optimized=True)
        dataset = DummyDataset()

        def subsample_for_smoke_test(train_dataset):
            return train_dataset[:1]

        with patch.object(DummyOptimizablePipeline, "self_optimize", return_value=optimized_pipe) as mock:
            mock.__name__ = "self_optimize"
            result = GridSearchCV(
                DummyOptimizablePipeline(),
                ParameterGrid({"para_1": [1, 2]}),
                scoring=dummy_single_score_func,
                cv=2,
                return_optimized=True,
                return_train_score=True,
                train_dataset_transform=subsample_for_smoke_test,
                safe_optimize=False,
            ).optimize(dataset)

        # Two candidates in two folds, followed by optimization of the best candidate on all data.
        assert [len(call.args[0]) for call in mock.call_args_list] == [1, 1, 1, 1, 1]
        assert all(len(labels) == 2 for labels in result.cv_results_["split0__train__data_labels"])
        assert all(len(labels) == 3 for labels in result.cv_results_["split1__train__data_labels"])
        assert len(dataset) == 5

    @pytest.mark.parametrize(("pure_paras", "call_count"), [(False, 6 * 2), (True, 2 * 2), (["para_1"], 2 * 2)])
    def test_pure_parameters(self, pure_paras, call_count):
        optimized_pipe = DummyOptimizablePipeline()
        optimized_pipe.optimized = True
        ds = DummyDataset()

        with patch.object(DummyOptimizablePipeline, "self_optimize", return_value=optimized_pipe) as mock:
            mock.__name__ = "self_optimize"
            DummyOptimizablePipeline.self_optimize = make_optimize_safe(DummyOptimizablePipeline.self_optimize)
            GridSearchCV(
                DummyOptimizablePipeline(),
                ParameterGrid({"para_1": [1, 2, 3], "para_2": [0, 1]}),
                scoring=dummy_single_score_func,
                cv=2,
                return_optimized=False,
                pure_parameters=pure_paras,
            ).optimize(ds)

        assert mock.call_count == call_count

    def test_pure_parameters_cache(self):
        """Test that pure parameter cache is deleted after run."""
        # We just run our test twice. If the cache is not deleted, the second run should fail.
        self.test_pure_parameters(True, 4)
        self.test_pure_parameters(True, 4)

    @pytest.mark.parametrize("depth", [1, 2])
    @pytest.mark.parametrize("pure_parameters", [False, True])
    def test_nested_pure_parameters_reuse_training_and_score_each_candidate(self, depth, pure_parameters):
        CountingOptimizablePipeline.optimize_calls = 0
        pipeline = CountingOptimizablePipeline()
        for _ in range(depth):
            pipeline = NestedOptimizablePipeline(pipeline)
        prefix = "algorithm__" * depth
        grid = ParameterGrid({prefix + "para_1": [1, 2, 3], prefix + "para_2": [1, 2]})
        result = GridSearchCV(
            pipeline,
            grid,
            scoring=Scorer(lambda p, _: p.get_params()[prefix + "para_1"], progress_bar=False),
            cv=2,
            pure_parameters=pure_parameters,
            progress_bar=False,
        ).optimize(DummyDataset())

        # Two training configurations in two folds, followed by the final fit.
        assert CountingOptimizablePipeline.optimize_calls == (5 if pure_parameters else 13)
        assert list(result.cv_results_["mean__test__agg__score"]) == [1, 1, 2, 2, 3, 3]
        assert result.optimized_pipeline_.get_params()[prefix + "para_1"] == 3

    def test_pure_parameters_in_optimizable_composite_field(self):
        CountingOptimizablePipeline.optimize_calls = 0
        result = GridSearchCV(
            CompositeOptimizablePipeline([("detector", CountingOptimizablePipeline())]),
            ParameterGrid({"algorithms__detector__para_1": [1, 2, 3], "algorithms__detector__para_2": [1, 2]}),
            scoring=Scorer(lambda p, _: p.algorithms[0][1].para_1, progress_bar=False),
            cv=2,
            pure_parameters=True,
            progress_bar=False,
        ).optimize(DummyDataset())

        assert CountingOptimizablePipeline.optimize_calls == 5
        assert list(result.cv_results_["mean__test__agg__score"]) == [1, 1, 2, 2, 3, 3]

    def test_containing_pipeline_can_override_nested_pure_annotation(self):
        CountingOptimizablePipeline.optimize_calls = 0
        GridSearchCV(
            OverrideNestedAnnotationPipeline(CountingOptimizablePipeline()),
            ParameterGrid({"algorithm__para_1": [1, 2, 3], "algorithm__para_2": [1, 2]}),
            scoring=Scorer(lambda p, _: p.algorithm.para_1, progress_bar=False),
            cv=2,
            pure_parameters=True,
            progress_bar=False,
        ).optimize(DummyDataset())

        assert CountingOptimizablePipeline.optimize_calls == 13

    def test_pure_annotations_on_non_optimizable_objects_are_not_inferred(self):
        result = GridSearchCV(
            TrainingFromConfigPipeline(DummyOptimizablePipeline()),
            ParameterGrid({"algorithm__para_1": [1, 2, 3]}),
            scoring=Scorer(lambda p, _: p.fitted, progress_bar=False),
            cv=2,
            pure_parameters=True,
            progress_bar=False,
        ).optimize(DummyDataset())

        # This child parameter is pure only for the child's own training, not for its parent.
        assert list(result.cv_results_["mean__test__agg__score"]) == [1, 2, 3]

    def test_containing_pipeline_can_override_nested_subtree_annotations(self):
        CountingOptimizablePipeline.optimize_calls = 0
        GridSearchCV(
            OverrideNestedSubtreePipeline(NestedOptimizablePipeline(CountingOptimizablePipeline())),
            ParameterGrid({"algorithm__algorithm__para_1": [1, 2, 3], "algorithm__algorithm__para_2": [1, 2]}),
            scoring=Scorer(lambda p, _: p.algorithm.algorithm.para_1, progress_bar=False),
            cv=2,
            pure_parameters=True,
            progress_bar=False,
        ).optimize(DummyDataset())

        assert CountingOptimizablePipeline.optimize_calls == 13

    def test_replacing_child_in_grid_does_not_infer_roles_from_original_child(self):
        result = GridSearchCV(
            NestedOptimizablePipeline(CountingOptimizablePipeline()),
            ParameterGrid(
                {
                    "algorithm": [ReplacementOptimizablePipeline(para_1=1, para_2=1)],
                    "algorithm__para_1": [1, 2, 3],
                    "algorithm__para_2": [1, 2],
                }
            ),
            scoring=Scorer(lambda p, _: p.algorithm.optimized, progress_bar=False),
            cv=2,
            pure_parameters=True,
            progress_bar=False,
        ).optimize(DummyDataset())

        assert list(result.cv_results_["mean__test__agg__score"]) == [2, 3, 3, 4, 4, 5]

    def test_pure_parameter_modified_error(self):
        optimized_pipe = DummyOptimizablePipeline()
        optimized_pipe.optimized = True
        # Modify pure para
        optimized_pipe.para_1 = "something"
        ds = DummyDataset()

        with patch.object(DummyOptimizablePipeline, "self_optimize", return_value=optimized_pipe) as mock:
            mock.__name__ = "self_optimize"
            DummyOptimizablePipeline.self_optimize = make_optimize_safe(DummyOptimizablePipeline.self_optimize)
            with pytest.raises(OptimizationError) as e:
                GridSearchCV(
                    DummyOptimizablePipeline(),
                    ParameterGrid({"para_1": [1, 2, 3], "para_2": [0, 1]}),
                    scoring=dummy_single_score_func,
                    cv=2,
                    pure_parameters=["para_1"],
                    return_optimized=False,
                ).optimize(ds)

        # We check that the error message is in the error one up in the stack (__cause__)
        assert "Optimizing the pipeline modified a parameter marked as `pure`." in str(e.value.__cause__)

    def test_parameters_set_correctly(self):
        ds = DummyDataset()
        with TemporaryDirectory() as tmp:
            # We run that multiple times to trigger the cache
            for _ in range(2):
                result = _optimize_and_score(
                    Optimize(DummyOptimizablePipeline()),
                    Scorer(dummy_single_score_func),
                    ds[np.array([0])],
                    ds[np.array([1])],
                    pure_parameters={"pipeline__para_1": "some_value"},
                    hyperparameters={"pipeline__para_2": "some_other_value"},
                    return_optimizer=True,
                    memory=joblib.Memory(tmp),
                )
                assert result["optimizer"].optimized_pipeline_.para_1 == "some_value"
                assert result["optimizer"].optimized_pipeline_.para_2 == "some_other_value"
                assert result["optimizer"].optimized_pipeline_.optimized == "some_other_value"

    @pytest.mark.parametrize("return_raw_scores", [False, True])
    def test_with_custom_aggregator(self, return_raw_scores):
        cv = PredefinedSplit(test_fold=[0, 0, 1, 1, 1])  # Test Fold 0 has len==2 and 1 has len == 3

        # This aggregator returns values with new names
        class Agg(Aggregator):
            @classmethod
            def aggregate(cls, /, values, datapoints):
                return {"new_score_name": np.mean(values)}

        agg = Agg(return_raw_scores=return_raw_scores)

        def scoring(pipeline, data_point):
            return {
                "score_1": data_point.group_labels[0][0],
                "score_2": data_point.group_labels[0][0] + 1,
                "custom_agg": agg(data_point.group_labels[0][0]),
            }

        gs = GridSearchCV(
            DummyOptimizablePipeline(),
            ParameterGrid({"para_1": [1, 2]}),
            scoring=scoring,
            return_optimized=False,
            cv=cv,
        )
        gs.optimize(DummyDataset())
        results = gs.cv_results_
        results_df = pd.DataFrame(results)

        for split in range(2):
            # We don't expect an aggregated value with the name of the aggregator, as it returned a dict
            assert f"split{split}__test__agg__custom_agg" not in results_df.columns

            # But we expect an agg value with the nested name
            assert f"split{split}__test__agg__custom_agg__new_score_name" in results_df.columns

            # If we have the raw values depends on the settings of the aggregator
            assert (f"split{split}__test__single__custom_agg" in results_df.columns) == return_raw_scores

            # Wo don't expect a non-aggreagted version with the name of the final agg value
            assert f"split{split}__test__single__custom_agg__new_score_name" not in results_df.columns

        assert "mean__test__agg__custom_agg__new_score_name" in results_df.columns

    @pytest.mark.parametrize("error_fold", [0, 2])
    @pytest.mark.parametrize("error_para", [1, 2])
    def test_custom_error_message(self, error_para, error_fold):
        def simple_scorer(pipeline, data_point):
            pipeline.run(data_point)
            return data_point.group_labels[0][0]

        gs = GridSearchCV(
            OptimizableCustomErrorPipeline(error_para=error_para, error_fold=error_fold),
            ParameterGrid({"para": [1, 2]}),
            cv=5,
            scoring=simple_scorer,
        )

        with pytest.raises(OptimizationError, match="Optimization failed") as e:
            gs.optimize(DummyDataset())

        assert str(e.value) == "Optimization failed."
        assert e.value.__notes__[0].startswith("Context: optimize:")
        assert e.value.__notes__[1:] == [
            f"Context: cv_fold: i={error_fold}",
            f"Context: parameter_candidate: i={error_para - 1}, parameters={{'para': {error_para}}}",
        ]


class TestOptimize:
    def test_self_optimized_called(self):
        optimized_pipe = DummyOptimizablePipeline()
        optimized_pipe.optimized = True

        ds = DummyDataset()
        kwargs = {"some_kwargs": "some value"}
        with patch.object(DummyOptimizablePipeline, "self_optimize", return_value=optimized_pipe) as mock:
            mock.__name__ = "self_optimize"
            DummyOptimizablePipeline.self_optimize = make_optimize_safe(DummyOptimizablePipeline.self_optimize)
            pipe = DummyOptimizablePipeline()
            # We make the mock a bound method for this test
            mock.__self__ = pipe
            result = Optimize(pipe).optimize(ds, **kwargs)

        mock.assert_called_once()
        mock.assert_called_with(ds, **kwargs)

        assert result.optimized_pipeline_.get_params() == optimized_pipe.get_params()
        # The id must been different, indicating that `optimize` correctly called clone on the output
        assert id(result.optimized_pipeline_) != id(optimized_pipe)

    def test_train_dataset_transform_changes_only_the_dataset_used_for_optimization(self):
        optimized_pipe = DummyOptimizablePipeline(optimized=True)
        dataset = DummyDataset()

        def subsample_for_smoke_test(train_dataset):
            return train_dataset.set_params(subset_index=train_dataset.index.iloc[:2].reset_index(drop=True))

        with patch.object(DummyOptimizablePipeline, "self_optimize", return_value=optimized_pipe) as mock:
            mock.__name__ = "self_optimize"
            result = Optimize(
                DummyOptimizablePipeline(),
                train_dataset_transform=subsample_for_smoke_test,
                safe_optimize=False,
            ).optimize(dataset)

        transformed_dataset = mock.call_args.args[0]
        assert len(transformed_dataset) == 2
        assert len(dataset) == 5
        assert result.dataset is dataset
        assert result.transformed_dataset_ is transformed_dataset
        assert transformed_dataset is not dataset

    def test_mutable_inputs(self):
        """Test how mutable inputs are handled.

        Sometimes we have mutableobjects (e.g. dicts or sklearn classifier) as parameters.
        These might be modified during training.
        However, in no case should this modify the original pipeline when using Optimize.
        """
        ds = DummyDataset()
        mutable_instance = MutableCustomClass()
        p = MutableParaPipeline(para_mutable=mutable_instance)
        opt = Optimize(p).optimize(ds)

        assert joblib.hash(mutable_instance) == joblib.hash(p.para_mutable)
        mutable_instance = clone(mutable_instance)
        mutable_instance.test = True
        assert joblib.hash(mutable_instance) == joblib.hash(opt.optimized_pipeline_.para_mutable)
        assert joblib.hash(p.para_mutable) != joblib.hash(opt.optimized_pipeline_.para_mutable)

    @pytest.mark.parametrize("use_safe", [True, False])
    def test_safe_optimize(self, use_safe):
        """Test that we can disable the safe check.

        We basically create a pipeline that is not safe and check if an error is raised or not.
        """
        optimized_pipe = DummyOptimizablePipelineUnsafe()
        ds = DummyDataset()
        with patch.object(DummyOptimizablePipelineUnsafe, "self_optimize", return_value=optimized_pipe) as mock:
            mock.__name__ = "self_optimize"
            warning = PotentialUserErrorWarning if use_safe else None
            with warns_or_none(warning) as w:
                Optimize(DummyOptimizablePipelineUnsafe(), safe_optimize=use_safe).optimize(ds)

            if use_safe:
                assert "Optimizing the algorithm doesn't seem to have changed" in str(w[0])
            else:
                assert len(w) == 0

    @pytest.mark.parametrize("wrap", [True, False])
    def test_double_wrap(self, wrap):
        """Test that we do not check twice."""
        optimized_pipe = DummyOptimizablePipelineUnsafe()
        ds = DummyDataset()
        with patch.object(
            DummyOptimizablePipelineUnsafe, "self_optimize_with_info", return_value=(optimized_pipe, None)
        ) as mock:
            mock.__name__ = "self_optimize_with_info"
            if wrap:
                DummyOptimizablePipelineUnsafe.self_optimize_with_info = make_optimize_safe(
                    DummyOptimizablePipelineUnsafe.self_optimize_with_info
                )
            with pytest.warns(PotentialUserErrorWarning) as w:
                Optimize(DummyOptimizablePipelineUnsafe()).optimize(ds)

            # If we double wrap, the warning should appear twice
            assert len(w) == 1

    @pytest.mark.parametrize("use_with_info", [True, False])
    def test_correct_method_called(self, use_with_info):
        optimized_pipe = DummyOptimizablePipeline()
        ds = DummyDataset()
        with patch.object(
            DummyOptimizablePipeline, "self_optimize_with_info", return_value=(optimized_pipe, None)
        ) as mock_with_info:
            with patch.object(DummyOptimizablePipeline, "self_optimize", return_value=optimized_pipe) as mock:
                mock_with_info.__name__ = "self_optimize_with_info"
                mock.__name__ = "self_optimize"
                Optimize(DummyOptimizablePipeline(), optimize_with_info=use_with_info).optimize(ds)

                assert mock_with_info.call_count == int(use_with_info)
                assert mock.call_count == int(not use_with_info)


class TestDummyOptimize:
    def test_optimize_does_not_modify(self):
        pipeline = DummyPipeline()
        optimizer = DummyOptimize(pipeline)

        optimized = optimizer.optimize(dataset=None).optimized_pipeline_
        assert optimized is not pipeline
        assert joblib.hash(pipeline) == joblib.hash(optimized)

    def test_warning(self):
        with pytest.warns(PotentialUserErrorWarning) as w:
            DummyOptimize(DummyOptimizablePipeline()).optimize(dataset=None)

        assert len(w.list) == 1

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            DummyOptimize(DummyPipeline()).optimize(dataset=None)

        assert len(w) == 0

    def test_warning_suppression(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            DummyOptimize(DummyOptimizablePipeline(), ignore_potential_user_error_warning=True).optimize(dataset=None)

        assert len(w) == 0


class TestOptimizeBase:
    optimizer: BaseOptimize

    @pytest.fixture(
        autouse=True,
        params=(
            Optimize(DummyOptimizablePipeline()),
            GridSearch(DummyOptimizablePipeline(), ParameterGrid({"para_1": [1]}), scoring=NOTHING),
        ),
    )
    def optimizer_instance(self, request):
        self.optimizer = request.param

    def test_run(self):
        ds = DummyDataset()[0]
        return_val = "return_val"
        self.optimizer.optimized_pipeline_ = DummyOptimizablePipeline()
        with patch.object(DummyOptimizablePipeline, "run", return_value=return_val) as mock_method:
            out = self.optimizer.run(ds)

        mock_method.assert_called_with(ds)
        assert return_val == out


def test_gridsearch_uses_reset_when_runtime_safety_checks_disabled_and_isolates_non_tpcp_targets():
    from sklearn.linear_model import LogisticRegression

    from tpcp import config_context

    class UncopyableModel:
        def __deepcopy__(self, memo):
            raise AssertionError("deepcopy must not be called on untouched heavy model")

    class HybridPipeline(Pipeline):
        def __init__(self, model, clf, threshold=0.5):
            self.model = model
            self.clf = clf
            self.threshold = threshold

        def run(self, datapoint):
            self.score_ = float(self.clf.C) + self.threshold + float(datapoint.index["value"].iloc[0])
            return self

    model = UncopyableModel()
    orig_clf = LogisticRegression(C=1.0)
    pipe = HybridPipeline(model=model, clf=orig_clf, threshold=0.5)
    ds = DummyDataset()

    def score_func(p, d):
        assert p.model is model
        p.safe_run(d)
        return p.score_

    gs = GridSearch(
        pipe,
        ParameterGrid({"threshold": [0.1, 0.2], "clf__C": [2.0, 5.0]}),
        scoring=score_func,
        return_optimized=False,
        progress_bar=False,
    )

    with config_context(runtime_safety_checks=False):
        gs.optimize(ds)

    # Original pipeline and its sklearn estimator were never mutated by GridSearch
    assert pipe.threshold == 0.5
    assert orig_clf.C == 1.0
    assert sorted(gs.gs_results_["agg__score"]) == [4.1, 4.2, 7.1, 7.2]


def test_gridsearch_isolates_distinct_parameter_supplied_composite_paths_with_same_names():
    from sklearn.linear_model import LogisticRegression

    from tpcp import Algorithm, config_context

    class BranchAlgo(Algorithm):
        _composite_params = ("steps",)

        def __init__(self, steps):
            self.steps = steps

    class DualBranchPipeline(Pipeline):
        def __init__(self, a, b):
            self.a = a
            self.b = b

        def run(self, datapoint):
            self.score_ = float(self.a.steps[0][1].C + self.b.steps[0][1].C)
            return self

    clf_a = LogisticRegression(C=1.0)
    clf_b = LogisticRegression(C=1.0)
    pipe = DualBranchPipeline(
        a=BranchAlgo([("clf", LogisticRegression(C=0.5))]),
        b=BranchAlgo([("clf", LogisticRegression(C=0.5))]),
    )
    gs = GridSearch(
        pipe,
        ParameterGrid(
            {
                "a__steps": [[("clf", clf_a)]],
                "b__steps": [[("clf", clf_b)]],
                "a__steps__clf__C": [2.0],
                "b__steps__clf__C": [3.0],
            }
        ),
        scoring=lambda p, d: p.safe_run(d).score_,
        return_optimized=False,
        progress_bar=False,
    )

    with config_context(runtime_safety_checks=False):
        gs.optimize(DummyDataset())

    assert clf_a.C == 1.0
    assert clf_b.C == 1.0
    assert gs.gs_results_["agg__score"] == [5.0]


def test_gridsearch_isolates_grid_supplied_estimator_below_sklearn_pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline as SklearnPipeline

    from tpcp import config_context

    class UncopyableModel:
        def __deepcopy__(self, memo):
            raise AssertionError("deepcopy must not be called on untouched heavy model")

    class SklearnWrapperPipeline(Pipeline):
        def __init__(self, model, heavy):
            self.model = model
            self.heavy = heavy

        def run(self, datapoint):
            self.score_ = float(self.model.named_steps["clf"].C)
            return self

    heavy = UncopyableModel()
    grid_clf = LogisticRegression(C=1.0)
    pipe = SklearnWrapperPipeline(
        model=SklearnPipeline([("clf", LogisticRegression(C=0.5))]),
        heavy=heavy,
    )

    def score_func(p, d):
        assert p.heavy is heavy
        return p.safe_run(d).score_

    gs = GridSearch(
        pipe,
        ParameterGrid(
            {
                "model__clf": [grid_clf],
                "model__clf__C": [2.0, 7.0],
            }
        ),
        scoring=score_func,
        return_optimized=False,
        progress_bar=False,
    )

    with config_context(runtime_safety_checks=False):
        gs.optimize(DummyDataset())

    assert grid_clf.C == 1.0
    assert pipe.model.named_steps["clf"].C == 0.5
    assert sorted(gs.gs_results_["agg__score"]) == [2.0, 7.0]

    # Also verify with return_optimized=True (default) and sibling model__steps + model__clf__C
    grid_clf_steps = LogisticRegression(C=1.0)
    pipe_copyable = SklearnWrapperPipeline(
        model=SklearnPipeline([("clf", LogisticRegression(C=0.5))]),
        heavy={"tag": "ok"},
    )
    gs_steps = GridSearch(
        pipe_copyable,
        ParameterGrid(
            {
                "model__steps": [[("clf", grid_clf_steps)]],
                "model__clf__C": [3.0, 9.0],
            }
        ),
        scoring=lambda p, d: p.safe_run(d).score_,
        return_optimized=True,
        progress_bar=False,
    )
    with config_context(runtime_safety_checks=False):
        gs_steps.optimize(DummyDataset())

    assert grid_clf_steps.C == 1.0
    assert gs_steps.optimized_pipeline_.model.named_steps["clf"].C == 9.0
    assert sorted(gs_steps.gs_results_["agg__score"]) == [3.0, 9.0]

    # Unrelated sibling replacement (model__prep) and untouched step in model__steps stay by reference
    from sklearn.base import BaseEstimator, TransformerMixin

    class UncopyableTransformer(BaseEstimator, TransformerMixin):
        def __deepcopy__(self, memo):
            raise AssertionError("deepcopy must not be called on untouched sibling transformer")

    untouched_prep = UncopyableTransformer()
    grid_clf_2 = LogisticRegression(C=1.0)
    pipe_two_steps = SklearnWrapperPipeline(
        model=SklearnPipeline([("prep", "passthrough"), ("clf", LogisticRegression(C=0.5))]),
        heavy=heavy,
    )

    def score_func_two(p, d):
        assert p.heavy is heavy
        assert p.model.named_steps["prep"] is untouched_prep
        return p.safe_run(d).score_

    for grid_dict in (
        {"model__prep": [untouched_prep], "model__clf": [grid_clf_2], "model__clf__C": [4.0, 8.0]},
        {"model__steps": [[("prep", untouched_prep), ("clf", grid_clf_2)]], "model__clf__C": [4.0, 8.0]},
    ):
        gs_sibling = GridSearch(
            pipe_two_steps,
            ParameterGrid(grid_dict),
            scoring=score_func_two,
            return_optimized=False,
            progress_bar=False,
        )
        with config_context(runtime_safety_checks=False):
            gs_sibling.optimize(DummyDataset())

        assert grid_clf_2.C == 1.0
        assert sorted(gs_sibling.gs_results_["agg__score"]) == [4.0, 8.0]


class _CustomHookEst:
    def __init__(self, c=1.0):
        self.c = c

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def __deepcopy__(self, memo):
        raise AssertionError("deepcopy must not bypass __clone_param__ during refit")


def test_gridsearch_return_optimized_respects_custom_clone_param_hook():
    from tpcp import config_context

    class CustomCloneBox:
        def __init__(self, val):
            self.val = val

        def __deepcopy__(self, memo):
            raise AssertionError("deepcopy must not bypass __clone_param__")

    class HookPipeline(Pipeline):
        def __init__(self, box):
            self.box = box

        @classmethod
        def __clone_param__(cls, param_name, value):
            if param_name == "box":
                return CustomCloneBox(value.val)
            return super().__clone_param__(param_name, value)

        def run(self, datapoint):
            self.score_ = float(self.box.val)
            return self

    b1 = CustomCloneBox(1.0)
    b2 = CustomCloneBox(5.0)
    gs = GridSearch(
        HookPipeline(CustomCloneBox(0.0)),
        ParameterGrid({"box": [b1, b2]}),
        scoring=lambda p, d: p.safe_run(d).score_,
        return_optimized=True,
        progress_bar=False,
    )

    with config_context(runtime_safety_checks=False):
        gs.optimize(DummyDataset())

    assert gs.optimized_pipeline_.box.val == 5.0
    assert gs.optimized_pipeline_.box is not b2

    # Scalar nested update on a non-tpcp estimator managed via __clone_param__ must not call deepcopy
    class EstHookPipeline(Pipeline):
        def __init__(self, model):
            self.model = model

        @classmethod
        def __clone_param__(cls, param_name, value):
            if param_name == "model":
                return _CustomHookEst(value.c)
            return super().__clone_param__(param_name, value)

        def run(self, datapoint):
            self.score_ = float(self.model.c)
            return self

    orig_est = _CustomHookEst(1.0)
    gs_est = GridSearch(
        EstHookPipeline(orig_est),
        ParameterGrid({"model__c": [2.0, 4.0]}),
        scoring=lambda p, d: p.safe_run(d).score_,
        return_optimized=True,
        progress_bar=False,
    ).optimize(DummyDataset())

    assert orig_est.c == 1.0
    assert gs_est.optimized_pipeline_.model.c == 4.0


def test_gridsearch_return_optimized_does_not_mutate_grid_supplied_tpcp_object():
    from tpcp import Algorithm

    class InnerParamAlgo(Algorithm):
        def __init__(self, a=1):
            self.a = a

    class OuterParamPipe(Pipeline):
        def __init__(self, algo):
            self.algo = algo

        def run(self, datapoint):
            self.score_ = float(self.algo.a)
            return self

    grid_algo = InnerParamAlgo(a=1)
    gs_tpcp = GridSearch(
        OuterParamPipe(InnerParamAlgo(a=0)),
        ParameterGrid({"algo": [grid_algo], "algo__a": [2, 3]}),
        scoring=lambda p, d: p.safe_run(d).score_,
        return_optimized=True,
        progress_bar=False,
    ).optimize(DummyDataset())

    assert grid_algo.a == 1
    assert gs_tpcp.best_params_["algo"].a == 1
    assert gs_tpcp.optimized_pipeline_.algo.a == 3


def test_gridsearch_nested_sklearn_steps_tuple_cv_and_explicit_override():
    import numpy as np
    from sklearn.base import BaseEstimator
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline as SklearnPipeline

    from tpcp import config_context

    class UncopyableDiscardedEst(BaseEstimator):
        def __deepcopy__(self, memo):
            raise AssertionError("discarded step overridden by explicit replacement must not be deepcopied")

    class NestedSklearnPipe(Pipeline):
        def __init__(self, model):
            self.model = model

        def run(self, datapoint):
            inner = self.model.named_steps["inner"]
            self.score_ = float(inner.named_steps["clf"].C)
            return self

    # 1. Nested sklearn Pipeline `model__inner__steps` (both list and tuple) + `model__inner__clf__C`
    for make_seq in (list, tuple):
        inner_clf = LogisticRegression(C=1.0)
        outer = NestedSklearnPipe(SklearnPipeline([("inner", SklearnPipeline([("clf", LogisticRegression(C=0.5))]))]))
        gs_nested = GridSearch(
            outer,
            ParameterGrid(
                {
                    "model__inner__steps": [make_seq([("clf", inner_clf)])],
                    "model__inner__clf__C": [2.0, 6.0],
                }
            ),
            scoring=lambda p, d: p.safe_run(d).score_,
            return_optimized=False,
            progress_bar=False,
        )
        with config_context(runtime_safety_checks=False):
            gs_nested.optimize(DummyDataset())
        assert inner_clf.C == 1.0
        assert sorted(gs_nested.gs_results_["agg__score"]) == [2.0, 6.0]

    # 2. Explicit step replacement (`model__inner__clf`) overrides discarded entry in `model__inner__steps`
    discarded = UncopyableDiscardedEst()
    replacement_clf = LogisticRegression(C=1.0)
    outer_override = NestedSklearnPipe(
        SklearnPipeline([("inner", SklearnPipeline([("clf", LogisticRegression(C=0.5))]))])
    )
    gs_override = GridSearch(
        outer_override,
        ParameterGrid(
            {
                "model__inner__steps": [[("clf", discarded)]],
                "model__inner__clf": [replacement_clf],
                "model__inner__clf__C": [3.0, 5.0],
            }
        ),
        scoring=lambda p, d: p.safe_run(d).score_,
        return_optimized=False,
        progress_bar=False,
    )
    with config_context(runtime_safety_checks=False):
        gs_override.optimize(DummyDataset())
    assert replacement_clf.C == 1.0
    assert sorted(gs_override.gs_results_["agg__score"]) == [3.0, 5.0]

    # 3. Non-named list of tuples with unhashable NumPy arrays (`model__cv`) does not raise TypeError
    class CalibratedPipe(Pipeline):
        def __init__(self, model):
            self.model = model

        def run(self, datapoint):
            self.score_ = float(self.model.estimator.C)
            return self

    splits = [(np.array([0, 1]), np.array([2, 3]))]
    gs_cv = GridSearch(
        CalibratedPipe(CalibratedClassifierCV(estimator=LogisticRegression(C=0.5))),
        ParameterGrid({"model__cv": [splits], "model__estimator__C": [2.0, 4.0]}),
        scoring=lambda p, d: p.safe_run(d).score_,
        return_optimized=False,
        progress_bar=False,
    )
    with config_context(runtime_safety_checks=False):
        gs_cv.optimize(DummyDataset())
    assert sorted(gs_cv.gs_results_["agg__score"]) == [2.0, 4.0]


def test_gridsearch_composite_param_grid_preserves_untouched_siblings_by_reference():
    from sklearn.linear_model import LogisticRegression

    from tpcp import config_context

    class UncopyableModel:
        def __deepcopy__(self, memo):
            raise AssertionError("deepcopy must not be called on untouched sibling in composite param")

    class CompositePipeline(Pipeline):
        _composite_params = ("steps",)

        def __init__(self, steps):
            self.steps = steps

        def run(self, datapoint):
            self.score_ = float(dict(self.steps)["clf"].C)
            return self

    untouched = UncopyableModel()
    grid_clf = LogisticRegression(C=1.0)
    pipe = CompositePipeline(steps=[("clf", LogisticRegression(C=0.5)), ("model", untouched)])

    def score_func(p, d):
        assert dict(p.steps)["model"] is untouched
        return p.safe_run(d).score_

    gs = GridSearch(
        pipe,
        ParameterGrid(
            {
                "steps": [[("clf", grid_clf), ("model", untouched)]],
                "steps__clf__C": [2.0, 6.0],
            }
        ),
        scoring=score_func,
        return_optimized=False,
        progress_bar=False,
    )

    with config_context(runtime_safety_checks=False):
        gs.optimize(DummyDataset())

    assert grid_clf.C == 1.0
    assert sorted(gs.gs_results_["agg__score"]) == [2.0, 6.0]


def test_optimize_still_deep_clones_when_runtime_safety_checks_disabled():
    from tpcp import OptimizableParameter, config_context

    class MutatingOptPipeline(OptimizablePipeline):
        weights: OptimizableParameter[list[int]]

        def __init__(self, weights):
            self.weights = weights

        def self_optimize(self, dataset, **kwargs):
            self.weights.append(99)
            return self

        def run(self, datapoint):
            self.out_ = len(self.weights)
            return self

    orig_weights = [1, 2]
    pipe = MutatingOptPipeline(weights=orig_weights)

    with config_context(runtime_safety_checks=False):
        opt = Optimize(pipe).optimize(DummyDataset())

    # Optimization still deep-clones even when runtime_safety_checks=False
    assert orig_weights == [1, 2]
    assert pipe.weights == [1, 2]
    assert opt.optimized_pipeline_.weights == [1, 2, 99]
