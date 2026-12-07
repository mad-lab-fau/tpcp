"""Asynchronous optimization actions."""

import time
from typing import Any, Literal, Self

from joblib import Memory

from tpcp._async_execution import _gather_with_progress, _LocalWorkflow, _optimization_resource
from tpcp._dataset import DatasetT
from tpcp._hash import custom_hash
from tpcp._optimize import _Optimizer
from tpcp._pipeline import OptimizablePipelineT, PipelineT
from tpcp._utils._general import _prefix_para_dict
from tpcp._utils._score import _cached_optimize, _clone_parameter_dict, _score
from tpcp.aio._pipeline import Algorithm
from tpcp.aio.parallel import BoundTask, Task, get_job_metadata, job_metadata
from tpcp.aio.validate import _require_sync_pipeline, _serial_scorer
from tpcp.misc import warning_error_context
from tpcp.optimize import DummyOptimize as SyncDummyOptimize
from tpcp.optimize import Optimize as SyncOptimize
from tpcp.optimize._optimize import _DummyOptimize, _GridSearch, _GridSearchCV, _Optimize

__all__ = ["BaseOptimize", "DummyOptimize", "GridSearch", "GridSearchCV", "Optimize"]


class BaseOptimize(_Optimizer[PipelineT, DatasetT], Algorithm):
    """Base for optimizers whose optimize action binds a task."""

    def optimize(self, dataset: DatasetT, **kwargs: Any) -> BoundTask[Self]:
        """Bind optimization on dataset with optimizer-specific kwargs. Await the task for the fitted optimizer."""
        raise NotImplementedError

    def run(self, datapoint: DatasetT, *, resource: Literal["cpu", "gpu"] = "cpu") -> BoundTask[PipelineT]:
        """Bind prediction on datapoint with the fitted pipeline in a CPU or GPU resource slot."""
        return self.action(self._predict, datapoint, resource, False)

    def safe_run(self, datapoint: DatasetT, *, resource: Literal["cpu", "gpu"] = "cpu") -> BoundTask[PipelineT]:
        """Bind checked prediction on datapoint in a CPU or GPU resource slot.

        See :meth:`tpcp.aio.optimize.BaseOptimize.run` for the unchecked action.
        """
        return self.action(self._predict, datapoint, resource, True)

    async def _predict(self, datapoint, resource, safe):
        method = self.optimized_pipeline_.safe_run if safe else self.optimized_pipeline_.run
        self.optimized_pipeline_ = await Task(method, resource=resource)(datapoint)
        return self.optimized_pipeline_


def _fit(optimizer, dataset, params):
    fitted = optimizer.optimize(dataset, **params)
    state = {"optimized_pipeline_": fitted.optimized_pipeline_, "transformed_dataset_": fitted.transformed_dataset_}
    if hasattr(fitted, "optimization_info_"):
        state["optimization_info_"] = fitted.optimization_info_
    return state


class DummyOptimize(_DummyOptimize[PipelineT, DatasetT], BaseOptimize[PipelineT, DatasetT]):
    """Clone the pipeline without fitting it."""

    def optimize(self, dataset: DatasetT, **kwargs: Any) -> BoundTask[Self]:
        """Bind a workflow that records dataset and clones the pipeline. kwargs are forwarded to DummyOptimize."""
        return _LocalWorkflow(self._run)(dataset, kwargs)

    async def _run(self, dataset, kwargs):
        _require_sync_pipeline(self.pipeline)
        self.dataset = dataset
        fitted = SyncDummyOptimize(**self.get_params(deep=False)).optimize(dataset, **kwargs)
        self.optimized_pipeline_ = fitted.optimized_pipeline_
        return self


class Optimize(_Optimize[OptimizablePipelineT, DatasetT], BaseOptimize[OptimizablePipelineT, DatasetT]):
    """Fit a synchronous pipeline in one worker slot."""

    def optimize(
        self, dataset: DatasetT, *, resource: Literal["cpu", "gpu"] | None = None, **kwargs: Any
    ) -> BoundTask[Self]:
        """Fit on dataset with the supplied optimization kwargs when awaited.

        resource selects a CPU or GPU slot, defaulting to the enclosing optimization resource.
        """
        return _LocalWorkflow(self._run)(dataset, resource or _optimization_resource.get(), kwargs)

    async def _run(self, dataset, resource, kwargs):
        _require_sync_pipeline(self.pipeline)
        state = await Task(_fit, resource=resource)(SyncOptimize(**self.get_params(deep=False)), dataset, kwargs)
        self.dataset = dataset
        vars(self).pop("optimization_info_", None)
        vars(self).update(state)
        return self


def _score_candidate(pipeline, dataset, scoring, parameters):
    return _score(
        pipeline.clone(),
        dataset,
        scoring,
        parameters,
        return_parameters=True,
        return_times=True,
    )


class GridSearch(_GridSearch[PipelineT, DatasetT], BaseOptimize[PipelineT, DatasetT]):
    """Search a parameter grid using the current async worker pool.

    Configuration and results follow :class:`tpcp.optimize.GridSearch`.
    Set concurrency on :class:`tpcp.aio.parallel.Pool`.
    """

    def optimize(
        self, dataset: DatasetT, *, resource: Literal["cpu", "gpu"] | None = None, **kwargs: Any
    ) -> BoundTask[Self]:
        """Bind an async optimization workflow without executing it.

        Await the bound task inside :class:`tpcp.aio.parallel.Pool`.
        Candidates score dataset serially in each worker. Extra kwargs are ignored.
        ``resource="gpu"`` requests both GPU and CPU slots. ``progress_bar``
        shows candidate completion; synchronous ``n_jobs`` is ignored. Selection
        and result attributes are applied to this instance on the main thread.
        """
        if resource is None:
            resource = _optimization_resource.get()
        return _LocalWorkflow(self._run_search)(dataset, resource=resource, **kwargs)

    async def _run_search(self, dataset: DatasetT, *, resource: Literal["cpu", "gpu"] = "cpu", **_: Any) -> Self:
        self.dataset = dataset
        scoring = _serial_scorer(self.pipeline, self.scoring)

        pipeline = self.pipeline.clone()

        # Pandas creates the label namedtuple class at runtime. Keep it out of persisted scores.
        labels = dataset.group_labels

        async def evaluate(index, parameters):
            with (
                job_metadata(parameter_candidate=index, parameters=parameters, stage="candidate_score"),
                warning_error_context("parameter_candidate", {"i": index, "parameters": parameters}),
            ):
                result = await Task(_score_candidate, resource=resource)(pipeline, dataset, scoring, parameters)
                return {**result, "data_labels": list(labels)}

        fold = get_job_metadata().get("cv_fold")
        desc = "Parameter Combinations" if fold is None else f"Parameter Combinations [fold {fold}]"
        results = await _gather_with_progress(
            (evaluate(i, paras) for i, paras in enumerate(self.parameter_grid)),
            total=len(self.parameter_grid),
            desc=desc,
            progress_bar=self.progress_bar,
        )
        return self._set_search_results(results)


def _fit_fold(optimizer, train, hyper, pure_names, kwargs):
    start = time.perf_counter()
    fitted = _cached_optimize(
        optimizer,
        train,
        _clone_parameter_dict(_prefix_para_dict(hyper)),
        dict.fromkeys(pure_names),
        Memory(None),
        kwargs,
    )
    return fitted.optimized_pipeline_, time.perf_counter() - start


def _score_fold(pipeline, pure, scorer, train, test, return_train):
    pipeline = pipeline.clone().set_params(**_clone_parameter_dict(pure))
    start = time.perf_counter()

    def score(prefix, subset):
        values = _score(pipeline, subset, scorer, None)
        return {f"{prefix}__{key}": value for key, value in values.items()}

    result = score("test", test)
    result["debug__score_time"] = time.perf_counter() - start
    if return_train:
        result.update(score("train", train))
    return result


async def _evaluate_search_fold(
    split, optimizer, train, test, pairs, share_fits, scorer, return_train, resource, kwargs
):
    fit_jobs = {}
    groups = []
    for candidate, (hyper, pure_params) in enumerate(pairs):
        names = tuple(sorted(_prefix_para_dict(pure_params) or {}))
        group = custom_hash((hyper, names)) if share_fits else candidate
        groups.append(group)
        if group not in fit_jobs:
            fit_jobs[group] = Task(
                _fit_fold, resource=resource, metadata={"cv_fold": split, "parameter_candidate": candidate}
            )(optimizer.clone(), train, hyper, names, kwargs)

    fitted = dict(
        zip(
            fit_jobs,
            await _gather_with_progress(
                fit_jobs.values(), total=len(fit_jobs), desc="Fit candidates", progress_bar=False
            ),
            strict=True,
        )
    )

    train_labels = train.group_labels
    test_labels = test.group_labels

    async def score(candidate, group):
        pipeline, fit_time = fitted[group]
        with job_metadata(parameter_candidate=candidate, cv_fold=split):
            scores = await Task(_score_fold, resource=resource)(
                pipeline, pairs[candidate][1], scorer, train, test, return_train
            )
        return (
            candidate,
            split,
            {
                **scores,
                "debug__optimize_time": fit_time,
                "train__data_labels": train_labels,
                "test__data_labels": test_labels,
            },
        )

    return await _gather_with_progress(
        (score(i, group) for i, group in enumerate(groups)),
        total=len(groups),
        desc="Score candidates",
        progress_bar=False,
    )


class GridSearchCV(_GridSearchCV[OptimizablePipelineT, DatasetT], BaseOptimize[OptimizablePipelineT, DatasetT]):
    """Evaluate the candidates within each fold, select a winner and optionally refit it."""

    def optimize(
        self, dataset: DatasetT, *, resource: Literal["cpu", "gpu"] | None = None, **kwargs: Any
    ) -> BoundTask[Self]:
        """Bind fold fits, candidate scoring and optional final refitting on dataset.

        resource selects the CPU or GPU slots for worker calls. kwargs are optimization arguments.
        """
        return _LocalWorkflow(self._run, name="grid_search_cv")(
            dataset, resource or _optimization_resource.get(), kwargs
        )

    async def _run(self, dataset, resource, kwargs):
        self.dataset = dataset
        vars(self).pop("optimization_info_", None)
        scorer = _serial_scorer(self.pipeline, self.scoring)
        _, optimizer, _, parameters, pairs, splits = self._plan(dataset)
        n_splits = len(splits)

        fold_results = await _gather_with_progress(
            (
                Task(_evaluate_search_fold, name="fold", key=j, resource=resource)(
                    j,
                    optimizer,
                    dataset.get_subset(group_labels=train),
                    dataset.get_subset(group_labels=test),
                    pairs,
                    self.pure_parameters is not False,
                    scorer,
                    self.return_train_score,
                    resource,
                    kwargs,
                )
                for j, (train, test) in enumerate(splits)
            ),
            total=n_splits,
            desc="CV Folds",
            progress_bar=self.progress_bar,
        )
        indexed = {(candidate, split): result for fold in fold_results for candidate, split, result in fold}
        results = [indexed[i, j] for i in range(len(parameters)) for j in range(n_splits)]
        if self._select(parameters, n_splits, results):
            start = time.perf_counter()
            optimizer.pipeline = self.pipeline.clone().set_params(**self.best_params_).clone()
            fitted = await Task(_fit, resource=resource)(optimizer, dataset, kwargs)
            self.optimized_pipeline_ = fitted["optimized_pipeline_"]
            if "optimization_info_" in fitted:
                self.optimization_info_ = fitted["optimization_info_"]
            self.final_optimize_time_ = time.perf_counter() - start
        return self
