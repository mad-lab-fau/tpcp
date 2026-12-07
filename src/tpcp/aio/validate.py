"""Asynchronous pipeline validation."""

from __future__ import annotations

import asyncio
import inspect
import time
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar, cast

from tqdm.auto import tqdm

from tpcp._async_execution import _gather_with_progress, _LocalWorkflow, _optimization_resource
from tpcp._dataset import DatasetT
from tpcp._pipeline import PipelineT
from tpcp._utils._score import _score
from tpcp.aio._pipeline import Pipeline as AsyncPipeline
from tpcp.misc import warning_error_context
from tpcp.parallel import BoundTask, Task, job_metadata
from tpcp.validate._cross_val_helper import _normalize_splitter
from tpcp.validate._scorer import Scorer as SyncScorer
from tpcp.validate._scorer import (
    _aggregate_scores,
    _datapoint_scoring_context,
    _record_score,
    _score_datapoint,
    _Scorer,
    _validate_scorer,
)
from tpcp.validate._validate import _format_cv_results, _format_validation_results

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sklearn.model_selection import BaseCrossValidator

    from tpcp import Dataset
    from tpcp.aio.optimize import BaseOptimize
    from tpcp.validate._cross_val_helper import BaseDatasetSplitter
    from tpcp.validate._scorer import Aggregator, ScorerTypes, ScoreType

__all__ = ["Scorer", "cross_validate", "validate"]

_Pipeline = TypeVar("_Pipeline", bound="Pipeline | AsyncPipeline")

if TYPE_CHECKING:
    from tpcp import Pipeline

    _ScoreFunc = Callable[[_Pipeline, DatasetT], ScoreType | Awaitable[ScoreType]]


def cross_validate(
    optimizable: BaseOptimize[PipelineT, DatasetT],
    dataset: DatasetT,
    *,
    scoring: ScorerTypes[PipelineT, DatasetT] | Scorer[PipelineT, DatasetT] | _ScoreFunc[PipelineT, DatasetT],
    cv: BaseDatasetSplitter | int | BaseCrossValidator | list | None = None,
    optimize_params: dict[str, Any] | None = None,
    return_train_score: bool = False,
    return_optimizer: bool = False,
    progress_bar: bool = True,
    resource: Literal["cpu", "gpu"] = "cpu",
) -> BoundTask:
    """Bind a lazy cross-validation workflow; await it inside an execution context.

    optimizable is cloned for each training split of dataset. cv accepts the
    splitters supported by :func:`tpcp.validate.cross_validate`. optimize_params
    supplies keyword arguments to each fit. scoring evaluates the held-out
    data. Enable return_train_score to evaluate the training split as well,
    and return_optimizer to retain fitted fold optimizers.

    By default, fold workflows run on the coordinator and their leaf jobs share
    one process pool. A task stream can submit a complete fold to one worker.
    ``resource="gpu"`` requests both CPU and GPU slots for leaf jobs.
    ``progress_bar`` shows fold completion; candidate bars follow the search's
    settings. Synchronous scorers run serially within each scoring job. Timings include queue waits.
    See :func:`tpcp.validate.cross_validate` for result fields. Failures from composed jobs
    propagate as an ``ExceptionGroup``.
    """
    return Task(_cross_validate_async, name="cross_validate", resource=resource)(
        optimizable,
        dataset,
        scoring=scoring,
        cv=cv,
        optimize_params=optimize_params,
        return_train_score=return_train_score,
        return_optimizer=return_optimizer,
        progress_bar=progress_bar,
        resource=resource,
    )


async def _cross_validate_async(
    optimizable: BaseOptimize[PipelineT, DatasetT],
    dataset: DatasetT,
    *,
    scoring: ScorerTypes[PipelineT, DatasetT] | Scorer[PipelineT, DatasetT] | _ScoreFunc[PipelineT, DatasetT],
    cv: BaseDatasetSplitter | int | BaseCrossValidator | list | None = None,
    optimize_params: dict[str, Any] | None = None,
    return_train_score: bool = False,
    return_optimizer: bool = False,
    progress_bar: bool = True,
    resource: Literal["cpu", "gpu"] = "cpu",
):
    """Clone each optimizer, await its action and score the pipeline it returns."""
    if _is_async_scoring(scoring):
        scorer = scoring if isinstance(scoring, Scorer) else Scorer(cast("_ScoreFunc", scoring))
        scorer = scorer.clone().set_params(progress_bar=False)
    else:
        scorer = _serial_scorer(optimizable.pipeline, scoring)
    splits = list(_normalize_splitter(cv).split(cast("Dataset", dataset)))

    results = await _gather_with_progress(
        (
            Task(_evaluate_fold, name="fold", key=i, resource=resource)(
                i,
                optimizable,
                dataset.get_subset(group_labels=train),
                dataset.get_subset(group_labels=test),
                scorer,
                optimize_params,
                return_train_score,
                return_optimizer,
                resource,
            )
            for i, (train, test) in enumerate(splits)
        ),
        total=len(splits),
        desc="CV Folds",
        progress_bar=progress_bar,
    )
    return _format_cv_results(results)


async def _evaluate_fold(
    index, optimizable, train, test, scorer, optimize_params, return_train_score, return_optimizer, resource
):
    optimizer = optimizable.clone()
    with job_metadata(cv_fold=index), warning_error_context("cv_fold", {"i": index}):
        start = time.perf_counter()
        with warning_error_context("optimize", {"data_labels": train.group_labels}):
            parameters = dict(optimize_params or {})
            token = _optimization_resource.set(resource)
            try:
                optimizer = await optimizer.optimize(train, **parameters)
            finally:
                _optimization_resource.reset(token)
        optimize_time = time.perf_counter() - start
        score_start = time.perf_counter()
        result: dict[str, Any] = {"debug__optimize_time": optimize_time}
        scoring_sets = [("test", test)]
        if return_train_score:
            scoring_sets.append(("train", train))
        for prefix, subset in scoring_sets:
            with (
                job_metadata(stage=f"{prefix}_score"),
                warning_error_context(f"{prefix}_score", {"data_labels": subset.group_labels}),
            ):
                if isinstance(scorer, Scorer):
                    agg, single = await scorer(optimizer.optimized_pipeline_, subset, resource=resource)
                    scores = {"scores": agg, "single__scores": single}
                else:
                    scores = cast(
                        "dict[str, Any]",
                        await Task(_score, resource=resource)(
                            optimizer.optimized_pipeline_, cast("Dataset", subset), scorer, None
                        ),
                    )
            result[f"{prefix}__scores"] = scores["scores"]
            result[f"{prefix}__single__scores"] = scores["single__scores"]
        result["debug__score_time"] = time.perf_counter() - score_start
        result["train__data_labels"] = train.group_labels
        result["test__data_labels"] = test.group_labels
        if return_optimizer:
            result["optimizer"] = optimizer
        return result


class Scorer(_Scorer[Any, DatasetT], Generic[_Pipeline, DatasetT]):
    """Score pipeline clones and aggregate results in dataset order.

    Async score functions run on the coordinator and can await pipeline actions.
    Synchronous score functions on synchronous pipelines run in the worker pool.
    See :class:`tpcp.validate.Scorer` for score_func, aggregators and callback
    parameters. The pool controls concurrency. progress_bar counts successful
    datapoints as they finish. single_score_callback receives them in dataset order.
    """

    if TYPE_CHECKING:

        def __init__(
            self,
            score_func: _ScoreFunc[_Pipeline, DatasetT],
            *,
            final_aggregator: Callable[..., Any] | None = None,
            default_aggregator: Aggregator = ...,
            single_score_callback: Callable[..., None] | None = None,
            n_jobs: int | None = None,
            verbose: int = 0,
            pre_dispatch: str | int = "2*n_jobs",
            progress_bar: bool = True,
        ) -> None: ...

    def __call__(self, pipeline: _Pipeline, dataset: DatasetT, *, resource="cpu") -> BoundTask:
        """Bind scoring of pipeline clones over dataset. resource selects the slot for synchronous calls."""
        return _LocalWorkflow(_score_dataset)(self, pipeline, dataset, resource)


def _is_async_scoring(scoring):
    func = scoring.score_func if isinstance(scoring, _Scorer) else scoring
    return inspect.iscoroutinefunction(func) or (callable(func) and inspect.iscoroutinefunction(func.__call__))


async def _score_datapoint_async(score_func, pipeline, index, datapoint):
    with _datapoint_scoring_context(index, datapoint):
        return index, await score_func(pipeline.clone(), datapoint)


async def _score_dataset(scorer, pipeline, dataset, resource):
    is_async = _is_async_scoring(scorer)
    if not is_async:
        _require_sync_pipeline(pipeline)
    score_datapoint = _score_datapoint_async if is_async else _score_datapoint
    scores = []
    with tqdm(total=len(dataset), desc="Datapoints", disable=not scorer.progress_bar) as bar:

        async def score(index, datapoint):
            result = await Task(score_datapoint, name="score", key=index, resource=resource)(
                scorer.score_func, pipeline, index, datapoint
            )
            bar.update()
            return result

        tasks = []
        try:
            for index, datapoint in enumerate(dataset):
                tasks.append(asyncio.create_task(score(index, datapoint)))
            for task in tasks:
                try:
                    result = await task
                except Exception as error:  # noqa: BLE001 - preserve the workflow exception group
                    raise ExceptionGroup("Datapoint scoring failed", [error]) from None
                _record_score(scorer, pipeline, dataset, scores, result)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    return _aggregate_scores(scorer, pipeline, dataset, scores)


def _require_sync_pipeline(pipeline):
    from tpcp.aio.optimize import BaseOptimize

    if isinstance(pipeline, (AsyncPipeline, BaseOptimize)):
        raise TypeError(
            "This operation requires a synchronous pipeline. "
            "Use an async score function with aio.validate for native async pipelines."
        )


def _serial_scorer(pipeline, scoring):
    _require_sync_pipeline(pipeline)
    if _is_async_scoring(scoring):
        raise TypeError("This operation requires a synchronous score function.")
    if type(scoring) is Scorer:
        scoring = SyncScorer(**scoring.get_params(deep=False))
    elif isinstance(scoring, Scorer):
        raise TypeError("Use a synchronous Scorer subclass for scoring inside worker jobs.")
    return _validate_scorer(scoring).clone().set_params(n_jobs=1, progress_bar=False)


def validate(
    pipeline: _Pipeline,
    dataset: DatasetT,
    *,
    scoring: ScorerTypes[PipelineT, DatasetT] | Scorer[_Pipeline, DatasetT] | _ScoreFunc[_Pipeline, DatasetT],
    progress_bar: bool | None = None,
    resource: Literal["cpu", "gpu"] = "cpu",
) -> BoundTask:
    """Bind evaluation of pipeline on dataset using scoring.

    Supply a score function or :class:`tpcp.aio.validate.Scorer`. Set progress_bar
    on a supplied scorer, or pass it here for a function. resource selects the
    worker slot for synchronous scoring. Await the task for the result fields
    described by :func:`tpcp.validate.validate`.
    """
    return _LocalWorkflow(_validate)(pipeline, dataset, scoring, resource, progress_bar)


async def _validate(pipeline, dataset, scoring, resource, progress_bar):
    if not _is_async_scoring(scoring):
        _require_sync_pipeline(pipeline)
    if progress_bar is not None:
        if isinstance(scoring, _Scorer):
            raise ValueError("Set progress_bar on the supplied Scorer.")
        scoring = Scorer(scoring, progress_bar=progress_bar)
    start = time.perf_counter()
    if isinstance(scoring, SyncScorer) and type(scoring) is not SyncScorer and not _is_async_scoring(scoring):
        result = await Task(_score, resource=resource)(
            pipeline.clone(), dataset, scoring.clone().set_params(n_jobs=1), None, return_times=True
        )
    else:
        pipeline = pipeline.clone()
        if isinstance(scoring, Scorer):
            agg, single = await scoring(pipeline, dataset, resource=resource)
        else:
            agg, single = await _score_dataset(_validate_scorer(scoring), pipeline, dataset, resource)
        result = {"scores": agg, "single__scores": single, "debug__score_time": time.perf_counter() - start}
    return _format_validation_results({**result, "data_labels": dataset.group_labels})
