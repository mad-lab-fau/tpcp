"""Score and fit results.

This is a modified version of sklearn fit and score functionality.

The original code is licenced under BSD-3: https://github.com/scikit-learn/scikit-learn
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, TypedDict

from joblib import Memory

from tpcp._base import _IMMUTABLE_ATOMIC_TYPES, BaseTpcpObject, clone, reset
from tpcp._config import _runtime_safety_checks
from tpcp._hash import custom_hash
from tpcp._utils._general import _get_nested_paras
from tpcp.exceptions import OptimizationError, TestError
from tpcp.misc import warning_error_context

if TYPE_CHECKING:
    from tpcp._dataset import Dataset
    from tpcp._optimize import BaseOptimize
    from tpcp._pipeline import Pipeline
    from tpcp.validate import Scorer

_SCORE_TYPE = dict[str, float] | float  # pylint: disable=invalid-name
_AGG_SCORE_TYPE = dict[str, float] | float  # pylint: disable=invalid-name
_SINGLE_SCORE_TYPE = dict[str, list[float]] | list[float] | None  # pylint: disable=invalid-name


class _ScoreResults(TypedDict, total=False):
    """Type representing results of _score."""

    scores: _AGG_SCORE_TYPE
    single__scores: _SINGLE_SCORE_TYPE
    debug__score_time: float
    data_labels: list[str | tuple[str, ...]]
    parameters: dict[str, Any] | None


class _OptimizeScoreResults(TypedDict, total=False):
    """Type representing results of _score_and_optimize."""

    test__scores: _AGG_SCORE_TYPE
    test__single__scores: _SINGLE_SCORE_TYPE
    train__scores: _AGG_SCORE_TYPE
    train__single__scores: _SINGLE_SCORE_TYPE
    debug__score_time: float
    debug__optimize_time: float
    train__data_labels: list[str | tuple[str, ...]]
    test__data_labels: list[str | tuple[str, ...]]
    parameters: dict[str, Any] | None
    optimizer: BaseOptimize


def _score(
    pipeline: Pipeline,
    dataset: Dataset,
    scorer: Scorer,
    parameters: dict[str, Any] | None,
    return_parameters=False,
    return_data_labels=False,
    return_times=False,
) -> _ScoreResults:
    """Set parameters and return score.

    Parameters
    ----------
    pipeline
        An instance of a tpcp pipeline
    dataset
        An instance of a tpcp dataset with multiple data points.
    scorer
        A scorer that calculates a score by running the pipeline on each data point and then aggregates the results.
    parameters : dict of valid parameters for the pipeline
        The parameters that should be set for the pipeline before scoring
    return_parameters
        If the parameter value that was inputted should be added to the result dict
    return_data_labels
        If the names of the data points should be added to the result dict
    return_times
        If the time required to score the dataset should be added to the result dict

    Returns
    -------
    result : dict with the following attributes
        scores : dict of scorer name -> float
            Calculated scores
        scores_single : dict of scorer name -> np.ndarray
            Calculated scores for each individual data point
        score_time : float
            Time required to score the dataset
        data : list
            List of data point labels used
        parameters : dict or None
            The parameters that have been evaluated.

    """
    if parameters is not None:
        if _runtime_safety_checks.get():
            # Clone parameters in case any are estimators (like pipeline steps) or mutable objects.
            parameters = _clone_parameter_dict(parameters)
        else:
            parameters = _reset_parameter_dict(parameters)
            _isolate_non_tpcp_nested_targets(pipeline, parameters)

        pipeline = pipeline.set_params(**parameters)

    score_context: dict[str, Any] = {}
    data_labels = None
    with warning_error_context("score", context_provider=lambda: score_context):
        try:
            start_time = time.time()
            data_labels = dataset.group_labels
            score_context = {"data_labels": data_labels}
            agg_scores, single_scores = scorer(pipeline, dataset)
            score_time = time.time() - start_time
        except Exception as e:
            raise TestError("Testing failed.") from e

    result: _ScoreResults = {
        "scores": agg_scores,
        "single__scores": single_scores,
    }
    if return_times:
        result["debug__score_time"] = score_time
    if return_data_labels:
        result["data_labels"] = data_labels
    if return_parameters:
        result["parameters"] = parameters
    return result


def _optimize_and_score(  # noqa: C901, PLR0915
    optimizer: BaseOptimize,
    scorer: Scorer,
    train_set: Dataset,
    test_set: Dataset,
    *,
    optimize_params: dict | None = None,
    hyperparameters: dict | None = None,
    pure_parameters: dict | None = None,
    return_train_score=False,
    return_optimizer=False,
    return_parameters=False,
    return_data_labels=False,
    return_times=False,
    memory: Memory | None = None,
) -> _OptimizeScoreResults:
    """Optimize and score the optimized pipeline on the train and test data, respectively.

    This method is aware of the differences between hyperparameters and normal (pure) parameters.
    This can be used to cache the results of training, as the training results should only depend on hyperparameters,
    but not on normal parameters.
    The provided `memory` instance is used to perform this caching step.

    Note, that caching in this context should only be performed in the context of a single call to e.g. GridSearchCV
    and the cache should be deleted afterwards to avoid cache leak.
    Therefore, the cachedir should ideally be set to a random tmp dir by the caller.

    Note: In the past, we only provided the index to the optimize method and not the subsets of the data directly.
    We changed that, because in cases, where the data index is non-deterministic, the order of the dataset might
    change between the point where we calculate the split (in the caller) and the point where we extract the respective
    data points (here).
    This might even happen in a different Python process (in the case of multiprocessing) where the dataset object was
    recreated.
    Hence, it might be that the dataobject recreated after pickling and unpickling is not the same as the original one.
    To avoid this entirely, we split and extract the subset right in the same process in the caller and only pass
    the subset to this method.
    Really badly written Datasets might still get past this, but let's hope this rarely happens.
    Note, that the Dataset object itself has a safeguard against non-deterministic indices, but this is not a guarantee.
    Let's better be safe and reduce the surface for bugs even further here.

    """
    if memory is None:
        memory = Memory(None)
    # clone after setting parameters in case any parameters are estimators (like pipeline steps).
    hyperparameters = _clone_parameter_dict(hyperparameters)
    pure_parameters = _clone_parameter_dict(pure_parameters)

    optimize_params_clean: dict = optimize_params or {}

    optimize_context: dict[str, Any] = {}
    train_labels = None
    with warning_error_context("optimize", context_provider=lambda: optimize_context):
        try:
            start_time = time.time()
            train_labels = train_set.group_labels
            optimize_context = {"data_labels": train_labels}
            optimizer = _cached_optimize(
                optimizer, train_set, hyperparameters, pure_parameters, memory, optimize_params_clean
            )
            optimize_time = time.time() - start_time
        except Exception as e:
            raise OptimizationError("Optimization failed.") from e

    # Now we set the remaining paras.
    # Because, we need to set the parameters on the optimized pipeline and not the input pipeline we strip the
    # naming prefix.
    striped_paras = _get_nested_paras(pure_parameters, "pipeline")
    if striped_paras:
        optimizer.optimized_pipeline_.set_params(**striped_paras)
    # We also set the parameters of the input pipeline to make it seem that all parameters were set from the
    # beginning.
    if pure_parameters:
        optimizer = optimizer.set_params(**pure_parameters)

    test_score_context: dict[str, Any] = {}
    test_labels = None
    with warning_error_context("test_score", context_provider=lambda: test_score_context):
        try:
            test_labels = test_set.group_labels
            test_score_context = {"data_labels": test_labels}
            agg_scores, single_scores = scorer(optimizer.optimized_pipeline_, test_set)
            score_time = time.time() - optimize_time - start_time
        except Exception as e:
            raise TestError("Testing failed.") from e

    result: _OptimizeScoreResults = {
        "test__scores": agg_scores,
        "test__single__scores": single_scores,
    }
    if return_train_score:
        train_score_context: dict[str, Any] = {}
        with warning_error_context("train_score", context_provider=lambda: train_score_context):
            try:
                train_score_context = {"data_labels": train_labels}
                train_agg_scores, train_single_scores = scorer(optimizer.optimized_pipeline_, train_set)
            except Exception as e:
                raise TestError("Testing failed.") from e
        result["train__scores"] = train_agg_scores
        result["train__single__scores"] = train_single_scores
    if return_times:
        result["debug__score_time"] = score_time
        result["debug__optimize_time"] = optimize_time
    if return_data_labels:
        # Note we always return the train data attribute as it is interesting information independent of the train
        # score and has 0 runtime impact.
        result["train__data_labels"] = train_labels
        result["test__data_labels"] = test_labels
    if return_optimizer:
        # This is the actual trained optimizer. This means that `optimizer.optimized_pipeline_` contains the actual
        # instance of the trained pipeline.
        result["optimizer"] = optimizer
    if return_parameters:
        result["parameters"] = {**hyperparameters, **pure_parameters}
    return result


def _cached_optimize(
    optimizer: BaseOptimize, data: Dataset, hyperparameters: dict, pure_parameters: dict, memory: Memory, optimize_paras
):
    """Set parameters and optimize a pipeline and cache the optimization result.

    This method will cache the training as long as the hyperparameters stay the same.
    Changing the pure parameters will not invalidate the cache.

    """

    # We do not set all paras right away, we first create a cached optimize function that only has the hyper
    # parameters as input.
    # This allows to cache the train results, if the _optimize_and_score is called multiple times with the same hyper
    # parameters.
    # To be sure that nothing "bad" happens here, we also pass in the pipeline class itself to invalidate the cache,
    # in case a completely different pipeline/algorithm is optimized.
    # Ideally the `memory` object used here should only be used once.
    # E.g. for a single a GridSearchCV.
    def cachable_optimize(
        opti: type[BaseOptimize], hyperparas: dict[str, Any], data: Dataset, optimize_params: dict
    ) -> BaseOptimize:
        _ = opti
        return optimizer.set_params(**hyperparas).optimize(data, **optimize_params)

    if not pure_parameters:
        if memory.store_backend is None:
            return optimizer.set_params(**hyperparameters).optimize(data, **optimize_paras)
        optimize_func = memory.cache(cachable_optimize)
        return optimize_func(type(optimizer), hyperparameters, data, optimize_paras)

    optimize_func = memory.cache(cachable_optimize)
    # Optimization must never modify pure parameters, or we have a problem.
    # We check that by calculating the hash of all pure parameters before and after the optimization.
    opti_paras = optimizer.get_params()
    pure_para_subset = {k: opti_paras[k] for k in pure_parameters}
    pure_para_hash = custom_hash(pure_para_subset)
    pipeline_pure_para_hash = custom_hash(_get_nested_paras(pure_para_subset, "pipeline"))

    # This is the actual call to train the optimizer:
    optimizer = optimize_func(type(optimizer), hyperparameters, data, optimize_paras)

    opti_paras = optimizer.get_params()
    optimized_pipeline_paras = optimizer.optimized_pipeline_.get_params()
    # We check that the pure parameters on the optimize object haven't changed and that the pure parameters belonging
    # to the pipeline have not changed in the `optimized_pipeline`.
    # Note, that the first case will never happen with tpcp native Optimizers, but could happen for custom
    # optimizers.
    if pipeline_pure_para_hash != custom_hash(
        {k: optimized_pipeline_paras[k] for k in _get_nested_paras(pure_parameters, "pipeline")}
    ) or pure_para_hash != custom_hash({k: opti_paras[k] for k in pure_parameters}):
        raise ValueError(
            "Optimizing the pipeline modified a parameter marked as `pure`. "
            "This must not happen. "
            "Double check your optimize implementation and the list of pure parameters."
        )

    return optimizer


def _clone_parameter_dict(param_dict: dict | None) -> dict:
    cloned_param_dict = {}
    if param_dict is not None:
        for k, v in param_dict.items():
            cloned_param_dict[k] = clone(v, safe=False)
    return cloned_param_dict


def _reset_parameter_dict(param_dict: dict | None) -> dict:
    reset_param_dict = {}
    if param_dict is not None:
        for k, v in param_dict.items():
            reset_param_dict[k] = reset(v, safe=False)
    return reset_param_dict


_MISSING = object()


def _isolate_composite_child(
    obj: BaseTpcpObject,
    seg: str,
    item_name: str,
    cur_prefix: str,
    item_prefix: str,
    parameters: dict[str, Any],
    cloned_targets: set[tuple[int, str] | tuple[int, str, str]],
    cloned_param_keys: set[str],
    *,
    clone_existing_children: bool,
) -> Any:
    """Resolve and isolate one step through a ``_composite_params`` field; returns next TPCP object or ``_MISSING``."""
    if item_prefix in parameters:
        if item_prefix not in cloned_param_keys and not isinstance(parameters[item_prefix], BaseTpcpObject):
            parameters[item_prefix] = clone(parameters[item_prefix], safe=False)
            cloned_param_keys.add(item_prefix)
        return parameters[item_prefix]

    from_params = cur_prefix in parameters
    comp_seq = parameters[cur_prefix] if from_params else getattr(obj, seg, _MISSING)
    if comp_seq is _MISSING or comp_seq is None:
        return _MISSING
    found_pos, found = next(
        (
            (pos, entry[1])
            for pos, entry in enumerate(comp_seq)
            if isinstance(entry, tuple) and len(entry) == 2 and entry[0] == item_name
        ),
        (-1, _MISSING),
    )
    if found is _MISSING:
        return _MISSING
    if isinstance(found, BaseTpcpObject):
        return found
    if not (from_params or clone_existing_children):
        return _MISSING
    target_id = (id(parameters) if from_params else id(obj), cur_prefix if from_params else seg, item_name)
    if target_id not in cloned_targets:
        new_seq = list(comp_seq)
        new_seq[found_pos] = (item_name, clone(found, safe=False))
        if from_params:
            parameters[cur_prefix] = new_seq
        else:
            setattr(obj, seg, new_seq)
        cloned_targets.add(target_id)
    return _MISSING


_SKLEARN_NAMED_COLLECTION_ATTRS = frozenset({"steps", "estimators", "transformers"})


def _clone_targeted_named_steps(
    val: list[Any] | tuple[Any, ...],
    targeted_names: set[str],
    owner_prefix: str,
    parameters: dict[str, Any],
) -> list[Any] | tuple[Any, ...] | None:
    new_items: list[Any] | None = None
    for idx, entry in enumerate(val):
        if (
            isinstance(entry, tuple)
            and len(entry) >= 2
            and isinstance(entry[0], str)
            and entry[0] in targeted_names
            and f"{owner_prefix}{entry[0]}" not in parameters
        ):
            if new_items is None:
                new_items = list(val)
            new_items[idx] = (entry[0], clone(entry[1], safe=False), *entry[2:])
    if new_items is None:
        return None
    return tuple(new_items) if type(val) is tuple else new_items


def _isolate_non_tpcp_subtree_params(
    boundary_prefix: str, parameters: dict[str, Any], cloned_param_keys: set[str]
) -> None:
    """Clone only grid-supplied values under a non-tpcp boundary that deeper keys will actually mutate."""
    sub_prefix = f"{boundary_prefix}__"
    sub_keys = [k for k in parameters if k.startswith(sub_prefix)]
    nested_sub_keys = [k for k in sub_keys if "__" in k[len(sub_prefix) :]]
    if not nested_sub_keys:
        return
    for key in sub_keys:
        if key in cloned_param_keys or type(parameters[key]) in _IMMUTABLE_ATOMIC_TYPES:
            continue
        val = parameters[key]
        if any(other.startswith(f"{key}__") for other in nested_sub_keys):
            parameters[key] = clone(val, safe=False)
            cloned_param_keys.add(key)
        elif isinstance(val, (list, tuple)):
            owner_part, _, leaf_name = key.rpartition("__")
            if leaf_name not in _SKLEARN_NAMED_COLLECTION_ATTRS:
                continue
            owner_prefix = f"{owner_part}__" if owner_part else ""
            targeted_names = {
                other[len(owner_prefix) :].split("__", 1)[0]
                for other in nested_sub_keys
                if other.startswith(owner_prefix) and "__" in other[len(owner_prefix) :]
            }
            if targeted_names:
                new_seq = _clone_targeted_named_steps(val, targeted_names, owner_prefix, parameters)
                if new_seq is not None:
                    parameters[key] = new_seq
                    cloned_param_keys.add(key)


def _isolate_regular_child(
    obj: BaseTpcpObject,
    seg: str,
    cur_prefix: str,
    parameters: dict[str, Any],
    cloned_targets: set[tuple[int, str] | tuple[int, str, str]],
    cloned_param_keys: set[str],
    *,
    clone_existing_children: bool,
) -> Any:
    """Resolve and isolate one step through a regular attribute; returns next TPCP object or ``_MISSING``."""
    if cur_prefix in parameters:
        if cur_prefix not in cloned_param_keys and not isinstance(parameters[cur_prefix], BaseTpcpObject):
            parameters[cur_prefix] = clone(parameters[cur_prefix], safe=False)
            cloned_param_keys.add(cur_prefix)
        child = parameters[cur_prefix]
        if isinstance(child, BaseTpcpObject):
            return child
        _isolate_non_tpcp_subtree_params(cur_prefix, parameters, cloned_param_keys)
        return _MISSING

    child = getattr(obj, seg, _MISSING)
    if child is _MISSING:
        return _MISSING
    if isinstance(child, BaseTpcpObject):
        return child
    if clone_existing_children:
        target_id = (id(obj), seg)
        if target_id not in cloned_targets:
            setattr(obj, seg, clone(child, safe=False))
            cloned_targets.add(target_id)
    _isolate_non_tpcp_subtree_params(cur_prefix, parameters, cloned_param_keys)
    return _MISSING


def _isolate_non_tpcp_nested_targets(
    pipeline: BaseTpcpObject,
    parameters: dict[str, Any],
    *,
    clone_existing_children: bool = True,
) -> None:
    """Clone only non-tpcp child objects targeted by nested ``set_params`` keys (e.g., ``clf__C``)."""
    nested_keys = [k for k in parameters if "__" in k]
    if not nested_keys:
        return
    cloned_targets: set[tuple[int, str] | tuple[int, str, str]] = set()
    cloned_param_keys: set[str] = set()
    for full_key in nested_keys:
        parts = full_key.split("__")
        obj: Any = pipeline
        prefix = ""
        idx = 0
        while idx < len(parts) - 1 and isinstance(obj, BaseTpcpObject):
            seg = parts[idx]
            cur_prefix = f"{prefix}__{seg}" if prefix else seg
            if seg in getattr(obj, "_composite_params", ()):
                if idx + 1 >= len(parts) - 1:
                    break
                item_name = parts[idx + 1]
                item_prefix = f"{cur_prefix}__{item_name}"
                obj = _isolate_composite_child(
                    obj,
                    seg,
                    item_name,
                    cur_prefix,
                    item_prefix,
                    parameters,
                    cloned_targets,
                    cloned_param_keys,
                    clone_existing_children=clone_existing_children,
                )
                if not isinstance(obj, BaseTpcpObject):
                    _isolate_non_tpcp_subtree_params(item_prefix, parameters, cloned_param_keys)
                prefix = item_prefix
                idx += 2
                continue

            obj = _isolate_regular_child(
                obj,
                seg,
                cur_prefix,
                parameters,
                cloned_targets,
                cloned_param_keys,
                clone_existing_children=clone_existing_children,
            )
            prefix = cur_prefix
            idx += 1
