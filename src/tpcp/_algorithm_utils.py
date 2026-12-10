"""Basic utilities to work with algorithm and pipeline objects."""

from __future__ import annotations

import struct
import types
import warnings
from functools import wraps
from inspect import isclass
from pickle import PicklingError
from typing import TYPE_CHECKING, Any, Concatenate, ParamSpec, TypeVar, cast, overload

import numpy as np
import pandas as pd

from tpcp import Algorithm
from tpcp._base import (
    NOTHING,
    BaseTpcpObject,
    _BaseTpcpObject,
    _get_annotated_fields_of_type,
    _get_param_names_tuple,
    _Nothing,
    _recursive_validate,
)
from tpcp._config import _action_safety_checks
from tpcp._hash import _fast_hash_sequence, custom_hash
from tpcp._parameters import _ParaTypes
from tpcp.exceptions import PotentialUserErrorWarning

ACTION_METHOD_INDICATOR = "__tpcp_action_method"
OPTIMIZE_METHOD_INDICATOR = "__tpcp_optimize_method"

if TYPE_CHECKING:
    from collections.abc import Callable

    from tpcp._algorithm import AlgorithmT


T = TypeVar("T")
K = TypeVar("K")
P = ParamSpec("P")

_PACK_d = struct.Struct("<d").pack
_TRULY_IMMUTABLE_SCALARS = frozenset(
    {
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        bytes,
        range,
        _Nothing,
    }
)
_OBJ_DIR = object.__dir__
_OBJ_REDUCE_EX = object.__reduce_ex__
_OBJ_REDUCE = object.__reduce__
_OBJ_GETSTATE = object.__getstate__
_BASE_NO_RESULT_CLASSES = frozenset({object, _BaseTpcpObject, BaseTpcpObject, Algorithm})


def _is_deeply_immutable(val: Any) -> bool:
    """Return True only when ``val`` cannot be mutated in place (exact built-in types only)."""
    t = type(val)
    if t in _TRULY_IMMUTABLE_SCALARS:
        return True
    if t is tuple:
        return all(type(x) in _TRULY_IMMUTABLE_SCALARS for x in val)
    return False


def _immutable_equal(a: Any, b: Any) -> bool:
    """Exact type- and bit-preserving equality matching ``custom_hash`` for deeply immutable values."""
    if a is b:
        return True
    ta = type(a)
    if ta is not type(b):
        return False
    if ta is float:
        return _PACK_d(a) == _PACK_d(b)
    if ta is tuple:
        return len(a) == len(b) and all(_immutable_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _only_parameter_attrs_present(obj: BaseTpcpObject, active: set[int]) -> bool:  # noqa: PLR0911
    """Return True if we can guarantee ``custom_hash(obj.clone()) == custom_hash(obj)`` without cloning."""
    cls = type(obj)
    if (
        cls.get_params is not BaseTpcpObject.get_params
        or getattr(cls.__clone_param__, "__func__", None) is not BaseTpcpObject.__clone_param__.__func__
        or cls.__reduce_ex__ is not _OBJ_REDUCE_EX
        or cls.__reduce__ is not _OBJ_REDUCE
        or cls.__getstate__ is not _OBJ_GETSTATE
        or not getattr(cls.__init__, "__tpcp_wrapped__", False)
    ):
        return False
    inst_dict = getattr(obj, "__dict__", None)
    if inst_dict is None or obj.__getstate__() is not inst_dict:
        return False
    param_names = _get_param_names_tuple(cls)
    if len(inst_dict) != len(param_names):
        return False
    for name in param_names:
        if name not in inst_dict:
            return False
    obj_id = id(obj)
    if obj_id in active:
        return False
    active.add(obj_id)
    try:
        for name in param_names:
            if not _value_is_clone_invariant(inst_dict[name], active):
                return False
    finally:
        active.remove(obj_id)
    return True


_OBJECT_DTYPE = np.dtype("O")


def _value_is_clone_invariant(val: Any, active: set[int]) -> bool:  # noqa: PLR0911
    """Return True when cloning ``val`` is guaranteed to preserve its exact serialized state."""
    t = type(val)
    if t in _TRULY_IMMUTABLE_SCALARS:
        return True
    if isinstance(val, BaseTpcpObject):
        return _only_parameter_attrs_present(val, active)
    if t is np.ndarray:
        return not val.dtype.hasobject
    if t is pd.DataFrame:
        return not val.attrs and all(d != _OBJECT_DTYPE for d in val.dtypes)
    if t is pd.Series:
        return not val.attrs and val.dtype != _OBJECT_DTYPE
    if t is list or t is tuple:
        val_id = id(val)
        if val_id in active:
            return False
        active.add(val_id)
        try:
            return all(_value_is_clone_invariant(x, active) for x in val)
        finally:
            active.remove(val_id)
    if t is dict:
        val_id = id(val)
        if val_id in active:
            return False
        active.add(val_id)
        try:
            return all(
                _value_is_clone_invariant(k, active) and _value_is_clone_invariant(v, active) for k, v in val.items()
            )
        finally:
            active.remove(val_id)
    return False


@overload
def _split_returns(values: tuple[T, K]) -> tuple[T, K]: ...


@overload
def _split_returns(values: T) -> tuple[T, tuple[_Nothing, _Nothing]]: ...


def _split_returns(values):
    if isinstance(values, (list, tuple)):
        value, other = values
    else:
        value = values
        other = (NOTHING, NOTHING)
    return value, other


def get_action_method(instance: type[Algorithm] | Algorithm, method_name: str | None = None) -> Callable:
    """Get the action method for an Algorithm.

    If method_name is None, the primary action method is returned (the one listed first in `Algorithm._action_methods`).
    Otherwise, the action method belonging to the respective name is returned.
    """
    method_names = get_action_methods_names(instance)
    if method_name is not None:
        if method_name not in method_names:
            raise ValueError(
                "`method_name` must be one of the specified action methods of the algorithm. "
                f"Valid ones are {method_names}"
            )
    else:
        method_name = method_names[0]
    return getattr(instance, method_name)


def get_action_methods_names(instance_or_cls: type[Algorithm] | Algorithm) -> tuple[str, ...]:
    """Get the names of all action methods of a class.

    This basically returns `instance_or_cls._action_method`, but ensures that the return type is a tuple.
    """
    method_names = instance_or_cls._action_methods
    if isinstance(method_names, str):
        method_names = (method_names,)
    if not isinstance(method_names, tuple) and len(method_names) == 0:
        if isclass(instance_or_cls):
            instance_or_cls = cast("type[Algorithm]", instance_or_cls)
            name = instance_or_cls.__name__
        else:
            name = type(instance_or_cls).__name__
        raise ValueError(f"`_action_methods` of {name} must either be a string or a tuple of strings.")
    return method_names


def get_action_params(instance: Algorithm) -> dict[str, Any]:
    """Get all "Action Params" / "Other Parameters" of the Algorithm.

    Action params are all parameters passed as input to the action method.

    Note: We do not magically set these values on the algorithm instance. Instead, the developer of the algorithms must
    implement the algorithm to follow this convention.

    In general, this function is not that useful but might be used for debugging purposes.

    Returns
    -------
    params : dict
        Parameter names mapped to their values.

    """
    params = instance.get_params()
    attrs = {
        v: getattr(instance, v)
        for v in vars(instance)
        if not v.endswith("_") and not v.startswith("_") and v not in params
    }
    return attrs


def _collect_class_trailing_attrs(cls: type) -> set[str] | None:
    class_trailing: set[str] | None = None
    for base in cls.__mro__:
        if base in _BASE_NO_RESULT_CLASSES:
            continue
        for name in base.__dict__:
            if name.endswith("_") and not name.startswith("__"):
                if class_trailing is None:
                    class_trailing = set()
                class_trailing.add(name)
    return class_trailing


def get_results(instance: Algorithm) -> dict[str, Any]:  # noqa: C901
    """Get all Results of the Algorithm.

    "Results" or "Attributes" are all values considered results of the algorithm.
    They are indicated by a trailing "_" in their name.
    The values are only populated after the action method of the algorithm was called.

    Returns
    -------
    params : dict
        Parameter names mapped to their values.

    Raises
    ------
    AttributeError
        If one or more of the attributes are not retrievable from the instance.
        This usually indicates that the action method was not called yet.

    """
    cls = type(instance)
    if cls.__dir__ is _OBJ_DIR:
        class_trailing = _collect_class_trailing_attrs(cls)
        attrs: dict[str, Any] = {}
        inst_dict = getattr(instance, "__dict__", None)
        if inst_dict is not None:
            for name, val in inst_dict.items():
                if (
                    name.endswith("_")
                    and not name.startswith("__")
                    and (class_trailing is None or name not in class_trailing)
                    and not isinstance(val, types.MethodType)
                ):
                    attrs[name] = val
        if class_trailing is not None:
            for name in class_trailing:
                val = getattr(instance, name)
                if not isinstance(val, types.MethodType):
                    attrs[name] = val
        return attrs

    attrs = {}
    for v in dir(instance):
        if v.endswith("_") and not v.startswith("__"):
            val = getattr(instance, v)
            if not isinstance(val, types.MethodType):
                attrs[v] = val
    return attrs


def is_action_applied(instance: Algorithm) -> bool:
    """Check if the action method was already called/results were generated."""
    cls = type(instance)
    if cls.__dir__ is _OBJ_DIR:
        inst_dict = getattr(instance, "__dict__", None)
        if inst_dict is not None:
            for name, val in inst_dict.items():
                if name.endswith("_") and not name.startswith("__") and not isinstance(val, types.MethodType):
                    return True
        for base in cls.__mro__:
            if base in _BASE_NO_RESULT_CLASSES:
                continue
            for name in base.__dict__:
                if name.endswith("_") and not name.startswith("__"):
                    val = getattr(instance, name)
                    if not isinstance(val, types.MethodType):
                        return True
        return False
    return len(get_results(instance)) != 0


def _check_safe_run(algorithm: AlgorithmT, old_method: Callable, *args: Any, **kwargs: Any) -> AlgorithmT:  # noqa: C901, PLR0912, PLR0915
    """Run the pipeline and check that run behaved as expected."""
    if not _action_safety_checks.get():
        return (
            old_method(*args, **kwargs) if hasattr(old_method, "__self__") else old_method(algorithm, *args, **kwargs)
        )

    algo_cls = type(algorithm)
    use_fast_params = algo_cls.get_params is BaseTpcpObject.get_params
    before_mutables: list[Any] = []
    mutable_names: list[str] = []
    before_immutables: list[tuple[str, Any]] = []
    if use_fast_params:
        if not algo_cls.__dict__.get("__tpcp_validated_hidden__", False):
            _recursive_validate(algo_cls)
        param_names = _get_param_names_tuple(algo_cls)
        for name in param_names:
            val = getattr(algorithm, name)
            if _is_deeply_immutable(val):
                before_immutables.append((name, val))
            else:
                mutable_names.append(name)
                before_mutables.append(val)
        before_mutable_hash = _fast_hash_sequence(before_mutables) if before_mutables else None
    else:
        before_paras = algorithm.get_params(deep=False)
        for k, v in before_paras.items():
            if _is_deeply_immutable(v):
                before_immutables.append((k, v))
            else:
                mutable_names.append(k)
                before_mutables.append(v)
        before_keys = before_paras.keys()
        before_mutable_hash = _fast_hash_sequence(before_mutables) if before_mutables else None

    # In this case the method is already bound and we do not need to pass the algo as first argument
    output: AlgorithmT = (
        old_method(*args, **kwargs) if hasattr(old_method, "__self__") else old_method(algorithm, *args, **kwargs)
    )

    modified = False
    if use_fast_params:
        for name, expected in before_immutables:
            after_val = getattr(algorithm, name)
            if after_val is not expected and not _immutable_equal(expected, after_val):
                modified = True
                break
        if not modified and mutable_names:
            after_mutables = [getattr(algorithm, name) for name in mutable_names]
            if _fast_hash_sequence(after_mutables) != before_mutable_hash:
                modified = True
    else:
        after_paras = algorithm.get_params(deep=False)
        if after_paras.keys() != before_keys:
            modified = True
        else:
            for k, expected in before_immutables:
                after_val = after_paras[k]
                if after_val is not expected and not _immutable_equal(expected, after_val):
                    modified = True
                    break
            if not modified and mutable_names:
                after_mutables = [after_paras[k] for k in mutable_names]
                if _fast_hash_sequence(after_mutables) != before_mutable_hash:
                    modified = True

    if modified:
        raise ValueError(
            f"Running `{old_method.__name__}` of {algo_cls.__name__} did modify the parameters of the "
            "algorithm. "
            "This must not happen to make sure individual runs of the algorithm/pipeline are independent.\n\n"
            "This usually happens when you use an algorithm object or other mutable objects as a parameter to your "
            "algorithm/pipeline. "
            "In this case, make sure you call `algo_object.clone()` or more general `clone(mutable_input)` on the "
            f"object within the `{old_method.__name__}` method before modifying the mutable or running the nested "
            "algorithm."
        )
    if not isinstance(output, algo_cls):
        raise TypeError(
            f"The `{old_method.__name__}` method of {algo_cls.__name__} must return `self` or in rare cases a "
            f"new instance of {algo_cls.__name__}. "
            f"But the return value had the type {type(output)}."
        )
    if not is_action_applied(output):
        raise ValueError(
            f"Running the `{old_method.__name__}` method of {algo_cls.__name__} did not set any results on the "
            "output. "
            f"Make sure the `{old_method.__name__}` method sets the result values as expected as class attributes and "
            f"all names of result attributes have a trailing `_` to mark them as such."
        )
    return output


def make_action_safe(action_method: Callable[P, T]) -> Callable[P, T]:
    """Mark a method as an "action" and apply a set of runtime checks to prevent implementation errors.

    This decorator marks a method as action.
    Each algorithm is expected to have at least one action method.
    For pipelines this action method is called "run".
    This means, when implementing a custom action or run method, it must always be wrapped in this decorator.

    Besides registering the method, the following things are checked at runtime:

        - The action method must return `self` (or at least an instance of the algorithm or pipeline)
        - The action method must set result attributes on the pipeline
        - All result attributes must have a trailing `_` in their name
        - The action method must not modify the input parameters of the pipeline

    In general, we recommend to just apply this decorator to all custom action methods.
    The runtime overhead is usually small enough to not make a difference.

    Notes
    -----
    Parameter checks hash ``get_params(deep=False)``. Hashing already includes each parameter object's serialized
    nested state, including fitted sklearn model state. Nested ``get_params`` methods are not called separately;
    changes omitted by a parameter object's serialization cannot be detected by these checks.
    All action checks can be disabled with ``tpcp.set_config(action_safety_checks=False)`` or temporarily with
    ``tpcp.config_context(action_safety_checks=False)``. The action itself still runs and its exceptions propagate.

    Examples
    --------
    >>> from tpcp import Algorithm, make_action_safe
    >>> class MyAlgorithm(Algorithm):
    ...     @make_action_safe
    ...     def detect(self, data, sampling_rate_hz):
    ...         ...
    ...         return self

    """
    if getattr(action_method, ACTION_METHOD_INDICATOR, False) is True:
        # It seems like the decorator was already applied and we do not want to apply it multiple times and run
        # duplicated checks.
        return action_method

    @wraps(action_method)
    def safe_wrapped(*args: P.args, **kwargs: P.kwargs) -> AlgorithmT:
        if not _action_safety_checks.get():
            return action_method(*args, **kwargs)
        self: AlgorithmT = args[0]
        if action_method.__name__ not in get_action_methods_names(self):
            warnings.warn(
                "The `make_action_safe` decorator should only be applied to an action method "
                f"({get_action_methods_names(self)} for {type(self)}) of an algorithm or methods. "
                f"To register an action method add the following to the class definition of {type(self)}:\n\n"
                f"`    _action_methods = ({action_method.__name__},)`\n\n"
                "Or append it to the tuple, if it already exists.",
                PotentialUserErrorWarning,
                stacklevel=2,
            )
        return _check_safe_run(self, action_method, *args[1:], **kwargs)

    setattr(safe_wrapped, ACTION_METHOD_INDICATOR, True)
    return cast("Callable[P, T]", safe_wrapped)


def _get_nested_opti_paras(
    algorithm: BaseTpcpObject, opti_para_names: list[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    paras = algorithm.get_params(deep=True)
    opti_set = set(opti_para_names)
    opti_prefixes = tuple(o + "__" for o in opti_para_names)
    optimizable_paras = {}
    other_paras = {}
    for p, v in paras.items():
        if p in opti_set or p.startswith(opti_prefixes):
            # For each optimizable parameter, we also add all children, as they are also allowed to change,
            # if the parent is allowed to.
            optimizable_paras[p] = v
        else:
            other_paras[p] = v
    # We need to exclude "parent" objects, when a nested para is marked as optimizable
    # Because, if the nested para changes, the parent para will change as well, and we can not do anything about it.
    for p in optimizable_paras:
        if "__" in p:
            parent_name = p.rsplit("__", 1)[0]
            other_paras.pop(parent_name, None)

    return optimizable_paras, other_paras


def _snapshot_param_dict(params: dict[str, Any]) -> dict[str, tuple[bool, Any]]:
    return {k: (True, v) if _is_deeply_immutable(v) else (False, custom_hash(v)) for k, v in params.items()}


def _param_snapshots_equal(before: dict[str, tuple[bool, Any]], after: dict[str, Any]) -> bool:
    if before.keys() != after.keys():
        return False
    for k, (is_imm, expected) in before.items():
        after_val = after[k]
        if is_imm:
            if after_val is not expected and not _immutable_equal(expected, after_val):
                return False
        elif custom_hash(after_val) != expected:
            return False
    return True


def _check_safe_optimize(  # noqa: C901, PLR0912
    algorithm: AlgorithmT,
    old_method: Callable[Concatenate[AlgorithmT, P], AlgorithmT | tuple[AlgorithmT, T]],
    *args: Any,
    **kwargs: Any,
) -> AlgorithmT | tuple[AlgorithmT, T]:
    # record the state of the pipeline to make an educated guess if the optimization works
    opti_para_names = _get_annotated_fields_of_type(algorithm, _ParaTypes.OPTI)
    optimizable_paras, other_paras = _get_nested_opti_paras(algorithm, opti_para_names)
    if len(optimizable_paras) == 0:
        raise ValueError(
            f"No parameter of {type(algorithm).__name__} was marked as optimizable. "
            "Mark at least one; parameter with the `OptiPara`/`OptimizablePara` annotation to use "
            "`self_optimize`."
        )
    before_opti_snapshots = _snapshot_param_dict(optimizable_paras)
    # Precalculate individual snapshots once before optimization so mutable changes are captured without double hashing.
    before_other_snapshots = _snapshot_param_dict(other_paras)

    optimized_algorithm: AlgorithmT
    if hasattr(old_method, "__self__"):
        # In this case the method is already bound and we do not need to pass the algo as first argument
        optimized_algorithm, other_returns = _split_returns(old_method(*args, **kwargs))
    else:
        optimized_algorithm, other_returns = _split_returns(old_method(algorithm, *args, **kwargs))
    if old_method.__name__ == "self_optimize" and other_returns != (NOTHING, NOTHING):
        raise ValueError(
            "Calling `self_optimize` returned further return values beside `self`."
            "If you want to return other results besides the optimized pipeline itself, implement and "
            "use `self_optimize_with_info` instead of `self_optimize`."
        )
    if old_method.__name__ == "self_optimize_with_info" and other_returns == (NOTHING, NOTHING):
        raise ValueError(
            "Calling `self_optimize_with_info` returned only a single result."
            "This method is expected to return the optimized pipline/algorithm AND additional "
            "information from the optimization process."
            "If you don't have additional information to return, use/implement `self_optimize` instead "
            "of `self_optimize_with_info` or return `None` as additional information."
        )
    if not isinstance(optimized_algorithm, type(algorithm)):
        raise TypeError(
            "Calling `self_optimize`/`self_optimize_with_info` did not return an instance of the algorithm/pipeline "
            "itself! Normally, this method should return `self`."
        )
    # Check that no non-parameter attributes were changed/added during optimization.
    # When we can prove clone-invariance directly from __dict__ keys, skip cloning and double hashing.
    if not _only_parameter_attrs_present(optimized_algorithm, set()):
        after_hash = custom_hash(optimized_algorithm)
        after_hash_after_clone = custom_hash(optimized_algorithm.clone())
        if after_hash_after_clone != after_hash:
            raise RuntimeError(
                "Optimizing seems to have changed class attributes that are not parameters (i.e. not provided in the "
                "`__init__`). "
                "This can lead to unexpected issues!"
            )

    # Check which parameters have been modified.
    # Only parameters marked as "Optimizable" are allowed to change.
    after_optimizable_paras, after_other_paras = _get_nested_opti_paras(algorithm, opti_para_names)
    removed_paras = before_other_snapshots.keys() - after_other_paras.keys()
    added_paras = after_other_paras.keys() - before_other_snapshots.keys()
    changed_paras = []
    for k in before_other_snapshots.keys() - removed_paras:
        is_imm, expected = before_other_snapshots[k]
        after_val = after_other_paras[k]
        if is_imm:
            if after_val is not expected and not _immutable_equal(expected, after_val):
                changed_paras.append(k)
        elif custom_hash(after_val) != expected:
            changed_paras.append(k)

    if removed_paras or added_paras or changed_paras:
        changed_paras.sort()
        changed_paras.extend([f"{p} (removed)" for p in sorted(removed_paras)])
        changed_paras.extend([f"{p} (added)" for p in sorted(added_paras)])
        raise RuntimeError(
            "Optimizing the pipeline has modified the following parameters, that were not marked as optimizable: "
            f"{changed_paras}. "
            "Double check the implementation of `self_optimize`/`self_optimize_with_info` and either mark the changing "
            "parameters as optimizable by adding `OptiPara`/`OptimizableParameter` as type annotation or make sure "
            "that they are not accidentally modified in your implementation."
        )
    if _param_snapshots_equal(before_opti_snapshots, after_optimizable_paras):
        # If none of the optimizable parameters changed, something might have gone wrong.
        warnings.warn(
            "Optimizing the algorithm doesn't seem to have changed any of the parameters marked as optimizable "
            f"({optimizable_paras}). "
            "This could indicate an implementation error of the `self_optimize` method.",
            PotentialUserErrorWarning,
            stacklevel=2,
        )
    if other_returns != (NOTHING, NOTHING):
        return optimized_algorithm, other_returns
    return optimized_algorithm


def make_optimize_safe(self_optimize_method: Callable[P, T]) -> Callable[P, T]:
    """Apply a set of runtime checks to a custom `self_optimize` method to prevent implementation errors.

    The following things are checked:

        - The `self_optimize` method must return `self` (or at least an instance of the algorithm or pipeline).
        - The `self_optimize` method must only modify input parameters of the pipeline and not any other attributes.
        - The `self_optimize` method should modify at least one of the input parameters (this doesn't raise an error,
          but just a warning).

    In general, we recommend to just apply this decorator to all custom `self_optimize` methods.
    The runtime overhead is usually small enough to not make a difference.

    The only execption are custom pipelines that you only optimize using the :class:`~tpcp.optimize.Optimize` wrapper.
    This wrapper will apply the same runtime checks anyway.
    However, it doesn't hurt to apply it as decorator as well.
    We make sure that the cheks will still only be performed once.

    Examples
    --------
    >>> from tpcp import Algorithm, make_optimize_safe
    >>> class MyAlgorithm(Algorithm):
    ...     def __init__(self, para_1: int = 4):
    ...         self.para_1 = para_1
    ...
    ...     @make_optimize_safe
    ...     def self_optimize(self, train_data, **kwargs):
    ...         # find a better value for para_1 based on the provided trainings data
    ...         better_value_for_para_1 = 5
    ...         self.para_1 = better_value_for_para_1
    ...         return self

    """
    if getattr(self_optimize_method, OPTIMIZE_METHOD_INDICATOR, False) is True:
        # It seems like the decorator was already applied, and we do not want to apply it multiple times and run
        # duplicated checks.
        return self_optimize_method

    @wraps(self_optimize_method)
    def safe_wrapped(self: Algorithm, *args: P.args, **kwargs: P.kwargs) -> T:
        if self_optimize_method.__name__ not in ("self_optimize", "self_optimize_with_info"):
            warnings.warn(
                "The `make_optimize_safe` decorator is only meant for the `self_optimize` method, but you applied it "
                f"to the `{self_optimize_method.__name__}` method.",
                PotentialUserErrorWarning,
                stacklevel=2,
            )
        try:
            return _check_safe_optimize(self, self_optimize_method, *args, **kwargs)
        except PicklingError as e:
            raise ValueError(
                "We had trouble hashing your class instance."
                "This is required to run the safety checks for the optimize method. "
                "This usually happens, if your pipeline or algorithm or one of its parameters is based "
                "on a dynamically defined class (e.g. a class defined within a function). "
                "Try defining your classes on a module level. "
                "If this is not possible for you, you need to disable the safety checks."
            ) from e

    setattr(safe_wrapped, OPTIMIZE_METHOD_INDICATOR, True)
    return cast("Callable[P, T]", safe_wrapped)
