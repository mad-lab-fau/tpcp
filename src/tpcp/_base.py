"""Private base classes for tpcp.

These classes are in a separate module to avoid circular imports.
In basically all cases, you do not need them.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import io
import sys
import types
import warnings
from collections import defaultdict
from functools import wraps
from itertools import islice
from reprlib import Repr
from textwrap import TextWrapper
from types import MethodWrapperType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Concatenate,
    Generic,
    Literal,
    ParamSpec,
    Self,
    TypeVar,
    cast,
    get_args,
    get_origin,
)

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from tpcp._config import _runtime_safety_checks
from tpcp._parameters import _ParaTypes
from tpcp._utils._general import _DEVNULL
from tpcp.exceptions import (
    MutableDefaultsError,
    PotentialUserErrorWarning,
    ValidationError,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

T = TypeVar("T")
P = ParamSpec("P")
BaseTpcpObjectT = TypeVar("BaseTpcpObjectT", bound="BaseTpcpObject")
_BaseTpcpObjectT = TypeVar("_BaseTpcpObjectT", bound="_BaseTpcpObject")

_repr_limits = Repr()
_repr_limits.maxstring = 72
_column_repr_limits = Repr()
_column_repr_limits.maxstring = 24


def _dtype_summary(dtype: object) -> str:
    description = str(dtype)
    return description if len(description) <= 32 else description[:29] + "..."


def _wrap_repr_lines(representation: str) -> str:
    """Keep deeply indented representation lines within the display width."""
    lines = []
    for line in representation.splitlines():
        content = line.lstrip(" ")
        indent = len(line) - len(content)
        rendered_line = line
        if indent > 40:
            rendered_line = " " * 40 + "... " + content
            indent = 40
        if len(rendered_line) <= 88:
            lines.append(rendered_line)
            continue
        wrapper = TextWrapper(
            width=88,
            initial_indent=" " * indent,
            subsequent_indent=" " * (indent + 2),
            break_long_words=True,
            break_on_hyphens=False,
            replace_whitespace=False,
        )
        lines.extend(wrapper.wrap(rendered_line[indent:]))
    return "\n".join(lines)


def _is_complex_repr_parameter(value: object, rendered: str) -> bool:
    return isinstance(value, (BaseTpcpObject, pd.DataFrame, pd.Series, pd.Index, np.ndarray, list, tuple, dict)) or (
        "\n" in rendered or len(rendered) > 80
    )


def _matches_repr_default(value: Any, default: Any) -> bool:  # noqa: C901, PLR0911
    """Compare parameter defaults without ambiguous array truth values."""
    if isinstance(default, CloneFactory):
        default = default.default_value
    if type(value) is not type(default):
        return False
    if value is default:
        return True
    if isinstance(value, (float, np.floating)) and np.isnan(value) and np.isnan(default):
        return True
    if isinstance(value, (BaseTpcpObject, BaseEstimator)):
        params = value.get_params(deep=False)
        default_params = default.get_params(deep=False)
        return params.keys() == default_params.keys() and all(
            _matches_repr_default(param, default_params[name]) for name, param in params.items()
        )
    if isinstance(value, pd.Series):
        return (
            _matches_repr_default(value.name, default.name)
            and _matches_repr_default(list(value.index.names), list(default.index.names))
            and value.equals(default)
        )
    if isinstance(value, pd.DataFrame):
        return (
            _matches_repr_default(list(value.index.names), list(default.index.names))
            and _matches_repr_default(list(value.columns.names), list(default.columns.names))
            and value.equals(default)
        )
    if isinstance(value, pd.Index):
        return _matches_repr_default(list(value.names), list(default.names)) and value.equals(default)
    if isinstance(value, np.ndarray):
        return bool(np.array_equal(value, default, equal_nan=np.issubdtype(value.dtype, np.number)))
    if isinstance(value, (list, tuple)):
        return len(value) == len(default) and all(
            _matches_repr_default(item, default_item) for item, default_item in zip(value, default, strict=True)
        )
    if isinstance(value, dict):
        return value.keys() == default.keys() and all(
            _matches_repr_default(item, default[key]) for key, item in value.items()
        )
    try:
        equal = value == default
    except (TypeError, ValueError):
        return False
    return isinstance(equal, (bool, np.bool_)) and bool(equal)


def _data_summary(value: object) -> str | None:
    """Describe array-like parameter data without printing its values."""
    if isinstance(value, pd.DataFrame):
        columns = []
        for column in islice(value.columns, 6):
            rendered = _column_repr_limits.repr(column)
            if len(", ".join([*columns, rendered])) > 36:
                break
            columns.append(rendered)
        if len(columns) < len(value.columns):
            columns.append("...")
        return f"DataFrame(shape={value.shape}, columns=[{', '.join(columns)}])"
    if isinstance(value, pd.Series):
        return (
            f"Series(shape={value.shape}, name={_column_repr_limits.repr(value.name)}, "
            f"dtype={_dtype_summary(value.dtype)})"
        )
    if isinstance(value, pd.Index):
        return f"Index(shape={value.shape}, dtype={_dtype_summary(value.dtype)})"
    if isinstance(value, np.ndarray):
        return f"ndarray(shape={value.shape}, dtype={_dtype_summary(value.dtype)})"
    return None


def _repr_value(value: object) -> str:
    """Format a parameter value while keeping nested structure visible."""
    if (summary := _data_summary(value)) is not None:
        return summary
    if isinstance(value, BaseTpcpObject):
        return repr(value)
    if isinstance(value, (list, tuple, dict)):
        items = value.items() if isinstance(value, dict) else enumerate(value)
        lines = [f"{type(value).__name__}[{len(value)}]"]
        for key, child in islice(items, 5):
            rendered = _repr_value(child).splitlines()
            key_repr = _column_repr_limits.repr(key)
            if len(key_repr) > 40:
                key_repr = key_repr[:37] + "..."
            label = f"  {key_repr}:"
            if len(label) + 1 + len(rendered[0]) <= 80:
                lines.append(f"{label} {rendered[0]}")
                lines.extend(f"  {line}" for line in rendered[1:])
            else:
                lines.append(label)
                lines.extend(f"    {line}" for line in rendered)
        if len(value) > 5:
            lines.append(f"  ... ({len(value) - 5} more)")
        return "\n".join(lines)
    return _repr_limits.repr(value)


class _Nothing:
    """Sentinel class to indicate the lack of a value when ``None`` is ambiguous.

    ``_Nothing`` is a singleton. There is only ever one of it.

    This implementation is taken from the attrs package.
    """

    _singleton: _Nothing | None = None

    def __new__(cls) -> _Nothing:
        if _Nothing._singleton is None:
            _Nothing._singleton = super().__new__(cls)
        return _Nothing._singleton

    def __repr__(self) -> str:
        return "NOTHING"

    def __bool__(self) -> Literal[False]:
        return False

    def __len__(self) -> Literal[0]:
        return 0  # __bool__ for Python 2


NOTHING = _Nothing()
"""
Sentinel to indicate the lack of a value when ``None`` is ambiguous.
"""

_SENTINEL = object()

_IMMUTABLE_ATOMIC_TYPES = frozenset(
    {
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        bytes,
        type,
        types.FunctionType,
        types.BuiltinFunctionType,
        types.BuiltinMethodType,
        range,
        type(Ellipsis),
        type(NotImplemented),
        _Nothing,
        np.bool_,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.intc,
        np.uintc,
        np.intp,
        np.uintp,
        np.longlong,
        np.ulonglong,
        np.float16,
        np.float32,
        np.float64,
        np.longdouble,
        np.complex64,
        np.complex128,
        np.clongdouble,
        np.str_,
        np.bytes_,
        np.datetime64,
        np.timedelta64,
    }
)


def _get_init_meta(cls: type[_BaseTpcpObject]) -> tuple[dict[str, inspect.Parameter], tuple[str, ...], bool]:
    """Return cached (defaults_dict, sorted_param_names, has_var_positional) for ``cls.__init__``."""
    init = cls.__init__
    sig_attr = getattr(init, "__signature__", None)
    cache = cls.__dict__.get("__tpcp_init_meta_cache__")
    if cache is not None and cache[0] is init and cache[1] is sig_attr:
        return cache[2], cache[3], cache[4]

    if init is object.__init__ or isinstance(init, MethodWrapperType):
        defaults: dict[str, inspect.Parameter] = {}
        param_names: tuple[str, ...] = ()
        has_var_pos = False
    else:
        init_signature = inspect.signature(init)
        defaults = {k: p for k, p in init_signature.parameters.items() if p.name != "self" and p.kind != p.VAR_KEYWORD}
        has_var_pos = any(p.kind == p.VAR_POSITIONAL for p in defaults.values())
        param_names = tuple(sorted(defaults))

    cls.__tpcp_init_meta_cache__ = (init, sig_attr, defaults, param_names, has_var_pos)
    return defaults, param_names, has_var_pos


def _get_init_defaults(cls: type[_BaseTpcpObject]) -> dict[str, inspect.Parameter]:
    defaults, _, _ = _get_init_meta(cls)
    return defaults


def _get_param_names_tuple(cls: type[_BaseTpcpObject]) -> tuple[str, ...]:
    _, param_names, has_var_pos = _get_init_meta(cls)
    if has_var_pos:
        raise RuntimeError(
            "tpcp algorithms and pipelines should always specify their parameters in the signature of their "
            f"__init__ (no varargs). {cls} doesn't follow this convention."
        )
    return param_names


_init_implementation_hint = (
    "All classes in using tpcp must set all parameters passed to the init as parameter "
    "without any modification.\n\n"
    "A typical `__init__` method should look like this:\n\n"
    ">>> def __init__(self, para_1, para_2):\n"
    ">>>     self.para_1 = para_1\n"
    ">>>     self.para_2 = para_2\n"
    "\nAny additional logic to validate parameters or set complicated defaults should be "
    "done at the start of the action method, not in the init.\n"
    "The reason for this is that you can modify parameters after the init has run. "
    "In case relevant logic is contained in the `__init__` method, this logic would be "
    "skipped, if parameters are modified after the init using `set_params`."
)


def _is_latest_init_in_mro(cls, instance):
    """Check if cls.__init__ is the first __init__ in the MRO of instance."""
    mro = type(instance).__mro__

    # Find the first class in MRO that defines its own __init__
    first_with_init = next((c for c in mro if "__init__" in c.__dict__), None)

    return first_with_init is cls


def _raise_init_param_error(cls: type[_BaseTpcpObject], param_name: str, set_value: Any) -> None:
    if set_value is _SENTINEL:
        raise RuntimeError(
            f"The class `{cls.__name__}`  did not set the parameter `{param_name}` in its init.\n\n"
            f"{_init_implementation_hint}"
        )
    raise RuntimeError(
        f"The class `{cls.__name__}` or one of its parent classes modified the parameter `{param_name}` in its "
        "init. "
        f"The value available as {cls.__name__}.{param_name} is not identical to the value passed to the init with "
        f"the same name.\n\n{_init_implementation_hint}"
    )


def _replace_defaults_wrapper(  # noqa: C901, PLR0915
    cls: type[_BaseTpcpObjectT], old_init: Callable[Concatenate[_BaseTpcpObjectT, P], T]
) -> Callable[Concatenate[_BaseTpcpObjectT, P], T]:
    """Decorate an init to create new instances of mutable defaults.

    This should only be used in combination with `default` and will be applied as part of `__init_subclass`.
    Direct usage of this decorator should not be required.
    """
    # Validate no *args and precompute signature parameter binding layout once at class definition time.
    _get_param_names_tuple(cls)
    init_defaults = _get_init_defaults(cls)

    pos_only_params: list[tuple[str, Any]] = []
    pos_or_kw_params: list[tuple[str, Any]] = []
    kw_only_params: list[tuple[str, Any]] = []
    for name, param in init_defaults.items():
        kind = param.kind
        if kind == inspect.Parameter.POSITIONAL_ONLY:
            pos_only_params.append((name, param.default))
        elif kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
            pos_or_kw_params.append((name, param.default))
        elif kind == inspect.Parameter.KEYWORD_ONLY:
            kw_only_params.append((name, param.default))

    pos_params = tuple(pos_only_params + pos_or_kw_params)
    n_pos_only = len(pos_only_params)
    n_pos_params = len(pos_params)
    kw_only_tuple = tuple(kw_only_params)
    all_kw_params = tuple(pos_or_kw_params + kw_only_params)
    no_pos_only = n_pos_only == 0
    sentinel = _SENTINEL
    base_factory_cls = BaseFactory

    @wraps(old_init)
    def new_init(self: _BaseTpcpObjectT, *args: P.args, **kwargs: P.kwargs) -> None:  # noqa: C901, PLR0912
        # Call the old init first; Python validates argument counts/names/duplicates for us.
        old_init(self, *args, **kwargs)
        # Only run checks once the outermost __init__ in the MRO finishes.
        inst_cls = type(self)
        if (
            inst_cls is not cls
            and inst_cls.__init__ is not new_init
            and ("__init__" in inst_cls.__dict__ or not _is_latest_init_in_mro(cls, self))
        ):
            return

        if not args and no_pos_only:
            for name, default in all_kw_params:
                passed_value = kwargs.get(name, default)
                set_value = getattr(self, name, sentinel)
                if set_value is not passed_value:
                    _raise_init_param_error(cls, name, set_value)
                if isinstance(set_value, base_factory_cls):
                    setattr(self, name, set_value.get_value())
            return

        n_args = len(args)
        for i in range(n_args):
            name = pos_params[i][0]
            passed_value = args[i]
            set_value = getattr(self, name, sentinel)
            if set_value is not passed_value:
                _raise_init_param_error(cls, name, set_value)
            if isinstance(set_value, base_factory_cls):
                setattr(self, name, set_value.get_value())

        if n_args < n_pos_only:
            for i in range(n_args, n_pos_only):
                name, passed_value = pos_params[i]
                set_value = getattr(self, name, sentinel)
                if set_value is not passed_value:
                    _raise_init_param_error(cls, name, set_value)
                if isinstance(set_value, base_factory_cls):
                    setattr(self, name, set_value.get_value())

        rem_start = n_args if n_args > n_pos_only else n_pos_only
        for i in range(rem_start, n_pos_params):
            name, default = pos_params[i]
            passed_value = kwargs.get(name, default)
            set_value = getattr(self, name, sentinel)
            if set_value is not passed_value:
                _raise_init_param_error(cls, name, set_value)
            if isinstance(set_value, base_factory_cls):
                setattr(self, name, set_value.get_value())

        for name, default in kw_only_tuple:
            passed_value = kwargs.get(name, default)
            set_value = getattr(self, name, sentinel)
            if set_value is not passed_value:
                _raise_init_param_error(cls, name, set_value)
            if isinstance(set_value, base_factory_cls):
                setattr(self, name, set_value.get_value())

    # This is just for introspection, in case we want to know if we have a modified init.
    new_init.__tpcp_wrapped__ = True

    return cast("Callable[Concatenate[_BaseTpcpObjectT, P], T]", new_init)


def _retry_eval_with_missing_locals(
    expression: str,
    globalns: dict[str, Any] | None = None,
    localns: dict[str, Any] | None = None,
) -> Any:
    globalns = globalns or {}
    localns = localns or {}
    # We make a copy to not overwrite the input dict
    localns = {**localns}

    # That seems scary :D Let's see if this causes any issues
    # We use a value here instead of a "while True" to not get the program stuck in an endless loop.
    for _ in range(100):
        try:
            val = eval(expression, globalns, localns)
            break
        except NameError as e:
            missing = str(e).split("'")[1]
            localns[missing] = None
        except AttributeError as e:
            raise RuntimeError(
                "You ran into an edge case of the builtin type resolver. "
                "This happens if you use a nested type annotation that is only valid during runtime. "
                "This usually happens if you are using a `if TYPE_CHECKING:` guard for some of your imports to avoid "
                "circular dependencies.\n"
                "For most of these cases we have a built in workaround, but only if you provide the type directly and "
                "not in an attribute notation:\n"
                "\n"
                "This is not allowed:"
                "\n"
                ">>> if TYPE_CHECKING:\n"
                "...     import my\n"
                ">>> MyClass:\n"
                "...     para: my.custom_type\n"
                "\n\n"
                "This should work:\n"
                ">>> if TYPE_CHECKING:\n"
                "...     from my import custom_type\n"
                ">>> MyClass:\n"
                "...     para: custom_type\n"
                "\n\n"
                "And this as well:\n"
                ">>> if TYPE_CHECKING:\n"
                "...     import my\n"
                "...     custom_type_var = my.custom_type\n"
                ">>> MyClass:\n"
                "...     para: custom_type_var\n"
            ) from e
    else:
        raise RuntimeError(
            "Trying to resolve Parameter Type hints has resulted in an unexpected issue. "
            f"We were trying to evaluate the expression: {expression} . "
            "It seems like this expression contained forward references that could not be resolved. "
            "This should not happen!"
            "Please open an issue on GitHub with an code example that results in this issue. "
            "Sry for the inconvenience :)"
        )
    return val


def _custom_get_type_hints(cls: type) -> dict[str, Any]:
    """Extract type hints while avoiding issues with forward references.

    We automatically skip all douple-underscore methods.
    """
    hints = {}
    for base in reversed(cls.__mro__):
        base_globals = sys.modules[base.__module__].__dict__
        ann = getattr(base, "__annotations__", {})
        for name, value in ann.items():
            if name.startswith("__"):
                continue
            if value is None:
                value = type(None)  # noqa: PLW2901
            elif isinstance(value, str):
                # NOTE: This does not check if the str is a valid expression.
                #       This might not be an issue, but could lead to obscure error messages.
                value = _retry_eval_with_missing_locals(value, base_globals)  # noqa: PLW2901
            hints[name] = value
    return hints


def _extract_annotations(
    cls: type[_BaseTpcpObject], init_fields: dict[str, inspect.Parameter]
) -> dict[str, _ParaTypes]:
    cls_annotations = _custom_get_type_hints(cls)
    para_annotations = {}
    for k, v in cls_annotations.items():
        origin = get_origin(v)
        if origin is ClassVar:
            # If the parameter is a ClassVar, we go one level deeper and check, if its argument was annotated.
            v = get_args(v)[0]  # noqa: PLW2901
            origin = get_origin(v)
        if origin is Annotated:
            for annot in get_args(v)[1:]:
                if isinstance(annot, _ParaTypes):
                    para_annotations[k] = annot
                    break
        elif k in init_fields:
            para_annotations[k] = _ParaTypes.SIMPLE
    return para_annotations


def _validate_parameter(cls: type[_BaseTpcpObject]):
    # We extract the fields of the init
    fields = _get_init_defaults(cls)

    # Validation
    _has_dangerous_mutable_default(fields, cls)
    _has_invalid_name(fields, cls)

    if (
        dataclasses.is_dataclass(cls)
        or getattr(
            cls, "__attrs_attrs__", False
        )  # This checks if the class it an `attrs` class, without importing `attrs`
    ) and any(isinstance(field.default, BaseFactory) for field in fields.values()):
        # When you are already using dataclasses or attrs, you must use their factory methods, as we don't overwrite
        # the init to support CloneFactory anymore.
        raise ValidationError(
            "You are using the tpcp default factory (`cf`/`CloneFactory`) in combination with "
            "`dataclasses` or `attrs`. "
            "Use the `default_factory`/`factory` option of `dataclasses.field`/`attrs.field` instead."
        )


def _validate_all_parent_parameters_implemented(cls: type[_BaseTpcpObject]):
    """Validate that a class implements all parameters of its parents.

    We don't raise an error in this case, we just warn the user.
    """
    param_names = set(get_param_names(cls))

    for base in cls.__bases__:
        if not issubclass(base, _BaseTpcpObject):
            continue
        base_params = set(get_param_names(base))
        if not base_params.issubset(param_names):
            missing_params = base_params - param_names
            warnings.warn(
                f"The class {cls.__name__} does not implement all parameters of its parent {base.__name__}. "
                f"Missing parameters: {missing_params}\n"
                "This might not be a problem, but indicates bad design and you might run into actual issues with some "
                "of the validation magic `tpcp` does in the background. "
                "We would recommend to implement all parameters of your parents in a subclass.",
                stacklevel=2,
            )


def _get_tpcp_validated(cls_or_instance: type[_BaseTpcpObject] | _BaseTpcpObject):
    cls = cls_or_instance if isinstance(cls_or_instance, type) else type(cls_or_instance)
    return cls.__dict__.get("__tpcp_validated_hidden__", False)


def _set_tpcp_validated(cls_or_instance: type[_BaseTpcpObject] | _BaseTpcpObject, value: bool):
    cls = cls_or_instance if isinstance(cls_or_instance, type) else type(cls_or_instance)
    cls.__tpcp_validated_hidden__ = value


class _BaseTpcpObject:
    # These two parameters should be initialized once per class.
    # This means, when we read them, we always check in the dictionary if they are defined.
    __field_annotations_cache__: dict[str, _ParaTypes]
    __tpcp_validated_hidden__: bool

    @property
    def __field_annotations__(self) -> dict[str, _ParaTypes]:
        """Get the field annotations that provide higher level information about the role of a parameter.

        We implement that as property to move the extraction of the annotations as far down in the initialization as
        possible, when we are sure the cls definition is properly finalized (i.e. dataclass decorators are run)
        """
        cls = type(self)
        # We check if we have a cache, and if it is our cache or the cache inherited by the parent class.
        # If it is from the parent class, we make sure, we create our own.
        if cache := cls.__dict__.get("__field_annotations_cache__", None):
            return cache
        # We need to create a new cache!
        fields = _get_init_defaults(cls)
        field_annotations = _extract_annotations(cls, fields)
        # We only validate the annotations here. If the user is not using the annotations, no need to bother them
        # with useless error messages
        _annotations_are_valid(field_annotations, fields, cls_name=cls.__name__)
        # We set the cache on the cls, so that only one instance is required to process it.
        cls.__field_annotations_cache__ = field_annotations
        return field_annotations

    def __init_subclass__(cls, **kwargs: Any):
        super().__init_subclass__(**kwargs)
        # If the class has no init or did inherit its init from the parent (i.e. it is not in its own dict), there is
        # nothing to do.
        if "__init__" not in cls.__dict__:
            return

        # If we have a custom init, we need to wrap it with a method that replaces our default values on init.
        setattr(cls, "__init__", _replace_defaults_wrapper(cls, cls.__init__))

    @classmethod
    def __custom_tpcp_validation__(cls):
        """Trigger custom validation.

        This method can be overwritten by the user to implement custom validation.
        The validation is triggered on the first call of `get_params.
        Within the method, either raise a `ValidationError` or privide warnings to the user.
        """
        return


class BaseTpcpObject(_BaseTpcpObject):
    """Baseclass for all tpcp objects."""

    _composite_params: ClassVar[tuple[str, ...]] = ()

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Get parameters for this algorithm.

        Parameters
        ----------
        deep
            Only relevant if object contains nested algorithm objects.
            If this is the case and deep is True, the params of these nested objects are included in the output using a
            prefix like `nested_object_name__` (Note the two "_" at the end)

        Returns
        -------
        params
            Parameter names mapped to their values.

        """
        return _get_params(self, deep)

    def set_params(self, **params: Any) -> Self:
        """Set the parameters of this Algorithm.

        To set parameters of nested objects use `nested_object_name__para_name=`.
        """
        return _set_params(self, **params)

    def clone(self) -> Self:
        """Create a new instance of the class with all parameters copied over.

        This will create a new instance of the class itself and all nested objects
        """
        return clone(self, safe=True)

    def reset(self) -> Self:
        """Return a fresh copy of this object with all results and non-parameter attributes removed.

        Use this method whenever you need a clean instance to run an inference or action method
        (e.g., ``run`` or ``detect``) without leftover results or stray attributes, assuming that
        parameters will not be modified.
        Use :meth:`clone` instead whenever parameters will be modified (for example before calling
        :meth:`set_params` or ``self_optimize``).

        When ``runtime_safety_checks`` is ``True`` (the default), this delegates to :meth:`clone`
        and deep-copies all parameters for full isolation.
        When ``runtime_safety_checks`` is ``False`` (via :func:`~tpcp.set_config` or
        :func:`~tpcp.config_context`), this returns a **shallow copy**: a new instance (with nested
        :class:`~tpcp.BaseTpcpObject` parameters recursively reset as well) that drops all results
        and non-parameter attributes while keeping non-tpcp parameter objects (such as fitted
        models, arrays, or DataFrames) by reference without deep-copying them.

        .. note::
            This method always returns a new instance and does **not** reset ``self`` in place.

        .. warning::
            When ``runtime_safety_checks=False``, non-tpcp parameter objects are shared between the
            original and reset instances. Do not mutate parameters on the returned object, and be
            cautious with threaded parallelism if a shared parameter object is not thread-safe.

        """
        return _reset_for_inference(self)

    def __repr_parameter__(self, name: str, value: Any) -> str:
        """Format a parameter for the __repr__ method.

        This method is used to format the parameters for the __repr__ method.
        It is called for each parameter and can be overwritten to customize the output.

        Parameters
        ----------
        name
            The name of the parameter
        value
            The value of the parameter

        Returns
        -------
        str
            The formatted string for the parameter

        """
        return f"{name}={_repr_value(value)}"

    def _repr_params(self) -> dict[str, Any]:
        """Return constructor parameters whose values differ from their defaults."""
        defaults = _get_init_defaults(type(self))
        return {
            name: value
            for name, value in self.get_params(deep=False).items()
            if defaults[name].default is inspect.Parameter.empty
            or not _matches_repr_default(value, defaults[name].default)
        }

    def __repr__(self) -> str:
        """Represent required and changed constructor parameters without results."""
        class_name = type(self).__name__
        paras = self._repr_params()
        parameters = [(para, self.__repr_parameter__(name, para)) for name, para in paras.items()]
        parameters.sort(key=lambda item: _is_complex_repr_parameter(*item))
        formatted = [rendered for _, rendered in parameters]
        compact = f"{class_name}({', '.join(formatted)})"
        if (
            "\n" not in compact
            and len(compact) <= 88
            and not any(_is_complex_repr_parameter(*parameter) for parameter in parameters)
        ):
            return compact
        body = ",\n".join("  " + parameter.replace("\n", "\n  ") for parameter in formatted)
        return _wrap_repr_lines(f"{class_name}(\n{body}\n)")

    @classmethod
    def __clone_param__(cls, param_name: str, value: Any) -> Any:  # pylint: disable=unused-argument
        """Handle cloning of specific parameters of the object.

        This method exists only to allow object the handling of "strange" python datatypes that can not be deepcopied
        for some reason.
        This can happen when library authors overwrite deepcopy behaviour or if handling objects can not be easily
        deepcopied as there are implemented in Cython (or similar).

        In such cases you can overwrite how certain objects should be cloned using this method.
        Note, that you are on your own, when you do that.
        I.e. we will not check that you do it correctly and that you ensure that the new object is really independent of
        the old or any other things you might run into.

        If you are using this method, we recommend to at least check that the cloned object is identical to the
        original based on our implemented hashing method.

        >>> from tpcp._hash import custom_hash
        >>> assert custom_hash(my_obj) == custom_hash(my_obj.clone())

        If this doesn't pass, many other features in tpcp will not work as well.
        """
        return clone(value, safe=False)


def _get_deep_params(obj, parent_key) -> dict[str, Any]:
    # This is a little magic, that also gets the parameters of nested sklearn classifiers.
    if hasattr(obj, "get_params"):
        deep_items = obj.get_params(deep=True).items()
        return {parent_key + "__" + k: val for k, val in deep_items}
    return {}


def _assert_is_allowed_composite_value(val, parent_key: str, iteration: int):
    if (not isinstance(val, tuple)) or (len(val) != 2) or (not isinstance(val[0], str)):
        raise ValidationError(
            f"The provided parameters for the composite field {parent_key} does not seem to be the "
            "right type. "
            "It should be a sequence of `(name, value)` tuples, but the obj at position "
            f"{iteration} in the sequence was not a tuple but:\n`{val}`"
        )


def _recursive_validate(cls: type[_BaseTpcpObject]):
    if cls.__dict__.get("__tpcp_validated_hidden__", False):
        return
    _validate_parameter(cls)
    _validate_all_parent_parameters_implemented(cls)
    cls.__custom_tpcp_validation__()

    cls.__tpcp_validated_hidden__ = True

    for base in cls.__bases__:
        if issubclass(base, _BaseTpcpObject):
            _recursive_validate(base)


def _get_params(instance: _BaseTpcpObject, deep: bool = True) -> dict[str, Any]:
    # At some point, we want to validate that the user defined the class correctly.
    # To allow for all strange modifications of the class, we run the validation, when we actually need the parameters.
    # This usually required a call to `get_params`.
    # Hence, we run the validation here.
    # To avoid running this validation on every get_params call, we use `__tpcp_validated_hidden__` to make sure it runs
    # only once per class.
    # We actually run this validation recursively for all base classes, in case `get_params` is never called on the base
    # directly.
    cls = type(instance)
    if not cls.__dict__.get("__tpcp_validated_hidden__", False):
        _recursive_validate(cls)

    valid_fields = _get_param_names_tuple(cls)
    if not deep:
        return {key: getattr(instance, key) for key in valid_fields}

    comp_fields = getattr(instance, "_composite_params", ())
    out: dict[str, Any] = {}
    for key in valid_fields:
        value = getattr(instance, key)
        if value is not None and comp_fields and key in comp_fields:
            # Here we handle composite field (i.e. fields that contain sequences of (name, tpcp_obj_instance)
            # tuples.
            # We basically flatten the list by storing the instance under the name `{key}__{name}` and then add
            # all the nested parameters
            for i, v in enumerate(value):
                _assert_is_allowed_composite_value(v, key, i)
                name, obj = v
                nested_key = f"{key}__{name}"
                out[nested_key] = obj
                if type(obj) not in _IMMUTABLE_ATOMIC_TYPES and hasattr(obj, "get_params"):
                    prefix = nested_key + "__"
                    for k, val in obj.get_params(deep=True).items():
                        out[prefix + k] = val
        elif type(value) not in _IMMUTABLE_ATOMIC_TYPES and hasattr(value, "get_params"):
            prefix = key + "__"
            for k, val in value.get_params(deep=True).items():
                out[prefix + k] = val
        out[key] = value
    return out


def _set_comp_field(instance, field_name, params):
    # We first partition our field names to know to which index they belong
    comp_params: defaultdict[str, Any] = defaultdict(dict)
    for key, value in params.items():
        key, delim, sub_key = key.partition("__")  # noqa: PLW2901
        if delim:
            comp_params[key][sub_key] = value
        else:
            comp_params[key]["*"] = value

    # Then we iterate over existing values in the compound field and recreate it
    new_list = []
    comp_list = list(getattr(instance, field_name))
    for key, old_value in comp_list:
        nested_values = comp_params.pop(key, {})
        new_value = old_value if "*" not in nested_values else nested_values.pop("*")
        if nested_values:
            new_value = new_value.set_params(**nested_values)
        new_list.append((key, new_value))
    if comp_params:
        # Some values are left over -> aka they are invalid
        raise ValueError(
            f"You are trying to set values for a compound field {field_name} with the identifiers "
            f"{list(comp_params.keys())}. "
            "These identifiers could not be found within the existing list of identifiers for this "
            f"field ({[c[0] for c in comp_list]}. "
            "We don't support setting params on not existent value in a compound field. "
            "Recreate the entire field if you want to add or delete entries from a compound field."
        )

    setattr(instance, field_name, new_list)


def _set_params(instance: BaseTpcpObjectT, **params: Any) -> BaseTpcpObjectT:
    """Set the parameters of an instance.

    To set parameters of nested objects use `nested_object_name__para_name=`.
    """
    # Basically copied from sklearn
    if not params:
        return instance
    valid_params = instance.get_params(deep=False)

    nested_params: defaultdict[str, Any] = defaultdict(dict)  # grouped by prefix
    for key, value in params.items():
        key, delim, sub_key = key.partition("__")  # noqa: PLW2901
        if key not in valid_params:
            raise ValueError(f"`{key}` is not a valid parameter name for {type(instance).__name__}.")

        if delim:
            nested_params[key][sub_key] = value
        else:
            setattr(instance, key, value)
            valid_params[key] = value

    if nested_params:
        comp_fields = getattr(instance, "_composite_params", ())
        for key, sub_params in nested_params.items():
            if key in comp_fields:
                _set_comp_field(instance, key, sub_params)
            else:
                valid_params[key].set_params(**sub_params)
    return instance


def get_param_names(obj: type[_BaseTpcpObject] | _BaseTpcpObject) -> list[str]:
    """Get parameter names for the object.

    The parameters of an algorithm/pipeline are defined based on its `__init__` method.
    All parameters of this method are considered parameters of the algorithm.

    Notes
    -----
    Adopted based on :meth:`sklearn.base.BaseEstimator._get_param_names`.

    Returns
    -------
    param_names
        List of parameter names of the algorithm

    """
    cls = obj if isinstance(obj, type) else type(obj)
    return list(_get_param_names_tuple(cls))


def _get_annotated_fields_of_type(
    instance_or_cls: BaseTpcpObject, field_type: _ParaTypes | Iterable[_ParaTypes], *, recursive: bool = False
) -> list[str]:
    """Find annotations, optionally following objects marked as optimizable.

    Annotations on the containing object take precedence over annotations discovered on its children.
    """
    if isinstance(field_type, _ParaTypes):
        field_type = [field_type]
    annotations = instance_or_cls.__field_annotations__
    matches = dict.fromkeys(k for k, v in annotations.items() if v in field_type)
    if recursive:
        parameters = instance_or_cls.get_params()
        for name, annotation in annotations.items():
            if annotation is not _ParaTypes.OPTI:
                continue
            value = parameters[name]
            children = (
                [(f"{name}__{key}", child) for key, child in value]
                if name in instance_or_cls._composite_params and value is not None
                else [(name, value)]
            )
            for prefix, child in children:
                if isinstance(child, BaseTpcpObject):
                    for nested in _get_annotated_fields_of_type(child, field_type, recursive=True):
                        path = f"{prefix}__{nested}"
                        if path not in annotations and not any(
                            path.startswith(f"{parent}__") and role is not _ParaTypes.OPTI
                            for parent, role in annotations.items()
                        ):
                            matches[path] = None
    return list(matches)


def _has_dangerous_mutable_default(fields: dict[str, inspect.Parameter], cls: type[_BaseTpcpObject]) -> None:
    mutable_defaults = []

    for name, field in fields.items():
        if _is_dangerous_mutable(field):
            # We do not raise an error right here, but wait until we checked everything to provide a more helpful
            # error message.
            mutable_defaults.append(name)

    if len(mutable_defaults) > 0:
        raise MutableDefaultsError(
            f"The class {cls.__name__} contains mutable objects as default values ({mutable_defaults}). "
            "This can lead to unexpected and unpleasant issues! "
            "To solve this the default value should be generated by a factory that produces a new value for each "
            "instance. "
            "If you simply want a new version of the provided default, wrap the value into `tpcp.CloneFactory`"
            "This will enforce a clone/copy of the respective input, whenever a new instance of your Algorithm "
            "or Pipeline is created. "
            "\n"
            "Note, that we do not check for all cases of mutable objects. "
            f"At the moment, we check only for {_get_dangerous_mutable_types()}. "
            "To learn more about this topic, check "
            "https://tpcp.readthedocs.io/en/latest/guides/general_concepts.html#mutable-defaults ."
        )


def _annotations_are_valid(
    field_annotations: dict[str, _ParaTypes],
    fields: dict[str, inspect.Parameter],
    cls_name: str,
) -> None:
    for k, v in field_annotations.items():
        if "__" in k:
            if v is _ParaTypes.SIMPLE:
                warnings.warn(
                    "Annotating a nested parameter (parameter like `nested_object__nest_para` as a simple "
                    "Parameter has no effect and the entire line should be removed.",
                    PotentialUserErrorWarning,
                    stacklevel=2,
                )
        elif k not in fields:
            raise ValueError(
                f"The field '{k}' of {cls_name} was annotated as a `tpcp` "
                "(Hyper/Pure/Normal/Optimizable)-Parameter, but is not a parameter listed in the init! "
                "Add the parameter to the init if it is an actual parameter of your algorithm, or remove the "
                "annotation."
            )


def _has_invalid_name(fields: dict[str, inspect.Parameter], cls: type[_BaseTpcpObject]) -> None:
    invalid_names = [f for f in fields if "__" in f]
    if len(invalid_names) > 0:
        raise ValidationError(
            f"The parameters {invalid_names} of {cls.__name__} have a double-underscore in their name. "
            "This is not allowed, as it interferes with the nested naming conventions in tpcp.\n\n"
            "If you are seeing this while using `dataclasses`, and trying to annotate nested parameters, make sure to "
            "exclude from the init using the explicit `field` syntax or by wrapping it with `ClassVar`:\n\n"
            ">>> @dataclasses.dataclass\n"
            "... class MyClass(BaseTpcpObject):\n"
            "...    # first option\n"
            "...    nested__parameter: OptiPara[int] = dataclasses.field(init=False)\n"
            "...    # second option\n"
            "...    other_nested__parameter: ClassVar[OptiPara[int]]\n\n"
        )
    invalid_names = [f for f in fields if f.endswith("_")]
    if len(invalid_names) > 0:
        raise ValidationError(
            f"The parameters {invalid_names} of {cls.__name__} have a trailing underscore in their name. "
            "This is not allowed, as it interferes naming convention of result objects in tpcp. "
            "Only result values are allowed to have a trailing underscore.\n\n"
            "If you are seeing this while using `dataclasses` or `attrs` and trying to annotate types of result "
            "objects, make sure to exclude them from the init using the explicit `field` syntax:\n\n"
            ">>> @dataclasses.dataclass\n"
            "... class MyClass(BaseTpcpObject):\n"
            "...    result_: int = dataclasses.field(init=False)\n"
        )


def _get_dangerous_mutable_types() -> tuple[type, ...]:
    # TODO: Update this list or even make it a white list?
    return _BaseTpcpObject, list, dict, np.ndarray, pd.DataFrame, BaseEstimator


def _is_dangerous_mutable(field: inspect.Parameter) -> bool:
    """Check if a parameter is one of the mutable objects "considered" dangerous."""
    if field.default is inspect.Parameter.empty or isinstance(field.default, BaseFactory):
        return False
    return isinstance(field.default, _get_dangerous_mutable_types())


def _is_builtin_class_instance(obj: Any) -> bool:
    return type(obj).__module__ == "builtins"


def _clone_keras_model(obj: Any, keras_mod: Any) -> Any:
    """Clone a Keras model, preferring direct variable assignment over NumPy weight round-trips."""
    model_copy = keras_mod.models.clone_model(obj)
    src_weights = getattr(obj, "weights", None)
    dst_weights = getattr(model_copy, "weights", None)
    if src_weights and dst_weights and len(dst_weights) == len(src_weights):
        try:
            for dst, src in zip(dst_weights, src_weights, strict=True):
                dst.assign(src)
        except Exception:  # noqa: BLE001 - fall back to Keras set_weights if variable shapes/types differ
            model_copy.set_weights(obj.get_weights())
        else:
            return model_copy
    model_copy.set_weights(obj.get_weights())
    return model_copy


def _clone_non_tpcp(obj: Any) -> Any:  # noqa: PLR0911
    """Clone a non-BaseTpcpObject leaf value, preserving deep-copy semantics."""
    obj_type = type(obj)
    if obj_type in _IMMUTABLE_ATOMIC_TYPES:
        return obj
    if obj_type is np.ndarray:
        if not obj.dtype.hasobject:
            return obj.copy(order="K")
    elif obj_type is pd.DataFrame or obj_type is pd.Series or isinstance(obj, pd.Index):
        return obj.copy(deep=True)

    # Delay optional torch/tensorflow/keras checks via sys.modules to avoid expensive imports.
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        nn_mod = getattr(torch_mod, "nn", None)
        if nn_mod is not None and isinstance(obj, nn_mod.Module):
            try:
                return copy.deepcopy(obj)
            except RuntimeError:
                # Non-leaf tensors (e.g. weight_norm) cannot be deepcopied directly:
                # https://github.com/pytorch/tutorials/issues/2177
                buffer = io.BytesIO()
                torch_mod.save(obj, buffer)
                buffer.seek(0)
                model = torch_mod.load(buffer, weights_only=False)
                buffer.close()
                return model

    tf_mod = sys.modules.get("tensorflow")
    keras_mod = getattr(tf_mod, "keras", None) if tf_mod is not None else sys.modules.get("keras")
    if keras_mod is not None:
        keras_model_cls = getattr(keras_mod, "Model", None)
        if keras_model_cls is not None and isinstance(obj, keras_model_cls):
            return _clone_keras_model(obj, keras_mod)

    # Some libraries print to stdout during deepcopy; redirect to an in-memory null stream.
    old_stdout = sys.stdout
    sys.stdout = _DEVNULL
    try:
        return copy.deepcopy(obj)
    finally:
        sys.stdout = old_stdout


def _verify_cloned_params(
    algorithm: BaseTpcpObjectT,
    new_object: BaseTpcpObjectT,
    new_object_params: dict[str, Any],
    *,
    default_get_params: bool,
    op_name: str,
) -> None:
    if default_get_params:
        for name, param1 in new_object_params.items():
            if getattr(new_object, name) is not param1:
                raise RuntimeError(
                    f"Cannot {op_name} object {algorithm}, as the constructor either does not set or modifies "
                    f"parameter {name}"
                )
    else:
        params_set = new_object.get_params(deep=False)
        for name, param1 in new_object_params.items():
            if param1 is not params_set[name]:
                raise RuntimeError(
                    f"Cannot {op_name} object {algorithm}, as the constructor either does not set or modifies "
                    f"parameter {name}"
                )


def _clone_tpcp_object(algorithm: BaseTpcpObjectT, overrides: dict[str, Any] | None = None) -> BaseTpcpObjectT:  # noqa: PLR0912
    """Clone a ``BaseTpcpObject`` instance, optionally substituting overrides without cloning replaced values."""
    klass = type(algorithm)
    default_get_params = klass.get_params is BaseTpcpObject.get_params
    default_clone_param = getattr(klass.__clone_param__, "__func__", None) is BaseTpcpObject.__clone_param__.__func__
    if default_get_params:
        if not klass.__dict__.get("__tpcp_validated_hidden__", False):
            _recursive_validate(klass)
        valid_fields = _get_param_names_tuple(klass)
        new_object_params: dict[str, Any] = {}
        for name in valid_fields:
            if overrides is not None and name in overrides:
                new_object_params[name] = overrides[name]
            else:
                val = getattr(algorithm, name)
                if default_clone_param:
                    new_object_params[name] = val if type(val) in _IMMUTABLE_ATOMIC_TYPES else clone(val, safe=False)
                else:
                    new_object_params[name] = klass.__clone_param__(name, val)
    else:
        new_object_params = algorithm.get_params(deep=False)
        for name, param in new_object_params.items():
            if overrides is not None and name in overrides:
                new_object_params[name] = overrides[name]
            elif default_clone_param:
                if type(param) not in _IMMUTABLE_ATOMIC_TYPES:
                    new_object_params[name] = clone(param, safe=False)
            else:
                new_object_params[name] = klass.__clone_param__(name, param)

    new_object = klass(**new_object_params)
    _verify_cloned_params(
        algorithm,
        new_object,
        new_object_params,
        default_get_params=default_get_params,
        op_name="clone",
    )
    return new_object


def clone(algorithm: T, *, safe: bool = False) -> T:  # noqa: C901, PLR0911
    """Construct a new algorithm object with the same parameters.

    This is a modified version from sklearn and the original was published under a BSD-3 license and the original file
    can be found here: https://github.com/scikit-learn/scikit-learn/blob/0d378913b/sklearn/base.py#L31

    The method creates a copy of tpcp algorithms and pipelines, without any results attached.
    I.e. it is equivalent to creating a new instance with the same parameter.
    For all objects that are not tpcp objects (or lists of them), a deepcopy is created.

    .. warning :: This function will not clone sklearn models as expected!
                  `sklearn.clone` will remove the trained model from sklearn object by creating a new instance.
                  This clone method, will deepcopy sklearn models.
                  This means fitted models will be copied and are still available afterwards.
                  For more information have a look at the documentation about "inputs and results" in tpcp.
                  (see :ref:`general concepts <general_concepts>` and :ref:`sklearn differences <sklearn_differences>`)

    Parameters
    ----------
    algorithm : {list, tuple, set} of algorithm instance or a single algorithm instance
        The algorithm or group of algorithms to be cloned.
    safe : bool, default=False
        If safe is False, clone will fall back to a deep copy on objects that are not algorithms.

    """
    algo_type = type(algorithm)
    if not safe and algo_type in _IMMUTABLE_ATOMIC_TYPES:
        return algorithm
    if algorithm is NOTHING:
        return algorithm
    if algo_type is dict:
        return {k: clone(v, safe=safe) for k, v in algorithm.items()}
    if algo_type is list:
        return [clone(a, safe=safe) for a in algorithm]
    if algo_type is tuple:
        return tuple([clone(a, safe=safe) for a in algorithm])

    # Compared to sklearn, we check specifically for BaseTpcpObject and not just if `get_params` is defined on the
    # object.
    if isinstance(algorithm, BaseTpcpObject):
        return _clone_tpcp_object(algorithm)

    # Handle subclasses of tuple (including namedtuples), dict, list, set, frozenset
    if isinstance(algorithm, tuple):
        if hasattr(algorithm, "_asdict") and hasattr(algorithm, "_fields"):
            return algo_type(*(clone(a, safe=safe) for a in algorithm))
        return algo_type([clone(a, safe=safe) for a in algorithm])
    if isinstance(algorithm, dict):
        return {k: clone(v, safe=safe) for k, v in algorithm.items()}
    if isinstance(algorithm, (list, set, frozenset)):
        return algo_type([clone(a, safe=safe) for a in algorithm])

    if safe:
        raise TypeError(
            f"Cannot clone object '{algorithm!r}' (type {algo_type}): "
            "it does not seem to be a compatible algorithm/pipline class or general `tpcp` object as it does not "
            "inherit from `BaseTpcpObject` or `Algorithm` or `Pipeline`."
        )
    return _clone_non_tpcp(algorithm)


def _reset_for_inference(algorithm: BaseTpcpObjectT) -> BaseTpcpObjectT:
    """Library-owned reset for internal inference paths, safe even if a subclass defines a ``reset`` attribute."""
    if _runtime_safety_checks.get():
        return algorithm.clone()
    return _shallow_clone(algorithm, safe=True)


def _shallow_clone_tpcp_object(
    algorithm: BaseTpcpObjectT,
    _active: set[int] | None = None,
    _memo: dict[int, Any] | None = None,
) -> BaseTpcpObjectT:
    """Create a fresh ``BaseTpcpObject`` shell while keeping non-tpcp leaf parameter objects by reference."""
    klass = type(algorithm)
    default_get_params = klass.get_params is BaseTpcpObject.get_params
    preallocated_shell: BaseTpcpObjectT | None = None
    if _memo is not None and klass.__new__ is object.__new__:
        preallocated_shell = object.__new__(klass)
        _memo[id(algorithm)] = preallocated_shell

    if default_get_params:
        if not klass.__dict__.get("__tpcp_validated_hidden__", False):
            _recursive_validate(klass)
        raw_params = {name: getattr(algorithm, name) for name in _get_param_names_tuple(klass)}
    else:
        raw_params = algorithm.get_params(deep=False)

    if _memo is not None:
        new_object_params = {
            name: val if type(val) in _IMMUTABLE_ATOMIC_TYPES else _shallow_clone_cyclic(val, safe=False, memo=_memo)
            for name, val in raw_params.items()
        }
    else:
        new_object_params = {
            name: val if type(val) in _IMMUTABLE_ATOMIC_TYPES else _shallow_clone(val, safe=False, _active=_active)
            for name, val in raw_params.items()
        }

    if preallocated_shell is not None:
        preallocated_shell.__init__(**new_object_params)
        new_object = preallocated_shell
    else:
        new_object = klass(**new_object_params)
        if _memo is not None:
            _memo[id(algorithm)] = new_object
    _verify_cloned_params(
        algorithm,
        new_object,
        new_object_params,
        default_get_params=default_get_params,
        op_name="reset",
    )
    return new_object


class _CyclicTpcpContainerError(Exception):
    def __init__(self, root_id: int) -> None:
        self.root_id = root_id


def _container_contains_tpcp(obj: Any, seen: set[int]) -> bool:
    if isinstance(obj, BaseTpcpObject):
        return True
    if not isinstance(obj, (list, tuple, dict, set, frozenset)):
        return False
    obj_id = id(obj)
    if obj_id in seen:
        return False
    seen.add(obj_id)
    values = obj.values() if isinstance(obj, dict) else obj
    return any(_container_contains_tpcp(v, seen) for v in values)


def _shallow_clone_cyclic(  # noqa: C901, PLR0911, PLR0912
    obj: Any,
    *,
    safe: bool,
    memo: dict[int, Any],
) -> Any:
    obj_type = type(obj)
    if not safe and obj_type in _IMMUTABLE_ATOMIC_TYPES:
        return obj
    if obj is NOTHING:
        return obj
    obj_id = id(obj)
    if obj_id in memo:
        return memo[obj_id]
    if isinstance(obj, BaseTpcpObject):
        new_tpcp = _shallow_clone_tpcp_object(obj, _memo=memo)
        memo[obj_id] = new_tpcp
        return new_tpcp
    if not isinstance(obj, (list, tuple, dict, set, frozenset)):
        if safe:
            raise TypeError(
                f"Cannot reset object '{obj!r}' (type {obj_type}): "
                "it does not seem to be a compatible algorithm/pipline class or general `tpcp` object as it does not "
                "inherit from `BaseTpcpObject` or `Algorithm` or `Pipeline`."
            )
        return obj
    if not safe and not _container_contains_tpcp(obj, set()):
        return obj
    if isinstance(obj, list):
        new_list: Any = [] if obj_type is list else obj_type()
        memo[obj_id] = new_list
        new_list.extend(_shallow_clone_cyclic(a, safe=safe, memo=memo) for a in obj)
        return new_list
    if isinstance(obj, dict):
        new_dict: dict[Any, Any] = {}
        memo[obj_id] = new_dict
        for k, v in obj.items():
            new_dict[k] = _shallow_clone_cyclic(v, safe=safe, memo=memo)
        return new_dict
    if isinstance(obj, tuple):
        # Like stdlib copy._deepcopy_tuple: rebuild elements first; if a nested mutable
        # cycle already visited and constructed this tuple, reuse memo[obj_id].
        items = [_shallow_clone_cyclic(a, safe=safe, memo=memo) for a in obj]
        if obj_id in memo:
            return memo[obj_id]
        if obj_type is tuple:
            new_tuple: Any = tuple(items)
        elif hasattr(obj, "_asdict") and hasattr(obj, "_fields"):
            new_tuple = obj_type(*items)
        else:
            new_tuple = obj_type(items)
        memo[obj_id] = new_tuple
        return new_tuple
    if isinstance(obj, set):
        new_set: Any = set() if obj_type is set else obj_type()
        memo[obj_id] = new_set
        new_set.update(_shallow_clone_cyclic(a, safe=safe, memo=memo) for a in obj)
        return new_set
    items = [_shallow_clone_cyclic(a, safe=safe, memo=memo) for a in obj]
    new_frozenset = obj_type(items)
    memo[obj_id] = new_frozenset
    return new_frozenset


def _rebuild_sequence_container(algorithm: T, algo_type: type, new_items: list[Any]) -> T:
    if algo_type is list:
        return cast("T", new_items)
    if algo_type is tuple:
        return cast("T", tuple(new_items))
    if isinstance(algorithm, tuple) and hasattr(algorithm, "_asdict") and hasattr(algorithm, "_fields"):
        return cast("T", algo_type(*new_items))
    return cast("T", algo_type(new_items))


def _shallow_clone(algorithm: T, *, safe: bool = False, _active: set[int] | None = None) -> T:  # noqa: C901, PLR0911, PLR0912
    """Recursively recreate ``BaseTpcpObject`` shells without deep-copying non-tpcp leaf objects."""
    algo_type = type(algorithm)
    if not safe and algo_type in _IMMUTABLE_ATOMIC_TYPES:
        return algorithm
    if algorithm is NOTHING:
        return algorithm

    if isinstance(algorithm, BaseTpcpObject):
        obj_id = id(algorithm)
        if _active is not None and obj_id in _active:
            raise _CyclicTpcpContainerError(obj_id)
        active = _active if _active is not None else set()
        active.add(obj_id)
        try:
            return _shallow_clone_tpcp_object(algorithm, _active=active)
        except _CyclicTpcpContainerError as exc:
            if exc.root_id != obj_id:
                raise
            return cast("T", _shallow_clone_cyclic(algorithm, safe=safe, memo={}))
        finally:
            active.discard(obj_id)

    if isinstance(algorithm, (list, tuple, dict, set, frozenset)):
        obj_id = id(algorithm)
        if _active is not None and obj_id in _active:
            if _container_contains_tpcp(algorithm, set()):
                raise _CyclicTpcpContainerError(obj_id)
            return algorithm
        active = _active if _active is not None else set()
        active.add(obj_id)
        try:
            if isinstance(algorithm, dict):
                changed = False
                new_dict: dict[Any, Any] = {}
                for k, v in algorithm.items():
                    new_v = _shallow_clone(v, safe=safe, _active=active)
                    if new_v is not v:
                        changed = True
                    new_dict[k] = new_v
                if not changed:
                    return algorithm
                return cast("T", new_dict)

            changed = False
            new_items = []
            for a in algorithm:
                new_a = _shallow_clone(a, safe=safe, _active=active)
                if new_a is not a:
                    changed = True
                new_items.append(new_a)
            if not changed:
                return algorithm
            return _rebuild_sequence_container(algorithm, algo_type, new_items)
        except _CyclicTpcpContainerError as exc:
            if exc.root_id != obj_id:
                raise
            return cast("T", _shallow_clone_cyclic(algorithm, safe=safe, memo={}))
        finally:
            active.discard(obj_id)

    if safe:
        raise TypeError(
            f"Cannot reset object '{algorithm!r}' (type {algo_type}): "
            "it does not seem to be a compatible algorithm/pipline class or general `tpcp` object as it does not "
            "inherit from `BaseTpcpObject` or `Algorithm` or `Pipeline`."
        )
    return algorithm


def reset(algorithm: T, *, safe: bool = False) -> T:
    """Return a fresh copy of a tpcp object with all results and non-parameter attributes removed.

    Use this function whenever you need a clean instance to run an inference or action method
    without leftover results, assuming that parameters will not be modified.
    Use :func:`clone` instead whenever parameters will be modified (for example before calling
    ``set_params`` or ``self_optimize``).

    When ``runtime_safety_checks`` is ``True`` (the default), this delegates to :func:`clone`
    and deep-copies all parameters for full isolation.
    When ``runtime_safety_checks`` is ``False`` (via :func:`~tpcp.set_config` or
    :func:`~tpcp.config_context`), this returns a **shallow copy**: nested
    :class:`~tpcp.BaseTpcpObject` instances (including inside standard Python containers) are
    recreated with only their constructor parameters—dropping all results and non-parameter
    attributes—while non-tpcp leaf parameter objects (such as fitted models, arrays, or
    DataFrames) are kept by reference without deep-copying them.

    Parameters
    ----------
    algorithm : {list, tuple, set, dict} of algorithm instance or a single algorithm instance
        The algorithm or group of algorithms to reset.
    safe : bool, default=False
        If safe is True, raise a ``TypeError`` if ``algorithm`` is not a :class:`~tpcp.BaseTpcpObject`
        (or a supported container of them).

    """
    if _runtime_safety_checks.get():
        return clone(algorithm, safe=safe)
    return _shallow_clone(algorithm, safe=safe)


class BaseFactory:
    """Baseclass for factories to circumvent mutable defaults."""

    def get_value(self) -> Any:
        """Provide the value generated by the factory.

        This method will be called every time a new instance of a class is created.
        """
        raise NotImplementedError()

    def __call__(self) -> Any:
        return self.get_value()


class CloneFactory(BaseFactory, Generic[T]):
    """Init factory that creates a clone of the provided default values on instance initialisation.

    This can be used to make sure that each instance get their own version own copy of a mutable default of a class
    init.
    Under the hood this uses :func:`~tpcp.clone`.
    """

    def __init__(self, default_value: T) -> None:
        self.default_value = default_value

    def get_value(self) -> T:
        """Clone the default value for each instance."""
        return clone(self.default_value)

    def __repr__(self) -> str:
        """Print the representation for the factory."""
        return f"cf({self.default_value!r})"


# The typing here is obviously wrong and a hack to make object that are wrapped by clone factory seem to be just of
# the same type.
# Ideally clone factory would be some generic type of proxy, but it isn't.
# Therefore, we fake the return type, so that external type checking in user code works without any errors.
# As long as `cf` is used for its intended purpose that should not matter much.
def cf(default_value: T) -> T:  # pylint: disable=invalid-name
    """Wrap mutable default value with the `CloneFactory`.

    This is basically an alias for :class:`~tpcp.CloneFactory`
    """
    return CloneFactory(default_value)  # type: ignore  # noqa: PGH003


class _Default:
    """Wrapper for default values.

    This can be used to check if an optional function argument was explicitly provided by the user or not.
    See :func:`~tpcp.validate.validate` for  a usage example.
    """

    def __init__(self, value):
        self.value = value

    def get_value(self):
        return self.value

    def __repr__(self):
        """Print the representation of the value."""
        return repr(self.value)
