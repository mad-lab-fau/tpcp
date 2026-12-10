"""A custom hash function implementation that properly supports pytorch."""

from __future__ import annotations

import functools
import marshal
import pickle
import struct
import sys
import types
import warnings
from operator import itemgetter
from typing import TYPE_CHECKING, Any

import xxhash
from joblib.func_inspect import get_func_code
from joblib.hashing import Hasher, NumpyHasher

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

Pickler = pickle._Pickler

_SELF_REF_ERROR = "The custom hasher used in tpcp does not support hashing of self-referential objects."

_EXCLUDED_CLASS_HASH_ATTRS = frozenset(
    {
        "__annotations__",
        "__annotations_cache__",
        "__annotate__",
        "__annotate_func__",
        "__field_annotations_cache__",
        "__slotnames__",
        "__tpcp_group_label_type_cache__",
        "__tpcp_init_meta_cache__",
        "__tpcp_validated_hidden__",
    }
)

_NONE_TYPE = type(None)
_ELLIPSIS_TYPE = type(Ellipsis)
_NOT_IMPLEMENTED_TYPE = type(NotImplemented)
_FUNC_TYPE = types.FunctionType
_BUILTIN_FUNC_TYPE = types.BuiltinFunctionType
_BUILTIN_METHOD_TYPE = types.BuiltinMethodType
_METHOD_TYPE = types.MethodType
_PARTIAL_TYPE = functools.partial
_OBJ_REDUCE_EX = object.__reduce_ex__
_OBJ_REDUCE = object.__reduce__
_OBJ_GETSTATE = object.__getstate__
_TUPLE_REDUCE_EX = tuple.__reduce_ex__
_PY_TPFLAGS_HEAPTYPE = 1 << 9

# Precompiled struct packers (single-byte type tag + payload, zero bytes concatenation)
_PACK_Bq = struct.Struct("<Bq").pack
_PACK_Bqq = struct.Struct("<Bqq").pack
_PACK_BQ = struct.Struct("<BQ").pack
_PACK_Bd = struct.Struct("<Bd").pack
_PACK_Bdd = struct.Struct("<Bdd").pack
_PACK_BQQ = struct.Struct("<BQQ").pack
_PACK_Q = struct.Struct("<Q").pack
_PACK_q = struct.Struct("<q").pack

# Tag bytes (integers for struct.pack('<B...'))
_TAG_INT64 = ord("I")
_TAG_BIGINT = ord("L")
_TAG_FLOAT = ord("f")
_TAG_STR = ord("s")
_TAG_BYTES = ord("b")
_TAG_BYTEARRAY = ord("B")
_TAG_COMPLEX = ord("c")
_TAG_DICT = ord("{")
_TAG_LIST = ord("[")
_TAG_TUPLE = ord("(")
_TAG_SET = ord("S")
_TAG_FROZENSET = ord("Z")
_TAG_DF = ord("D")
_TAG_NT = ord("T")

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1

# Exact primitive types serialized deterministically by marshal(version=2) without memo refs.
_MARSHAL_SCALARS = frozenset({_NONE_TYPE, bool, int, float, complex, str, bytes})
_MARSHAL_DUMPS = marshal.dumps


class _DevNull:
    """In-memory null writer avoiding repeated OS open/close syscalls for os.devnull."""

    __slots__ = ()
    encoding = "utf-8"

    def write(self, s: str) -> int:
        return len(s)

    def writelines(self, lines: Iterable[str]) -> None:
        pass

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


_DEVNULL = _DevNull()


class _LibTypes:
    """Cached references to optional scientific library types, invalidated only if sys.modules entries change."""

    __slots__ = (
        "keras_mod",
        "np_generic",
        "np_memmap",
        "np_mod",
        "np_ndarray",
        "np_uint8",
        "pd_base_masked",
        "pd_categorical",
        "pd_df",
        "pd_dt_arrays",
        "pd_index",
        "pd_known_index_types",
        "pd_mod",
        "pd_multi_index",
        "pd_na",
        "pd_nat",
        "pd_range_index",
        "pd_series",
        "pd_string_array",
        "tf_keras_model",
        "tf_keras_scope",
        "tf_keras_serialize",
        "tf_mod",
        "tf_tensor",
        "torch_mod",
        "torch_nn_module",
        "torch_tensor",
    )

    def __init__(self) -> None:
        self.np_mod = None
        self.np_ndarray = None
        self.np_memmap = None
        self.np_generic = None
        self.np_uint8 = None
        self.pd_mod = None
        self.pd_df = None
        self.pd_series = None
        self.pd_index = None
        self.pd_range_index = None
        self.pd_multi_index = None
        self.pd_categorical = None
        self.pd_na = None
        self.pd_nat = None
        self.pd_string_array = None
        self.pd_base_masked: tuple[type, ...] = ()
        self.pd_dt_arrays: tuple[type, ...] = ()
        self.pd_known_index_types: frozenset[type] = frozenset()
        self.torch_mod = None
        self.torch_nn_module = None
        self.torch_tensor = None
        self.tf_mod = None
        self.keras_mod = None
        self.tf_keras_model = None
        self.tf_keras_scope = None
        self.tf_keras_serialize = None
        self.tf_tensor = None

    def refresh(self) -> None:
        modules = sys.modules
        np_mod = modules.get("numpy")
        if np_mod is not self.np_mod:
            self.np_mod = np_mod
            if np_mod is not None:
                self.np_ndarray = np_mod.ndarray
                self.np_memmap = np_mod.memmap
                self.np_generic = np_mod.generic
                self.np_uint8 = np_mod.uint8
            else:
                self.np_ndarray = self.np_memmap = self.np_generic = self.np_uint8 = None

        pd_mod = modules.get("pandas")
        if pd_mod is not self.pd_mod:
            self.pd_mod = pd_mod
            if pd_mod is not None:
                self.pd_df = pd_mod.DataFrame
                self.pd_series = pd_mod.Series
                self.pd_index = pd_mod.Index
                self.pd_range_index = pd_mod.RangeIndex
                self.pd_multi_index = pd_mod.MultiIndex
                self.pd_categorical = pd_mod.Categorical
                self.pd_na = pd_mod.NA
                self.pd_nat = pd_mod.NaT
                pd_arrays = pd_mod.arrays
                self.pd_string_array = getattr(pd_arrays, "StringArray", None)
                self.pd_base_masked = tuple(
                    cls
                    for cls in (
                        getattr(pd_arrays, "IntegerArray", None),
                        getattr(pd_arrays, "FloatingArray", None),
                        getattr(pd_arrays, "BooleanArray", None),
                    )
                    if cls is not None
                )
                self.pd_dt_arrays = tuple(
                    cls
                    for cls in (
                        getattr(pd_arrays, "DatetimeArray", None),
                        getattr(pd_arrays, "TimedeltaArray", None),
                        getattr(pd_arrays, "PeriodArray", None),
                    )
                    if cls is not None
                )
                self.pd_known_index_types = frozenset(
                    cls
                    for cls in (
                        self.pd_index,
                        self.pd_range_index,
                        self.pd_multi_index,
                        getattr(pd_mod, "DatetimeIndex", None),
                        getattr(pd_mod, "TimedeltaIndex", None),
                        getattr(pd_mod, "CategoricalIndex", None),
                        getattr(pd_mod, "PeriodIndex", None),
                        getattr(pd_mod, "IntervalIndex", None),
                    )
                    if cls is not None
                )
            else:
                self.pd_df = self.pd_series = self.pd_index = self.pd_range_index = self.pd_multi_index = None
                self.pd_categorical = self.pd_na = self.pd_nat = self.pd_string_array = None
                self.pd_base_masked = ()
                self.pd_dt_arrays = ()
                self.pd_known_index_types = frozenset()

        torch_mod = modules.get("torch")
        if torch_mod is not self.torch_mod:
            self.torch_mod = torch_mod
            if torch_mod is not None:
                self.torch_nn_module = getattr(getattr(torch_mod, "nn", None), "Module", None)
                self.torch_tensor = getattr(torch_mod, "Tensor", None)
            else:
                self.torch_nn_module = self.torch_tensor = None

        tf_mod = modules.get("tensorflow")
        keras_mod = modules.get("keras")
        if tf_mod is not self.tf_mod or keras_mod is not self.keras_mod:
            self._refresh_tf_keras(tf_mod, keras_mod)

    def _refresh_tf_keras(self, tf_mod: Any, keras_mod: Any) -> None:
        self.tf_mod = tf_mod
        self.keras_mod = keras_mod
        self.tf_tensor = getattr(tf_mod, "Tensor", None) if tf_mod is not None else None
        effective_keras = getattr(tf_mod, "keras", None) if tf_mod is not None else keras_mod
        self.tf_keras_model = getattr(effective_keras, "Model", None) if effective_keras is not None else None
        self.tf_keras_scope = None
        self.tf_keras_serialize = None
        if tf_mod is not None:
            try:
                from tensorflow.python.keras.utils.generic_utils import (
                    SharedObjectSavingScope,
                    serialize_keras_object,
                )

                self.tf_keras_scope = SharedObjectSavingScope
                self.tf_keras_serialize = serialize_keras_object
            except ImportError:
                pass
        if self.tf_keras_serialize is None and keras_mod is not None:
            saving = getattr(keras_mod, "saving", None)
            self.tf_keras_serialize = getattr(saving, "serialize_keras_object", None)


_LIB = _LibTypes()


_FUNC_CODE_CACHE: dict[types.CodeType, tuple[str, int]] = {}
_FUNC_CODE_CACHE_MAX = 2048


def _get_func_code_cached(func_ref: types.FunctionType) -> tuple[str, int]:
    """Cache joblib.func_inspect.get_func_code keyed only by the immutable code object."""
    code = func_ref.__code__
    cached = _FUNC_CODE_CACHE.get(code)
    if cached is not None:
        return cached
    result = get_func_code(func_ref)
    if len(_FUNC_CODE_CACHE) >= _FUNC_CODE_CACHE_MAX:
        _FUNC_CODE_CACHE.clear()
    _FUNC_CODE_CACHE[code] = result
    return result


class NoMemoizeHasher(Hasher):
    """A joblib hasher with all memoize features disabled."""

    def memoize(self, obj):  # noqa: ARG002
        return

    def hash(self, obj, return_digest=True):
        """Get hash while handling some edgecases."""
        try:
            return super().hash(obj, return_digest)
        except RecursionError as e:
            raise ValueError(_SELF_REF_ERROR) from e

    def save(self, obj):
        try:
            super().save(obj)
        except pickle.PicklingError:
            if not ("<locals>" in obj.__qualname__ or "__main__" in obj.__module__):
                raise
            if isinstance(obj, types.FunctionType):
                if "<lambda>" in obj.__qualname__:
                    warnings.warn(
                        "You are attempting to hash a lambda defined within a closure, likely because you used it as a "
                        "parameter to a tpcp object (e.g. an Aggregator). "
                        "While this works most of the time, it can to lead to some unexpected false positive hash "
                        "equalities, depending on how you define the lambdas. "
                        "We highly recommend to use a named function or a `functools.partial` instead.",
                        stacklevel=1,
                    )
                obj = ("F", obj.__qualname__, get_func_code(obj), vars(obj))

            if isinstance(obj, type):
                class_state = {
                    name: value for name, value in vars(obj).items() if name not in _EXCLUDED_CLASS_HASH_ATTRS
                }
                obj = ("C", obj.__qualname__, obj.__bases__, class_state)

            super().save(obj)


class NoMemoizeNumpyHasher(NoMemoizeHasher, NumpyHasher):
    """A joblib numpy hasher with all memoize features disabled."""


class NNHasher(NoMemoizeNumpyHasher):
    """A hasher that can handle torch models."""

    def __init__(self, hash_name="md5", coerce_mmap=False) -> None:
        super().__init__(hash_name, coerce_mmap)
        self.torch = sys.modules.get("torch")
        self.tensorflow = sys.modules.get("tensorflow")

    def _convert_tensors_to_numpy(self, obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                obj[key] = self._convert_tensors_to_numpy(value)
        if isinstance(obj, self.torch.nn.Module):
            state_dict = obj.state_dict()
            obj = {key: self._convert_tensors_to_numpy(value) for key, value in state_dict.items()}
            return obj
        if isinstance(obj, self.torch.Tensor):
            obj_as_numpy = obj.cpu().detach().numpy()
            return obj_as_numpy
        return obj

    def save(self, obj):
        if self.tensorflow and isinstance(obj, (self.tensorflow.keras.Model,)):
            from tensorflow.python.keras.utils.generic_utils import SharedObjectSavingScope, serialize_keras_object

            with SharedObjectSavingScope():
                super().save(
                    [obj.__class__.__name__, serialize_keras_object(obj), obj.get_weights()],
                )
            return

        if self.torch and isinstance(obj, (self.torch.nn.Module, self.torch.Tensor)):
            obj = self._convert_tensors_to_numpy(obj)

        super().save(obj)


def _resolve_global(module_name: str, qualname: str) -> Any:
    mod = sys.modules.get(module_name)
    if mod is None:
        return None
    if "." not in qualname:
        return getattr(mod, qualname, None)
    obj: Any = mod
    for part in qualname.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


def _hash_str(s: str, update: Callable[[bytes | memoryview], None]) -> None:
    b = s.encode("utf-8", "surrogatepass")
    update(_PACK_BQ(_TAG_STR, len(b)))
    update(b)


def _pickle_fallback(val: Any, hasher: Any, coerce_mmap: bool, lib: _LibTypes) -> None:
    hasher.update(b"PKL")
    if lib.torch_mod is not None or lib.tf_mod is not None:
        fb = NNHasher(hash_name="md5", coerce_mmap=coerce_mmap)
    elif lib.np_mod is not None:
        fb = NoMemoizeNumpyHasher(hash_name="md5", coerce_mmap=coerce_mmap)
    else:
        fb = NoMemoizeHasher(hash_name="md5")
    fb._hash = hasher
    fb.hash(val, return_digest=False)


def _hash_class(cls: type, hasher: Any, update: Any, active: set[int], coerce_mmap: bool, lib: _LibTypes) -> None:
    mod_name = cls.__module__
    qualname = cls.__qualname__
    if "<locals>" not in qualname:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            resolved = getattr(mod, qualname, None) if "." not in qualname else _resolve_global(mod_name, qualname)
            if resolved is cls:
                update(b"CL")
                _hash_str(mod_name, update)
                _hash_str(qualname, update)
                return

    if not ("<locals>" in qualname or "__main__" in mod_name):
        raise pickle.PicklingError(f"Can't pickle {cls!r}: it's not found as {mod_name}.{qualname}")

    cls_id = id(cls)
    if cls_id in active:
        raise ValueError(_SELF_REF_ERROR)
    active.add(cls_id)
    try:
        class_state = {name: value for name, value in vars(cls).items() if name not in _EXCLUDED_CLASS_HASH_ATTRS}
        update(b"LC")
        _hash_str(qualname, update)
        _hash_obj(cls.__bases__, hasher, update, active, coerce_mmap, lib)
        _hash_dict(class_state, hasher, update, active, coerce_mmap, lib)
    finally:
        active.remove(cls_id)


def _hash_dict(  # noqa: C901, PLR0912
    d: dict[Any, Any], hasher: Any, update: Any, active: set[int], coerce_mmap: bool, lib: _LibTypes
) -> None:
    n = len(d)
    if n == 0:
        update(b"{0}")
        return
    d_id = id(d)
    if d_id in active:
        raise ValueError(_SELF_REF_ERROR)
    active.add(d_id)
    try:
        update(_PACK_BQ(_TAG_DICT, n))
        if n == 1:
            for k, v in d.items():
                _hash_obj(k, hasher, update, active, coerce_mmap, lib)
                _hash_obj(v, hasher, update, active, coerce_mmap, lib)
        else:
            try:
                keys = sorted(d)
            except TypeError:
                items = sorted(
                    ((_sub_digest(k, coerce_mmap, lib), k, v) for k, v in d.items()),
                    key=itemgetter(0),
                )
                for _, k, v in items:
                    _hash_obj(k, hasher, update, active, coerce_mmap, lib)
                    _hash_obj(v, hasher, update, active, coerce_mmap, lib)
            else:
                if type(keys[0]) is str:
                    try:
                        # In Python 3, str cannot be ordered against other built-in types, so all keys are str
                        # (and marshal rejects str subclasses with ValueError).
                        update(b"MK")
                        update(_MARSHAL_DUMPS(keys, 2))
                    except ValueError:
                        for k in keys:
                            _hash_obj(k, hasher, update, active, coerce_mmap, lib)
                            _hash_obj(d[k], hasher, update, active, coerce_mmap, lib)
                    else:
                        values = [d[k] for k in keys]
                        if all(type(v) in _MARSHAL_SCALARS for v in values):
                            update(b"MV")
                            update(_MARSHAL_DUMPS(values, 2))
                        else:
                            update(b"DV")
                            for v in values:
                                _hash_obj(v, hasher, update, active, coerce_mmap, lib)
                else:
                    for k in keys:
                        _hash_obj(k, hasher, update, active, coerce_mmap, lib)
                        _hash_obj(d[k], hasher, update, active, coerce_mmap, lib)
        update(b"}")
    finally:
        active.remove(d_id)


def _sub_digest(val: Any, coerce_mmap: bool, lib: _LibTypes) -> bytes:
    sub_h = xxhash.xxh3_128()
    _hash_obj(val, sub_h, sub_h.update, set(), coerce_mmap, lib)
    return sub_h.digest()


def _is_pure_python_state_type(cls: type) -> bool:
    """Return True when ``cls`` has no C-level base payload and no custom constructor reduction args."""
    if (
        cls.__reduce_ex__ is not _OBJ_REDUCE_EX
        or cls.__reduce__ is not _OBJ_REDUCE
        or hasattr(cls, "__getnewargs__")
        or hasattr(cls, "__getnewargs_ex__")
    ):
        return False
    for base in cls.__mro__:
        if not (base.__flags__ & _PY_TPFLAGS_HEAPTYPE):
            return base is object
    return False


def _hash_numpy_dtype(
    dtype: Any, hasher: Any, update: Any, active: set[int], coerce_mmap: bool, lib: _LibTypes
) -> None:
    """Hash a NumPy dtype completely, including metadata, structured/overlapping fields, and subarray dtypes."""
    meta = dtype.metadata
    if dtype.names is None and dtype.subdtype is None:
        _hash_str(dtype.str, update)
        if meta is None:
            update(b"M0")
        else:
            update(b"M1")
            _hash_dict(dict(meta), hasher, update, active, coerce_mmap, lib)
        return
    if dtype.subdtype is not None:
        sub_dt, sub_shape = dtype.subdtype
        update(b"DSUB")
        _hash_numpy_dtype(sub_dt, hasher, update, active, coerce_mmap, lib)
        update(_PACK_Q(len(sub_shape)))
        for dim in sub_shape:
            update(_PACK_Q(dim))
    else:
        update(b"DSTR")
        update(_PACK_BQQ(1 if dtype.isalignedstruct else 0, dtype.itemsize, len(dtype.names)))
        fields = dtype.fields
        for name in dtype.names:
            _hash_str(name, update)
            entry = fields[name]
            update(_PACK_Q(entry[1]))
            if len(entry) == 3:
                update(b"T1")
                _hash_obj(entry[2], hasher, update, active, coerce_mmap, lib)
            else:
                update(b"T0")
            _hash_numpy_dtype(entry[0], hasher, update, active, coerce_mmap, lib)
    if meta is None:
        update(b"M0")
    else:
        update(b"M1")
        _hash_dict(dict(meta), hasher, update, active, coerce_mmap, lib)


def _hash_numpy_array(  # noqa: C901, PLR0912
    arr: Any,
    hasher: Any,
    update: Any,
    active: set[int],
    coerce_mmap: bool,
    lib: _LibTypes,
    *,
    is_memmap: bool = False,
    include_strides: bool = True,
) -> None:
    if is_memmap and not coerce_mmap:
        update(b"MM")
        _hash_class(type(arr), hasher, update, active, coerce_mmap, lib)
    else:
        update(b"NP")
    dtype = arr.dtype
    _hash_numpy_dtype(dtype, hasher, update, active, coerce_mmap, lib)
    shape = arr.shape
    ndim = len(shape)
    if ndim == 1:
        update(_PACK_BQ(1, shape[0]))
    elif ndim == 2:
        update(_PACK_BQQ(2, shape[0], shape[1]))
    else:
        update(_PACK_BQ(0, ndim))
        for dim in shape:
            update(_PACK_Q(dim))
    if include_strides:
        strides = arr.strides
        if ndim == 1:
            update(_PACK_Bq(1, strides[0]))
        elif ndim == 2:
            update(_PACK_Bqq(2, strides[0], strides[1]))
        else:
            update(_PACK_BQ(0, ndim))
            for st in strides:
                update(_PACK_q(st))
    if dtype.hasobject:
        arr_id = id(arr)
        if arr_id in active:
            raise ValueError(_SELF_REF_ERROR)
        active.add(arr_id)
        try:
            items = arr.ravel(order="C").tolist()
            if all(type(item) in _MARSHAL_SCALARS for item in items):
                update(b"OM")
                update(_MARSHAL_DUMPS(items, 2))
            else:
                update(b"O")
                for item in items:
                    _hash_obj(item, hasher, update, active, coerce_mmap, lib)
        finally:
            active.remove(arr_id)
    else:
        c_arr = arr if arr.flags.c_contiguous else lib.np_mod.ascontiguousarray(arr)
        update(c_arr.reshape(-1).view(lib.np_uint8))


def _hash_pd_array(arr: Any, hasher: Any, update: Any, active: set[int], coerce_mmap: bool, lib: _LibTypes) -> None:
    t_arr = type(arr)
    if t_arr is lib.np_ndarray:
        _hash_numpy_array(arr, hasher, update, active, coerce_mmap, lib, include_strides=False)
        return
    if lib.pd_string_array is not None and isinstance(arr, lib.pd_string_array) and hasattr(arr, "_ndarray"):
        update(b"PSA")
        _hash_str(str(arr.dtype), update)
        raw = arr._ndarray
        if raw.dtype.hasobject:
            items = raw.tolist()
            try:
                # StringArray elements are str, float('nan'), None, or pd.NA (no dicts/sets).
                update(b"SM")
                update(_MARSHAL_DUMPS(items, 2))
            except ValueError:
                update(b"SO")
                for item in items:
                    _hash_obj(item, hasher, update, active, coerce_mmap, lib)
        else:
            _hash_numpy_array(raw, hasher, update, active, coerce_mmap, lib, include_strides=False)
        return
    if lib.pd_categorical is not None and isinstance(arr, lib.pd_categorical):
        update(b"PCAT")
        update(b"T" if arr.ordered else b"F")
        _hash_pd_index(arr.categories, hasher, update, active, coerce_mmap, lib)
        _hash_numpy_array(arr.codes, hasher, update, active, coerce_mmap, lib, include_strides=False)
        return
    if lib.pd_base_masked and isinstance(arr, lib.pd_base_masked):
        update(b"PMASK")
        _hash_str(str(arr.dtype), update)
        mask = arr._mask
        data = lib.np_mod.where(mask, 0, arr._data) if mask.any() else arr._data
        _hash_numpy_array(data, hasher, update, active, coerce_mmap, lib, include_strides=False)
        _hash_numpy_array(mask, hasher, update, active, coerce_mmap, lib, include_strides=False)
        return
    if lib.pd_dt_arrays and isinstance(arr, lib.pd_dt_arrays) and hasattr(arr, "_ndarray"):
        update(b"PDT")
        _hash_str(str(arr.dtype), update)
        _hash_obj(getattr(arr, "freq", None), hasher, update, active, coerce_mmap, lib)
        _hash_numpy_array(arr._ndarray, hasher, update, active, coerce_mmap, lib, include_strides=False)
        return
    _pickle_fallback(arr, hasher, coerce_mmap, lib)


def _hash_pd_index(idx: Any, hasher: Any, update: Any, active: set[int], coerce_mmap: bool, lib: _LibTypes) -> None:
    t_idx = type(idx)
    if t_idx is lib.pd_range_index:
        update(b"PRI")
        _hash_obj(idx.start, hasher, update, active, coerce_mmap, lib)
        _hash_obj(idx.stop, hasher, update, active, coerce_mmap, lib)
        _hash_obj(idx.step, hasher, update, active, coerce_mmap, lib)
        _hash_obj(idx.name, hasher, update, active, coerce_mmap, lib)
        return
    if t_idx is lib.pd_multi_index:
        update(b"PMI")
        _hash_obj(tuple(idx.names), hasher, update, active, coerce_mmap, lib)
        update(_PACK_Q(idx.nlevels))
        for lvl in idx.levels:
            _hash_pd_index(lvl, hasher, update, active, coerce_mmap, lib)
        for code in idx.codes:
            _hash_numpy_array(code, hasher, update, active, coerce_mmap, lib)
        return
    if t_idx in lib.pd_known_index_types:
        update(b"PIX")
        _hash_str(t_idx.__qualname__, update)
        _hash_obj(idx.name, hasher, update, active, coerce_mmap, lib)
        update(_PACK_Q(len(idx)))
        _hash_pd_array(idx._values, hasher, update, active, coerce_mmap, lib)
        return
    _pickle_fallback(idx, hasher, coerce_mmap, lib)


def _hash_obj(  # noqa: C901, PLR0911, PLR0912, PLR0915
    val: Any, hasher: Any, update: Any, active: set[int], coerce_mmap: bool, lib: _LibTypes
) -> None:
    t = type(val)

    # 1. Exact built-in primitives (fastest path)
    if t is str:
        b = val.encode("utf-8", "surrogatepass")
        update(_PACK_BQ(_TAG_STR, len(b)))
        update(b)
        return
    if t is int:
        if _INT64_MIN <= val <= _INT64_MAX:
            update(_PACK_Bq(_TAG_INT64, val))
        else:
            b = val.to_bytes((val.bit_length() + 8) // 8, "little", signed=True)
            update(_PACK_BQ(_TAG_BIGINT, len(b)))
            update(b)
        return
    if t is float:
        update(_PACK_Bd(_TAG_FLOAT, val))
        return
    if t is _NONE_TYPE:
        update(b"N")
        return
    if t is bool:
        update(b"T" if val else b"F")
        return
    if t is bytes:
        update(_PACK_BQ(_TAG_BYTES, len(val)))
        update(val)
        return

    # 2. Exact built-in containers
    if t is dict:
        _hash_dict(val, hasher, update, active, coerce_mmap, lib)
        return
    if t is list:
        n = len(val)
        if n == 0:
            update(b"[0]")
            return
        if n >= 4 and all(type(x) in _MARSHAL_SCALARS for x in val):
            update(b"[M")
            update(_MARSHAL_DUMPS(val, 2))
            return
        val_id = id(val)
        if val_id in active:
            raise ValueError(_SELF_REF_ERROR)
        active.add(val_id)
        try:
            update(_PACK_BQ(_TAG_LIST, n))
            for item in val:
                _hash_obj(item, hasher, update, active, coerce_mmap, lib)
            update(b"]")
        finally:
            active.remove(val_id)
        return
    if t is tuple:
        n = len(val)
        if n == 0:
            update(b"(0)")
            return
        if n >= 4 and all(type(x) in _MARSHAL_SCALARS for x in val):
            update(b"(M")
            update(_MARSHAL_DUMPS(val, 2))
            return
        val_id = id(val)
        if val_id in active:
            raise ValueError(_SELF_REF_ERROR)
        active.add(val_id)
        try:
            update(_PACK_BQ(_TAG_TUPLE, n))
            for item in val:
                _hash_obj(item, hasher, update, active, coerce_mmap, lib)
            update(b")")
        finally:
            active.remove(val_id)
        return

    # 3. NumPy arrays & scalars
    if lib.np_ndarray is not None:
        if t is lib.np_ndarray:
            _hash_numpy_array(val, hasher, update, active, coerce_mmap, lib)
            return
        if t is lib.np_memmap:
            _hash_numpy_array(val, hasher, update, active, coerce_mmap, lib, is_memmap=True)
            return
        if isinstance(val, lib.np_generic):
            update(b"NG")
            _hash_str(t.__module__, update)
            _hash_str(t.__qualname__, update)
            dtype = val.dtype
            _hash_numpy_dtype(dtype, hasher, update, active, coerce_mmap, lib)
            if dtype.hasobject:
                _hash_obj(val.item(), hasher, update, active, coerce_mmap, lib)
            else:
                update(val.tobytes())
            return

    # 4. Pandas DataFrame / Series / Index / NA / NaT
    if lib.pd_mod is not None:
        if t is lib.pd_df:
            val_id = id(val)
            if val_id in active:
                raise ValueError(_SELF_REF_ERROR)
            active.add(val_id)
            try:
                n_rows, n_cols = val.shape
                update(_PACK_BQQ(_TAG_DF, n_rows, n_cols))
                update(b"D1" if val.flags.allows_duplicate_labels else b"D0")
                _hash_pd_index(val.index, hasher, update, active, coerce_mmap, lib)
                _hash_pd_index(val.columns, hasher, update, active, coerce_mmap, lib)
                _hash_dict(val.attrs, hasher, update, active, coerce_mmap, lib)
                for col_arr in val._iter_column_arrays():
                    _hash_pd_array(col_arr, hasher, update, active, coerce_mmap, lib)
            finally:
                active.remove(val_id)
            return
        if t is lib.pd_series:
            val_id = id(val)
            if val_id in active:
                raise ValueError(_SELF_REF_ERROR)
            active.add(val_id)
            try:
                update(b"SR")
                update(b"D1" if val.flags.allows_duplicate_labels else b"D0")
                _hash_obj(val.name, hasher, update, active, coerce_mmap, lib)
                _hash_pd_index(val.index, hasher, update, active, coerce_mmap, lib)
                _hash_dict(val.attrs, hasher, update, active, coerce_mmap, lib)
                _hash_pd_array(val._values, hasher, update, active, coerce_mmap, lib)
            finally:
                active.remove(val_id)
            return
        if t in lib.pd_known_index_types:
            _hash_pd_index(val, hasher, update, active, coerce_mmap, lib)
            return
        if val is lib.pd_na:
            update(b"PNA")
            return
        if val is lib.pd_nat:
            update(b"PNT")
            return

    # 5. Less common built-ins
    if t is complex:
        update(_PACK_Bdd(_TAG_COMPLEX, val.real, val.imag))
        return
    if t is bytearray:
        update(_PACK_BQ(_TAG_BYTEARRAY, len(val)))
        update(val)
        return
    if t is set or t is frozenset:
        val_id = id(val)
        if val_id in active:
            raise ValueError(_SELF_REF_ERROR)
        active.add(val_id)
        try:
            digests = sorted(_sub_digest(item, coerce_mmap, lib) for item in val)
            update(_PACK_BQ(_TAG_SET if t is set else _TAG_FROZENSET, len(digests)))
            for d_bytes in digests:
                update(d_bytes)
        finally:
            active.remove(val_id)
        return
    if t is slice:
        update(b"SL")
        _hash_obj(val.start, hasher, update, active, coerce_mmap, lib)
        _hash_obj(val.stop, hasher, update, active, coerce_mmap, lib)
        _hash_obj(val.step, hasher, update, active, coerce_mmap, lib)
        return
    if t is range:
        update(b"RG")
        _hash_obj(val.start, hasher, update, active, coerce_mmap, lib)
        _hash_obj(val.stop, hasher, update, active, coerce_mmap, lib)
        _hash_obj(val.step, hasher, update, active, coerce_mmap, lib)
        return
    if t is _ELLIPSIS_TYPE:
        update(b"EL")
        return
    if t is _NOT_IMPLEMENTED_TYPE:
        update(b"NI")
        return

    # 6. Callables & classes
    if t is _FUNC_TYPE:
        mod_name = val.__module__
        qualname = val.__qualname__
        if "<locals>" not in qualname and _resolve_global(mod_name, qualname) is val:
            update(b"FN")
            _hash_str(mod_name, update)
            _hash_str(qualname, update)
            return
        if not ("<locals>" in qualname or "__main__" in mod_name):
            raise pickle.PicklingError(f"Can't pickle {val!r}: it's not found as {mod_name}.{qualname}")
        if "<lambda>" in qualname:
            warnings.warn(
                "You are attempting to hash a lambda defined within a closure, likely because you used it as a "
                "parameter to a tpcp object (e.g. an Aggregator). "
                "While this works most of the time, it can to lead to some unexpected false positive hash "
                "equalities, depending on how you define the lambdas. "
                "We highly recommend to use a named function or a `functools.partial` instead.",
                stacklevel=1,
            )
        val_id = id(val)
        if val_id in active:
            raise ValueError(_SELF_REF_ERROR)
        active.add(val_id)
        try:
            update(b"LF")
            _hash_str(qualname, update)
            _hash_obj(_get_func_code_cached(val), hasher, update, active, coerce_mmap, lib)
            _hash_dict(vars(val), hasher, update, active, coerce_mmap, lib)
        finally:
            active.remove(val_id)
        return

    if t is _PARTIAL_TYPE:
        val_id = id(val)
        if val_id in active:
            raise ValueError(_SELF_REF_ERROR)
        active.add(val_id)
        try:
            update(b"PT")
            _hash_obj(val.func, hasher, update, active, coerce_mmap, lib)
            _hash_obj(val.args, hasher, update, active, coerce_mmap, lib)
            _hash_dict(val.keywords, hasher, update, active, coerce_mmap, lib)
            _hash_dict(vars(val), hasher, update, active, coerce_mmap, lib)
        finally:
            active.remove(val_id)
        return

    if isinstance(val, type):
        _hash_class(val, hasher, update, active, coerce_mmap, lib)
        return

    if t is _BUILTIN_FUNC_TYPE or t is _BUILTIN_METHOD_TYPE:
        self_obj = val.__self__
        if self_obj is None or isinstance(self_obj, types.ModuleType):
            update(b"BF")
            _hash_obj(val.__module__, hasher, update, active, coerce_mmap, lib)
            _hash_str(val.__qualname__, update)
        else:
            update(b"BM")
            _hash_str(val.__name__, update)
            _hash_obj(self_obj, hasher, update, active, coerce_mmap, lib)
        return

    if t is _METHOD_TYPE:
        val_id = id(val)
        if val_id in active:
            raise ValueError(_SELF_REF_ERROR)
        active.add(val_id)
        try:
            update(b"MT")
            _hash_obj(val.__func__, hasher, update, active, coerce_mmap, lib)
            _hash_obj(val.__self__, hasher, update, active, coerce_mmap, lib)
        finally:
            active.remove(val_id)
        return

    # 7. PyTorch & TensorFlow/Keras special handling
    if lib.torch_nn_module is not None and isinstance(val, lib.torch_nn_module):
        update(b"TM")
        state_dict = val.state_dict()
        torch_tensor = lib.torch_tensor
        converted = {k: v.detach().cpu().numpy() if isinstance(v, torch_tensor) else v for k, v in state_dict.items()}
        _hash_dict(converted, hasher, update, active, coerce_mmap, lib)
        return
    if lib.torch_tensor is not None and isinstance(val, lib.torch_tensor):
        update(b"TT")
        _hash_numpy_array(val.detach().cpu().numpy(), hasher, update, active, coerce_mmap, lib)
        return
    if lib.tf_keras_model is not None and isinstance(val, lib.tf_keras_model) and lib.tf_keras_serialize is not None:
        update(b"TF")
        if lib.tf_keras_scope is not None:
            with lib.tf_keras_scope():
                serialized_cfg = lib.tf_keras_serialize(val)
        else:
            serialized_cfg = lib.tf_keras_serialize(val)
        _hash_str(t.__name__, update)
        _hash_obj(serialized_cfg, hasher, update, active, coerce_mmap, lib)
        weights = getattr(val, "weights", None)
        if weights is not None:
            update(_PACK_BQ(_TAG_LIST, len(weights)))
            for w in weights:
                raw_w = getattr(w, "value", w)
                if hasattr(raw_w, "read_value"):
                    raw_w = raw_w.read_value()
                arr = None
                if hasattr(raw_w, "_numpy"):
                    try:
                        arr = raw_w._numpy()
                    except Exception:  # noqa: BLE001
                        arr = None
                if arr is None:
                    arr = w.numpy()
                _hash_numpy_array(arr, hasher, update, active, coerce_mmap, lib, include_strides=False)
            update(b"]")
        else:
            _hash_obj(val.get_weights(), hasher, update, active, coerce_mmap, lib)
        return
    if lib.tf_tensor is not None and isinstance(val, lib.tf_tensor):
        update(b"TFT")
        arr = None
        if hasattr(val, "_numpy"):
            try:
                arr = val._numpy()
            except Exception:  # noqa: BLE001
                arr = None
        if arr is None:
            arr = val.numpy()
        _hash_numpy_array(arr, hasher, update, active, coerce_mmap, lib, include_strides=False)
        return

    # 8. General objects (BaseTpcpObject, sklearn BaseEstimator, dataclasses, custom classes, Cython objects, etc.)
    val_id = id(val)
    if val_id in active:
        raise ValueError(_SELF_REF_ERROR)
    active.add(val_id)
    try:
        if _is_pure_python_state_type(t) and (hasattr(val, "__dict__") or t.__getstate__ is not _OBJ_GETSTATE):
            state = val.__getstate__()
            update(b"OBJ")
            _hash_class(t, hasher, update, active, coerce_mmap, lib)
            if type(state) is dict:
                _hash_dict(state, hasher, update, active, coerce_mmap, lib)
            else:
                _hash_obj(state, hasher, update, active, coerce_mmap, lib)
            return

        if (
            isinstance(val, tuple)
            and t.__reduce_ex__ is _TUPLE_REDUCE_EX
            and t.__reduce__ is _OBJ_REDUCE
            and hasattr(t, "_fields")
            and not hasattr(t, "__getnewargs_ex__")
        ):
            update(_PACK_BQ(_TAG_NT, len(val)))
            _hash_class(t, hasher, update, active, coerce_mmap, lib)
            for item in val:
                _hash_obj(item, hasher, update, active, coerce_mmap, lib)
            if hasattr(val, "__dict__"):
                update(b"D1")
                _hash_dict(val.__dict__, hasher, update, active, coerce_mmap, lib)
            else:
                update(b"D0")
            return

        try:
            rv = val.__reduce_ex__(4)
        except TypeError:
            _pickle_fallback(val, hasher, coerce_mmap, lib)
            return

        if isinstance(rv, str):
            update(b"RS")
            _hash_class(t, hasher, update, active, coerce_mmap, lib)
            _hash_str(rv, update)
            return

        if isinstance(rv, tuple) and 2 <= len(rv) <= 6:
            n_rv = len(rv)
            update(b"RD")
            _hash_obj(rv[0], hasher, update, active, coerce_mmap, lib)
            _hash_obj(rv[1], hasher, update, active, coerce_mmap, lib)
            if n_rv >= 3 and rv[2] is not None:
                update(b"S1")
                _hash_obj(rv[2], hasher, update, active, coerce_mmap, lib)
            else:
                update(b"S0")
            if n_rv >= 4 and rv[3] is not None:
                update(b"L1")
                for item in rv[3]:
                    update(b"I")
                    _hash_obj(item, hasher, update, active, coerce_mmap, lib)
                update(b"L/")
            else:
                update(b"L0")
            if n_rv >= 5 and rv[4] is not None:
                update(b"M1")
                for k, v in rv[4]:
                    update(b"K")
                    _hash_obj(k, hasher, update, active, coerce_mmap, lib)
                    _hash_obj(v, hasher, update, active, coerce_mmap, lib)
                update(b"M/")
            else:
                update(b"M0")
            if n_rv == 6 and rv[5] is not None:
                update(b"P1")
                _hash_obj(rv[5], hasher, update, active, coerce_mmap, lib)
            else:
                update(b"P0")
            update(b"RE")
            return

        _pickle_fallback(val, hasher, coerce_mmap, lib)
    finally:
        active.remove(val_id)


def _fast_hash_sequence(values: list[Any], *, coerce_mmap: bool = False) -> str:
    """Hash a sequence of values in a single xxhash pass to avoid per-item setup overhead."""
    lib = _LIB
    lib.refresh()
    hasher = xxhash.xxh3_128()
    update = hasher.update
    active: set[int] = set()
    old_stdout = sys.stdout
    sys.stdout = _DEVNULL
    try:
        try:
            update(_PACK_BQ(_TAG_LIST, len(values)))
            for val in values:
                _hash_obj(val, hasher, update, active, coerce_mmap, lib)
            update(b"]")
        except RecursionError as e:
            raise ValueError(_SELF_REF_ERROR) from e
    finally:
        sys.stdout = old_stdout
    return hasher.hexdigest()


def _fast_hash(obj: Any, *, coerce_mmap: bool = False) -> str:
    """Compute a fast deterministic xxh3_128 hex digest without pickle overhead on common types."""
    lib = _LIB
    lib.refresh()
    hasher = xxhash.xxh3_128()
    old_stdout = sys.stdout
    sys.stdout = _DEVNULL
    try:
        try:
            _hash_obj(obj, hasher, hasher.update, set(), coerce_mmap, lib)
        except RecursionError as e:
            raise ValueError(_SELF_REF_ERROR) from e
    finally:
        sys.stdout = old_stdout
    return hasher.hexdigest()


# This function is modified based on
# https://github.com/joblib/joblib/blob/4dafaff788a3b5402acfed091558b4c511982959/joblib/hashing.py#L244
def custom_hash(obj, hash_name=None, coerce_mmap=False):
    """Hash Python objects to detect accidental changes or check repeatability.

    Supports NumPy arrays, pandas objects, and Torch and TensorFlow models.

    Parameters
    ----------
    obj
        The object to be hashed
    hash_name: None, 'md5' or 'sha1'
        Use the default for fast checks of whether an object has changed.
        Select 'md5' or 'sha1' when you need to compare with hashes generated
        using that algorithm. This function is not intended for security checks.
    coerce_mmap: boolean
        Make no difference between np.memmap and np.ndarray

    """
    if hash_name is None:
        return _fast_hash(obj, coerce_mmap=coerce_mmap)

    valid_hash_names = (None, "md5", "sha1")
    if hash_name not in valid_hash_names:
        raise ValueError(f"Valid options for 'hash_name' are {valid_hash_names}. Got hash_name={hash_name!r} instead.")
    if "torch" in sys.modules or "tensorflow" in sys.modules:
        hasher = NNHasher(hash_name=hash_name, coerce_mmap=coerce_mmap)
    elif "numpy" in sys.modules:
        hasher = NoMemoizeNumpyHasher(hash_name=hash_name, coerce_mmap=coerce_mmap)
    else:
        hasher = NoMemoizeHasher(hash_name=hash_name)
    old_stdout = sys.stdout
    sys.stdout = _DEVNULL
    try:
        # Some objects decide to print stuff to stdout when pickling.
        # As we potentially pickle a lot of objects, we don't want to see this.
        return hasher.hash(obj)
    finally:
        sys.stdout = old_stdout
