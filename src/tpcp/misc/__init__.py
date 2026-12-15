"""Some general utilities for tpcp."""

from tpcp._hash import custom_hash
from tpcp._hash_wrappers import hash_transparent_wraps
from tpcp.misc._class_utils import classproperty, set_defaults
from tpcp.misc._measure_time import MeasureTimeResults, measure_time
from tpcp.misc._typed_iterator import (
    BaseTypedIterator,
    TypedIterator,
    TypedIteratorResultTuple,
    collect_iterator_results,
)
from tpcp.misc._warning_error_context import (
    WarningErrorContext,
    WarningErrorContextRecord,
    iter_with_warning_error_context,
    print_with_context,
    warning_error_context,
)

__all__ = [
    "BaseTypedIterator",
    "MeasureTimeResults",
    "TypedIterator",
    "TypedIteratorResultTuple",
    "WarningErrorContext",
    "WarningErrorContextRecord",
    "classproperty",
    "collect_iterator_results",
    "custom_hash",
    "hash_transparent_wraps",
    "iter_with_warning_error_context",
    "measure_time",
    "print_with_context",
    "set_defaults",
    "warning_error_context",
]
