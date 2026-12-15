"""Timing for arbitrary code blocks."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from time import perf_counter
from typing import TypedDict


class MeasureTimeResults(TypedDict):
    """Elapsed seconds, local ISO 8601 datetimes and their Unix timestamps."""

    runtime_s: float
    start_datetime: str
    start_datetime_utc_timestamp: float
    end_datetime: str
    end_datetime_utc_timestamp: float


@contextmanager
def measure_time() -> Iterator[MeasureTimeResults]:
    """Measure a block with a monotonic clock.

    Read the dictionary after leaving the block, including when an exception
    propagates. See the :ref:`algorithm runtime example <algorithm_runtime>`.
    """
    start = datetime.now().astimezone()
    timing: MeasureTimeResults = {
        "start_datetime": start.isoformat(),
        "start_datetime_utc_timestamp": start.timestamp(),
        "end_datetime": "",
        "end_datetime_utc_timestamp": 0.0,
        "runtime_s": 0.0,
    }
    before = perf_counter()
    try:
        yield timing
    finally:
        timing["runtime_s"] = perf_counter() - before
        end = datetime.now().astimezone()
        timing["end_datetime"] = end.isoformat()
        timing["end_datetime_utc_timestamp"] = end.timestamp()
