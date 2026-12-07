"""Typed iterators with task-based mapping."""

from __future__ import annotations

import asyncio
import inspect
from collections import deque
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING, Generic, TypeVar, cast

from tpcp.aio.parallel import Task
from tpcp.misc import BaseTypedIterator as _BaseTypedIterator
from tpcp.misc import TypedIterator as _TypedIterator
from tpcp.misc._typed_iterator import TypedIteratorResultTuple, _NotSet

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator, Iterable, Iterator
    from typing import Any, Literal

_Input = TypeVar("_Input")
_Result = TypeVar("_Result")
_Child = TypeVar("_Child")
_Item = TypeVar("_Item")

__all__ = ["BaseTypedIterator", "IterationRow", "TypedIterator"]


class IterationRow(Generic[_Input, _Result]):
    """Input and writable result for one mapped row."""

    def __init__(self, item: _Input, result: _Result):
        self.item = item
        self.result = result
        self._children: list[TypedIteratorResultTuple] = []

    def subiterate(
        self, items: Iterable[_Child], *, name: str, context: dict[str, Any] | None = None
    ) -> Iterator[IterationRow[_Child, _Result]]:
        """Yield writable child rows for items, recording each under iteration name.

        Each record receives a copy of context for use by result aggregators.
        """
        if not is_dataclass(self.result):
            raise TypeError("Child rows require a result dataclass.")
        for item in items:
            result = type(self.result)(**{field.name: _NotSet() for field in fields(self.result)})
            self._children.append(TypedIteratorResultTuple(name, item, result, dict(context or {})))
            child = IterationRow(item, result)
            child._children = self._children
            yield child


def _map_row(function, row):
    return function(row), row._children


async def _map_row_async(function, row):
    return await function(row), row._children


class _Iteration(Generic[_Input, _Result]):
    def __init__(self, owner: BaseTypedIterator, rows: Generator[tuple[_Input, _Result], None, None], name: str):
        self._owner = owner
        self._rows = rows
        self._name = name
        self._started = False

    def __iter__(self):
        return self

    def __next__(self) -> tuple[_Input, _Result]:
        self._started = True
        return next(self._rows)

    def close(self) -> None:
        """Close the underlying iteration."""
        self._rows.close()

    async def map(
        self,
        function: Callable[[IterationRow[_Input, _Result]], _Result | Awaitable[_Result]],
        *,
        name: str = "item",
        key: Callable[[_Input], Any] | None = None,
        max_pending: int = 8,
        resource: Literal["cpu", "gpu"] = "cpu",
    ) -> None:
        """Map one callable over rows and collect its returned results in input order.

        Call map before consuming the iteration. For each row, function must return
        an instance of the result dataclass. The name identifies its task path.
        max_pending bounds the number of submitted rows awaiting collection.
        resource selects the CPU or GPU slot for synchronous functions.

        Supply a stable key selector for checkpoint identity. Otherwise the input
        position is used. Synchronous callables run in worker processes. Async
        callables compose tasks on the coordinator.
        """
        if self._started:
            raise RuntimeError("Call map() on an iteration before consuming its rows.")
        if max_pending < 1:
            raise ValueError("max_pending must be positive.")
        self._started = True

        async def execute(task):
            return await task

        owner = self._owner
        pending = deque()
        completed = []
        wrapper = _map_row_async if inspect.iscoroutinefunction(function) else _map_row

        async def collect():
            index, record, handle = pending.popleft()
            result, children = await handle
            if not isinstance(result, owner.data_type):
                raise TypeError("The mapped function must return an instance of the iterator's result dataclass.")
            completed.append((index, record._replace(result=result), children))

        try:
            async with asyncio.TaskGroup() as group:
                for index, (item, result) in enumerate(self._rows):
                    record_index = len(owner._raw_results) - 1
                    record = owner._raw_results[record_index]
                    task = Task(wrapper, name=name, key=index if key is None else key(item), resource=resource)(
                        function, IterationRow(item, result)
                    )
                    pending.append((record_index, record, group.create_task(execute(task))))
                    if len(pending) >= max_pending:
                        await collect()
                owner.done_[self._name] = False
                while pending:
                    await collect()
        finally:
            self.close()

        self._merge_results(completed)

    def _merge_results(self, completed):
        owner = self._owner
        # Insert from the end to retain the offsets of earlier parent records.
        for index, record, children in reversed(completed):
            for entry in (record, *children):
                for field in fields(entry.result):
                    if isinstance(getattr(entry.result, field.name), _NotSet):
                        setattr(entry.result, field.name, owner.NULL_VALUE)
            owner._raw_results[index : index + 1] = [record, *children]
        owner.done_[self._name] = True
        owner.__dict__.pop("_results", None)
        owner.__dict__.pop("_additional_results", None)


class BaseTypedIterator(_BaseTypedIterator[_Input, _Result]):
    """Base typed iterator with an optional task-based map on each iteration."""

    def _iterate(
        self, iterable: Iterable[_Item], *, iteration_name="__main__", iteration_context=None
    ) -> _Iteration[_Item, _Result]:
        rows = super()._iterate(iterable, iteration_name=iteration_name, iteration_context=iteration_context)
        return _Iteration(self, cast("Generator[tuple[_Item, _Result], None, None]", rows), iteration_name)


class TypedIterator(BaseTypedIterator[_Input, _Result], _TypedIterator[_Input, _Result]):
    """Collect typed results using either ordinary iteration or task-based mapping."""

    def iterate(self, iterable: Iterable[_Item]) -> _Iteration[_Item, _Result]:
        """Return a lazy iteration over iterable.

        Consume rows directly or await :meth:`tpcp.aio.misc._Iteration.map` before iteration.
        """
        return self._iterate(iterable)
