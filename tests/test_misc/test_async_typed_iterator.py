"""Check task-mapped typed iterator results and task identities."""

import asyncio
from dataclasses import dataclass

import pytest

from tpcp.aio import Pool, Task
from tpcp.aio.misc import TypedIterator


@dataclass
class Result:
    value: int
    optional: int


def analyze(row):
    row.result.value = row.item * 10
    for child in row.subiterate([row.item + 1], name="child", context={"parent": row.item}):
        child.result.value = child.item
    return row.result


def test_mapped_subiterations_use_parent_order_and_existing_aggregation():
    def sum_children(records):
        return sum(record.result.value for record in records if record.iteration_name == "child")

    iterator = TypedIterator(Result, aggregations=[("child_sum", sum_children)])

    async def run():
        async with Pool(n_jobs=2):
            await iterator.iterate([3, 5, 1]).map(analyze, key=str, name="roi", max_pending=2)

    asyncio.run(run())
    assert iterator.results_.value == [30, 4, 50, 6, 10, 2]
    assert all(value is iterator.NULL_VALUE for value in iterator.results_.optional)
    assert iterator.additional_results_ == {"child_sum": 12}
    assert [r.iteration_context["parent"] for r in iterator.raw_results_ if r.iteration_name == "child"] == [3, 5, 1]


def test_mapped_rows_are_individually_schedulable():
    iterator = TypedIterator(Result)
    paths = []

    async def workflow():
        await iterator.iterate([2, 1]).map(analyze, name="roi", key=lambda item: f"roi-{item}")
        return iterator.results_.value

    async def run():
        async with Pool() as pool, Task(workflow, name="recording")().as_generator() as stream:
            async for step in stream:
                paths.append(step.path.segments)
                pool.submit(step)
            return await stream.result()

    assert asyncio.run(run()) == [20, 3, 10, 2]
    assert paths == [(("recording", None), ("roi", "roi-2")), (("recording", None), ("roi", "roi-1"))]


def test_failed_mapping_keeps_iteration_incomplete():
    iterator = TypedIterator(Result)

    def fail(_):
        raise ValueError("invalid row")

    async def run():
        async with Pool(), asyncio.timeout(10):
            with pytest.raises(ExceptionGroup) as error:
                await iterator.iterate([1, 2]).map(fail)
            assert error.value.subgroup(ValueError) is not None

    asyncio.run(run())
    assert not iterator.done_["__main__"]


def test_async_iterator_still_supports_regular_iteration():
    iterator = TypedIterator(Result)
    for item, result in iterator.iterate([1, 2]):
        result.value = item * 10
    assert iterator.results_.value == [10, 20]
