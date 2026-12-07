"""Public task admission, placement, and checkpoint behavior."""

import asyncio
import os

import pytest
from joblib import Memory

from tpcp.aio.parallel import Pool, SQLiteTaskStorage, Task, job_metadata


async def branch():
    """Identify both workflow and leaf processes."""
    return os.getpid(), await Task(os.getpid, name="pid")()


async def root():
    """Bind the keyed branch under job metadata."""
    with job_metadata(source="root"):
        return await Task(branch, name="branch", key=2)()


def test_flat_and_nested_streams():
    """Submit each offer once and collect a single root result."""

    async def scenario():
        async with Pool() as pool:
            async with Task(root, name="root")().as_generator() as run:
                step = await anext(run)
                assert step.path.segments == (("root", None), ("branch", 2))
                assert step.metadata == {"source": "root"}
                handle = pool.submit(step)
                with pytest.raises(RuntimeError):
                    pool.submit(step)
                leaf = await anext(run)
                assert leaf.path.levels == ("root", "branch", "pid")
                await pool.submit(leaf)
                assert [other async for other in run] == []
                assert await handle == await run.result()
                assert (await run.result())[0] == os.getpid() != (await run.result())[1]
            async with Task(root)().as_generator(flat=False) as run:
                step = await anext(run)
                async with step.as_generator() as nested:
                    async for leaf in nested:
                        await pool.submit(leaf)
                assert [other async for other in run] == []
                assert await run.result() == await nested.result()
            inside, leaf = await pool.submit(Task(branch)(), descendants="inline")
            assert inside == leaf != os.getpid()

    asyncio.run(asyncio.wait_for(scenario(), 20))


def test_checkpoint_resume_and_collisions(tmp_path):
    """Resume across pools and reject ambiguous paths in the same execution."""
    memory = Memory(tmp_path / "cache")
    store = SQLiteTaskStorage(tmp_path / "state")
    counter = []

    async def value():
        counter.append(None)
        return len(counter)

    async def parent():
        return await Task(value, name="value")().as_checkpoint()

    async def duplicate():
        await Task(parent, name="parent")()
        await Task(parent, name="parent")()

    async def scenario():
        for _ in range(2):
            async with Pool(memory, store, run_id="trial"):
                assert await Task(parent)() == 1
        async with Pool(memory, store, run_id="new"):
            assert await Task(parent)() == 2
            with pytest.raises(ValueError, match="Duplicate checkpoint"):
                await Task(duplicate)()
            assert await Task(value)() != await Task(value)()

    asyncio.run(scenario())


def test_early_close_and_failure():
    """Cancel outstanding offers and wake an iterator after failure."""

    async def broken():
        await Task(os.getpid)()
        raise ValueError("broken")

    async def scenario():
        async with Pool() as pool:
            async with Task(root)().as_generator() as run:
                stale = await anext(run)
            with pytest.raises(RuntimeError):
                pool.submit(stale)
            async with Task(broken)().as_generator() as run:
                await pool.submit(await anext(run))
                with pytest.raises(ValueError, match="broken"):
                    await anext(run)

    asyncio.run(asyncio.wait_for(scenario(), 20))


def test_checkpoint_variant_consumes_original_offer(tmp_path):
    """Checkpointing a ready child preserves its path and consumes the offer."""

    async def scenario():
        async with Pool(Memory(tmp_path)) as pool:
            for _ in range(2):
                async with Task(root)().as_generator(flat=False) as run:
                    step = await anext(run)
                    handle = pool.submit(step.as_checkpoint(), descendants="inline")
                    with pytest.raises(RuntimeError, match="consumed"):
                        pool.submit(step)
                    assert [other async for other in run] == []
                    assert await run.result() == await handle
                    inside, leaf = handle.result()
                    assert inside == leaf != os.getpid()

    asyncio.run(scenario())


def test_inline_rejects_gpu_descendant_and_stateful_root():
    """Reject placement that loses caller state or requires an unallocated GPU."""
    from tpcp._async_execution import _LocalWorkflow

    async def gpu_child():
        return await Task(os.getpid, resource="gpu")()

    async def scenario():
        async with Pool() as pool:
            with pytest.raises(ValueError, match="GPU descendants"):
                await pool.submit(Task(gpu_child)(), descendants="inline")
            unsafe = _LocalWorkflow(root)()
            with pytest.raises(TypeError):
                unsafe.as_checkpoint()
            with pytest.raises(TypeError):
                await pool.submit(unsafe, descendants="inline")

    asyncio.run(scenario())


def test_checkpoint_shared_waiter_cancellation(tmp_path):
    """The remaining consumer receives the first attempt after a waiter cancels."""

    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()
        calls = []

        async def work():
            calls.append(None)
            started.set()
            await release.wait()
            return len(calls)

        async with Pool(Memory(tmp_path)) as pool:
            call = Task(work)().as_checkpoint()
            first = pool.submit(call)
            await started.wait()
            second = pool.submit(call)
            async with asyncio.timeout(3):
                while not any(shared.waiters == 2 for shared in pool._checkpoints.values()):
                    await asyncio.sleep(0)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            release.set()
            assert await second == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("placement", ["auto", "inline"])
def test_worker_warning_records_include_task_path(placement):
    """The existing warning collector sees paths from both execution modes."""
    import warnings

    from tpcp.misc import warning_error_context

    def warn():
        warnings.warn("short signal", stacklevel=1)

    async def workflow():
        await Task(warn, name="detect", key=7)()

    async def run():
        with warning_error_context("recording", {"ordinal": 2}, record_only=True) as context:
            async with Pool() as pool:
                await pool.submit(Task(workflow, name="recording", key=2)(), descendants=placement)
        return context.records

    [record] = asyncio.run(run())
    assert record.type == "warning"
    assert "(('recording', 2), ('detect', 7))" in record.context
    assert "ordinal=2" in record.context
