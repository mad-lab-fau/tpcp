"""Admission of lazy calls and manually controlled workflow children."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, replace
from typing import Any

from joblib import hash as joblib_hash

from tpcp._async_execution import (
    BoundTask,
    _current_execution,
    _current_worker_context,
    _LocalWorkflow,
    get_job_metadata,
    get_worker_context,
    job_metadata,
)
from tpcp._task_worker import _Coordinator


@dataclass(frozen=True)
class TaskPath:
    """Store segments as ordered (name, key) pairs from the root call to this task."""

    segments: tuple = ()

    @property
    def levels(self):
        """Return the names in root-to-leaf order, omitting keys."""
        return tuple(name for name, _ in self.segments)


active_worker: ContextVar[Pool | _Inline | None] = ContextVar("active_worker", default=None)
_EMPTY_PATH = TaskPath()
_path = ContextVar("task_path", default=_EMPTY_PATH)
_stream: ContextVar[TaskRun | None] = ContextVar("task_stream", default=None)
_seen: ContextVar[dict[str | None, object] | None] = ContextVar("checkpoint_paths", default=None)
_ancestry: ContextVar[tuple[object, ...]] = ContextVar("task_ancestry", default=())


def _child_path(task):
    name = task.name or getattr(task.func, "__qualname__", type(task.func).__name__)
    return TaskPath((*_path.get().segments, (name, task.key)))


def _task_diagnostics(task):
    from tpcp.misc import warning_error_context

    return warning_error_context("task", {"path": _path.get().segments, "resource": task.resource})


class Step:
    """A ready child call with its bound task, keyed path and inherited metadata."""

    def __init__(self, task, stream):
        self.task = task
        self.path = _path.get()
        self.metadata = get_job_metadata()
        self._context = copy_context()
        self._stream = stream
        self._reply = asyncio.get_running_loop().create_future()
        stream.replies.add(self._reply)
        self._reply.add_done_callback(stream.replies.discard)
        self._claimed = False
        self._pool = active_worker.get()

    def as_checkpoint(self):
        """Select checkpoint persistence before submitting this offer to its pool."""
        return _CheckpointStep(self)

    def as_generator(self, *, flat=True):
        """Consume this offer in a child stream. Set flat=False to offer only immediate children."""
        return TaskRun(self, flat)

    def start(self, pool, task, stream, descendants):
        """Start task in its captured context for pool, forwarding stream and descendants policy."""
        if self._pool is not pool:
            raise ValueError("Submit a step to its originating Pool.")
        if self._claimed or self._reply.done() or self._stream.closed:
            raise RuntimeError("Step already consumed or closed.")
        self._claimed = True
        handle = self._context.run(pool._start, task, stream, descendants)
        self._stream.handles.add(handle)

        def finish(done):
            self._stream.handles.discard(done)
            if self._reply.done():
                if not done.cancelled():
                    done.exception()
                return
            if done.cancelled():
                self._reply.cancel()
            elif done.exception():
                self._reply.set_exception(done.exception())
            else:
                self._reply.set_result(done.result())

        self._reply.add_done_callback(lambda reply: handle.cancel() if reply.cancelled() else None)
        handle.add_done_callback(finish)
        return handle


class _CheckpointStep:
    def __init__(self, step):
        self.step = step
        self.task = step.task.as_checkpoint()
        self.path = step.path
        self.metadata = step.metadata

    def as_generator(self, *, flat=True):
        """Consume this offer in a child stream. Set flat=False to offer only immediate children."""
        return TaskRun(self, flat)


class TaskRun:
    """Async context and iterator returned by :meth:`tpcp.aio.parallel.BoundTask.as_generator`."""

    def __init__(self, root, flat):
        self.root = root
        self.flat = flat
        self.queue = asyncio.Queue()
        self.handles = set()
        self.replies = set()
        self.closed = False

    async def __aenter__(self):
        self.stack = AsyncExitStack()
        pool = active_worker.get()
        if not isinstance(pool, Pool):
            execution = _current_execution.get()
            options = {}
            if execution is not None:
                jobs, gpu_jobs, devices, callback, extra = execution.configuration
                options = dict(extra, n_jobs=jobs, n_gpu_jobs=gpu_jobs, gpu_ids=devices, on_job_event=callback)
            pool = await self.stack.enter_async_context(Pool(**options))
        self.pool = pool
        try:
            self.handle = pool._submit(self.root, self, "auto")
        except BaseException:
            await self.stack.aclose()
            raise
        self.handle.add_done_callback(lambda _: self.queue.put_nowait(None))
        return self

    def __aiter__(self):
        return self

    async def __anext__(self):
        while not self.handle.done():
            step = await self.queue.get()
            if step is not None and not step._reply.done():
                return step
        await self.handle
        raise StopAsyncIteration

    async def result(self):
        """Wait for the root return value."""
        return await asyncio.shield(self.handle)

    async def __aexit__(self, *exc):
        self.closed = True
        for reply in self.replies:
            reply.cancel()
        pending = [self.handle, *self.handles]
        for handle in pending:
            handle.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await self.stack.aclose()


class Pool(_Coordinator):
    """Schedule workflows locally and leaves in the shared process pool.

    Parameters
    ----------
    memory
        Filesystem joblib Memory for cached calls and checkpoints.
    storage
        Transactional claim store. Defaults to a private in-memory store.
    run_id
        Namespace for checkpoint paths. Change it when a path denotes different work.
    **options
        Scheduling options from :func:`tpcp.aio.parallel.execution_context` and
        positive lease_seconds (default 60) for renewable storage claims.
    """

    def __init__(self, memory=None, storage=None, *, run_id="default", **options):
        super().__init__(memory, storage, **options)
        self.run_id = run_id
        self._handles = set()
        self._checkpoints = {}
        self._loop = None

    async def __aenter__(self):
        await super().__aenter__()
        self._token = active_worker.set(self)
        self._loop = asyncio.get_running_loop()
        return self

    async def __aexit__(self, *exc):
        try:
            while self._handles:
                await asyncio.gather(*self._handles, return_exceptions=True)
        finally:
            try:
                await super().__aexit__(*exc)
            finally:
                active_worker.reset(self._token)
                self._loop = None

    def submit(self, task, *, descendants="auto"):
        """Schedule task immediately and return its asyncio handle.

        Pass a bound task or an unconsumed step from this pool. Set descendants
        to "auto" for normal scheduling or "inline" to run a workflow and its
        children in one worker. See :doc:`/guides/async_tasks` for restrictions.
        """
        return self._submit(task, None, descendants)

    def _submit(self, task, stream, descendants):
        if self._loop is not asyncio.get_running_loop():
            raise RuntimeError("Submit from the event loop of an active Pool.")
        if descendants not in ("auto", "inline"):
            raise ValueError("descendants must be auto or inline")
        if isinstance(task, (Step, _CheckpointStep)):
            step = task if isinstance(task, Step) else task.step
            if stream is None and step._stream.flat:
                stream = step._stream
            return step.start(self, task.task, stream, descendants)
        if not isinstance(task, BoundTask):
            raise TypeError("Pool.submit expects a bound task or offered step.")
        return self._track(self._admit(task, stream, descendants, offer=False))

    def _track(self, coro):
        handle = asyncio.create_task(coro)
        self._handles.add(handle)
        handle.add_done_callback(self._handles.discard)
        return handle

    async def execute(self, task):
        """Await a bound task, offering it to the active stream when present."""
        return await self._admit(task, _stream.get(), "auto", offer=True)

    async def _admit(self, task, stream, descendants, *, offer):
        path_token = _path.set(_child_path(task))
        ancestor_token = _ancestry.set((*_ancestry.get(), object()))
        registry = _seen.get()
        seen_token = _seen.set({} if registry is None else registry)
        try:
            with job_metadata(**task.metadata):
                if offer and stream is not None:
                    if stream.closed:
                        raise asyncio.CancelledError
                    step = Step(task, stream)
                    stream.queue.put_nowait(step)
                    return await step._reply
                return await self._run_task(task, stream, descendants)
        finally:
            _seen.reset(seen_token)
            _ancestry.reset(ancestor_token)
            _path.reset(path_token)

    def _start(self, task, stream, descendants):
        return self._track(self._run_task(task, stream, descendants))

    async def _run_task(self, task, stream, descendants):
        stream_token = _stream.set(stream)
        worker_token = active_worker.set(self)
        try:
            with _task_diagnostics(task):
                self._check_active_parents()
                if (descendants == "inline" or task.checkpoint) and isinstance(task, _LocalWorkflow):
                    raise TypeError("State-mutating workflows require coordinator execution.")
                if task.checkpoint or task.cached:
                    if self.memory is None:
                        raise ValueError("Persistent tasks require joblib Memory.")
                    path = _path.get().segments
                    if task.checkpoint:
                        _register_checkpoint(path)
                    prepared = await asyncio.to_thread(
                        self._prepare, self._resolve(task), (self.run_id, path), self._parents.get()
                    )
                    if descendants == "inline" and task.kind == "workflow":
                        prepared = replace(prepared, task=_inline_task(prepared.task))
                    if stream is not None:
                        # The stream owns its offers. A peer can reacquire the storage claim if it closes.
                        return await self._execute(prepared)
                    if task.cached:
                        key = (prepared.task_id, tuple(p.attempt for p in prepared.parents))
                        return await self._shared_call(key, self._execute, prepared)
                    return await self._checkpoint_result(prepared)
                if descendants == "inline" and task.kind == "workflow":
                    task = _inline_task(task)
                result = await task._execute()
                self._check_active_parents()
                return result
        finally:
            _stream.reset(stream_token)
            active_worker.reset(worker_token)

    async def _checkpoint_result(self, prepared):
        key = (prepared.task_id, tuple(parent.attempt for parent in prepared.parents))
        shared = self._checkpoints.get(key)
        if shared is None:
            shared = _SharedCheckpoint(asyncio.create_task(self._execute(prepared)))
            self._checkpoints[key] = shared
        shared.waiters += 1
        try:
            return await asyncio.shield(shared.handle)
        finally:
            shared.waiters -= 1
            if shared.waiters == 0:
                del self._checkpoints[key]
                if not shared.handle.done():
                    shared.handle.cancel()
                    await asyncio.gather(shared.handle, return_exceptions=True)


@dataclass
class _SharedCheckpoint:
    handle: asyncio.Task
    waiters: int = 0


def _register_checkpoint(path):
    seen = _seen.get()
    assert seen is not None
    for index, ancestor in enumerate(_ancestry.get(), 1):
        key = joblib_hash(path[:index])
        if seen.setdefault(key, ancestor) is not ancestor:
            raise ValueError(f"Duplicate checkpoint path {path[:index]!r}")


def _inline_task(task):
    return BoundTask(_inline_root, args=(task, _path.get()), resource=task.resource, metadata=task.metadata)


class _Inline:
    async def execute(self, task: BoundTask) -> Any:
        token = _path.set(_child_path(task))
        try:
            with _task_diagnostics(task):
                return await self._execute(task)
        finally:
            _path.reset(token)

    async def _execute(self, task: BoundTask) -> Any:
        if task.cached or task.checkpoint:
            raise TypeError("Inline descendants cannot access coordinator persistence.")
        if task.resource == "gpu" and get_worker_context().resource != "gpu":
            raise ValueError("GPU descendants require a GPU root.")
        with job_metadata(**task.metadata):
            args: tuple = task.args() if callable(task.args) else task.args
            context = replace(get_worker_context(), metadata=get_job_metadata())
            if task.pass_context:
                args = (context, *args)
            token = _current_worker_context.set(context)
            try:
                value = task.func(*args, **task.kwargs)
                return await value if task.kind == "workflow" else value
            finally:
                _current_worker_context.reset(token)


def _inline_root(task, path):
    worker = _Inline()
    token = active_worker.set(worker)
    path_token = _path.set(path)
    try:
        # Cached and checkpointed roots are coordinated before dispatch.
        return asyncio.run(worker._execute(replace(task, checkpoint=False, cached=False)))
    finally:
        _path.reset(path_token)
        active_worker.reset(token)
