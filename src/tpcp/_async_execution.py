"""Experimental async execution over joblib's reusable loky pool."""

from __future__ import annotations

import asyncio
import functools
import inspect
import multiprocessing
import os
import queue as queue_module
import threading
import time
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from contextvars import Context, ContextVar, copy_context
from dataclasses import dataclass, field, replace
from itertools import count
from typing import TYPE_CHECKING, Any, Generic, Literal, ParamSpec, TypeVar, cast, overload

import joblib
from joblib.executor import get_memmapping_executor
from joblib.externals.loky.process_executor import _ExceptionWithTraceback
from joblib.parallel import BatchedCalls
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator, Sequence

_optimization_resource: ContextVar[Literal["cpu", "gpu"]] = ContextVar("optimization_resource", default="cpu")
T = TypeVar("T")
_Result_co = TypeVar("_Result_co", covariant=True)


@dataclass(frozen=True)
class Job(Generic[_Result_co]):
    """Describe a worker call for :func:`tpcp.aio.parallel.run_in_worker`.

    func receives args and kwargs. Supply args as a callable to prepare positional
    arguments at dispatch. metadata augments the enclosing job metadata. resource
    selects a CPU or GPU slot. pass_context prepends the worker context to args.
    """

    func: Callable[..., Any]
    args: tuple[Any, ...] | Callable[[], tuple[Any, ...]] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    resource: Literal["cpu", "gpu"] = "cpu"
    pass_context: bool = False


@dataclass(frozen=True)
class TaskConfig:
    """Inspect the kind ("worker" or "workflow") and resource of a bound call.

    resource is None for workflows, which normally run on the coordinator.
    """

    kind: Literal["worker", "workflow"]
    resource: Literal["cpu", "gpu"] | None


@dataclass(frozen=True, eq=False)
class BoundTask(Job[_Result_co]):
    """An early-bound, awaitable action with callee-owned scheduling requirements.

    Worker tasks execute their callable in the shared process pool. Workflow
    tasks await an async callable on the coordinating event loop, where it can
    compose further tasks. Constructing either kind performs no computation.
    Arguments are bound by reference, as with ``joblib.delayed``.
    See :class:`tpcp.aio.parallel.Task` for the argument and scheduling fields.
    """

    func: Callable[..., _Result_co | Awaitable[_Result_co]]
    kind: Literal["worker", "workflow"] = "worker"
    cached: bool = False
    name: str | None = None
    key: Any = None
    checkpoint: bool = False
    # Awaitables represent executions, not values. Override the inherited Job
    # equality/hash as well: gather deduplicates awaitables by identity.
    __hash__ = object.__hash__

    def __eq__(self, other: object) -> bool:
        return self is other

    @property
    def config(self) -> TaskConfig:
        """Inspect scheduling without running the action."""
        return TaskConfig(self.kind, self.resource if self.kind == "worker" else None)

    def as_checkpoint(self):
        """Return a copy whose result is stored under the pool run ID and full keyed path.

        Use a pool with filesystem Memory. Cached calls and actions that update
        coordinator state cannot be checkpointed. See :doc:`/guides/async_tasks`.
        """
        if isinstance(self, _LocalWorkflow) or self.cached:
            raise TypeError("This task cannot be checkpointed.")
        return replace(self, checkpoint=True)

    def as_generator(self, *, flat=True):
        """Inspect ready children in an async context manager.

        With flat=True, submitted workflows offer descendants in the same stream.
        With flat=False, only immediate children appear. See :class:`tpcp._task_pool.TaskRun`.
        """
        from tpcp._task_pool import TaskRun

        return TaskRun(self, flat)

    def __await__(self) -> Generator[Any, None, _Result_co]:
        from tpcp._task_pool import active_worker

        worker = active_worker.get()
        if (self.cached or self.checkpoint) and worker is None:
            raise RuntimeError("CachedTask or checkpoint requires an active Pool.")
        return (worker.execute(self) if worker else self._execute()).__await__()

    async def _execute(self) -> _Result_co:
        if self.kind == "worker":
            execution = _current_execution.get()
            if execution is None:
                raise RuntimeError("Async actions require an active execution_context.")
            return await execution._dispatch_job(self)
        with job_metadata(**self.metadata):
            args = self.args() if callable(self.args) else self.args
            return await cast("Awaitable[_Result_co]", self.func(*args, **self.kwargs))


P = ParamSpec("P")
Resource = Literal["cpu", "gpu"]


R = TypeVar("R")


class Task(BoundTask[T]):
    """Configure a lazy call. Bind function arguments with a second call.

    Parameters
    ----------
    func
        Synchronous worker function or coroutine function coordinating child tasks.
    args, kwargs
        Initial positional and keyword arguments. A callable supplying args runs at execution.
    metadata
        Fields added to the surrounding :func:`tpcp.aio.parallel.job_metadata` scope.
    resource
        CPU or GPU worker slot ("cpu" or "gpu").
    pass_context
        Pass the worker context as the first argument of a worker function.
    kind
        Override the inferred "workflow" or "worker" kind.
    cached
        Use joblib function caching. See :func:`tpcp.aio.parallel.CachedTask`.
    name, key
        Path segment identifying this call. Name defaults to the callable's qualified name.
        Supply a stable key to distinguish repeated siblings on checkpoint paths.
    checkpoint
        Persist by logical path. See :meth:`tpcp.aio.parallel.BoundTask.as_checkpoint`.
    """

    @overload
    def __new__(
        cls,
        func: Callable[P, Awaitable[R]],
        *,
        name: str | None = ...,
        key: Any = ...,
        resource: Resource = ...,
        kind: Literal["workflow"] = ...,
    ) -> _TaskFactory[P, R]: ...

    @overload
    def __new__(
        cls,
        func: Callable[P, R],
        *,
        name: str | None = ...,
        key: Any = ...,
        resource: Resource = ...,
        metadata: dict | None = ...,
    ) -> _TaskFactory[P, R]: ...

    @overload
    def __new__(
        cls,
        func: Callable[..., R],
        args: tuple | Callable[[], tuple],
        kwargs: dict | None = ...,
        metadata: dict | None = ...,
        resource: Resource = ...,
        pass_context: bool = ...,
        kind: str | None = ...,
    ) -> Task[R]: ...

    def __new__(cls, *_args, **_kwargs) -> Task:
        # Preserve the generic prototype class while the factory tracks the callable signature.
        return object.__new__(_TaskFactory if cls is Task else cls)

    def __init__(
        self,
        func,
        args=(),
        kwargs=None,
        metadata=None,
        resource: Resource = "cpu",
        pass_context=False,
        kind=None,
        cached=False,
        name=None,
        key=None,
        checkpoint=False,
    ):
        if resource not in ("cpu", "gpu"):
            raise ValueError("Task resource must be cpu or gpu.")
        kind = kind or ("workflow" if inspect.iscoroutinefunction(func) else "worker")
        super().__init__(
            func,
            args,
            {} if kwargs is None else kwargs,
            {} if metadata is None else metadata,
            resource,
            pass_context,
            kind,
            cached,
            name,
            key,
            checkpoint,
        )


class _TaskFactory(Task[T], Generic[P, T]):
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> BoundTask[T]:
        return replace(self, args=args, kwargs=kwargs)


class _LocalWorkflow(_TaskFactory[P, T]):
    """Apply workflow results to caller-owned state on every execution."""


@overload
def CachedTask(func: Callable[P, Awaitable[T]], *, resource: Resource = ...) -> _TaskFactory[P, T]: ...


@overload
def CachedTask(func: Callable[P, T], *, resource: Resource = ...) -> _TaskFactory[P, T]: ...


def CachedTask(func, *, resource: Resource = "cpu") -> _TaskFactory:  # noqa: N802
    """Bind calls to func using its joblib Memory cache identity across run IDs.

    Set resource to "cpu" or "gpu" for a worker function. Await the bound call
    inside a :class:`tpcp.aio.parallel.Pool` configured with filesystem Memory.
    """
    return cast("_TaskFactory", replace(Task(func, resource=resource), cached=True))


@dataclass(frozen=True)
class WorkerContext:
    """Identity, assigned device and metadata for one worker call.

    worker_id and pid identify the process. gpu_id is the assigned device for
    a GPU resource and None for CPU work. job_id identifies the call. batch_id,
    zero-based batch_index and batch_size locate it within its dispatched batch.
    metadata contains the merged workflow and call fields.
    """

    worker_id: str
    pid: int
    gpu_id: int | None
    job_id: int
    metadata: dict[str, Any]
    resource: Literal["cpu", "gpu"]
    batch_id: int = 0
    batch_index: int = 0
    batch_size: int = 1


@dataclass(frozen=True)
class JobEvent:
    """A job lifecycle notification delivered on the coordinating event-loop thread.

    job_id identifies the call across status changes. metadata and resource
    describe the request. worker is available for results returned by a worker.
    A started event marks admission to batch preparation.
    """

    job_id: int
    status: Literal["queued", "started", "completed", "failed", "cancelled"]
    metadata: dict[str, Any]
    resource: Literal["cpu", "gpu"] = "cpu"
    worker: WorkerContext | None = None


_current_job_metadata: ContextVar[dict[str, Any] | None] = ContextVar("tpcp_job_metadata", default=None)
_current_worker_context: ContextVar[WorkerContext | None] = ContextVar("tpcp_worker_context", default=None)


@contextmanager
def job_metadata(**metadata: Any):
    """Attach metadata to jobs created in this scope and its nested asyncio tasks."""
    token = _current_job_metadata.set({**get_job_metadata(), **metadata})
    try:
        yield
    finally:
        _current_job_metadata.reset(token)


def get_job_metadata() -> dict[str, Any]:
    """Return a copy of the metadata for the current workflow or worker job."""
    return (_current_job_metadata.get() or {}).copy()


def get_worker_context() -> WorkerContext:
    """Read the current worker identity, assigned GPU and metadata.

    Raises RuntimeError outside a worker job.
    """
    context = _current_worker_context.get()
    if context is None:
        raise RuntimeError("Worker context is only available inside a worker job.")
    return context


@dataclass
class _JobOutcome:
    worker: WorkerContext
    value: Any = None
    error: Any = None


@dataclass
class _Request:
    job: Job
    metadata: dict[str, Any]
    job_id: int
    wrapped: Callable
    context: Context
    future: asyncio.Future


def _run_async_job(func, args, kwargs, metadata, job_id, gpu_id, resource, pass_context, batch_id, index, batch_size):
    from tpcp.parallel import _run_with_parallel_side_channels

    # Explicit per-job restoration avoids leaking context across reusable workers.
    context = WorkerContext(
        multiprocessing.current_process().name,
        os.getpid(),
        gpu_id,
        job_id,
        metadata,
        resource,
        batch_id,
        index,
        batch_size,
    )
    worker_token = _current_worker_context.set(context)
    token = _current_job_metadata.set(metadata)
    try:
        if pass_context:
            args = (context, *args)
        try:
            return _JobOutcome(context, value=_run_with_parallel_side_channels(func, args, kwargs))
        except Exception as error:  # noqa: BLE001 - transport individual worker failures
            # Preserve loky's remote traceback format while isolating failures
            # between individual jobs in the same batch.
            return _JobOutcome(context, error=_ExceptionWithTraceback(error))
    finally:
        _current_job_metadata.reset(token)
        _current_worker_context.reset(worker_token)


async def _gather_with_progress(coroutines, *, total: int, desc: str, progress_bar: bool):
    async def execute(effect):
        return await effect

    with tqdm(total=total, desc=desc, disable=not progress_bar) as bar:

        def completed(task):
            if not task.cancelled() and task.exception() is None:
                bar.update(1)

        async with asyncio.TaskGroup() as group:
            tasks = []
            for coroutine in coroutines:
                task = group.create_task(coroutine if asyncio.iscoroutine(coroutine) else execute(coroutine))
                task.add_done_callback(completed)
                tasks.append(task)
    return [task.result() for task in tasks]


class _SharedSlots:
    """A capacity budget available to coordinators on separate event loops."""

    def __init__(self, count, gpu_count=0):
        self.capacity = count
        self.gpu_capacity = gpu_count
        self.lock = threading.Lock()
        self.deadlines = {}

    @asynccontextmanager
    async def reserve(self, duration, *, gpu=False):
        token = object()
        while True:
            with self.lock:
                now = time.time()
                self.deadlines = {key: slot for key, slot in self.deadlines.items() if slot[0] > now}
                if len(self.deadlines) < self.capacity and (
                    not gpu or sum(slot[1] for slot in self.deadlines.values()) < self.gpu_capacity
                ):
                    self.deadlines[token] = (now + duration, gpu)
                    break
            await asyncio.sleep(0.01)

        def renew(expires):
            with self.lock:
                if self.deadlines.get(token, (0, False))[0] <= time.time():
                    return False
                self.deadlines[token] = (expires, gpu)
                return True

        try:
            yield renew
        finally:
            with self.lock:
                self.deadlines.pop(token, None)


class _AsyncExecution:
    def __init__(
        self,
        n_jobs: int,
        *,
        n_gpu_jobs: int = 0,
        gpu_ids: tuple[int, ...] = (),
        on_job_event: Callable[[JobEvent], None] | None = None,
        **parallel_kwargs: Any,
    ):
        self.configuration = (n_jobs, n_gpu_jobs, gpu_ids, on_job_event, parallel_kwargs)
        self.loop = asyncio.get_running_loop()
        self._on_job_event = on_job_event
        self._job_ids = count()
        self._batch_ids = count()
        self.users = 0
        self.legacy_users = 0
        # Keep joblib's pool configuration and serialization in one adapter.
        # Going through Parallel's configuration also preserves worker thread
        # limits and the exact arguments used to select its reusable executor.
        parallel: Any = joblib.Parallel(n_jobs=n_jobs, backend="loky", **parallel_kwargs)
        self._batch_size = parallel.batch_size
        gpu_batching = type(parallel._backend)(nesting_level=parallel._backend.nesting_level)
        self._batching = {"cpu": parallel._backend, "gpu": gpu_batching}
        for backend in self._batching.values():
            backend.parallel = parallel
        self._context_id = parallel._id
        self._nested_backend = parallel._backend.get_nested_backend()
        # joblib 1.3 calls this mapping _backend_args; newer releases renamed it
        # and also allow constructor settings on the backend itself.
        settings = parallel._backend_kwargs if hasattr(parallel, "_backend_kwargs") else parallel._backend_args
        executor_kwargs = {**getattr(parallel._backend, "backend_kwargs", {}), **settings}
        # LokyBackend.configure consumes these hints before selecting the pool.
        executor_kwargs.pop("prefer", None)
        executor_kwargs.pop("require", None)
        timeout = executor_kwargs.pop("idle_worker_timeout", 300)
        self._executor: Any = get_memmapping_executor(
            n_jobs,
            timeout=timeout,
            env=parallel._backend._prepare_worker_env(n_jobs),
            context_id=self._context_id,
            **executor_kwargs,
        )
        # Coordinated participants sharing this pool share its admission budget.
        self.claim_slots = _SharedSlots(n_jobs, n_gpu_jobs)
        self._slots = asyncio.Semaphore(n_jobs)
        self._gpu_slots = asyncio.Semaphore(n_gpu_jobs)
        self._gpu_ids: queue_module.Queue[int] = queue_module.Queue()
        for slot in range(n_gpu_jobs):
            self._gpu_ids.put_nowait(gpu_ids[slot % len(gpu_ids)])
        self._n_gpu_jobs = n_gpu_jobs
        self._pending: set[asyncio.Future] = set()
        self._calls: set[asyncio.Future] = set()
        self._closing = False
        self._queues: dict[str, asyncio.Queue[_Request]] = {"cpu": asyncio.Queue(), "gpu": asyncio.Queue()}
        self._dispatchers = [asyncio.create_task(self._dispatch(resource)) for resource in self._queues]

    def _select_memmap_context(self) -> None:
        # BatchedCalls invokes this in loky's serialization thread, immediately
        # before reducing the job arguments, just as joblib.Parallel does.
        self._executor._temp_folder_manager.set_current_context(self._context_id)

    async def run(self, func: Callable[..., T] | Job[T], /, *args: Any, **kwargs: Any) -> T:
        if isinstance(func, BoundTask):
            return await func
        return await self._dispatch_job(func, *args, **kwargs)

    async def _dispatch_job(self, func: Callable[..., T] | Job[T], /, *args: Any, **kwargs: Any) -> T:
        from tpcp.parallel import _capture_worker_call, _merge_parallel_side_channel_data

        if self._closing:
            raise RuntimeError("The execution context is closing.")
        finished = asyncio.get_running_loop().create_future()
        job = func if isinstance(func, Job) else Job(func, args=args, kwargs=kwargs)
        metadata = {**get_job_metadata(), **job.metadata}
        job_id = next(self._job_ids)
        with job_metadata(**metadata):
            wrapped = _capture_worker_call(job.func)
        request = _Request(job, metadata, job_id, wrapped, copy_context(), self.loop.create_future())
        self._calls.add(finished)
        worker = None
        try:
            self._emit(job_id, "queued", metadata, job.resource)
            if job.resource == "gpu" and self._n_gpu_jobs == 0:
                raise RuntimeError("GPU jobs require n_gpu_jobs > 0 in execution_context.")
            self._queues[job.resource].put_nowait(request)
            outcome = await asyncio.shield(request.future)
            worker = outcome.worker
            if outcome.error is not None:
                raise outcome.error
            result = _merge_parallel_side_channel_data(outcome.value)
        except asyncio.CancelledError:
            request.future.cancel()
            self._emit(job_id, "cancelled", metadata, job.resource)
            raise
        except Exception:
            self._emit(job_id, "failed", metadata, job.resource, worker)
            raise
        else:
            self._emit(job_id, "completed", metadata, job.resource, worker)
            return result
        finally:
            finished.set_result(None)
            self._calls.discard(finished)

    def _emit(self, job_id, status, metadata, resource, worker=None):
        if self._on_job_event is not None:
            token = _current_job_metadata.set(metadata)
            try:
                self._on_job_event(JobEvent(job_id, status, metadata.copy(), resource, worker))
            finally:
                _current_job_metadata.reset(token)

    def _prepare(self, request):
        job = request.job
        args = cast("tuple[Any, ...]", job.args() if callable(job.args) else job.args)
        return request.wrapped, args, job.kwargs

    def _release_slots(self, gpu_id):
        self._slots.release()
        if gpu_id is not None:
            self._gpu_slots.release()

    def _take_batch(self, queue, first, resource):
        target = self._batching[resource].compute_batch_size() if self._batch_size == "auto" else self._batch_size
        requests = [first]
        while len(requests) < target and not queue.empty():
            candidate = queue.get_nowait()
            if not candidate.future.cancelled():
                requests.append(candidate)
        return requests

    @staticmethod
    def _fail_requests(requests, error=None):
        for request in requests:
            if not request.future.done():
                if error is None:
                    request.future.cancel()
                else:
                    request.future.set_exception(error)

    def _submit_batch(self, requests, resource, gpu_id):
        prepared = []
        for request in requests:
            if request.future.cancelled():
                continue
            try:
                self._emit(request.job_id, "started", request.metadata, resource)
                prepared.append((request, request.context.run(self._prepare, request)))
            except Exception as error:  # noqa: BLE001 - route preparation failures to their caller
                self._fail_requests([request], error)
        if not prepared:
            return False
        batch_id = next(self._batch_ids)
        size = len(prepared)
        packets = [
            (
                _run_async_job,
                (
                    func,
                    args,
                    kwargs,
                    request.metadata,
                    request.job_id,
                    gpu_id,
                    resource,
                    request.job.pass_context,
                    batch_id,
                    index,
                    size,
                ),
                {},
            )
            for index, (request, (func, args, kwargs)) in enumerate(prepared)
        ]
        started = time.perf_counter()
        batch = BatchedCalls(packets, self._nested_backend, reducer_callback=self._select_memmap_context)
        submitted = self._executor.submit(batch)
        if gpu_id is not None:
            submitted.add_done_callback(lambda _: self._gpu_ids.put_nowait(gpu_id))
        future = asyncio.wrap_future(submitted)
        self._pending.add(future)
        future.add_done_callback(
            functools.partial(
                self._batch_finished,
                requests=tuple(request for request, _ in prepared),
                resource=resource,
                gpu_id=gpu_id,
                started=started,
            )
        )
        return True

    async def _acquire_gpu_id(self):
        while True:
            try:
                return self._gpu_ids.get_nowait()
            except queue_module.Empty:
                await asyncio.sleep(0.01)

    async def _dispatch(self, resource):
        queue = self._queues[resource]
        while True:
            request = await queue.get()
            if request.future.cancelled():
                continue
            requests = [request]
            gpu_id = None
            gpu_acquired = False
            cpu_acquired = False
            try:
                if resource == "gpu":
                    await self._gpu_slots.acquire()
                    gpu_acquired = True
                    gpu_id = await self._acquire_gpu_id()
                await self._slots.acquire()
                cpu_acquired = True
                requests = self._take_batch(queue, request, resource)
                if not self._submit_batch(requests, resource, gpu_id):
                    continue
                cpu_acquired = gpu_acquired = False  # The batch callback now owns both slots.
            except asyncio.CancelledError:
                self._fail_requests(requests)
                raise
            except Exception as error:  # noqa: BLE001 - route dispatch failures to the batch's callers
                self._fail_requests(requests, error)
            finally:
                if cpu_acquired:
                    self._slots.release()
                if gpu_acquired:
                    if gpu_id is not None:
                        self._gpu_ids.put_nowait(gpu_id)
                    self._gpu_slots.release()

    def _batch_finished(self, future, *, requests, resource, gpu_id, started):
        try:
            outcomes = future.result()
        except BaseException as error:  # noqa: BLE001 - forward executor failures, always releasing slots
            self._fail_requests(requests, error)
        else:
            self._batching[resource].batch_completed(len(requests), time.perf_counter() - started)
            for request, outcome in zip(requests, outcomes, strict=True):
                if not request.future.done():
                    request.future.set_result(outcome)
        finally:
            self._pending.discard(future)
            self._release_slots(gpu_id)

    async def close(self) -> None:
        self._closing = True
        cancellation = None
        # Calls accepted before shutdown may still be waiting for a slot.
        # Shield Futures directly, without a separate Task that runner-wide
        # cancellation could interrupt independently of the owner.
        for futures in (self._calls, self._pending, self._dispatchers):
            if futures is self._dispatchers:
                for task in self._dispatchers:
                    task.cancel()
            if not futures:
                continue
            waiting = asyncio.gather(*(asyncio.shield(future) for future in futures), return_exceptions=True)
            while not waiting.done():
                try:
                    await asyncio.shield(waiting)
                except asyncio.CancelledError as error:
                    cancellation = error
            waiting.result()
        # Release this context's memmaps, retaining the reusable loky workers.
        self._executor._temp_folder_manager._clean_temporary_resources(
            context_id=self._context_id, force=False, allow_non_empty=True
        )
        if cancellation is not None:
            raise cancellation


_current_execution: ContextVar[_AsyncExecution | None] = ContextVar("tpcp_async_execution", default=None)
_active_executions: dict[asyncio.AbstractEventLoop, _AsyncExecution] = {}
_execution_ownership_lock = threading.Lock()


def execution_context(
    *,
    n_jobs: int = 1,
    n_gpu_jobs: int = 0,
    gpu_ids: Sequence[int] | None = None,
    on_job_event: Callable[[JobEvent], None] | None = None,
    **parallel_kwargs: Any,
):
    """Use joblib's reusable loky pool for experimental async actions.

    Use ``async with execution_context(n_jobs=2)`` around an awaited action.
    Nested asyncio tasks inherit the execution context. The positive ``n_jobs``
    limits concurrent batches; async orchestration stays in the calling process.
    ``n_gpu_jobs`` limits GPU batches, which also occupy a CPU slot. ``gpu_ids``
    assigns devices to those slots; the job callable handles device placement.
    ``batch_size`` uses joblib's fixed or automatic batching. ``on_job_event``
    receives lifecycle notifications on the coordinating event-loop thread.
    Exit waits for submitted work and releases temporary array files, including
    after failure, while leaving workers available for later joblib calls.
    Worker functions must not create their own pools.

    Additional keyword arguments are forwarded to ``joblib.Parallel`` for
    serialization configuration, such as ``max_nbytes``, ``mmap_mode`` and
    ``temp_folder``. TPCP worker context transfer is preserved. This prototype
    uses private joblib pool and batch interfaces, isolated in this module.
    Overlapping contexts share the same execution adapter and must use identical
    configuration, so they cannot replace joblib's active singleton pool.
    """
    return _execution_context(
        n_jobs=n_jobs,
        n_gpu_jobs=n_gpu_jobs,
        gpu_ids=gpu_ids,
        on_job_event=on_job_event,
        coordinated=False,
        **parallel_kwargs,
    )


def _device_configuration(n_jobs, n_gpu_jobs, gpu_ids):
    if n_jobs < 1:
        raise ValueError("n_jobs must be positive.")
    if n_gpu_jobs < 0:
        raise ValueError("n_gpu_jobs must be non-negative.")
    devices = tuple(range(n_gpu_jobs)) if gpu_ids is None else tuple(gpu_ids)
    if n_gpu_jobs and not devices:
        raise ValueError("GPU slots require at least one gpu_id.")
    return devices


@asynccontextmanager
async def _execution_context(*, n_jobs, n_gpu_jobs, coordinated, gpu_ids=None, on_job_event=None, **parallel_kwargs):
    if _current_worker_context.get() is not None:
        raise RuntimeError("Worker processes cannot open a nested execution pool.")
    devices = _device_configuration(n_jobs, n_gpu_jobs, gpu_ids)
    loop = asyncio.get_running_loop()
    with _execution_ownership_lock:
        active = next(iter(_active_executions.values()), None)
        execution = _active_executions.get(loop)
        if active is not None:
            legacy_elsewhere = any(
                other.legacy_users for other in _active_executions.values() if other is not execution
            )
            joining_new_loop = execution is None
            if (joining_new_loop and not coordinated) or (legacy_elsewhere and (joining_new_loop or not coordinated)):
                raise RuntimeError("Overlapping execution contexts must use the same event loop.")
            if active.configuration != (n_jobs, n_gpu_jobs, devices, on_job_event, parallel_kwargs):
                raise ValueError("Overlapping execution contexts require identical configuration.")
        if execution is None:
            execution = _AsyncExecution(
                n_jobs, n_gpu_jobs=n_gpu_jobs, gpu_ids=devices, on_job_event=on_job_event, **parallel_kwargs
            )
            if active is not None:
                execution._job_ids = active._job_ids
                execution._batch_ids = active._batch_ids
                execution.claim_slots = active.claim_slots
                execution._gpu_ids = active._gpu_ids
            _active_executions[loop] = execution
        elif execution._closing:
            raise RuntimeError("The active execution context is closing.")
        execution.legacy_users += int(not coordinated)
        execution.users += 1
    token = _current_execution.set(execution)
    try:
        yield execution
    finally:
        _current_execution.reset(token)
        with _execution_ownership_lock:
            execution.legacy_users -= int(not coordinated)
            execution.users -= 1
            last_user = execution.users == 0
        if last_user:
            try:
                await execution.close()
            finally:
                with _execution_ownership_lock:
                    del _active_executions[loop]


async def _run_local_call(func, /, *args, **kwargs):
    """Admit a live, non-replayable CPU operation and wait for it before releasing capacity."""
    from tpcp._task_pool import _Inline, active_worker

    worker = active_worker.get()
    if isinstance(worker, _Inline):
        return func(*args, **kwargs)
    execution = _current_execution.get()
    if execution is None:
        raise RuntimeError("Async actions require an active execution_context.")
    async with AsyncExitStack() as capacity:
        if worker is not None:
            await capacity.enter_async_context(execution.claim_slots.reserve(float("inf")))
        await capacity.enter_async_context(execution._slots)
        if worker is not None:
            worker._check_active_parents()
        running = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
        cancellation = None
        while not running.done():
            try:
                await asyncio.shield(running)
            except asyncio.CancelledError as error:
                cancellation = error
        if worker is not None:
            worker._check_active_parents()
        if cancellation is not None:
            raise cancellation
        return running.result()


async def run_in_worker(func: Callable[..., T] | Job[T], /, *args: Any, **kwargs: Any) -> T:
    """Await a leaf job in the active :func:`tpcp.aio.parallel.execution_context` pool.

    Pass a callable with args and kwargs, or a :class:`tpcp.aio.parallel.Job`
    with arguments already bound. Result and side-channel merging happen in the calling event loop. Cancelling
    the await does not interrupt a job already running in a worker process.
    """
    if isinstance(func, BoundTask):
        return await func
    if _current_worker_context.get() is not None:
        job = func if isinstance(func, Job) else Job(func, args=args, kwargs=kwargs)
        return await BoundTask(job.func, job.args, job.kwargs, job.metadata, job.resource, job.pass_context)
    execution = _current_execution.get()
    if execution is None:
        raise RuntimeError("Async actions require an active execution_context.")
    return await execution.run(func, *args, **kwargs)
