Experimental async tasks
========================

A :class:`~tpcp.aio.parallel.Task` binds a call without running it. Await a
bound call inside a :class:`~tpcp.aio.parallel.Pool` to get its return value.

.. doctest::

    >>> import asyncio
    >>> from tpcp.aio import Pool, Task
    >>> async def calculate():
    ...     power = Task(pow, name="power")(2, 5)
    ...     async with Pool(n_jobs=1) as pool:
    ...         return await pool.submit(power)
    >>> asyncio.run(calculate())
    32

Use :class:`tpcp.aio.optimize.GridSearch` for asynchronous search. Its
:meth:`~tpcp.aio.optimize.GridSearch.optimize` action and :func:`tpcp.aio.validate.cross_validate` both return lazy,
awaitable bound tasks. Inspect a task before execution, await it directly,
or pass it to ``Pool.submit``. Arguments are bound by reference, as with
``joblib.delayed``. For ``asyncio.create_task`` or ``TaskGroup.create_task``,
wrap the await in a coroutine.

.. code-block:: python

    from tpcp.aio.optimize import GridSearch
    from tpcp.aio import Pool
    from tpcp.aio.validate import cross_validate

    async def evaluate(pipeline, parameter_grid, dataset, scoring):
        search = GridSearch(pipeline, parameter_grid, scoring=scoring)
        task = cross_validate(search, dataset, scoring=scoring, cv=5)
        assert task.config.kind == "workflow"
        async with Pool(n_jobs=4):
            return await task

Worker tasks run synchronous callables in joblib's reusable loky process pool.
``Task(async_function)(...)`` instead awaits an async callable on the
main event loop. Workflow tasks compose child tasks without reserving a worker;
only leaf tasks occupy slots. ``asyncio.gather`` can await independent tasks
concurrently. A GPU search can override ``optimize`` to return
``super().optimize(dataset, resource="gpu")``; the surrounding CV awaits
its task normally. An optimizer task may return a new fitted instance, for
example after process serialization. CV uses the returned instance for held-out
scoring and ``return_optimizer``. ``resource="gpu"`` on CV is also available as a convenience
for its candidate and held-out scoring jobs.

``n_jobs`` is a positive CPU/process budget. ``n_gpu_jobs`` is an independent
nonnegative GPU budget; each GPU batch also occupies a CPU/process slot. Waiting
for a GPU does not reserve a CPU worker. ``gpu_ids=(0, 1)`` assigns devices to GPU
slots in rotation (by default IDs run from zero to ``n_gpu_jobs - 1``). Device placement is
performed by your callable. These slots coordinate this execution context;
they do not coordinate unrelated programs using the same device.

The adapter uses joblib's native ``BatchedCalls``, cloudpickle, automatic array
memmapping and reusable loky executor. ``batch_size`` accepts a positive integer
or ``"auto"``; automatic tuning uses joblib's batch timings, independently for
CPU and GPU queues. A batch runs its jobs serially under one resource reservation.
``n_jobs`` therefore limits concurrent batches, rather than their total number
of contained jobs. Worker exceptions are returned separately for each job in a
batch. Pass serialization settings such as ``max_nbytes``, ``mmap_mode`` and
``temp_folder`` to ``execution_context``. Private joblib interfaces are isolated
in the experimental adapter and require compatibility checks when joblib changes.

Metadata and worker state
~~~~~~~~~~~~~~~~~~~~~~~~~

``job_metadata(cv_fold=2)`` attaches metadata to nested tasks through a context
variable; ``Task(..., metadata={"stage": "train"})`` adds per-call metadata.
Read it with ``get_job_metadata()`` in the workflow or worker. GridSearch/CV
include fold, parameter-candidate, parameter values and scoring-stage metadata.
``get_worker_context()`` additionally returns worker name, PID, assigned GPU ID,
job ID and batch ID/index/size. With ``Task(..., pass_context=True)``, the callable
receives this ``WorkerContext`` as its first positional argument. Context is
restored for every job and reset afterward, including between jobs in a batch.
Existing TPCP worker-state callbacks and result side channels are preserved.

``execution_context(on_job_event=callback)`` delivers queued, started, completed,
failed and cancelled notifications on the main event-loop thread. Successful
completion and worker failures include the worker context. Started means a job
was admitted for batch preparation; it does not mean the process has begun that job.
The callback can update a tqdm bar on completed events. These events count
dispatched worker calls. A cache hit or an inline descendant has no separate
worker dispatch. Built-in search and CV bars count successfully completed
candidates or folds. The async scorer advances its bar as datapoints finish
and invokes its score callback in input order.

Lifecycle and prototype limits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Asyncio tasks inherit the execution context. Overlapping pools in one process
must have identical settings and share a slot budget. A plain
``execution_context`` also requires the same event loop.
The last context to exit drains accepted calls, including queued calls, then
cleans its memmap files and leaves the pool available for subsequent joblib calls.
Cancellation does not interrupt running processes. Context exit waits without
blocking the event loop, and propagates cancellation after drain and cleanup.

Results and search selection are applied on the main thread. Timings include
scheduler waits and process startup. Task-group failures raise ``ExceptionGroup``.
Synchronous search/scorer ``n_jobs`` and ``pre_dispatch`` settings do not apply;
search workers score their datasets serially. Custom worker functions must
also avoid spawning pools. This prototype flattens explicitly composed async
workflows; it does not transform arbitrary synchronous optimizers or user code.
For best responsiveness with long jobs, use ``batch_size=1``.

See :ref:`sphx_glr_auto_examples_validation__05_async_grid_search.py` for a runnable example.

Scheduling and sharing task results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Pool`` runs ready leaf tasks in a shared process pool. A workflow coordinates
its children on the calling event loop. Awaiting a task schedules it and waits
for its result. ``pool.submit(task)`` schedules it immediately and returns an
awaitable handle. Ordinary tasks run without recording a durable result.

To choose how ready calls run, iterate over the workflow:

.. code-block:: python

    async with Pool(n_jobs=4) as pool:
        async with cross_validate(search, dataset, scoring=score, cv=3).as_generator() as run:
            async for step in run:
                if step.path.levels == ("cross_validate", "fold", "grid_search_cv", "fold"):
                    pool.submit(step, descendants="inline")
                else:
                    pool.submit(step)
            results = await run.result()

The default flat stream offers workflow steps before their children. Submitting
a workflow normally lets its children appear in the same stream. Submitting it
with ``descendants="inline"`` runs the whole subtree in one process. With
``flat=False``, the stream exposes only immediate children. Open a child's own
stream to inspect its descendants, or submit the child to schedule them
automatically. Each step belongs to its originating pool. Submit it once, or
consume it by opening its child stream. Drain all offers before awaiting the
root result. Exiting early cancels outstanding offers and stream handles.

Inline descendants share the root worker and cannot use persistence. A GPU
descendant requires a GPU root. Actions that apply state to the caller, such as
an optimizer action, require coordinator execution when submitted as the root
of an inline subtree or checkpoint.

Use :meth:`~tpcp.aio.parallel.BoundTask.as_checkpoint` on a task or
:meth:`~tpcp._task_pool.Step.as_checkpoint` on a ready step to save its completed result.
The checkpoint key is the task's full ``path.segments`` in the logical run
identified by ``Pool(run_id=...)``. Assign stable keys to repeated siblings at every level leading to a checkpoint.
Two distinct calls with the same ancestor path in one execution are ambiguous
and raise ValueError when checkpointed. Choose
a different run ID when inputs, splits, or configuration change what the paths
mean. A replay returns the saved result and skips the workflow's descendants.
The owner of an interrupted checkpoint may have to rerun its body. If a completed
checkpoint artifact is missing or unreadable, loading raises an error.

Give the pool a filesystem joblib ``Memory`` to store artifacts. Participants
on one machine can use the same SQLite database and artifact directory.
Share the same in-memory storage instance to coordinate pools within one
process. SQLite records and filesystem artifacts persist after the pool exits.

:func:`~tpcp.aio.parallel.CachedTask` identifies a call by its function and
arguments, independently of the run ID and task path. Include inputs that
affect the result in the function arguments. A cache hit skips the function
body, including any child tasks.
Use ``Memory.cache`` directly for regular functions that can run in the calling
process. See :ref:`sphx_glr_auto_examples_validation__08_shared_tasks.py` for a runnable example.

Task-based iteration
~~~~~~~~~~~~~~~~~~~~

Import ``TypedIterator`` from ``tpcp.aio.misc`` to keep ordinary iteration and
add an async ``map()`` on the returned iteration. Pass a function that fills
and returns ``row.result``. The mapper submits each row as a task and collects
the results in input order. Existing aggregators still run when you access
``results_``.

.. code-block:: python

    from dataclasses import dataclass

    from tpcp.aio import Pool
    from tpcp.aio.misc import TypedIterator

    @dataclass
    class Result:
        centered: float

    def analyze(row):
        row.result.centered = row.item - 2
        return row.result

    async def evaluate():
        iterator = TypedIterator(Result)
        async with Pool(n_jobs=2):
            await iterator.iterate([1, 2, 3]).map(
                analyze, name="measurement", key=str, max_pending=4
            )
        return iterator.results_.centered

Mapped functions can use ``row.subiterate(items, name=..., context=...)`` to
record children within the parent task. The context travels with those results,
so custom aggregators can use it for tasks such as applying parent offsets.
A custom iterator can inherit ``tpcp.aio.misc.BaseTypedIterator`` and return
``self._iterate(...)`` directly from its ``iterate()`` method to expose the map.

Task warnings and errors
~~~~~~~~~~~~~~~~~~~~~~~~

Pool tasks add their keyed path and resource to the existing warning and error
context. User contexts contribute their own fields. Descendants of a workflow
submitted inline retain their full path inside the subprocess.

See :doc:`/modules/aio` for the scheduling and storage API.
