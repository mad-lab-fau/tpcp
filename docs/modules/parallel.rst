tpcp.parallel: Context-aware parallel execution
================================================

For practical caveats around joblib-based multiprocessing, worker state, serialization, and import costs, see
:ref:`multiprocessing_caveats`.

.. automodule:: tpcp.parallel
    :no-members:
    :no-inherited-members:

Functions
---------

.. currentmodule:: tpcp.parallel

.. autosummary::
    :toctree: generated/parallel
    :template: function.rst

    delayed
    execution_context
    run_in_worker
    job_metadata
    get_job_metadata
    get_worker_context
    register_global_parallel_callback
    register_parallel_side_channel
    remove_global_parallel_callback
    remove_parallel_side_channel

Classes
-------

.. autosummary::
    :toctree: generated/parallel
    :template: class.rst

    Parallel
    Task
    TaskConfig
    Job
    JobEvent
    WorkerContext

Experimental async execution
----------------------------

Use ``GridSearch`` from ``tpcp.aio.optimize`` for asynchronous search. Its
``optimize`` action and ``tpcp.aio.validate.cross_validate`` both return lazy,
awaitable bound tasks. Inspect a task before execution, await it directly,
or pass it to ``Pool.submit``. Arguments are bound by reference, as with
``joblib.delayed``. For ``asyncio.create_task`` or ``TaskGroup.create_task``,
wrap the await in a coroutine.

.. code-block:: python

    from tpcp.aio.optimize import GridSearch
    from tpcp.aio.parallel import execution_context
    from tpcp.aio.validate import cross_validate

    async def evaluate(pipeline, parameter_grid, dataset, scoring):
        search = GridSearch(pipeline, parameter_grid, scoring=scoring)
        effect = cross_validate(search, dataset, scoring=scoring, cv=5)
        assert effect.config.kind == "workflow"
        async with execution_context(n_jobs=4, n_gpu_jobs=1, batch_size="auto"):
            return await effect

Worker tasks run synchronous callables in joblib's reusable loky process pool.
``Task(async_function)(...)`` instead awaits an async callable on the
main event loop. Workflow tasks compose child effects without reserving a worker;
only leaf effects occupy slots. ``asyncio.gather`` can await independent effects
concurrently. A GPU search can override ``optimize`` to return
``super().optimize(dataset, resource="gpu")``; the surrounding CV awaits
its effect normally. An optimizer effect may return a new fitted instance, for
example after process serialization. CV uses the returned instance for held-out
scoring and ``return_optimizer``. ``resource="gpu"`` on CV is also available as a convenience
for its candidate and held-out scoring jobs.

``n_jobs`` is a positive CPU/process budget. ``n_gpu_jobs`` is an independent
nonnegative GPU budget; each GPU batch also occupies a CPU/process slot. Waiting
for a GPU does not reserve a CPU worker. ``gpu_ids=(0, 1)`` assigns devices to GPU
slots (by default IDs run from zero to ``n_gpu_jobs - 1``). Device placement is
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
The callback can update custom progress displays. Built-in tqdm bars report
completed CV folds and candidate combinations; inner bars use fold labels.

Lifecycle and prototype limits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Asyncio tasks inherit the execution context. Overlapping contexts must use the
same event loop and identical configuration, sharing one adapter and slot budget.
The last context to exit drains accepted calls, including queued calls, then
cleans its memmap files and leaves the pool available for subsequent joblib calls.
Cancellation does not interrupt running processes. Context exit waits without
blocking the event loop, and propagates cancellation after drain and cleanup.

Results and search selection are applied on the main thread. Timings include
scheduler waits and process startup. Task-group failures raise ``ExceptionGroup``.
Synchronous search/scorer ``n_jobs`` and ``pre_dispatch`` settings do not apply;
datapoints run serially inside each scoring job. Custom worker functions must
also avoid spawning pools. This prototype flattens explicitly composed async
workflows; it does not transform arbitrary synchronous optimizers or user code.
For best responsiveness with long jobs, use ``batch_size=1``.

See ``examples/validation/_05_async_grid_search.py`` for a runnable example.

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
automatically. Submit a step once and fetch the final result from the run.

Use ``task.as_checkpoint()`` on a task or ready step to save its completed result.
The checkpoint key is the task's full ``path.segments`` in the logical run
identified by ``Pool(run_id=...)``. Assign stable keys to repeated tasks. Choose
a different run ID when inputs, splits, or configuration change what the paths
mean. A replay returns the saved result and skips the workflow's descendants.
The owner of an interrupted checkpoint may have to rerun its body. If a completed
checkpoint artifact is missing or unreadable, loading raises an error.

Give the pool a filesystem joblib ``Memory`` to store artifacts. Participants
on one machine can use the same SQLite database and artifact directory.
In-memory task storage can be shared within one process. Files and records
persist after the pool exits. The draft's ``Worker.subtask()`` API is replaced
by submitting or awaiting a workflow as a checkpoint.

``CachedTask`` uses the ordinary joblib function cache across run IDs.
Use ``Memory.cache`` directly for regular functions that can run in the calling
process. See ``examples/validation/_08_shared_tasks.py`` for a runnable example.

Task warnings and errors
~~~~~~~~~~~~~~~~~~~~~~~~

Pool tasks add their keyed path and resource to the existing warning and error
context. User contexts contribute their own fields. Descendants of a workflow
submitted inline retain their full path inside the subprocess.
