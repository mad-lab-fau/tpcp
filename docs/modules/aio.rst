Experimental async tasks
========================

See :doc:`/guides/async_tasks` for scheduling, checkpointing and worker setup.

.. currentmodule:: tpcp.aio.parallel

Binding and scheduling
----------------------

.. autoclass:: Task

.. autofunction:: CachedTask

.. autoclass:: BoundTask

.. autoclass:: TaskConfig

.. autoclass:: TaskPath

.. autoclass:: Pool

Storage
-------

.. autoclass:: TaskStorage

.. autoclass:: TaskTransaction

.. autoclass:: TaskRecord

.. autoclass:: SQLiteTaskStorage

.. autoclass:: InMemoryTaskStorage

.. autoclass:: ClaimLostError

Worker context and events
-------------------------

.. autofunction:: execution_context

.. autofunction:: run_in_worker

.. autoclass:: Job

.. autoclass:: JobEvent

.. autoclass:: WorkerContext

.. autofunction:: job_metadata

.. autofunction:: get_job_metadata

.. autofunction:: get_worker_context

Task streams
------------

.. autoclass:: tpcp._task_pool.TaskRun

.. autoclass:: tpcp._task_pool.Step

Typed iteration
---------------

.. autoclass:: tpcp.aio.misc.TypedIterator
   :no-inherited-members:

.. autoclass:: tpcp.aio.misc.BaseTypedIterator
   :no-inherited-members:

.. autoclass:: tpcp.aio.misc.IterationRow

.. autoclass:: tpcp.aio.misc._Iteration()
   :members: map, close

See :doc:`/guides/async_tasks` for a mapped iteration, :doc:`algorithm_and_pipeline` for async actions,
:doc:`optimize` for searches and :doc:`validate` for scoring.
