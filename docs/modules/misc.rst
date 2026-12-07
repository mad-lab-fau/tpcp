tpcp.misc: Miscellaneous helper and utility functions
=====================================================

.. automodule:: tpcp.misc
    :no-members:
    :no-inherited-members:

Classes
-------

.. currentmodule:: tpcp.misc

.. autosummary::
    :toctree: generated/misc
    :template: classes.rst

    BaseTypedIterator
    TypedIterator
    WarningErrorContext
    WarningErrorContextRecord


Functions
---------
.. autosummary::
    :toctree: generated/misc
    :template: function.rst

    custom_hash
    classproperty
    iter_with_warning_error_context
    print_with_context
    set_defaults
    warning_error_context

Task-based iteration
--------------------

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
