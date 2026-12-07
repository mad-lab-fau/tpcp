tpcp.validate: Validation helper
================================

.. automodule:: tpcp.validate
    :no-members:
    :no-inherited-members:

Classes
-------

.. currentmodule:: tpcp.validate

.. autosummary::
   :toctree: generated/validate
   :template: class_with_private.rst

    BaseDatasetSplitter
    CombinedSplitter
    DatasetSplitter
    NoSplit
    SubsetSplitter

Scoring
-------
.. currentmodule:: tpcp.validate


.. autosummary::
   :toctree: generated/validate
   :template: class_with_private.rst

    Scorer
    Aggregator
    FloatAggregator
    MacroFloatAggregator

.. currentmodule:: tpcp.validate

.. autosummary::
   :toctree: generated/validate
   :template: function.rst

    mean_agg
    no_agg


Functions
---------
.. currentmodule:: tpcp.validate

.. autosummary::
   :toctree: generated/validate
   :template: function.rst

    cross_validate
    validate

The :doc:`scoring aliases <types>` describe score functions, aggregator return values, and the
``scoring`` argument accepted by validation functions.

Async scoring
-------------

``tpcp.aio.validate.Scorer`` calls the score function with an independent
pipeline clone, then runs callbacks and aggregation on the coordinator in
dataset order. Synchronous score functions on synchronous pipelines run in
worker processes. An async score function runs on the coordinator and can await
the pipeline's actions. Its child tasks use the same pool.

.. code-block:: python

    from tpcp.aio import Pool
    from tpcp.aio.validate import Scorer, validate

    async def evaluate(pipeline, dataset, score_result):
        async def score_one(candidate, datapoint):
            fitted = await candidate.safe_run(datapoint)
            return score_result(fitted, datapoint)

        async with Pool(n_jobs=4):
            return await validate(pipeline, dataset, scoring=Scorer(score_one))

The async validate function returns the same score fields and group labels as
synchronous validation. Search objectives that evaluate candidates within a
worker, such as GridSearchCV and OptunaSearch, still require synchronous score
functions and pipelines. See :doc:`algorithm_and_pipeline` for native async
pipeline actions.

.. autosummary::
   :toctree: generated/aio
   :template: class_with_private.rst

    tpcp.aio.validate.Scorer

.. autosummary::
   :toctree: generated/aio
   :template: function.rst

    tpcp.aio.validate.validate
    tpcp.aio.validate.cross_validate
