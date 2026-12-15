Custom Algorithms and Pipelines
===============================

Classes
-------

.. currentmodule:: tpcp

.. autosummary::
   :toctree: generated/algorithm
   :template: class_with_private.rst

    Algorithm
    Pipeline
    OptimizablePipeline


Functions
---------

.. currentmodule:: tpcp

.. autosummary::
   :toctree: generated/algorithm
   :template: function.rst

    make_action_safe
    make_optimize_safe
    timed_action_method
    timed_action_methods
    remove_action_timing
    get_param_names
    get_action_params
    get_results
    get_config
    set_config
    config_context

The :ref:`action safety example <action_safety>` shows how to check action methods, use :meth:`~tpcp.BaseTpcpObject.reset` for inference, and configure ``runtime_safety_checks`` in parallel tasks.

The :doc:`typing helpers <types>` include type variables for algorithms and pipelines that retain
the concrete subclass in generic code.
