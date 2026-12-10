Parameter and Custom Objects
============================

.. currentmodule:: tpcp

Parameter Annotations
---------------------

.. autosummary::
   :toctree: generated/parameter
   :template: data.rst

    HyperParameter
    HyperPara
    OptimizableParameter
    OptiPara
    PureParameter
    PurePara
    Parameter
    Para


Utility functions
-----------------

.. autosummary::
   :toctree: generated/parameter
   :template: function.rst

    clone
    reset
    cf

Utility classes
---------------

.. autosummary::
   :toctree: generated/utils
   :template: class.rst

    BaseTpcpObject
    CloneFactory
    BaseFactory

Use :data:`tpcp.types.BaseTpcpObjectT` to preserve a concrete :class:`tpcp.BaseTpcpObject`
subclass in a typed helper.
