"""This tests the BaseAlgorithm and fundamental functionality."""

import dataclasses
from collections import namedtuple
from inspect import Parameter, signature
from typing import Any, ClassVar
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from tests.conftest import _get_params_without_nested_class
from tpcp import Algorithm, OptimizablePipeline, OptiPara, Para, Pipeline, cf, clone
from tpcp._algorithm_utils import (
    get_action_method,
    get_action_methods_names,
    get_action_params,
    get_results,
    is_action_applied,
)
from tpcp._base import BaseTpcpObject, CloneFactory, _get_tpcp_validated, _validate_parameter
from tpcp._parameters import _ParaTypes
from tpcp.exceptions import MutableDefaultsError, ValidationError


def _init_getter():
    def _fake_init(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    return _fake_init


def create_test_class(
    action_method_name, params=None, private_params=None, action_method_callable=None, **_
) -> Algorithm:
    params = params or {}
    private_params = private_params or {}

    class_dict = {"_action_methods": action_method_name, "__init__": _init_getter()}
    user_set_params = {**params, **private_params}
    if action_method_callable:
        class_dict = {**class_dict, action_method_name: action_method_callable}

    # We create the class once, then create a proper signature and then create the class again to trigger the
    # signature related checks of the metaclass
    test_class = type("TestClass", (object,), class_dict)

    # Set the signature to conform to the expected conventions
    sig = signature(test_class.__init__)
    sig = sig.replace(
        parameters=(
            Parameter("self", Parameter.POSITIONAL_OR_KEYWORD),
            *(Parameter(k, Parameter.KEYWORD_ONLY, default=v) for k, v in user_set_params.items()),
        )
    )
    test_class.__init__.__signature__ = sig
    class_dict = {**class_dict, "__init__": test_class.__init__}
    # Recreate the class with the correct init
    test_class = type("TestClass", (Algorithm,), class_dict)

    test_instance = test_class(**user_set_params)

    return test_instance


@pytest.fixture(
    params=[
        {
            "action_method_name": "test",
            "attributes": {"attr1_": "test1"},
            "params": {},
            "other_params": {},
            "private_params": {},
            "action_method_callable": None,
        },
        {
            "action_method_name": "test",
            "attributes": {"attr1_": "test1", "attr2_": "test2"},
            "params": {"para1": "test1", "para2": "test2"},
            "other_params": {"other_para1": "other_test1", "other_para2": "other_test2"},
            "private_params": {"_private": "private_test"},
            "action_method_callable": lambda self=None: "test",
        },
    ]
)
def example_test_class_initialised(request) -> tuple[Algorithm, dict[str, Any]]:
    test_instance = create_test_class(**request.param)
    return test_instance, request.param


@pytest.fixture
def example_test_class_after_action(example_test_class_initialised) -> tuple[Algorithm, dict[str, Any]]:
    test_instance, params = example_test_class_initialised
    action_params = {
        **params["attributes"],
        **params["other_params"],
    }
    for k, v in action_params.items():
        setattr(test_instance, k, v)
    return test_instance, params


def test_get_action_method(example_test_class_after_action):
    instance, test_parameters = example_test_class_after_action

    assert instance._action_methods == test_parameters["action_method_name"]
    if test_parameters["action_method_callable"] is not None:
        assert get_action_method(instance)() == test_parameters["action_method_callable"]()
    else:
        with pytest.raises(AttributeError):
            get_action_method(instance)


def test_get_results(example_test_class_after_action):
    instance, test_parameters = example_test_class_after_action

    assert get_results(instance) == test_parameters["attributes"]


def test_get_parameter(example_test_class_after_action):
    instance, test_parameters = example_test_class_after_action

    assert instance.get_params() == {**test_parameters["params"], **test_parameters["private_params"]}


def test_get_action_params(example_test_class_after_action):
    instance, test_parameters = example_test_class_after_action

    assert get_action_params(instance) == test_parameters["other_params"]


def test_normal_wrong_attr_still_raises_attr_error(example_test_class_initialised):
    instance, test_parameters = example_test_class_initialised

    key = "not_existend_without_underscore"

    with pytest.raises(AttributeError) as e:
        getattr(instance, key)

    assert "result" not in str(e.value)
    assert key in str(e.value)
    assert get_action_methods_names(instance)[0] not in str(e.value)


@pytest.mark.parametrize("key", ["wrong_with_", "wrong_without"])
def test_attribute_helper_after_action_wrong(example_test_class_after_action, key):
    instance, test_parameters = example_test_class_after_action

    if not test_parameters["attributes"]:
        pytest.skip("Invalid fixture for this test")

    with pytest.raises(AttributeError) as e:
        getattr(instance, key)

    assert "result" not in str(e.value)
    assert key in str(e.value)
    assert get_action_methods_names(instance)[0] not in str(e.value)


def test_action_is_not_applied(example_test_class_initialised):
    instance, _ = example_test_class_initialised

    assert is_action_applied(instance) is False


def test_action_is_applied(example_test_class_after_action):
    instance, test_parameters = example_test_class_after_action

    if not test_parameters["attributes"]:
        pytest.skip("Invalid fixture for this test")

    assert is_action_applied(instance) is True


def test_nested_get_params():
    nested_instance = create_test_class("nested", params={"nested1": "n1", "nested2": "n2"})
    top_level_params = {"test1": "t1"}
    test_instance = create_test_class("test", params={**top_level_params, "nested_class": cf(nested_instance)})

    params = test_instance.get_params()

    assert isinstance(params["nested_class"], nested_instance.__class__)

    for k, v in nested_instance.get_params().items():
        assert params["nested_class__" + k] == v

    for k, v in top_level_params.items():
        assert params[k] == v


def test_nested_set_params():
    nested_instance = create_test_class("nested", params={"nested1": "n1", "nested2": "n2"})
    top_level_params = {"test1": "t1"}
    test_instance = create_test_class("test", params={**top_level_params, "nested_class": cf(nested_instance)})
    # We get the actual object here again, because the meta class has created a copy of the nested instance.
    nested_instance = test_instance.nested_class
    new_params_top_level = {"test1": "new_t1"}
    new_params_nested = {"nested2": "new_n2"}
    test_instance.set_params(**new_params_top_level, **{"nested_class__" + k: v for k, v in new_params_nested.items()})

    params = test_instance.get_params()
    params_nested = nested_instance.get_params()

    for k, v in new_params_top_level.items():
        assert params[k] == v
    for k, v in new_params_nested.items():
        assert params["nested_class__" + k] == v
        assert params_nested[k] == v


def test_nested_clone():
    nested_instance = create_test_class("nested", params={"nested1": "n1", "nested2": "n2"})
    top_level_params = {"test1": "t1"}
    test_instance = create_test_class("test", params={**top_level_params, "nested_class": cf(nested_instance)})

    cloned_instance = clone(test_instance)

    # Check that the ids are different
    assert test_instance is not cloned_instance
    assert test_instance.nested_class is not cloned_instance.nested_class

    params = _get_params_without_nested_class(test_instance)
    cloned_params = _get_params_without_nested_class(cloned_instance)

    for k, v in params.items():
        assert cloned_params[k] == v


def test_clone_mutable():
    """Test cloning with mutable paras.

    In this case, we expect that a deepcopy of the mutable objects are created.
    I.e. content stays the same, but memory address changes.
    """
    mutable = {"m1": "m1", "m2": "m2"}
    test_instance = create_test_class("mutable", params={"mutable": None, "normal": "n1"})
    test_instance.mutable = mutable

    # deep cloning (the default)
    cloned_instance = test_instance.clone()

    # Check that the object is different, but the content is still the same
    assert cloned_instance is not test_instance
    assert cloned_instance.mutable is not test_instance.mutable
    assert test_instance.mutable is mutable
    assert cloned_instance.mutable is not mutable
    assert joblib.hash(cloned_instance.mutable) == joblib.hash(test_instance.mutable) == joblib.hash(mutable)


@pytest.mark.parametrize("mutable", [True, False])
def test_clone_namedtuple(mutable):
    """Test that objects with namedtuples are cloned correctly.

    We expect a deepcopy of the named tuple and all its elements
    """
    # create a new namedtuple
    namedtuple_class = namedtuple("namedtuple_class", ["a", "b"])
    # Create named tuple with either mutable or imutable elements
    if mutable:
        namedtuple_instance = namedtuple_class(a={"a": "a"}, b={"b": "b"})
    else:
        # Note: we use tuples here, as they are immutable, but we can still use `is` to check the mem address
        namedtuple_instance = namedtuple_class(a=("a",), b=("b",))

    test_class = create_test_class("test", params={"namedtuple": namedtuple_instance})

    # Test clone with instance
    # We expect that the cloned namedtuple has the same content as the original, but the memory address is different
    cloned_class = clone(test_class)
    cloned_named_tuble = cloned_class.namedtuple
    assert namedtuple_instance is not cloned_named_tuble
    assert namedtuple_instance.a is not cloned_named_tuble.a
    assert namedtuple_instance.b is not cloned_named_tuble.b
    assert namedtuple_instance.a == cloned_named_tuble.a
    assert namedtuple_instance.b == cloned_named_tuble.b


def test_recursive_clone_dict():
    """Test that objects with dicts are cloned correctly.

    We expect a deepcopy of the dict and all its elements
    """
    # create a new dict
    dict_instance = {"a": {"a": "a"}, "b": {"b": "b"}}

    # We expect that the cloned dict has the same content as the original, but the memory address is different
    cloned_dict = clone(dict_instance)
    assert dict_instance is not cloned_dict
    assert dict_instance["a"] is not cloned_dict["a"]
    assert dict_instance["b"] is not cloned_dict["b"]
    assert dict_instance["a"] == cloned_dict["a"]
    assert dict_instance["b"] == cloned_dict["b"]


def test_mutable_default_nested_objects_error():
    nested_instance = create_test_class("nested", params={"nested1": "n1", "nested2": "n2"})

    with pytest.raises(MutableDefaultsError):
        create_test_class("test", params={"normal": "n1", "mutable": nested_instance}).get_params()

    # When wrapped in default, no error is raised
    create_test_class("mutable", params={"normal": "n1", "mutable": cf(nested_instance)}).get_params()


def test_nested_mutable_algorithm_copy():
    """When a object is wrapped with default, it will be copied on init."""
    nested_params = {"nested1": "n1", "nested2": "n2"}
    nested_instance = create_test_class("nested", params=nested_params)

    test_instance = create_test_class("mutable", params={"normal": "n1", "mutable": cf(nested_instance)})

    assert nested_instance is not test_instance.mutable
    assert (
        joblib.hash(test_instance.mutable.get_params())
        == joblib.hash(nested_instance.get_params())
        == joblib.hash(dict(nested_params.items()))
    )


def test_invalid_parameter_names():
    class Test(Algorithm):
        def __init__(self, invalid__name):
            self.invalid__name = invalid__name

    with pytest.raises(ValidationError) as e:
        Test(invalid__name="test").get_params()

    assert "double-underscore" in str(e)


@patch("tpcp._base._validate_parameter", wraps=_validate_parameter)
def test_processing_is_only_run_once_on_get_params(mock_process):
    class Test(Algorithm):
        def __init__(self, name):
            self.name = name

    Test("test").get_params()
    Test("test2").get_params()

    assert _get_tpcp_validated(Test) is True
    assert mock_process.call_count == 1


@patch("tpcp._base._validate_parameter", wraps=_validate_parameter)
def test_processing_is_correctly_called_on_all_subclasses(mock_process):
    class Test(Algorithm):
        def __init__(self, name):
            self.name = name

    class Test2(Test):
        pass

    Test("test").get_params()
    assert _get_tpcp_validated(Test2) is False
    Test2("test").get_params()
    assert _get_tpcp_validated(Test2) is True

    assert mock_process.call_count == 2


@patch("tpcp._base._validate_parameter", wraps=_validate_parameter)
def test_processing_is_correctly_called_on_all_subclasses_2(mock_process):
    class Test(Algorithm):
        def __init__(self, name):
            self.name = name

    # We force processing, before the second class is created
    Test("test").get_params()

    class Test2(Test):
        pass

    assert _get_tpcp_validated(Test2) is False
    Test2("test").get_params()
    assert _get_tpcp_validated(Test2) is True

    assert mock_process.call_count == 2


def test_processing_works_with_class_without_init():
    class Test(Algorithm):
        pass

    Test().get_params()


def test_basic_dataclass_support():
    @dataclasses.dataclass
    class Test(Algorithm):
        a: OptiPara[int]
        b: int

    Test(a=1, b=2)

    class Test2(Test):
        c: OptiPara[int]

    DTest = dataclasses.dataclass(Test2)
    assert dataclasses.is_dataclass(DTest)
    dtest = DTest(a=1, b=2, c=3)
    assert dtest.get_params() == {"a": 1, "b": 2, "c": 3}


def test_dataclass_work_with_custom_annot():
    @dataclasses.dataclass
    class Test(Algorithm):
        a: OptiPara[int]
        b: int

    Test(a=1, b=2)

    @dataclasses.dataclass
    class Test2(Algorithm):
        c: Para[Test]
        c__a: ClassVar[OptiPara[int]]

    assert dataclasses.is_dataclass(Test2)
    dtest = Test2(c=Test(a=1, b=2))
    assert dtest.__field_annotations__ == {"c": _ParaTypes.SIMPLE, "c__a": _ParaTypes.OPTI}
    paras = dtest.get_params()
    paras.pop("c")
    assert paras == {"c__a": 1, "c__b": 2}


def test_dataclass_with_nested_para_is_invalid():
    class Test(Algorithm):
        c__a: int = 3

    with pytest.raises(ValidationError):
        dataclasses.dataclass(Test)().get_params()


def test_dataclass_warns_when_cf_is_used():
    @dataclasses.dataclass
    class Test(Algorithm):
        b: int
        a: OptiPara[int] = cf("test")

    with pytest.raises(ValidationError):
        Test(b=2).get_params()


def test_self_optimize_calls_with_info():
    class OnlyOptimize(OptimizablePipeline):
        def self_optimize(self, dataset, **kwargs):
            self.result_ = "optimized"
            return self

    test = OnlyOptimize()
    test.self_optimize_with_info(None)

    assert test.result_ == "optimized"


def test_with_info_calls_self_optimize():
    class OnlyWithInfo(OptimizablePipeline):
        def self_optimize_with_info(self, dataset, **kwargs):
            self.result_ = "optimized"
            return self, None

    test = OnlyWithInfo()
    test.self_optimize(None)

    assert test.result_ == "optimized"


@pytest.mark.parametrize("method", ["self_optimize_with_info", "self_optimize"])
def test_not_implemented_error_if_no_opti_method(method):
    # If both methods are not implemented, we should get a NotImplemented Error

    with pytest.raises(NotImplementedError):
        getattr(OptimizablePipeline(), method)(None)


def test_object_representation():
    class Test(Algorithm):
        def __init__(self, a, b):
            self.a = a
            self.b = b

    test = Test(1, 2)
    assert repr(test) == "Test(a=1, b=2)"


def test_object_representation_puts_simple_parameters_before_nested_parameters():
    class Inner(Algorithm):
        def __init__(self, value):
            self.value = value

    class Outer(Algorithm):
        def __init__(self, algorithm, threshold):
            self.algorithm = algorithm
            self.threshold = threshold

    representation = repr(Outer(Inner(1), 0.5))

    assert representation.index("threshold=0.5") < representation.index("algorithm=Inner(")


def test_object_representation_omits_unchanged_defaults_but_keeps_required_parameters():
    class Test(Algorithm):
        def __init__(self, required, threshold=0.5):
            self.required = required
            self.threshold = threshold

    assert repr(Test(2)) == "Test(required=2)"
    assert repr(Test(2, threshold=0.7)) == "Test(required=2, threshold=0.7)"


def test_object_representation_omits_unchanged_factory_defaults():
    class Inner(Algorithm):
        def __init__(self, threshold=0.5):
            self.threshold = threshold

    class Outer(Algorithm):
        def __init__(self, algorithm=cf(Inner()), values=cf(np.array([1, 2]))):
            self.algorithm = algorithm
            self.values = values

    obj = Outer()
    assert repr(obj) == "Outer()"
    obj.algorithm.set_params(threshold=0.7)
    assert "algorithm=Inner(threshold=0.7)" in repr(obj)
    obj.values[0] = 3
    assert "values=ndarray(shape=(2,), dtype=int64)" in repr(obj)


def test_object_representation_omits_nan_default():
    class Test(Algorithm):
        def __init__(self, threshold=np.nan):
            self.threshold = threshold

    assert repr(Test(float("nan"))) == "Test()"


def test_object_representation_omits_factory_array_with_nan_default():
    class Test(Algorithm):
        def __init__(self, values=cf(np.array([1.0, np.nan]))):
            self.values = values

    assert repr(Test()) == "Test()"


def test_object_representation_omits_unchanged_sklearn_estimator_default():
    class Test(Algorithm):
        def __init__(self, scaler=cf(StandardScaler())):
            self.scaler = scaler

    obj = Test()
    assert repr(obj) == "Test()"
    obj.scaler.set_params(with_mean=False)
    assert "scaler=StandardScale" in repr(obj)


def test_object_representation_shows_factory_series_with_changed_name():
    class Test(Algorithm):
        def __init__(self, values=cf(pd.Series([1, 2], name="original"))):
            self.values = values

    obj = Test()
    assert repr(obj) == "Test()"
    obj.values.name = "renamed"
    assert "values=Series(shape=(2,), name='renamed', dtype=int64)" in repr(obj)
    obj = Test()
    obj.values.index.name = "row"
    assert "values=Series(shape=(2,), name='original', dtype=int64)" in repr(obj)


def test_object_representation_shows_factory_dataframe_with_changed_axis_name():
    class Test(Algorithm):
        def __init__(self, values=cf(pd.DataFrame({"a": [1]}))):
            self.values = values

    obj = Test()
    assert repr(obj) == "Test()"
    obj.values.index.name = "row"
    assert "values=DataFrame(shape=(1, 1), columns=['a'])" in repr(obj)
    obj = Test()
    obj.values.columns.name = "column"
    assert "values=DataFrame(shape=(1, 1), columns=['a'])" in repr(obj)


def test_object_representation_shows_factory_index_with_changed_name():
    class Test(Algorithm):
        def __init__(self, values=cf(pd.Index([1], name="original"))):
            self.values = values

    obj = Test()
    assert repr(obj) == "Test()"
    obj.values.name = "renamed"
    assert "values=Index(shape=(1,), dtype=int64)" in repr(obj)


def test_custom_object_representation():
    class Test(Algorithm):
        def __init__(self, a, b):
            self.a = a
            self.b = b

        def __repr_parameter__(self, name: str, value: Any) -> str:
            if name == "a":
                return "a=`custom`"
            return super().__repr_parameter__(name, value)

    test = Test(1, 2)
    assert repr(test) == "Test(a=`custom`, b=2)"


def test_nested_object_representation_summarizes_data_parameters_and_omits_results():
    class Inner(Algorithm):
        def __init__(self, table):
            self.table = table

    class Outer(Pipeline):
        def __init__(self, inner, tables):
            self.inner = inner
            self.tables = tables

    table = pd.DataFrame({"signal": ["hidden_value"] * 1000})
    obj = Outer(Inner(table), [table])
    obj.result_ = "hidden_result"

    representation = repr(obj)

    assert "\n" in representation
    assert "inner=Inner(" in representation
    assert "table=DataFrame(shape=(1000, 1), columns=['signal'])" in representation
    assert "tables=list[1]" in representation
    assert "hidden_value" not in representation
    assert "hidden_result" not in representation


def test_long_parameter_representation_wraps_and_bounds_value():
    class Test(Algorithm):
        def __init__(self, message, extra):
            self.message = message
            self.extra = extra

    representation = repr(Test("long_value_" * 100, "extra_value_" * 100))

    assert "\n" in representation
    assert "long_value_" * 100 not in representation
    assert max(map(len, representation.splitlines())) <= 88


def test_dataframe_column_preview_stays_bounded():
    class Test(Algorithm):
        def __init__(self, data):
            self.data = data

    columns = [f"a_long_column_name_{i}" for i in range(20)]
    representation = repr(Test(pd.DataFrame(columns=columns)))

    assert "DataFrame(shape=(0, 20), columns=[" in representation
    assert "..." in representation
    assert max(map(len, representation.splitlines())) <= 88


def test_dictionary_entries_with_long_keys_and_values_wrap():
    class Test(Algorithm):
        def __init__(self, settings):
            self.settings = settings

    representation = repr(Test({"long_key_" * 30: "long_value_" * 30}))

    assert "dict[1]" in representation
    assert max(map(len, representation.splitlines())) <= 88


def test_structured_array_dtype_summary_stays_bounded():
    class Test(Algorithm):
        def __init__(self, data):
            self.data = data

    dtype = np.dtype([(f"a_very_long_field_name_{i}", "f8") for i in range(20)])
    representation = repr(Test(np.zeros(1, dtype=dtype)))

    assert "ndarray(shape=(1,), dtype=" in representation
    assert max(map(len, representation.splitlines())) <= 88


def test_dictionary_tuple_key_preview_stays_bounded():
    class Test(Algorithm):
        def __init__(self, settings):
            self.settings = settings

    key = tuple(f"long_component_{i}" for i in range(20))
    representation = repr(Test({key: 1}))

    assert "dict[1]" in representation
    assert max(map(len, representation.splitlines())) <= 88


@pytest.mark.parametrize("depth", [10, 50])
def test_deeply_nested_collection_lines_wrap(depth):
    class Test(Algorithm):
        def __init__(self, settings):
            self.settings = settings

    settings = "long_value_" * 30
    for _ in range(depth):
        settings = {"key": settings}
    representation = repr(Test(settings))

    assert "dict[1]" in representation
    assert max(map(len, representation.splitlines())) <= 88


def test_clone_factory_repr():
    class Test(Algorithm):
        def __init__(self, a, b):
            self.a = a
            self.b = b

    test = Test(1, 2)
    clone = CloneFactory(test)
    assert repr(clone) == "cf(Test(a=1, b=2))"


def test_get_params_works_with_underscore():
    class Test(Algorithm):
        def __init__(self, a, _b):
            self.a = a
            self._b = _b

    test = Test(1, 2)
    assert test.get_params() == {"a": 1, "_b": 2}


def test_get_params_works_with_underscore_nested():
    class Test(Algorithm):
        def __init__(self, test):
            self.test = test

    class Test2(Algorithm):
        def __init__(self, a, _b):
            self.a = a
            self._b = _b

    test = Test(Test2(1, 2))
    test_params = test.get_params()
    test_params.pop("test")
    assert test_params == {"test__a": 1, "test___b": 2}


def test_set_params_works_with_underscore():
    class Test(Algorithm):
        def __init__(self, a, _b):
            self.a = a
            self._b = _b

    test = Test(1, 2)
    test.set_params(a=3, _b=4)
    assert test.a == 3
    assert test._b == 4


def test_set_params_works_with_underscore_nested():
    class Test(Algorithm):
        def __init__(self, test):
            self.test = test

    class Test2(Algorithm):
        def __init__(self, a, _b):
            self.a = a
            self._b = _b

    test = Test(Test2(1, 2))
    test.set_params(test__a=3, test___b=4)
    assert test.test.a == 3
    assert test.test._b == 4


def test_clone_works_with_underscore_nested():
    class Test(Algorithm):
        def __init__(self, test):
            self.test = test

    class Test2(Algorithm):
        def __init__(self, a, _b):
            self.a = a
            self._b = _b

    test = Test(Test2(1, 2))
    test2 = test.clone()
    assert test2.test.a == 1
    assert test2.test._b == 2


def test_trailing_underscore_parameter_raises():
    class Test(Algorithm):
        def __init__(self, test_):
            self.test_ = test_

    with pytest.raises(ValidationError):
        Test(1).get_params()


def test_subclass_with_wrong_super_call_order():
    class Foo(BaseTpcpObject):
        def __init__(self, foo=cf("foo")):
            self.foo = foo

    class Bar(Foo):
        def __init__(self, foo=cf("foo2"), bar="bar"):
            super().__init__(foo)
            self.bar = bar

    bar = Bar()
    assert bar.get_params() == {"foo": "foo2", "bar": "bar"}


def test_validate_all_parent_params_implemented():
    class Parent(Algorithm):
        def __init__(self, a):
            self.a = a

    class Child(Parent):
        # The child does not implement the parameter a
        def __init__(self, b):
            self.b = b
            super().__init__(1)

    with pytest.warns(UserWarning) as w:
        Child(2).get_params()

    assert "Child" in str(w[0].message)
    assert "Parent" in str(w[0].message)


def test_validate_called_recursively():
    class Parent(Algorithm):
        # The default here should triggere a validation error
        def __init__(self, a=[]):
            self.a = a

    class Child(Parent):
        def __init__(self, a, b):
            self.b = b
            super().__init__(a)

    with pytest.raises(MutableDefaultsError) as e:
        Child(2, 1).get_params()

    assert "Parent" in str(e.value)


def test_validate_not_setting_all_parameters():
    class Test(Algorithm):
        def __init__(self, a, b):
            self.a = a

    with pytest.raises(RuntimeError) as e:
        Test(a=1, b=2)

    assert "`b`" in str(e.value)


def test_validate_modifing_parameters():
    class Test(Algorithm):
        def __init__(self, a):
            self.a = a + 1

    with pytest.raises(RuntimeError) as e:
        Test(a=1)

    assert "`a`" in str(e.value)


def test_validation_triggered_with_child_class():
    class Parent(Algorithm):
        def __init__(self, a):
            self.a = a + 1

    class Child(Parent):
        def __init__(self, a, b):
            self.b = b
            super().__init__(a)

    with pytest.raises(RuntimeError) as e:
        Child(a=1, b=2)

    assert "`a`" in str(e.value)


def test_validation_triggered_with_child_class_without_init():
    class Parent(Algorithm):
        def __init__(self, a):
            self.a = a + 1

    class Child(Parent):
        pass

    with pytest.raises(RuntimeError) as e:
        Child(a=1)

    assert "`a`" in str(e.value)


def test_init_wrapper_supports_positional_only_and_kwonly_parameters():
    class MixedInit(Algorithm):
        def __init__(self, a, b=cf([1]), /, c=2, *, d=cf({"k": 1})):
            self.a = a
            self.b = b
            self.c = c
            self.d = d

    obj1 = MixedInit(10)
    obj2 = MixedInit(10, [2], 3, d={"k": 2})
    assert obj1.get_params() == {"a": 10, "b": [1], "c": 2, "d": {"k": 1}}
    assert obj1.b is not MixedInit(10).b
    assert obj1.d is not MixedInit(10).d
    assert obj2.get_params() == {"a": 10, "b": [2], "c": 3, "d": {"k": 2}}

    class BadPosOnly(Algorithm):
        def __init__(self, a, /, b=1):
            self.a = a + 1
            self.b = b

    with pytest.raises(RuntimeError, match="`a`"):
        BadPosOnly(1)


def test_clone_edge_cases_and_stdout_suppression(capsys):
    class NoisyDeepcopy:
        def __init__(self, val):
            self.val = val

        def __deepcopy__(self, memo):
            print("NOISY_CLONE")
            return NoisyDeepcopy(self.val)

    class CustomInt(int):
        def __new__(cls, val, tag="x"):
            obj = super().__new__(cls, val)
            obj.tag = tag
            return obj

    # safe=True still rejects non-TPCP scalars
    with pytest.raises(TypeError, match="Cannot clone object"):
        clone(42, safe=True)

    # Subclass of int with custom attribute is deepcopied rather than returned via exact-type fast path
    ci = CustomInt(5, tag="orig")
    ci_clone = clone(ci)
    assert ci_clone == 5
    assert ci_clone.tag == "orig"

    # Object numpy arrays deepcopy inner mutables
    obj_arr = np.empty(1, dtype=object)
    obj_arr[0] = [1, 2]
    obj_arr_clone = clone(obj_arr)
    assert obj_arr_clone is not obj_arr
    assert obj_arr_clone[0] is not obj_arr[0]
    assert obj_arr_clone[0] == [1, 2]

    # Fortran-order numpy array preserves layout and independence
    f_arr = np.asfortranarray(np.arange(6).reshape(2, 3))
    f_clone = clone(f_arr)
    assert f_clone is not f_arr
    assert f_clone.flags.f_contiguous
    assert np.array_equal(f_clone, f_arr)

    # MaskedArray subclass preserves mask
    m_arr = np.ma.array([1, 2, 3], mask=[False, True, False])
    m_clone = clone(m_arr)
    assert isinstance(m_clone, np.ma.MaskedArray)
    assert np.array_equal(m_clone.mask, m_arr.mask)

    # Structured NumPy scalar (np.void) is mutable and must be deepcopied independently
    structured_arr = np.array([(1,)], dtype=[("x", "i8")])
    record = structured_arr[0]
    record_clone = clone(record)
    assert record_clone is not record
    record_clone["x"] = 99
    assert int(record["x"]) == 1
    assert int(structured_arr[0]["x"]) == 1

    # Stdout during deepcopy is suppressed
    noisy_clone = clone(NoisyDeepcopy(7))
    captured = capsys.readouterr()
    assert captured.out == ""
    assert noisy_clone.val == 7


def test_reset_deep_clones_by_default_and_shallow_clones_when_disabled():
    from collections import namedtuple

    from tpcp import config_context, reset

    class UncopyableModel:
        def __deepcopy__(self, memo):
            raise AssertionError("deepcopy must not be called during shallow reset")

    class LeafAlgo(BaseTpcpObject):
        def __init__(self, model, weights):
            self.model = model
            self.weights = weights

    class CompositeAlgo(BaseTpcpObject):
        _composite_params = ("steps",)

        def __init__(self, leaf, steps, mapping, pair, raw_list):
            self.leaf = leaf
            self.steps = steps
            self.mapping = mapping
            self.pair = pair
            self.raw_list = raw_list

    Pair = namedtuple("Pair", ["first", "second"])

    # Default mode (runtime_safety_checks=True): deep clones everything and drops results + stray attrs
    arr = np.array([1.0, 2.0])
    leaf_safe = LeafAlgo(model={"k": [1]}, weights=arr)
    leaf_safe.result_ = "done"
    leaf_safe.stray = "leak"

    reset_safe = leaf_safe.reset()
    assert reset_safe is not leaf_safe
    assert not hasattr(reset_safe, "result_")
    assert not hasattr(reset_safe, "stray")
    assert reset_safe.model is not leaf_safe.model
    assert reset_safe.weights is not leaf_safe.weights
    assert np.array_equal(reset_safe.weights, arr)

    # Disabled mode (runtime_safety_checks=False): shallow copy across TPCP tree, zero deepcopy of leaves
    model = UncopyableModel()
    raw_list = [1, 2, 3]
    leaf = LeafAlgo(model=model, weights=arr)
    leaf.result_ = "leaf_res"
    leaf.stray = "leaf_stray"

    step_child = LeafAlgo(model=model, weights=arr)
    step_child.result_ = "step_res"
    step_child.extra = 42

    dict_child = LeafAlgo(model=model, weights=arr)
    dict_child.result_ = "dict_res"

    nt_child = LeafAlgo(model=model, weights=arr)
    nt_child.result_ = "nt_res"

    outer = CompositeAlgo(
        leaf=leaf,
        steps=[("s1", step_child)],
        mapping={"a": dict_child, "plain": [10, 20]},
        pair=Pair(first=nt_child, second=arr),
        raw_list=raw_list,
    )
    outer.outer_result_ = "outer_res"
    outer.accidental_attr = "oops"

    with config_context(runtime_safety_checks=False):
        r = outer.reset()

        assert r is not outer
        assert not hasattr(r, "outer_result_")
        assert not hasattr(r, "accidental_attr")

        # Direct nested TPCP object is reset, while its non-TPCP leaf params are shared by reference
        assert r.leaf is not leaf
        assert not hasattr(r.leaf, "result_")
        assert not hasattr(r.leaf, "stray")
        assert r.leaf.model is model
        assert r.leaf.weights is arr

        # Composite list/tuple containing a TPCP object rebuilds the shells and resets the child
        assert r.steps is not outer.steps
        assert r.steps[0][0] == "s1"
        assert r.steps[0][1] is not step_child
        assert not hasattr(r.steps[0][1], "result_")
        assert not hasattr(r.steps[0][1], "extra")
        assert r.steps[0][1].model is model

        # Dict containing a TPCP object rebuilds dict shell, resets TPCP value, keeps plain values by reference
        assert r.mapping is not outer.mapping
        assert r.mapping["a"] is not dict_child
        assert not hasattr(r.mapping["a"], "result_")
        assert r.mapping["a"].model is model
        assert r.mapping["plain"] is outer.mapping["plain"]

        # Namedtuple preserves type, resets TPCP element, keeps array by reference
        assert isinstance(r.pair, Pair)
        assert r.pair is not outer.pair
        assert r.pair.first is not nt_child
        assert not hasattr(r.pair.first, "result_")
        assert r.pair.second is arr

        # Plain container without TPCP objects is kept by reference
        assert r.raw_list is raw_list

        # Explicit clone() is unaffected by runtime_safety_checks=False and still deep-copies
        c = leaf_safe.clone()
        assert c is not leaf_safe
        assert c.model is not leaf_safe.model
        assert c.weights is not leaf_safe.weights

        # Top-level reset() respects safe=True for non-TPCP objects and containers of non-TPCP objects
        with pytest.raises(TypeError, match="Cannot reset object"):
            reset(42, safe=True)
        with pytest.raises(TypeError, match="Cannot reset object"):
            reset([1, 2], safe=True)
        assert reset(model, safe=False) is model

        # Cyclic plain containers do not cause RecursionError and stay shared by reference
        cyclic = []
        cyclic.append(cyclic)
        cyclic_algo = LeafAlgo(model=cyclic, weights=arr)
        cyclic_reset = cyclic_algo.reset()
        assert cyclic_reset is not cyclic_algo
        assert cyclic_reset.model is cyclic

        # Cyclic containers holding a TPCP child reconnect cycles to rebuilt containers without stale results
        cyclic_child = LeafAlgo(model=model, weights=arr)
        cyclic_child.result_ = "stale"
        cyclic_with_child = [cyclic_child]
        cyclic_with_child.append(cyclic_with_child)
        parent_cyclic = LeafAlgo(model=cyclic_with_child, weights=arr)
        parent_cyclic_reset = parent_cyclic.reset()
        assert parent_cyclic_reset.model is not cyclic_with_child
        assert parent_cyclic_reset.model[1] is parent_cyclic_reset.model
        assert parent_cyclic_reset.model[0] is not cyclic_child
        assert not hasattr(parent_cyclic_reset.model[0], "result_")
        assert not hasattr(parent_cyclic_reset.model[1][0], "result_")
        assert parent_cyclic_reset.model[0].model is model

        cyclic_dict: dict[str, Any] = {"child": cyclic_child}
        cyclic_dict["self"] = cyclic_dict
        parent_cyclic_dict_reset = LeafAlgo(model=cyclic_dict, weights=arr).reset()
        assert parent_cyclic_dict_reset.model is not cyclic_dict
        assert parent_cyclic_dict_reset.model["self"] is parent_cyclic_dict_reset.model
        assert not hasattr(parent_cyclic_dict_reset.model["self"]["child"], "result_")
        assert parent_cyclic_dict_reset.model["child"].model is model

        # Cycle passing through a TPCP child's own parameters resolves through memo without RecursionError
        tpcp_cycle_list: list[Any] = []
        tpcp_cycle_child = LeafAlgo(model=tpcp_cycle_list, weights=arr)
        tpcp_cycle_child.result_ = "stale"
        tpcp_cycle_list.append(tpcp_cycle_child)
        tpcp_cycle_reset = LeafAlgo(model=tpcp_cycle_list, weights=arr).reset()
        assert tpcp_cycle_reset.model is not tpcp_cycle_list
        assert tpcp_cycle_reset.model[0] is not tpcp_cycle_child
        assert not hasattr(tpcp_cycle_reset.model[0], "result_")
        assert tpcp_cycle_reset.model[0].model is tpcp_cycle_reset.model

        # Tuple-rooted cycle through a nested tuple rebuilds cleanly with no placeholder leakage
        tuple_cycle_list: list[Any] = []
        tuple_cycle_child = LeafAlgo(model=model, weights=arr)
        tuple_cycle_child.result_ = "stale"
        t_root = (tuple_cycle_child, tuple_cycle_list)
        u_nested = (t_root,)
        tuple_cycle_list.append(u_nested)
        tuple_cycle_reset = LeafAlgo(model=t_root, weights=arr).reset()
        assert isinstance(tuple_cycle_reset.model, tuple)
        assert tuple_cycle_reset.model[0] is not tuple_cycle_child
        assert not hasattr(tuple_cycle_reset.model[0], "result_")
        assert tuple_cycle_reset.model[0].model is model
        assert tuple_cycle_reset.model[1][0][0] is tuple_cycle_reset.model
        assert tuple_cycle_reset.model[1][0][0][0] is tuple_cycle_reset.model[0]

        # Direct self-cycle through a 1-element tuple works identically via both obj.reset() and tpcp.reset(obj)
        self_tuple_obj = LeafAlgo(model=None, weights=arr)
        self_tuple_obj.result_ = "stale"
        self_tuple_obj.model = (self_tuple_obj,)
        for r_self in (self_tuple_obj.reset(), reset(self_tuple_obj, safe=True)):
            assert r_self is not self_tuple_obj
            assert not hasattr(r_self, "result_")
            assert isinstance(r_self.model, tuple)
            assert r_self.model[0] is r_self
            assert not hasattr(r_self.model[0], "result_")
            assert r_self.weights is arr


def test_reset_raises_if_constructor_modifies_parameter():
    from tpcp import config_context

    class BadGetParams(BaseTpcpObject):
        def __init__(self, x):
            self.x = x

        def get_params(self, deep: bool = True):
            return {"x": list(self.x)}

    obj = BadGetParams([1, 2])
    with config_context(runtime_safety_checks=False), pytest.raises(RuntimeError, match="Cannot reset object"):
        obj.reset()
