import re
import warnings
from dataclasses import fields, make_dataclass

import pytest

from tpcp.misc import TypedIterator, collect_iterator_results


def test_error_wrong_type():
    with pytest.raises(TypeError):
        next(TypedIterator(int).iterate([1, 2, 3]))


def test_simple_no_agg():
    rt = make_dataclass("ResultType", ["result_1", "result_2", "result_3"])

    iterator = TypedIterator(rt)

    data = [1, 2, 3]

    check_data = []
    check_results = []
    for i, (d, r) in enumerate(iterator.iterate(data)):
        assert all(getattr(r, f.name) == iterator.NULL_VALUE for f in fields(rt))
        assert isinstance(r, rt)
        r.result_1 = i
        r.result_2 = i * 2
        r.result_3 = i * 3
        check_data.append(d)
        check_results.append(r)

    inputs = [r.input for r in iterator.raw_results_]
    assert check_data == data == inputs
    raw_output = [r.result for r in iterator.raw_results_]
    assert check_results == raw_output
    assert iterator.results_.result_1 == [0, 1, 2]
    assert iterator.results_.result_2 == [0, 2, 4]
    assert iterator.results_.result_3 == [0, 3, 6]


def test_simple_with_agg():
    rt = make_dataclass("ResultType", ["result_1", "result_2", "result_3"])

    iterator = TypedIterator(
        rt,
        aggregations=[
            ("result_1", lambda re: sum(r.input for r in re)),
            ("result_2", lambda re: sum(r.result.result_2 for r in re)),
        ],
    )

    data = [1, 2, 3]
    for i, r in iterator.iterate(data):
        r.result_1 = i - 1
        r.result_2 = i * 2
        r.result_3 = i * 3

    result_obj = iterator.results_

    assert isinstance(result_obj, rt)
    assert iterator.results_.result_1 == 6
    assert iterator.results_.result_2 == 12
    assert iterator.results_.result_3 == [3, 6, 9]


def test_callable_aggregation_splits_results_once_without_modifying_returned_dict():
    rt = make_dataclass("ResultType", ["measured", "unset"])
    calls = []
    summary = {"measured": object(), "unset": None, "count": 2}

    def aggregate(data_type, raw_results):
        calls.append((data_type, raw_results))
        return summary

    iterator = TypedIterator(rt, aggregations=aggregate)
    for item, result in iterator.iterate([3, 5]):
        if item == 3:
            result.measured = item * 2

    assert calls == []
    assert iterator.additional_results_ == {"count": 2}
    assert iterator.results_ == rt(summary["measured"], None)
    assert set(summary) == {"measured", "unset", "count"}
    assert len(calls) == 1
    assert calls[0][0] is rt
    assert calls[0][1] is iterator.raw_results_


def test_collect_iterator_results_preserves_positions_and_empty_fields():
    rt = make_dataclass("ResultType", ["value", "unset"])
    iterator = TypedIterator(rt)
    for item, result in iterator.iterate([3, 5]):
        if item == 5:
            result.value = None
    assert collect_iterator_results(rt, iterator.raw_results_) == {
        "value": [iterator.NULL_VALUE, None],
        "unset": [iterator.NULL_VALUE, iterator.NULL_VALUE],
    }
    assert collect_iterator_results(rt, []) == {"value": [], "unset": []}


def test_callable_aggregation_on_empty_iteration():
    rt = make_dataclass("ResultType", ["value"])

    def aggregate(data_type, raw_results):
        return {**collect_iterator_results(data_type, raw_results), "count": len(raw_results)}

    iterator = TypedIterator(rt, aggregations=aggregate)
    list(iterator.iterate([]))
    assert iterator.results_ == rt([])
    assert iterator.additional_results_ == {"count": 0}


def test_callable_aggregation_requires_a_dictionary():
    rt = make_dataclass("ResultType", ["value"])
    iterator = TypedIterator(rt, aggregations=lambda data_type, raw_results: [])
    list(iterator.iterate([]))
    with pytest.raises(TypeError, match="dictionary"):
        _ = iterator.results_


def test_callable_aggregation_requires_all_declared_fields():
    rt = make_dataclass("ResultType", ["missing"])
    iterator = TypedIterator(rt, aggregations=lambda data_type, raw_results: {"extra": 1})
    list(iterator.iterate([]))
    with pytest.raises(ValueError, match="missing"):
        _ = iterator.results_


@pytest.mark.parametrize("clone", [False, True], ids=["reuse", "clone"])
def test_callable_aggregation_runs_on_fresh_results(clone):
    rt = make_dataclass("ResultType", ["value"])

    def aggregate(data_type, raw_results):
        return {"value": sum(row.result.value for row in raw_results), "count": len(raw_results)}

    iterator = TypedIterator(rt, aggregations=aggregate)
    for item, result in iterator.iterate([1, 2]):
        result.value = item
    assert iterator.results_.value == 3

    next_iterator = iterator.clone() if clone else iterator
    for item, result in next_iterator.iterate([42]):
        result.value = item
    assert next_iterator.additional_results_ == {"count": 1}
    assert next_iterator.results_.value == 42


def test_warning_incomplete_iterate():
    rt = make_dataclass("ResultType", ["result_1", "result_2", "result_3"])
    iterator = TypedIterator(rt)
    data = [1, 2, 3]

    next(iterator.iterate(data))
    with pytest.warns(UserWarning):
        partial_results = [r.result for r in iterator.raw_results_]

    assert partial_results == [
        rt(result_1=TypedIterator.NULL_VALUE, result_2=TypedIterator.NULL_VALUE, result_3=TypedIterator.NULL_VALUE)
    ]

    with pytest.warns(UserWarning):
        partial_results = iterator.results_.result_1

    assert partial_results == [TypedIterator.NULL_VALUE]


def test_iterator_body_warning_contains_iteration_context():
    rt = make_dataclass("ResultType", ["result"])
    iterator = TypedIterator(rt)

    def emit_iteration_warning():
        for data_point, result in iterator.iterate([1]):
            with iterator.warning_error_context(
                "typed_iterator_iteration",
                {"iteration_name": "__main__", "input": data_point, "iteration_context": {}},
            ):
                warnings.warn("iteration warning", UserWarning, stacklevel=1)
                result.result = 1

    with pytest.warns(
        UserWarning,
        match=re.escape(
            "[typed_iterator_iteration: i=0, iteration_name='__main__', input=1, iteration_context={}] "
            "iteration warning"
        ),
    ):
        emit_iteration_warning()


def test_iterator_body_exception_contains_explicit_context():
    """The explicit iterator context annotates errors raised by the loop body."""
    rt = make_dataclass("ResultType", ["result"])
    iterator = TypedIterator(rt)

    def raise_iteration_error():
        for data_point, _ in iterator.iterate([1]):
            with iterator.warning_error_context("typed_iterator", {"input": data_point, "stage": "processing"}):
                raise ValueError("iteration error")

    with pytest.raises(ValueError, match="iteration error") as error:
        raise_iteration_error()

    assert error.value.__notes__ == ["Context: typed_iterator: i=0, input=1, stage='processing'"]


def test_iterator_context_provider_does_not_require_fixed_context():
    """The TypedIterator helper supports provider-only context plus its injected index."""
    rt = make_dataclass("ResultType", ["result"])
    iterator = TypedIterator(rt)

    def emit_warning():
        for data_point, _ in iterator.iterate([1]):
            with iterator.warning_error_context(
                "typed_iterator", context_provider=lambda data_point=data_point: {"input": data_point}
            ):
                warnings.warn("provider-only warning", UserWarning, stacklevel=1)

    with pytest.warns(UserWarning) as caught:
        emit_warning()

    assert str(caught[0].message) == "provider-only warning\n[typed_iterator: i=0, input=1] provider-only warning"


def test_additional_aggregations():
    rt = make_dataclass("ResultType", ["result_1", "result_2", "result_3"])

    iterator = TypedIterator(
        rt,
        aggregations=[
            ("result_1", lambda re: sum(r.input for r in re)),
            ("result_2", lambda re: sum(r.result.result_2 for r in re)),
            ("additional_results", lambda re: sum(r.result.result_2 + 1 for r in re)),
        ],
    )

    data = [1, 2, 3]
    for i, r in iterator.iterate(data):
        r.result_1 = i - 1
        r.result_2 = i * 2
        r.result_3 = i * 3

    result_obj = iterator.results_

    assert isinstance(result_obj, rt)
    assert iterator.results_.result_1 == 6
    assert iterator.results_.result_2 == 12
    assert iterator.results_.result_3 == [3, 6, 9]

    assert iterator.additional_results_["additional_results"] == iterator.results_.result_2 + len(data)

    for i, r in iterator.iterate([4]):
        r.result_1 = i - 1
        r.result_2 = i * 2
        r.result_3 = i * 3

    assert iterator.additional_results_ == {"additional_results": 9}
    assert iterator.results_ == rt(result_1=4, result_2=8, result_3=[12])


def test_typed_iterator_handwritten_kwonly_init():
    from dataclasses import dataclass

    @dataclass
    class KwOnlyInitResult:
        value: int

        def __init__(self, *, value):
            self.value = value

    iterator = TypedIterator(KwOnlyInitResult)
    for item, r in iterator.iterate([10, 20]):
        r.value = item * 2

    assert iterator.results_.value == [20, 40]
