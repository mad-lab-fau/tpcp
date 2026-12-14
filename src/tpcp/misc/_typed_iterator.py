import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import fields, is_dataclass
from typing import Any, Generic, NamedTuple, TypeAlias, TypeVar

from tpcp import Algorithm, cf
from tpcp.misc._warning_error_context import WarningErrorContext
from tpcp.misc._warning_error_context import warning_error_context as _warning_error_context

DataclassT = TypeVar("DataclassT")
InputTypeT = TypeVar("InputTypeT")
ResultT = TypeVar("ResultT")
T = TypeVar("T")


class TypedIteratorResultTuple(NamedTuple, Generic[InputTypeT, ResultT]):
    iteration_name: str
    input: InputTypeT
    result: ResultT
    iteration_context: dict[str, Any]


class _NotSet:
    def __repr__(self) -> str:
        return "NOT_SET"


_NULL_VALUE = _NotSet()
_NO_PREVIOUS_ITERATION_INDEX = object()


class BaseTypedIterator(Algorithm, Generic[InputTypeT, DataclassT]):
    """A Base class to implement custom typed iterators.

    This class is missing the ``iterate`` method, which needs to be implemented by the child class.
    It has a `_iterate` method though that does most of the heavy lifting.
    The actual iterate method should handle turning the inputs into an iterable and then call `_iterate`.

    :class:`TypedIterator` provides a "dummy" implementation that expects any type of iterator for the iterate method.
    Custom base classes could provide more elaborate preprocessing of the inputs before iteration.
    For example, cutting sections out of a dataframe based on a list of start and end indices, and then iterating over
    the cut sections.

    Parameters
    ----------
    data_type
        A dataclass that defines the result type you expect from each iteration.
    aggregations
        A sequence of ``(result_name, aggregation_function)`` pairs or a single callable.
        Each named function receives ``raw_results_`` and its return value is stored under the matching name in
        ``results_``. Fields without a named function collect their values into lists, including ``NULL_VALUE``
        entries. Names outside the result dataclass are available through ``additional_results_``.

        A single callable receives ``(field_name, raw_results_)`` once per dataclass field when the results are
        aggregated. Its return value is stored in the corresponding field of ``results_``. The callable receives
        the full list of raw result tuples, including rows with ``NULL_VALUE`` for the field, and
        ``additional_results_`` is empty.
    NULL_VALUE
        (Class attribute) The value that is used to initialize the result dataclass and will remain in the results, if
        no result was for a specific attribute in one or more iterations.
    IteratorResult
        (Class attribute) Type alias for the result-type of the iterator. ``raw_results_`` will be a list of these.
        Note, that when using this outside of the class, this type will be a generic without a type for the ``input``
        and ``result`` field.

    Attributes
    ----------
    results_
        The actual aggregated results.
        This is an instance of the provided custom result type (``data_type``).
        This makes it easy to access the individual result attributes.
        Each field holds its aggregated value or a list of values if it has no configured aggregation.
        The results can only be accessed once the iteration is done.
    additional_results_
        A dictionary with additional results that were created by aggregators with names not present in the result
        dataclass.
    raw_results_
        List of all results as ``TypedIteratorResultTuple`` instances.
        This is the input to the aggregation functions.
        An unset field on a ``result`` instance has the value ``NULL_VALUE``. Use ``value is self.NULL_VALUE``
        to check for it or ``filter_iterator_results(raw_results_, field_name)`` to collect the set values
        for a field with their iteration metadata.
    done_
        A dictionary indicating of a specific iterator is done.
        This usually only has the key ``__main__`` for the main iteration triggered by ``iterate``.
        However, subclasses can define nested iterations with more complex logic.
        The value will be ``True`` if the respective iteration is done, ``False`` if it is currently running and
        missing if it was never started.
        If the main iterator is not done, but you try to access the results, an error will be raised.

    Notes
    -----
    The protected ``_get_default_agg`` hook has been removed. Subclasses that overrode it should pass a callable
    as ``aggregations`` to ``super().__init__``. The callable implements the former per-field default by accepting
    both the field name and the raw results directly. If the subclass also accepts named overrides or additional
    aggregations, it can supply a sequence containing those entries and a named function for every field that
    needs the former default.

    Under the hood, the iterator supports having multiple iterations at the same time by providing an ``iteration_name``
    to the ``_iterate`` method.
    This information is stored in the results and can be used to separate the results of different iterations.
    Together with the ``iteration_context`` parameter, this allows for more complex iteration structures.
    One example, would be the use of nested iterations, that are aware of the parent iteration.

    In the ``mobilise-d/mobgap`` library this is used to support the iteration of multiple levels of interests within
    data.
    For example, the outer level iterates Gait-Tests, the inner level iterates gait sequences within each gait test
    that are dynamically detected within the outer iteration.
    The iterator can then still patch all results from the inner iteration together to provide a single result object
    with times that are relative to the start of the entire recording.

    """

    IteratorResult: TypeAlias = TypedIteratorResultTuple[InputTypeT, DataclassT]

    _raw_results: list[IteratorResult]
    data_type: type[DataclassT]
    aggregations: (
        Sequence[tuple[str, Callable[[list[IteratorResult]], Any]]] | Callable[[str, list[IteratorResult]], Any]
    )

    _result_fields: set[str]
    # We use this as cache
    _results: DataclassT
    _additional_results: dict[str, Any]

    done_: dict[str, bool]

    NULL_VALUE = _NULL_VALUE

    def __init__(
        self,
        data_type: type[DataclassT],
        aggregations: Sequence[tuple[str, Callable[[list[IteratorResult]], Any]]]
        | Callable[[str, list[IteratorResult]], Any] = cf([]),
    ) -> None:
        self.data_type = data_type
        self.aggregations = aggregations

    def _iterate(
        self,
        iterable: Iterable[T],
        *,
        iteration_name: str = "__main__",
        iteration_context: dict[str, Any] | None = None,
    ) -> Iterator[tuple[T, DataclassT]]:
        """Iterate over the given iterable and yield the input and a new empty result object for each iteration.

        Parameters
        ----------
        iterable
            The iterable to iterate over.
            Note, that the iterable is expected to yield a tuple of the form `(unique_iteration_id, value)` for each
            iteration.
            The iteration id is used internally to keep track of what results belong to which iteration.
        iteration_name
            The name of the iteration.
            This is an advanced feature and should only be used if you want to have multiple nested iterations.
            See the iterator example for potential usecases.
        iteration_context
            This is any piece of information that you want to pass to all aggregation functions via the result object.

        Yields
        ------
        input, result_object
            The input and a new empty result object.
            The result object is a dataclass instance of the type defined in ``self.data_type``.
            All values of the result object are set to ``TypedIterator.NULL_VALUE`` by default.

            To add context to warnings and exceptions from the loop body, explicitly enter
            :meth:`warning_error_context` inside the loop. Context must not remain active across this generator's
            ``yield`` boundary.

        """
        if not is_dataclass(self.data_type):
            raise TypeError(f"Expected a dataclass as data_type, got {self.data_type}")

        if iteration_name == "__main__":
            # Reset all caches
            if hasattr(self, "_results"):
                del self._results
            if hasattr(self, "_additional_results"):
                del self._additional_results
            self.done_ = {}
            self._raw_results = []

        self.done_[iteration_name] = False
        data_type = self.data_type
        dc_fields = fields(data_type)
        null_val = self.NULL_VALUE
        null_init_dict = {f.name: null_val for f in dc_fields if f.init}
        use_default_empty = type(self)._get_new_empty_object is BaseTypedIterator._get_new_empty_object
        use_default_report = type(self)._report_new_result is BaseTypedIterator._report_new_result
        raw_results = self._raw_results
        previous_i = getattr(self, "_warning_error_context_i", _NO_PREVIOUS_ITERATION_INDEX)
        try:
            for i, d in enumerate(iterable):
                result_object = data_type(**null_init_dict) if use_default_empty else self._get_new_empty_object()
                result_tuple = TypedIteratorResultTuple(iteration_name, d, result_object, iteration_context or {})
                if use_default_report:
                    raw_results.append(result_tuple)
                else:
                    self._report_new_result(result_tuple)
                self._warning_error_context_i = i
                yield d, result_object
        finally:
            if previous_i is _NO_PREVIOUS_ITERATION_INDEX:
                if hasattr(self, "_warning_error_context_i"):
                    del self._warning_error_context_i
            else:
                self._warning_error_context_i = previous_i
        self.done_[iteration_name] = True

    def warning_error_context(
        self,
        name: str,
        context: dict[str, Any] | None = None,
        /,
        *,
        context_provider: Callable[[], Mapping[str, Any]] | None = None,
        record_only: bool = False,
    ) -> WarningErrorContext:
        """Create explicit warning/error context for an iteration body.

        This convenience method has the same interface as
        :func:`~tpcp.misc.warning_error_context` and adds the current zero-based
        iteration index as ``i``. It deliberately does not infer any other context
        from the iterator or its current item. Enter the returned context manager
        inside the iteration body and pass all other relevant context explicitly.
        """
        context = {} if context is None else context
        if "i" in context:
            raise ValueError("The context key 'i' is reserved by TypedIterator.")
        try:
            i = self._warning_error_context_i
        except AttributeError as exc:
            raise RuntimeError(
                "warning_error_context must be called inside an active TypedIterator loop body."
            ) from exc
        return _warning_error_context(
            name,
            {"i": i, **context},
            context_provider=context_provider,
            record_only=record_only,
        )

    def _get_new_empty_object(self) -> DataclassT:
        init_dict = {k.name: self.NULL_VALUE for k in fields(self.data_type)}
        return self.data_type(**init_dict)

    def _report_new_result(self, r: TypedIteratorResultTuple[InputTypeT, DataclassT]) -> None:
        self._raw_results.append(r)

    @property
    def raw_results_(self) -> list[IteratorResult]:
        if "__main__" not in self.done_:
            raise ValueError(
                "The iterator has not been started yet. No results are available. Call the iterate method first."
            )
        if not self.done_["__main__"]:
            warnings.warn("The iterator is not done yet. The results might not be complete.", stacklevel=1)

        return self._raw_results

    def _agg_result(self, raw_results: list[IteratorResult]) -> tuple[dict[str, Any], dict[str, Any]]:
        aggregation_spec = self.aggregations
        result_fields = fields(self.data_type)
        if callable(aggregation_spec):
            return {field.name: aggregation_spec(field.name, raw_results) for field in result_fields}, {}

        aggregations = dict(aggregation_spec)
        agg_results = {}
        for field in result_fields:
            name = field.name
            if name in aggregations:
                values = aggregations.pop(name)(raw_results)
            else:
                values = [getattr(row.result, name) for row in raw_results]
            agg_results[name] = values
        additional_aggregations = {name: agg(raw_results) for name, agg in aggregations.items()}
        return agg_results, additional_aggregations

    def _cache_agg(self) -> None:
        agg_results, additional_aggregations = self._agg_result(self.raw_results_)
        self._results = self.data_type(**agg_results)
        self._additional_results = additional_aggregations

    @property
    def results_(self) -> DataclassT:
        """The aggregated results.

        Note, that this returns an instance of the result object, even-though the datatypes of the attributes might be
        different depending on the aggregation function.
        We still decided it makes sense to return an instance of the result object, as it will allow to autocomplete
        the attributes, even-though the associated times might not be correct.
        """
        if not hasattr(self, "_results"):
            self._cache_agg()
        return self._results

    @property
    def additional_results_(self) -> dict[str, Any]:
        if not hasattr(self, "_additional_results"):
            self._cache_agg()
        return self._additional_results

    @classmethod
    def filter_iterator_results(
        cls,
        values: list[IteratorResult[Any, Any]],
        result_name: str,
        _null_value: _NotSet = _NULL_VALUE,
    ) -> list[IteratorResult[Any, Any]]:
        return [v._replace(result=r) for v in values if (r := getattr(v.result, result_name)) is not _null_value]


class TypedIterator(BaseTypedIterator[InputTypeT, DataclassT], Generic[InputTypeT, DataclassT]):
    """Helper to iterate over data and collect results.

    Parameters
    ----------
    data_type
        A dataclass that defines the result type you expect from each iteration.
    aggregations
        A sequence of ``(result_name, aggregation_function)`` pairs or a single callable.
        Each named function receives ``raw_results_`` and its return value is stored under the matching name in
        ``results_``. Fields without a named function collect their values into lists, including ``NULL_VALUE``
        entries. Names outside the result dataclass are available through ``additional_results_``.

        A single callable receives ``(field_name, raw_results_)`` once per dataclass field when the results are
        aggregated. Its return value is stored in the corresponding field of ``results_``. The callable receives
        the full list of raw result tuples, including rows with ``NULL_VALUE`` for the field, and
        ``additional_results_`` is empty.
    NULL_VALUE
        (Class attribute) The value that is used to initialize the result dataclass and will remain in the results, if
        no result was for a specific attribute in one or more iterations.
    IteratorResult
        (Class attribute) Type alias for the result-type of the iterator. ``raw_results_`` will be a list of these.
        Note, that when using this outside of the class, this type will be a generic without a type for the ``input``
        and ``result`` field.

    Attributes
    ----------
    results_
        The actual aggregated results.
        This is an instance of the provided custom result type (``data_type``).
        This makes it easy to access the individual result attributes.
        Each field holds its aggregated value or a list of values if it has no configured aggregation.
        The results can only be accessed once the iteration is done.
    additional_results_
        A dictionary with additional results that were created by aggregators with names not present in the result
        dataclass.
    raw_results_
        List of all results as ``TypedIteratorResultTuple`` instances.
        This is the input to the aggregation functions.
        An unset field on a ``result`` instance has the value ``NULL_VALUE``. Use ``value is TypedIterator.NULL_VALUE``
        to check for it or ``filter_iterator_results(raw_results_, field_name)`` to collect the set values
        for a field with their iteration metadata.
    done_
        A dictionary indicating of a specific iterator is done.
        This usually only has the key ``__main__`` for the main iteration triggered by ``iterate``.
        However, subclasses can define nested iterations with more complex logic.
        The value will be ``True`` if the respective iteration is done, ``False`` if it is currently running and
        missing if it was never started.
        If the main iterator is not done, but you try to access the results, an error will be raised.

    Examples
    --------
    Use a single callable to count the values set for each field.

    .. code-block:: python

        from dataclasses import dataclass

        from tpcp.misc import TypedIterator


        @dataclass
        class Result:
            value: int


        def count_values(field_name, raw_results):
            return len(TypedIterator.filter_iterator_results(raw_results, field_name))


        iterator = TypedIterator(Result, aggregations=count_values)
        for item, result in iterator.iterate([1, 2]):
            if item == 1:
                result.value = item

        assert iterator.results_.value == 1

    """

    def iterate(self, iterable: Iterable[T]) -> Iterator[tuple[T, DataclassT]]:
        """Iterate over the given iterable and yield the input and a new empty result object for each iteration.

        Parameters
        ----------
        iterable
            The iterable to iterate over.

        Yields
        ------
        input, result_object
            The input and a new empty result object.
            The result object is a dataclass instance of the type defined in ``self.data_type``.
            All values of the result object are set to ``TypedIterator.NULL_VALUE`` by default.

        """
        yield from self._iterate(iterable)
