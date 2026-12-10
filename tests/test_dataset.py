import doctest
from itertools import product
from operator import itemgetter
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold, KFold

from tpcp import BaseTpcpObject, Dataset
from tpcp.exceptions import ValidationError


def _create_valid_index(input_dict=None, columns_names=None):
    if input_dict is None:
        return pd.DataFrame(
            {
                "patients": [
                    "patient_1",
                    "patient_1",
                    "patient_1",
                    "patient_1",
                    "patient_2",
                    "patient_2",
                    "patient_3",
                    "patient_3",
                    "patient_3",
                    "patient_3",
                    "patient_3",
                    "patient_3",
                ],
                "tests": [
                    "test_1",
                    "test_1",
                    "test_2",
                    "test_2",
                    "test_1",
                    "test_1",
                    "test_1",
                    "test_1",
                    "test_2",
                    "test_2",
                    "test_3",
                    "test_3",
                ],
                "extra with space": ["0", "1", "0", "1", "0", "1", "0", "1", "0", "1", "0", "1"],
            }
        )

    output = {column_name: [] for column_name in columns_names}

    for key, value in input_dict.items():
        combinations = list(product(*([[key], *list(map(itemgetter(1), value.items()))])))

        for i in range(len(combinations[0])):
            for val in map(itemgetter(i), combinations):
                output[columns_names[i]].append(val)

    return pd.DataFrame(output)


def _create_random_bool_map(n, seed):
    np.random.seed(seed)
    return [x >= 0.5 for x in np.random.rand(n)]


class TestDataset:
    def test_supplied_index_matches_declared_group_label_fields(self):
        class RowLabel(NamedTuple):
            participant: str
            test: str

        class TypedDataset(Dataset[RowLabel]):
            pass

        dataset = TypedDataset(subset_index=pd.DataFrame({"test": ["a"], "participant": ["p1"]}))

        with pytest.raises(ValueError, match="must match the fields"):
            _ = dataset.index

        valid_dataset = TypedDataset(subset_index=pd.DataFrame({"participant": ["p1"], "test": ["a"]}))
        assert valid_dataset.group_label.participant == "p1"

    @pytest.mark.parametrize("dataset_type", [Dataset.as_dataclass(), Dataset.as_attrs()])
    def test_repr_of_generated_dataset_types(self, dataset_type):
        dataset = dataset_type(subset_index=pd.DataFrame({"item": ["hidden"]}))

        representation = repr(dataset)

        assert f"{dataset_type.__name__}()" in representation
        assert "item" in representation
        assert "hidden" in representation

    def test_repr_shows_grouped_index_table(self):
        index = pd.DataFrame({"patient": ["private_patient"] * 100, "trial": range(100)})
        dataset = Dataset(subset_index=index, groupby_cols="patient")

        representation = repr(dataset)

        assert "Dataset(groupby_cols='patient')" in representation
        assert "Index [1 groups/rows]" in representation
        assert "patient  trial" in representation
        assert "private_patient" in representation

    def test_repr_formats_parameters_like_other_objects_then_shows_index(self):
        class ConfiguredDataset(Dataset):
            def __init__(self, threshold=0.5, *, groupby_cols=None, subset_index=None):
                self.threshold = threshold
                super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

        dataset = ConfiguredDataset(
            threshold=0.7,
            subset_index=pd.DataFrame({"item": ["hidden"]}),
        )

        assert (
            repr(dataset) == "ConfiguredDataset(threshold=0.7)\n\nIndex [1 groups/rows]\n\n        item\n   0  hidden"
        )

    def test_repr_shows_nested_dataset_and_summarizes_data_parameters(self):
        class ComposedDataset(Dataset):
            def __init__(self, source, samples, *, groupby_cols=None, subset_index=None):
                self.source = source
                self.samples = samples
                super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

        source = Dataset(subset_index=pd.DataFrame({"item": ["hidden_index"]}))
        samples = pd.DataFrame({"signal": ["hidden_sample"] * 1000})
        dataset = ComposedDataset(source, samples, subset_index=pd.DataFrame({"item": ["outer_index"]}))

        representation = repr(dataset)

        assert "ComposedDataset(" in representation
        assert "source=Dataset()" in representation
        assert "samples=DataFrame(shape=(1000, 1), columns=['signal'])" in representation
        assert representation.endswith("   0  outer_index")
        assert "hidden_index" in representation
        assert "hidden_sample" not in representation
        assert "outer_index" in representation

    def test_repr_puts_simple_custom_parameters_before_nested_ones(self):
        class ComposedDataset(Dataset):
            def __init__(self, source, threshold, *, groupby_cols=None, subset_index=None):
                self.source = source
                self.threshold = threshold
                super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

        dataset = ComposedDataset(
            Dataset(subset_index=pd.DataFrame({"item": [1]})),
            0.5,
            subset_index=pd.DataFrame({"item": [1]}),
        )

        representation = repr(dataset)

        assert representation.index("  threshold=0.5") < representation.index("  source=Dataset")

    def test_repr_omits_unchanged_custom_defaults(self):
        class LabeledDataset(Dataset):
            def __init__(self, label="all", *, groupby_cols=None, subset_index=None):
                self.label = label
                super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

            def create_index(self):
                return pd.DataFrame({"item": [1]})

        assert "label=" not in repr(LabeledDataset())
        assert "label='chosen'" in repr(LabeledDataset(label="chosen"))

    def test_repr_summarizes_dataframes_inside_collection_parameters(self):
        class CollectionDataset(Dataset):
            def __init__(self, sources, *, groupby_cols=None, subset_index=None):
                self.sources = sources
                super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

        dataset = CollectionDataset(
            [pd.DataFrame({"signal": ["hidden_signal"] * 100})],
            subset_index=pd.DataFrame({"item": [1]}),
        )

        representation = repr(dataset)

        assert "sources=list[1]" in representation
        assert "DataFrame(shape=(100, 1), columns=['signal'])" in representation
        assert "hidden_signal" not in representation

    def test_repr_bounds_series_names(self):
        class SeriesDataset(Dataset):
            def __init__(self, samples, *, groupby_cols=None, subset_index=None):
                self.samples = samples
                super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

        long_name = "sensitive_" * 100
        dataset = SeriesDataset(
            pd.Series([1], name=long_name),
            subset_index=pd.DataFrame({"item": [1]}),
        )

        representation = repr(dataset)

        assert "samples=Series(shape=(1,), name=" in representation
        assert long_name not in representation
        assert max(map(len, representation.splitlines())) <= 88

    def test_repr_shows_nested_tpcp_object_structure(self):
        class Source(BaseTpcpObject):
            def __init__(self, table):
                self.table = table

        class SourceDataset(Dataset):
            def __init__(self, source, *, groupby_cols=None, subset_index=None):
                self.source = source
                super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

        dataset = SourceDataset(
            Source(pd.DataFrame({"signal": ["hidden_signal"] * 100})),
            subset_index=pd.DataFrame({"item": [1]}),
        )

        representation = repr(dataset)

        assert "source=Source(\n    table=DataFrame(shape=(100, 1), columns=['signal'])" in representation
        assert "hidden_signal" not in representation

    def test_grouping_materialized_during_index_creation_applies_immediately(self):
        class LazyGroupedDataset(Dataset):
            def create_index(self) -> pd.DataFrame:
                self.groupby_cols = "patient"
                return pd.DataFrame(
                    {
                        "patient": ["patient_1", "patient_1", "patient_2"],
                        "recording": ["recording_1", "recording_2", "recording_1"],
                    }
                )

        dataset = LazyGroupedDataset()

        assert dataset.groupby_cols is None
        assert len(dataset) == 2
        assert dataset.groupby_cols == "patient"
        assert len(dataset) == 2

    @pytest.mark.parametrize(
        ("groupby", "length"),
        [
            ("patients", 3),
            (["patients"], 3),
            (["patients", "tests"], 6),
            (["patients", "tests", "extra with space"], 12),
            (["extra with space", "patients", "tests"], 12),
            ("extra with space", 2),
            (None, 12),
        ],
    )
    def test_groupby(self, groupby, length):
        ds = Dataset(subset_index=_create_valid_index())
        grouped = ds.groupby(groupby)

        assert id(grouped) != id(ds)
        assert grouped.groupby_cols == groupby
        assert grouped.shape[0] == length

        if isinstance(groupby, list):
            index_level = len(groupby)
        elif groupby is None:
            index_level = len(grouped.index.columns)
        else:
            index_level = 1
        assert grouped.grouped_index.index.nlevels == index_level
        assert len(grouped.group_labels) == length
        assert len(grouped.group_labels[0]) == index_level

    def test_groupby_error(self):
        ds = Dataset(subset_index=_create_valid_index())
        with pytest.raises(KeyError, match="You can only groupby columns that are part of the index columns"):
            ds.groupby("invalid_column_name")

    @pytest.mark.parametrize(
        ("index", "bool_map", "kwargs", "what_to_expect", "expect_error"),
        [
            (
                None,
                None,
                None,
                "At least one of `group_labels`, `selected_keys`, `index`, `bool_map` or kwarg must not be None!",
                ValueError,
            ),
            (
                _create_valid_index(),
                _create_random_bool_map(12, 432),
                None,
                "Only one of `group_labels`, `selected_keys`, `index`, `bool_map` or kwarg can be set!",
                ValueError,
            ),
        ],
    )
    def test_get_subset_generic_errors(self, index, bool_map, kwargs, what_to_expect, expect_error):
        df = Dataset(subset_index=_create_valid_index())
        kwargs = kwargs or {}

        with pytest.raises(expect_error, match=what_to_expect):
            df.get_subset(index=index, bool_map=bool_map, **kwargs)

    @pytest.mark.parametrize(
        ("index", "what_to_expect"),
        [
            (
                _create_valid_index(
                    {"patient_1": {"a": ["test_1", "test_2"], "b": ["0", "1"]}},
                    columns_names=["patients", "tests", "extra with space"],
                ),
                _create_valid_index(
                    {"patient_1": {"a": ["test_1", "test_2"], "b": ["0", "1"]}},
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
        ],
    )
    def test_get_subset_index_valid_input(self, index, what_to_expect):
        pd.testing.assert_frame_equal(
            left=what_to_expect, right=Dataset(subset_index=_create_valid_index()).get_subset(index=index).index
        )

    @pytest.mark.parametrize(
        ("group_labels", "what_to_expect"),
        [
            (
                [("patient_1", "test_2", "0")],
                _create_valid_index(
                    {"patient_1": {"a": ["test_2"], "b": ["0"]}},
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
            (
                [("patient_1", "test_2", "0"), ("patient_1", "test_2", "1")],
                _create_valid_index(
                    {"patient_1": {"a": ["test_2"], "b": ["0", "1"]}},
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
        ],
    )
    def test_get_subset_groups_valid_input(self, group_labels, what_to_expect):
        pd.testing.assert_frame_equal(
            left=what_to_expect,
            right=Dataset(subset_index=_create_valid_index()).get_subset(group_labels=group_labels).index,
        )

    @pytest.mark.parametrize("labels", [["alice"], [42], [("alice", "extra")]])
    def test_get_subset_group_labels_require_tuples_of_grouping_arity(self, labels):
        dataset = Dataset(subset_index=pd.DataFrame({"participant": ["alice", "a"]}))
        with pytest.raises(ValueError, match="group_labels.*tuple"):
            dataset.get_subset(group_labels=labels)

    def test_get_subset_group_labels_accept_namedtuples_and_empty_list(self):
        dataset = Dataset(subset_index=pd.DataFrame({"participant": ["alice", "a"]}))
        assert dataset.get_subset(group_labels=[dataset.group_labels[0]]).index["participant"].tolist() == ["alice"]
        assert dataset.get_subset(group_labels=[]).index.empty

    def test_get_subset_group_label_arity_uses_effective_grouping(self):
        dataset = Dataset(subset_index=_create_valid_index()).groupby(["patients", "tests"])
        with pytest.raises(ValueError, match="2 entries"):
            dataset.get_subset(group_labels=[("patient_1",)])
        with pytest.raises(ValueError, match="2 entries"):
            dataset.get_subset(group_labels=[("patient_1", "test_1", "0")])

    def test_equals(self):
        ds = Dataset(subset_index=_create_valid_index())
        ds2 = Dataset(subset_index=_create_valid_index())
        assert ds == ds2
        assert ds == ds
        assert ds != Dataset(subset_index=_create_valid_index(), groupby_cols="patients")
        # But only prams are considered
        ds2.random_params = 2
        assert ds == ds2

    @pytest.mark.parametrize(
        ("group_labels", "what_to_expect"),
        [
            (
                [("patient_1", "test_2")],
                _create_valid_index(
                    {"patient_1": {"a": ["test_2"], "b": ["0", "1"]}},
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
            (
                [("patient_1", "test_1"), ("patient_1", "test_2")],
                _create_valid_index(
                    {"patient_1": {"a": ["test_1", "test_2"], "b": ["0", "1"]}},
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
        ],
    )
    def test_get_subset_groups_valid_input_grouped(self, group_labels, what_to_expect):
        pd.testing.assert_frame_equal(
            left=what_to_expect,
            right=Dataset(subset_index=_create_valid_index())
            .groupby(["patients", "tests"])
            .get_subset(group_labels=group_labels)
            .index,
        )

    @pytest.mark.parametrize(
        ("index", "what_to_expect"),
        [
            (
                pd.DataFrame(),
                "Provided index is not formatted correctly",
            ),
        ],
    )
    def test_get_subset_index_error_input(self, index, what_to_expect):
        with pytest.raises(ValueError, match=what_to_expect):
            Dataset(subset_index=_create_valid_index()).get_subset(index=index)

    @pytest.mark.parametrize(
        ("bool_map", "what_to_expect"),
        [
            (
                _create_random_bool_map(12, 68752868),
                _create_valid_index()[_create_random_bool_map(12, 68752868)].reset_index(drop=True),
            ),
        ],
    )
    def test_get_subset_bool_map_valid_input(self, bool_map, what_to_expect):
        pd.testing.assert_frame_equal(
            left=what_to_expect, right=Dataset(subset_index=_create_valid_index()).get_subset(bool_map=bool_map).index
        )

    @pytest.mark.parametrize(
        ("bool_map", "what_to_expect"),
        [
            (
                _create_random_bool_map(12, 68752868)[:-1],
                "Parameter bool_map must have length",
            ),
        ],
    )
    def test_get_subset_bool_map_error_input(self, bool_map, what_to_expect):
        with pytest.raises(ValueError, match=what_to_expect):
            Dataset(subset_index=_create_valid_index()).get_subset(bool_map=bool_map)

    @pytest.mark.parametrize(
        ("kwargs", "what_to_expect"),
        [
            (
                {"patients": ["patient_1", "patient_3"], "tests": ["test_2", "test_3"], "extra with space": ["0"]},
                _create_valid_index(
                    {
                        "patient_1": {"a": ["test_2"], "b": ["0"]},
                        "patient_3": {"a": ["test_2", "test_3"], "b": ["0"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
        ],
    )
    def test_get_subset_kwargs_valid_input(self, kwargs, what_to_expect):
        pd.testing.assert_frame_equal(
            left=what_to_expect, right=Dataset(subset_index=_create_valid_index()).get_subset(**kwargs).index
        )

    @pytest.mark.parametrize(
        ("kwargs", "what_to_expect"),
        [
            (
                {"wrong": ["patient_1", "patient_3"], "tests": ["test_2", "test_3"], "extra with space": ["0"]},
                "Can not filter by key `wrong`!",
            ),
        ],
    )
    def test_get_subset_kwargs_error_input(self, kwargs, what_to_expect):
        with pytest.raises(KeyError, match=what_to_expect):
            Dataset(subset_index=_create_valid_index()).get_subset(**kwargs)

    @pytest.mark.parametrize(
        ("subscript", "groupby", "what_to_expect"),
        [
            (
                0,
                ["patients", "tests", "extra with space"],
                _create_valid_index(
                    {
                        "patient_1": {"a": ["test_1"], "b": ["0"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
            (
                [0, 1],
                "patients",
                _create_valid_index(
                    {
                        "patient_1": {"a": ["test_1", "test_2"], "b": ["0", "1"]},
                        "patient_2": {"a": ["test_1"], "b": ["0", "1"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
            (
                [0, 4],
                ["patients", "tests"],
                _create_valid_index(
                    {
                        "patient_1": {"a": ["test_1"], "b": ["0", "1"]},
                        "patient_3": {"a": ["test_2"], "b": ["0", "1"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
        ],
    )
    def test_getitem_valid_input(self, subscript, groupby, what_to_expect):
        pd.testing.assert_frame_equal(
            left=what_to_expect,
            right=Dataset(subset_index=_create_valid_index(), groupby_cols=groupby)[subscript].index,
        )

    @pytest.mark.parametrize(
        ("subscript", "select_lvl", "what_to_expect"),
        [
            (
                4,
                "patients",
                "out of bounds",
            ),
            (
                [0, 1, 4],
                "patients",
                "out of bounds",
            ),
        ],
    )
    def test_getitem_error_input(self, subscript, select_lvl, what_to_expect):
        with pytest.raises(IndexError, match=what_to_expect):
            _ = Dataset(subset_index=_create_valid_index(), groupby_cols=select_lvl)[subscript]

    @pytest.mark.parametrize(
        "groupby_level", [["patients"], ["patients", "tests"], ["patients", "tests", "extra with space"]]
    )
    @pytest.mark.parametrize(
        ("index", "is_single_level"),
        [
            (
                _create_valid_index(
                    {
                        "patient_2": {"a": ["test_1"], "b": ["0", "1"]},
                        "patient_3": {"a": ["test_1", "test_2", "test_3"], "b": ["0", "1"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
                [],
            ),
            (
                _create_valid_index(
                    {
                        "patient_3": {"a": ["test_1", "test_2", "test_3"], "b": ["0", "1"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
                [["patients"]],
            ),
            (
                _create_valid_index(
                    {
                        "patient_3": {"a": ["test_1"], "b": ["0", "1"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
                [["patients"], ["patients", "tests"]],
            ),
            (
                _create_valid_index(
                    {
                        "patient_3": {"a": ["test_1"], "b": ["1"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
                [["patients"], ["patients", "tests"], ["patients", "tests", "extra with space"], None],
            ),
        ],
    )
    def test_is_single(self, index, is_single_level, groupby_level):
        ds = Dataset(subset_index=index, groupby_cols=groupby_level)
        for gr in ["patients"], ["patients", "tests"], ["patients", "tests", "extra with space"], None:
            if gr in is_single_level:
                assert ds.is_single(gr) is True
                # Check that no error is raised
                ds.assert_is_single(gr, "test")

            else:
                assert ds.is_single(gr) is False
                with pytest.raises(ValueError):
                    ds.assert_is_single(gr, "test")
            if len(ds) == 1:
                assert ds.is_single_group() is True
                ds.assert_is_single_group("test")
            else:
                assert ds.is_single_group() is False
                with pytest.raises(ValueError):
                    ds.assert_is_single_group("test")

    def test_assert_is_single_error(self):
        index = _create_valid_index(
            {
                "patient_2": {"a": ["test_1"], "b": ["0", "1"]},
                "patient_3": {"a": ["test_1", "test_2", "test_3"], "b": ["0", "1"]},
            },
            columns_names=["patients", "tests", "extra with space"],
        )
        ds = Dataset(subset_index=index)
        with pytest.raises(ValueError) as e:
            ds.assert_is_single(None, "test_name")

        assert "test_name" in str(e)

    def test_create_index_call(self):
        with pytest.raises(NotImplementedError):
            _ = Dataset().index

    @pytest.mark.parametrize(
        ("n_splits", "groupby", "what_to_expect"),
        [
            (
                5,
                ["patients", "tests"],
                (
                    _create_valid_index(
                        {
                            "patient_2": {"a": ["test_1"], "b": ["0", "1"]},
                            "patient_3": {"a": ["test_1", "test_2", "test_3"], "b": ["0", "1"]},
                        },
                        columns_names=["patients", "tests", "extra with space"],
                    ),
                    _create_valid_index(
                        {
                            "patient_1": {"a": ["test_1", "test_2"], "b": ["0", "1"]},
                        },
                        columns_names=["patients", "tests", "extra with space"],
                    ),
                ),
            ),
        ],
    )
    def test_dataset_with_kfold_valid_input(self, n_splits, groupby, what_to_expect):
        df = Dataset(subset_index=_create_valid_index(), groupby_cols=groupby)
        train, test = next(KFold(n_splits=n_splits).split(df))
        pd.testing.assert_frame_equal(left=what_to_expect[0], right=df[train].index)
        pd.testing.assert_frame_equal(left=what_to_expect[1], right=df[test].index)

    @pytest.mark.parametrize(
        ("n_splits", "select_lvl", "what_to_expect"),
        [
            (13, "extra with space", "Cannot have number of splits"),
        ],
    )
    def test_dataset_with_kfold_error_input(self, n_splits, select_lvl, what_to_expect):
        with pytest.raises(ValueError, match=what_to_expect):
            next(KFold(n_splits=n_splits).split(Dataset(subset_index=_create_valid_index(), groupby_cols=select_lvl)))

    @pytest.mark.parametrize(
        ("select_lvl", "what_to_expect"),
        [
            (
                "patients",
                _create_valid_index(
                    {
                        "patient_1": {"a": ["test_1", "test_2"], "b": ["0", "1"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
            (
                ["patients", "tests"],
                _create_valid_index(
                    {
                        "patient_1": {"a": ["test_1"], "b": ["0", "1"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
            (
                ["patients", "tests", "extra with space"],
                _create_valid_index(
                    {
                        "patient_1": {"a": ["test_1"], "b": ["0"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
        ],
    )
    def test_iter(self, select_lvl, what_to_expect):
        pd.testing.assert_frame_equal(
            left=what_to_expect,
            right=next(Dataset(subset_index=_create_valid_index(), groupby_cols=select_lvl).__iter__()).index,
        )

    @pytest.mark.parametrize(
        ("level", "what_to_expect"),
        [
            (
                "extra with space",
                _create_valid_index(
                    {
                        "patient_1": {"a": ["test_1", "test_2"], "b": ["0"]},
                        "patient_2": {"a": ["test_1"], "b": ["0"]},
                        "patient_3": {"a": ["test_1", "test_2", "test_3"], "b": ["0"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
            (
                "tests",
                _create_valid_index(
                    {
                        "patient_1": {"a": ["test_1"], "b": ["0", "1"]},
                        "patient_2": {"a": ["test_1"], "b": ["0", "1"]},
                        "patient_3": {"a": ["test_1"], "b": ["0", "1"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
            (
                "patients",
                _create_valid_index(
                    {
                        "patient_1": {"a": ["test_1", "test_2"], "b": ["0", "1"]},
                    },
                    columns_names=["patients", "tests", "extra with space"],
                ),
            ),
        ],
    )
    def test_iter_level_valid_input(self, level, what_to_expect):
        # Create the generator
        values = list(Dataset(subset_index=_create_valid_index()).iter_level(level=level))
        pd.testing.assert_frame_equal(left=what_to_expect, right=values[0].index)

    def test_error_non_deterministic_create_index(self):
        class TestDataset(Dataset):
            def create_index(self):
                # Return a non-deterministic index
                return pd.DataFrame(np.random.rand(10, 3), columns=["a", "b", "c"])

        with pytest.raises(RuntimeError):
            _ = TestDataset().index

    @pytest.mark.parametrize(
        ("column_names"),
        [["else", "b", "c"], ["a", "has space", "c"], ["a", "b", "has-special-char"], ["a", "b", "1number_first"]],
    )
    def test_warning_index_no_valid_attribute(self, column_names):
        class TestDataset(Dataset):
            def create_index(self):
                # Return index with some invalid column names
                return pd.DataFrame(np.zeros((10, 3)), columns=column_names)

        with pytest.warns(RuntimeWarning):
            _ = TestDataset().index

    @pytest.mark.parametrize(
        ("level", "what_to_expect"),
        [
            (
                "wrong",
                "`level` must be one of",
            ),
        ],
    )
    def test_iter_level_error_input(self, level, what_to_expect):
        with pytest.raises(ValueError, match=what_to_expect):
            next(Dataset(subset_index=_create_valid_index()).iter_level(level=level))

    @pytest.mark.parametrize(
        ("groupby", "groupby_labels", "unique"),
        [
            (None, "patients", 3),
            (None, ["patients"], 3),
            (None, ["patients", "extra with space"], 6),
            (["patients", "tests"], ["patients"], 3),
        ],
    )
    def test_create_string_group_labels(self, groupby, groupby_labels, unique):
        ds = Dataset(subset_index=_create_valid_index(), groupby_cols=groupby)
        labels = ds.create_string_group_labels(groupby_labels)

        assert len(labels) == len(ds)
        assert len(set(labels)) == unique

    def test_create_string_group_labels_error_groupby(self):
        ds = Dataset(subset_index=_create_valid_index(), groupby_cols="patients")
        with pytest.raises(KeyError, match="When using `create_string_group_labels` with a grouped dataset"):
            ds.create_string_group_labels("recording")

    def test_create_string_group_labels_error_not_in_index(self):
        ds = Dataset(subset_index=_create_valid_index())
        with pytest.raises(KeyError, match="The selected label columns"):
            ds.create_string_group_labels("something_wrong")

    @pytest.mark.parametrize("groupby", ["patients", "tests", ["patients", "tests"], None])
    def test_group_label(self, groupby):
        ds = Dataset(subset_index=_create_valid_index(), groupby_cols=groupby)
        group = ds[0].group_label
        assert group == ds.group_labels[0]
        if groupby is None:
            assert group == tuple(ds.index.iloc[0])
        else:
            groupby = groupby if isinstance(groupby, list) else [groupby]
            assert group._fields == tuple(groupby)
            assert group == tuple(ds.index.iloc[0][groupby])

    def test_group_label_with_invalid_col_name(self):
        ds = Dataset(subset_index=_create_valid_index())
        group = ds[0].group_label

        # the named tuple will rename columns that are invalid, therefore instead of `extra with spaces`,
        # it should be `_2`
        assert group._fields == ("patients", "tests", "_2")

    def test_group_label_only_for_single_group(self):
        ds = Dataset(subset_index=_create_valid_index())

        with pytest.raises(ValueError, match="only a single group left"):
            _ = ds.group_label

    @pytest.mark.parametrize(
        ("groupby_cols", "expected_length", "expected_labels"),
        [
            (
                None,
                12,
                [
                    ("patient_1", "test_1", "0"),
                    ("patient_1", "test_1", "1"),
                    ("patient_1", "test_2", "0"),
                    ("patient_1", "test_2", "1"),
                    ("patient_2", "test_1", "0"),
                    ("patient_2", "test_1", "1"),
                    ("patient_3", "test_1", "0"),
                    ("patient_3", "test_1", "1"),
                    ("patient_3", "test_2", "0"),
                    ("patient_3", "test_2", "1"),
                    ("patient_3", "test_3", "0"),
                    ("patient_3", "test_3", "1"),
                ],
            ),
            ("patients", 3, [("patient_1",), ("patient_2",), ("patient_3",)]),
            ("tests", 3, [("test_1",), ("test_2",), ("test_3",)]),
            (
                ["patients", "tests"],
                6,
                [
                    ("patient_1", "test_1"),
                    ("patient_1", "test_2"),
                    ("patient_2", "test_1"),
                    ("patient_3", "test_1"),
                    ("patient_3", "test_2"),
                    ("patient_3", "test_3"),
                ],
            ),
            (
                ["tests", "patients"],
                6,
                [
                    ("test_1", "patient_1"),
                    ("test_2", "patient_1"),
                    ("test_1", "patient_2"),
                    ("test_1", "patient_3"),
                    ("test_2", "patient_3"),
                    ("test_3", "patient_3"),
                ],
            ),
        ],
    )
    def test_group_labels(self, groupby_cols, expected_length, expected_labels):
        ds = Dataset(subset_index=_create_valid_index(), groupby_cols=groupby_cols)
        labels = ds.group_labels
        assert len(labels) == expected_length
        assert (np.array(labels) == np.array(expected_labels)).all()

    @pytest.mark.parametrize(
        "groupby_cols",
        [
            None,
            "patients",
            "tests",
            ["patients", "tests"],
            ["tests", "patients"],
        ],
    )
    def test_index_as_tuples(self, groupby_cols):
        expected_labels = [
            ("patient_1", "test_1", "0"),
            ("patient_1", "test_1", "1"),
            ("patient_1", "test_2", "0"),
            ("patient_1", "test_2", "1"),
            ("patient_2", "test_1", "0"),
            ("patient_2", "test_1", "1"),
            ("patient_3", "test_1", "0"),
            ("patient_3", "test_1", "1"),
            ("patient_3", "test_2", "0"),
            ("patient_3", "test_2", "1"),
            ("patient_3", "test_3", "0"),
            ("patient_3", "test_3", "1"),
        ]
        expected_length = 12
        ds = Dataset(subset_index=_create_valid_index(), groupby_cols=groupby_cols)
        labels = ds.index_as_tuples()
        assert len(labels) == expected_length
        assert (np.array(labels) == np.array(expected_labels)).all()

    def test_doctest(self):
        from tpcp import _dataset

        doctest_results = doctest.testmod(m=_dataset)
        assert doctest_results.failed == 0

    def test_subclass_with_wrong_implementation_raises(self):
        class TestDataset(Dataset):
            # This init does not implement `groupby_cols` and `create_index`
            def __init__(self, a):
                self.a = a

            def create_index(self):
                return pd.DataFrame(np.random.rand(10, 3), columns=["a", "b", "c"])

        with pytest.raises(ValidationError):
            _ = TestDataset(1).index


class TestGroupLabelsKFold:
    def test_simple_group_labels(self):
        index = _create_valid_index(
            {
                "patient_1": {"a": ["test_1"], "b": ["0", "1", "3", "4"]},
                "patient_3": {"a": ["test_2"], "b": ["0", "1", "3", "4"]},
            },
            columns_names=["patients", "tests", "extra with space"],
        )
        # We sample the index to make sure the split can not be simple be performed by taking the first k
        ds = Dataset(subset_index=index.sample(frac=1))

        group_labels = ds.create_string_group_labels(["patients", "tests"])

        kfold = GroupKFold(n_splits=2)
        splits = kfold.split(
            X=ds,
            y=None,
            groups=group_labels,
        )

        assert len(list(splits)) == 2

        for split in splits:
            train, test = split
            # With the grouping we should have two splits that should always be uniform in their group.
            assert ds[train].is_single(["patients", "tests"])
            assert ds[test].is_single(["patients", "tests"])


class DummyExampleDataset(Dataset):
    def create_index(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "A": [1, 2, 3],
                "B": [4, 5, 6],
            }
        )


class TestIdentifyUnchanged:
    def test_unchanged_label_survives_clone(self):
        ds = DummyExampleDataset()

        assert ds.index_is_unchanged is True

        ds_clone = ds.clone()

        assert ds_clone.index_is_unchanged is True

    def test_label_survives_grouping(self):
        ds = DummyExampleDataset()

        assert ds.index_is_unchanged is True

        assert ds.groupby("A").index_is_unchanged is True

    def test_label_detects_subset(self):
        ds = DummyExampleDataset()

        assert ds.index_is_unchanged is True

        assert ds[0].index_is_unchanged is False
        assert ds.get_subset(A=1).index_is_unchanged is False
        assert ds.get_subset(index=ds.index.iloc[:-1]).index_is_unchanged is False


def test_dataset_handles_nans_duplicates_and_negative_indexing():
    df_with_nan = pd.DataFrame({"g": ["a", "a", np.nan, np.nan, "b"], "v": [1, 2, 3, 4, 5]})
    ds = Dataset(subset_index=df_with_nan, groupby_cols="g")
    assert len(ds) == 3
    assert len(ds.group_labels) == 3
    assert len(list(ds)) == 3
    assert ds[-1].group_label == ("b",)
    assert len(ds[1:3]) == 2
    assert len(ds[np.array([True, False, True])]) == 2

    df_dups = pd.DataFrame({"a": ["x", "x", "y"], "b": [1, 1, 2]})
    ds_dups = Dataset(subset_index=df_dups)
    assert len(ds_dups) == 2
    assert len(list(ds_dups)) == 2
    assert len(ds_dups[0].index) == 2

    # Native Python int scalars in group_label (JSON-serializable)
    assert type(ds_dups[0].group_label.b) is int
    assert type(ds_dups.group_labels[0].b) is int

    # Nullable StringDtype with pd.NA must not fail boolean checks in is_single
    df_nullable_str = pd.DataFrame({"g": pd.Series(["a", pd.NA], dtype="string"), "v": [1, 2]})
    ds_nullable = Dataset(subset_index=df_nullable_str, groupby_cols="g")
    assert ds_nullable.is_single("g") is False
    assert ds_nullable.is_single_group() is False

    # Object-dtype distinct missing sentinels [None, np.nan] must match len(ds) / pandas groupby semantics
    df_mixed_na = pd.DataFrame({"g": pd.Series([None, np.nan], dtype=object), "v": [1, 2]})
    ds_mixed_na = Dataset(subset_index=df_mixed_na, groupby_cols="g")
    assert ds_mixed_na.is_single("g") == (len(ds_mixed_na) == 1)
    assert ds_mixed_na.is_single_group() == (len(ds_mixed_na) == 1)

    # Datetime64 / timedelta64 grouping columns preserve pandas Timestamp/Timedelta labels on round-trip
    df_dt = pd.DataFrame(
        {
            "ts": pd.date_range("2025-01-01", periods=3, freq="D"),
            "td": pd.timedelta_range("1D", periods=3, freq="D"),
        }
    )
    ds_dt = Dataset(subset_index=df_dt, groupby_cols="ts")
    assert isinstance(ds_dt.group_labels[0].ts, pd.Timestamp)
    assert ds_dt[0].group_label == ds_dt.group_labels[0]
    assert len(ds_dt.get_subset(group_labels=[ds_dt[0].group_label])) == 1
    assert isinstance(ds_dt.index_as_tuples()[0].ts, pd.Timestamp)
    assert isinstance(ds_dt.index_as_tuples()[0].td, pd.Timedelta)
