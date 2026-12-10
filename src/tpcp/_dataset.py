"""Base class for all datasets."""

from __future__ import annotations

import functools
import warnings
from collections import namedtuple
from keyword import iskeyword
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Self, TypeVar, cast, get_args, get_origin, overload

import numpy as np
import pandas as pd

from tpcp._base import (
    _IMMUTABLE_ATOMIC_TYPES,
    BaseTpcpObject,
    _get_param_names_tuple,
    _recursive_validate,
    clone,
    get_param_names,
)
from tpcp._hash import custom_hash
from tpcp.exceptions import ValidationError

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

DatasetT = TypeVar("DatasetT", bound="_Dataset")

GroupLabelT = TypeVar("GroupLabelT", bound=tuple[str, ...])


@functools.lru_cache(maxsize=256)
def _get_group_label_namedtuple_cls(name: str, columns: tuple[str, ...]) -> type[tuple[Any, ...]]:
    return namedtuple(name, columns, rename=True)


def _get_group_label_meta(cls: type[_Dataset]) -> tuple[Any, tuple[str, ...] | None, str]:
    """Return cached (group_label_type, label_fields, default_namedtuple_name) for a dataset class."""
    cached = cls.__dict__.get("__tpcp_group_label_type_cache__")
    if cached is not None:
        return cached
    group_label_type = None
    for base in cls.__mro__:
        for generic_base in getattr(base, "__orig_bases__", ()):
            origin = get_origin(generic_base)
            if isinstance(origin, type) and issubclass(origin, _Dataset) and (args := get_args(generic_base)):
                group_label_type = args[0]
                break
        if group_label_type is not None:
            break
    label_fields = getattr(group_label_type, "_fields", None)
    nt_name = group_label_type.__name__ if label_fields else cls.__name__ + "GroupLabel"
    result = (group_label_type, label_fields, nt_name)
    cls.__tpcp_group_label_type_cache__ = result
    return result


def _first_row_python_values(index: pd.DataFrame, cols: list[str]) -> tuple[Any, ...]:
    """Return row 0 values for ``cols`` as Python scalars (matching ``DataFrame.itertuples``)."""
    return tuple(v.item() if isinstance(v, np.generic) else v for v in (index[c].iloc[0] for c in cols))


def _validate_groupby_cols_in_index(index: pd.DataFrame, cols: list[str], raw_groupby_cols: Any) -> None:
    index_cols = index.columns
    for c in cols:
        if c not in index_cols:
            raise KeyError(
                f"You can only groupby columns that are part of the index columns ({list(index_cols)}) and not"
                f" {raw_groupby_cols}"
            )


def _get_col_lists_if_no_na(
    index: pd.DataFrame, cols: list[str], *, all_columns: bool = False
) -> list[list[Any]] | None:
    """Extract column values as Python lists if no grouping column contains NaN/NA."""
    if all_columns:
        arrays = list(index._iter_column_arrays())
    else:
        col_locs = [index.columns.get_loc(c) for c in cols]
        # Handle duplicate column names safely by falling back to pandas
        if any(not isinstance(loc, int) for loc in col_locs):
            return None
        arrays = [index._ixs(loc, axis=1)._values for loc in col_locs]
    col_lists: list[list[Any]] = []
    for arr in arrays:
        if type(arr) is np.ndarray and arr.dtype.kind in ("i", "u", "b", "U", "S"):
            col_lists.append(arr.tolist())
            continue
        if isinstance(arr, pd.arrays.StringArray) and hasattr(arr, "_ndarray"):
            lst = arr._ndarray.tolist()
            if all(type(v) is str for v in lst):
                col_lists.append(lst)
                continue
            return None
        if pd.isna(arr).any():
            return None
        col_lists.append(arr.tolist())
    return col_lists


def _compute_group_dict(
    index: pd.DataFrame, cols: list[str], *, all_columns: bool = False
) -> dict[tuple[Any, ...], list[int]] | None:
    """Group row positions by column tuple values in first-occurrence order.

    Returns None when any grouping column contains NaN/NA or unhashable values so callers can fall back to pandas.
    """
    col_lists = _get_col_lists_if_no_na(index, cols, all_columns=all_columns)
    if col_lists is None:
        return None
    try:
        groups: dict[tuple[Any, ...], list[int]] = {}
        if len(col_lists) == 1:
            for i, v in enumerate(col_lists[0]):
                key = (v,)
                pos = groups.get(key)
                if pos is None:
                    groups[key] = [i]
                else:
                    pos.append(i)
        else:
            for i, key in enumerate(zip(*col_lists, strict=True)):
                pos = groups.get(key)
                if pos is None:
                    groups[key] = [i]
                else:
                    pos.append(i)
    except TypeError:
        return None
    return groups


class _Dataset(BaseTpcpObject, Generic[GroupLabelT]):
    groupby_cols: list[str] | str | None
    subset_index: pd.DataFrame | None

    @property
    def index(self) -> pd.DataFrame:
        """Get index."""
        # Before we do anything, we manually trigger validation.
        # This is usually done by the `get_params` call, but for dataset classes there is a high chance that people
        # use the class without ever (explicitly or implicitly) calling `get_params`.
        cls = type(self)
        if not cls.__dict__.get("__tpcp_validated_hidden__", False):
            _recursive_validate(cls)

        subset_index = self.subset_index
        if subset_index is None:
            # Note, in the past we recreated the index whenever there was a call to `self.index` and there was no
            # subset index.
            # To avoid unnecessary overhead and potential edgecases where the index creation is not deterministic (
            # i.e. the data on disc changes between calls), we now only create the index once.
            # This still doesn't solve the issues of having a non-deterministic index creation (still bad!),
            # but the errors that you are running into are hopefully less obscure.
            subset_index = self._create_check_index()
            self.subset_index = subset_index

        _, label_fields, _ = _get_group_label_meta(cls)
        if label_fields is not None and label_fields != (index_cols := tuple(subset_index.columns)):
            raise ValueError(
                f"The columns of the index ({index_cols}) must match the fields (in order!) of the group label "
                f"named tuple ({label_fields}) provided as Generic to the dataset."
            )

        return subset_index

    @classmethod
    def __custom_tpcp_validation__(cls):
        """Run custom validation for dataset classes.

        We check that the subclass correctly implements `groupby_cols` and `subset_index`.
        """
        if cls is _Dataset or cls is Dataset:
            return
        super().__custom_tpcp_validation__()
        params = get_param_names(cls)
        if "groupby_cols" not in params or "subset_index" not in params:
            raise ValidationError(
                f"Dataset classes must implement `groupby_cols` and `subset_index` as parameters and forward them to "
                f"the `super().__init__` call.\n"
                f"{cls.__name__} does only implement the following parameters: {params}\n\n"
                "Add `groupby_cols: Optional[Union[List[str], str]] = None, subset_index: Optional[pd.DataFrame] = "
                "None` to the end of the input arguments in the `__init__` method and forward them to the "
                "`super().__init__` call."
            )

    @property
    def index_is_unchanged(self) -> bool:
        """Returns True if the index is the same as the one created by `create_index`.

        This can be used to check, if the index represents a subset or the actual full index.
        Note, that this is independent of the `groupby_cols` setting.


        .. note:: Under the hood this uses the attrs functionality of pandas to store a hash of the original index on
                  the dataframe.
                  If the index is modified or a new index is created, this property does either not exist anymore or the
                  content is modified.
        """
        index = self.index
        original_index_hash = index.attrs["__tpcp__index_is_unchanged"]
        copy_index = index.copy(deep=False)
        copy_index.attrs = {k: v for k, v in index.attrs.items() if k != "__tpcp__index_is_unchanged"}
        return custom_hash(copy_index) == original_index_hash

    def _create_check_index(self):
        """Check the index creation.

        We create the index twice to check if the index creation is deterministic.
        If not we raise an error.
        This is fundamentally important for datasets to be deterministic.
        While we can not catch all related issues (i.e. determinism across different machines), this should catch the
        most obvious ones.

        Furthermore, we check if all columns of the index are valid Python attribute names and throw a warning if not.

        In case, creating the index twice is too expensive, users can overwrite this method.
        But better to catch errors early.
        """
        index_1 = self.create_index()
        index_2 = self.create_index()
        if not index_1.equals(index_2):
            raise RuntimeError(
                "Index creation is not deterministic! "
                "This is a fundamental requirement for datasets to be deterministic otherwise you might run into all "
                "kinds of issues. "
                "Please check your implementation of the `create_index` method.\n\n"
                "Typically sources of non-determinism are:\n"
                " - Using `random` somewhere in the code\n"
                " - Storing (intermediate) data in non-sorted containers (e.g. `set`)\n"
                " - Relying on the ordering of files from the file system\n\n"
                "For the last to cases we recommend to sort the dataframe you return from `create_index` "
                "explicitly using `sort_values`."
            )

        invalid_elements = [
            s for s in index_1.columns if not isinstance(s, str) or not s.isidentifier() or iskeyword(s)
        ]
        if invalid_elements:
            warnings.warn(
                f"Some of your index columns are not valid Python attribute names: {invalid_elements}. "
                "This will cause issues when using further methods such as `get_subset`, `group_label`, "
                "`group_labels`, and `datapoint_label`.\n"
                "To be a valid Python attribute, you index column labels need to be a string that only consist of "
                "alphanumeric letters and underscores. "
                "Strings starting with a number, containing spaces or special characters are not allowed."
                "Furthermore, they must not shadow a built-in Python keyword.",
                RuntimeWarning,
                stacklevel=1,
            )

        # Attach a attribute to indicate that this is the original index.
        index_1.attrs = {**index_1.attrs, "__tpcp__index_is_unchanged": custom_hash(index_1)}

        return index_1

    @property
    def group_labels(self) -> list[GroupLabelT]:
        """Get all group labels of the dataset based on the set groupby level.

        This will return a list of named tuples.
        The tuples will contain only one entry if there is only one groupby level or index column.

        The elements of the named tuples will have the same names as the groupby columns and will be in the same order.

        Note, that if one of the groupby levels/index columns is not a valid Python attribute name (e.g. in contains
        spaces or starts with a number), the named tuple will not contain the correct column name!
        For more information see the documentation of the `rename` parameter of :func:`collections.namedtuple`.

        For some examples and additional explanation see this :ref:`example <custom_dataset_basics>`.
        """
        index = self.index
        all_columns = self.groupby_cols is None
        cols = index.columns.to_list() if all_columns else _ensure_is_list(self.groupby_cols)
        if not all_columns:
            _validate_groupby_cols_in_index(index, cols, self.groupby_cols)
        _, _, nd_tuple_name = _get_group_label_meta(type(self))
        n_rows = len(index)
        if n_rows == 0:
            return []
        nt_cls = _get_group_label_namedtuple_cls(nd_tuple_name, tuple(cols))
        if n_rows == 1:
            return [cast("GroupLabelT", nt_cls(*_first_row_python_values(index, cols)))]

        col_lists = _get_col_lists_if_no_na(index, cols, all_columns=all_columns)
        if col_lists is not None:
            try:
                if len(col_lists) == 1:
                    return [cast("GroupLabelT", nt_cls(v)) for v in dict.fromkeys(col_lists[0])]
                return [cast("GroupLabelT", nt_cls(*k)) for k in dict.fromkeys(zip(*col_lists, strict=True))]
            except TypeError:
                pass

        return list(self._get_unique_groups().to_frame().itertuples(index=False, name=nd_tuple_name))

    @property
    def groups(self) -> list[GroupLabelT]:
        """Get the current group labels. Deprecated, use `group_labels` instead."""
        warnings.warn(
            "The attribute `groups` is deprecated and will be removed in a future version. Use `group_labels` instead.",
            DeprecationWarning,
            stacklevel=1,
        )
        return self.group_labels

    @property
    def group_label(self) -> GroupLabelT:
        """Get the current group label.

        The group is defined by the current groupby settings.

        Note, this attribute can only be used, if there is just a single group.
        This will return a named tuple. The tuple will contain only one entry if there is only a single groupby column
        or column in the index.
        The elements of the named tuple will have the same names as the groupby columns and will be in the same order.
        """
        self.assert_is_single_group("group")
        index = self.index
        cols = index.columns.to_list() if self.groupby_cols is None else _ensure_is_list(self.groupby_cols)
        _, _, nd_tuple_name = _get_group_label_meta(type(self))
        nt_cls = _get_group_label_namedtuple_cls(nd_tuple_name, tuple(cols))
        return cast("GroupLabelT", nt_cls(*_first_row_python_values(index, cols)))

    @property
    def group(self) -> GroupLabelT:
        """Get the current group label. Deprecated, use `group_label` instead."""
        warnings.warn(
            "The attribute `group` is deprecated and will be removed in a future version. Use `group_label` instead.",
            DeprecationWarning,
            stacklevel=1,
        )
        return self.group_label

    def index_as_tuples(self) -> list[GroupLabelT]:
        """Get all datapoint labels of the dataset (i.e. a list of the rows of the index as named tuples)."""
        index = self.index
        group_label_type, label_fields, _ = _get_group_label_meta(type(self))
        col_lists = [arr.tolist() for arr in index._iter_column_arrays()]
        if label_fields:
            return list(map(group_label_type, *col_lists))
        nt_cls = _get_group_label_namedtuple_cls(type(self).__name__ + "GroupLabel", tuple(index.columns))
        return cast("list[GroupLabelT]", list(map(nt_cls, *col_lists)))

    def __len__(self) -> int:
        """Get the length of the dataset.

        This is equal to the number of rows in the index, if `self.groupby_cols=None`.
        Otherwise, it is equal to the number of unique groups.
        """
        index = self.index
        all_columns = self.groupby_cols is None
        cols = index.columns.to_list() if all_columns else _ensure_is_list(self.groupby_cols)
        if not all_columns:
            _validate_groupby_cols_in_index(index, cols, self.groupby_cols)
        n_rows = len(index)
        if n_rows <= 1:
            return n_rows
        if len(cols) == 1:
            return int(index[cols[0]].nunique(dropna=False))
        col_lists = _get_col_lists_if_no_na(index, cols, all_columns=all_columns)
        if col_lists is not None:
            try:
                return len(set(zip(*col_lists, strict=True)))
            except TypeError:
                pass
        return len(self._get_unique_groups())

    @property
    def shape(self) -> tuple[int]:
        """Get the shape of the dataset.

        This only reports a single dimension.
        This is equal to the number of rows in the index, if `self.groupby_cols=None`.
        Otherwise, it is equal to the number of unique groups.
        """
        return (len(self),)

    @property
    def grouped_index(self) -> pd.DataFrame:
        """Return the index with the `groupby` columns set as multiindex."""
        groupby_cols = self._get_groupby_columns()
        try:
            return self.index.set_index(groupby_cols, drop=False)
        except KeyError as e:
            raise KeyError(
                f"You can only groupby columns that are part of the index columns ({list(self.index.columns)}) and not"
                f" {self.groupby_cols}"
            ) from e

    def _get_groupby_columns(self) -> list[str]:
        """Get the groupby columns after materializing the dataset index."""
        # `create_index` may establish the grouping based on the materialized index.
        index = self.index
        if self.groupby_cols is None:
            return index.columns.to_list()
        return _ensure_is_list(self.groupby_cols)

    def _get_group_label_type(self):
        """Find the concrete group-label type in the dataset inheritance hierarchy."""
        return _get_group_label_meta(type(self))[0]

    def _get_unique_groups(self) -> pd.MultiIndex | pd.Index:
        return self.grouped_index.index.unique()

    def _clone_with_overrides(self, **overrides: Any) -> Self:
        """Clone dataset parameters while directly substituting overridden fields (e.g., ``subset_index``)."""
        cls = type(self)
        if (
            cls.clone is not BaseTpcpObject.clone
            or cls.set_params is not BaseTpcpObject.set_params
            or cls.get_params is not BaseTpcpObject.get_params
        ):
            return self.clone().set_params(**overrides)

        if not cls.__dict__.get("__tpcp_validated_hidden__", False):
            _recursive_validate(cls)
        valid_fields = _get_param_names_tuple(cls)
        default_clone_param = getattr(cls.__clone_param__, "__func__", None) is BaseTpcpObject.__clone_param__.__func__
        new_params: dict[str, Any] = {}
        for name in valid_fields:
            if name in overrides:
                new_params[name] = overrides[name]
            else:
                val = getattr(self, name)
                if default_clone_param:
                    new_params[name] = val if type(val) in _IMMUTABLE_ATOMIC_TYPES else clone(val, safe=False)
                else:
                    new_params[name] = cls.__clone_param__(name, val)

        new_object = cls(**new_params)
        for name, param1 in new_params.items():
            if getattr(new_object, name) is not param1:
                raise RuntimeError(
                    f"Cannot clone object {self}, as the constructor either does not set or modifies parameter {name}"
                )
        return new_object

    def __getitem__(self, subscript: int | Sequence[int] | np.ndarray | slice) -> Self:
        """Return a dataset object containing only the selected row indices of `self.group_labels`."""
        index = self.index
        all_columns = self.groupby_cols is None
        cols = index.columns.to_list() if all_columns else _ensure_is_list(self.groupby_cols)
        if not all_columns:
            _validate_groupby_cols_in_index(index, cols, self.groupby_cols)
        groups = _compute_group_dict(index, cols, all_columns=all_columns)
        if groups is not None:
            group_positions = list(groups.values())
            n_groups = len(group_positions)
            if isinstance(subscript, (int, np.integer)):
                idx = int(subscript)
                if idx < 0:
                    idx += n_groups
                if idx < 0 or idx >= n_groups:
                    raise IndexError(f"index {subscript} is out of bounds for axis 0 with size {n_groups}")
                rows = group_positions[idx]
                sub_df = (
                    index.iloc[rows[0] : rows[0] + 1].reset_index(drop=True)
                    if len(rows) == 1
                    else index.iloc[rows].reset_index(drop=True)
                )
                return self._clone_with_overrides(subset_index=sub_df)
            pos_arr = np.empty(n_groups, dtype=object)
            pos_arr[:] = group_positions
            selected = pos_arr[subscript]
            rows = selected if isinstance(selected, list) else [r for grp in selected for r in grp]
            return self._clone_with_overrides(subset_index=index.iloc[rows].reset_index(drop=True))

        grouped_index = self.grouped_index
        multi_index = grouped_index.index.unique()[subscript]
        if not isinstance(multi_index, pd.Index):
            multi_index = [multi_index]

        return self._clone_with_overrides(subset_index=grouped_index.loc[multi_index].reset_index(drop=True))

    def groupby(self, groupby_cols: list[str] | str | None) -> Self:
        """Return a copy of the dataset grouped by the specified columns.

        This does not change the order of the rows of the dataset index.

        Each unique group represents a single data point in the resulting dataset.

        Parameters
        ----------
        groupby_cols
            None (no grouping) or a valid subset of the columns available in the dataset index.

        """
        grouped_ds = self._clone_with_overrides(groupby_cols=groupby_cols)
        # Validate groupby_cols against the materialized index (matching previous grouped_index check).
        index = grouped_ds.index
        cols = index.columns.to_list() if grouped_ds.groupby_cols is None else _ensure_is_list(grouped_ds.groupby_cols)
        _validate_groupby_cols_in_index(index, cols, grouped_ds.groupby_cols)
        return grouped_ds

    def get_subset(  # noqa: C901, PLR0912
        self,
        *,
        group_labels: list[tuple[str, ...]] | None = None,
        index: pd.DataFrame | None = None,
        bool_map: Sequence[bool] | None = None,
        **kwargs: list[str] | str,
    ) -> Self:
        """Get a subset of the dataset.

        .. note::
            All arguments are mutable exclusive!

        Parameters
        ----------
        group_labels
            A list of group-label tuples with one entry per effective grouping column, such as
            ``[("alice",)]`` for a one-column dataset. Named tuples from ``self.group_labels`` and
            an empty list are valid. Scalar labels such as ``["alice"]`` are not accepted.
            This is the only indexer that works on the grouped index. All other indexers work on
            the pure index.
        index
            `pd.DataFrame` that is a valid subset of the current dataset index.
        bool_map
            bool-map that is used to index the current index-dataframe.
            The list **must** be of same length as the number of rows in the index.
        **kwargs
            The key **must** be the name of an index column.
            The value is a list containing strings that correspond to the categories that should be kept.
            For examples see above.

        Returns
        -------
        subset
            New dataset object filtered by specified parameters.

        """
        if [x is None or (isinstance(x, dict) and len(x) == 0) for x in [group_labels, index, bool_map, kwargs]].count(
            False
        ) > 1:
            raise ValueError("Only one of `group_labels`, `selected_keys`, `index`, `bool_map` or kwarg can be set!")

        if group_labels is not None:
            ds_index = self.index
            all_columns = self.groupby_cols is None
            cols = ds_index.columns.to_list() if all_columns else _ensure_is_list(self.groupby_cols)
            if not all_columns:
                _validate_groupby_cols_in_index(ds_index, cols, self.groupby_cols)
            group_arity = len(cols)
            if any(not isinstance(label, tuple) or len(label) != group_arity for label in group_labels):
                raise ValueError(f"group_labels must contain tuples with {group_arity} entries each.")
            groups = _compute_group_dict(ds_index, cols, all_columns=all_columns)
            if groups is not None:
                rows: list[int] = []
                for label in group_labels:
                    rows.extend(groups[label])
                return self._clone_with_overrides(subset_index=ds_index.iloc[rows].reset_index(drop=True))
            grouped_index = self.grouped_index
            # A one-column grouped index is a pandas Index of scalars, while group labels are one-item tuples.
            locator = (
                group_labels if isinstance(grouped_index.index, pd.MultiIndex) else [label[0] for label in group_labels]
            )
            return self._clone_with_overrides(subset_index=grouped_index.loc[locator, :].reset_index(drop=True))

        if index is not None:
            if len(index) == 0:
                raise ValueError("Provided index is not formatted correctly. Make sure it is not empty!")

            return self._clone_with_overrides(subset_index=index.reset_index(drop=True))

        if bool_map is not None:
            ds_index = self.index
            if len(bool_map) != ds_index.shape[0]:
                raise ValueError(f"Parameter bool_map must have length {ds_index.shape[0]} but has {len(bool_map)}!")

            return self._clone_with_overrides(subset_index=ds_index[bool_map].reset_index(drop=True))

        if len(kwargs) > 0:
            ds_index = self.index
            cleaned_kwargs = cast("dict[str, list[str]]", {k: _ensure_is_list(v) for k, v in kwargs.items()})

            # Check if all values are actually in their respective columns.
            # This is not strictly required, but avoids user error
            _assert_all_in_df(ds_index, cleaned_kwargs)

            mask = None
            for col_name, allowed in cleaned_kwargs.items():
                col_mask = ds_index[col_name].isin(allowed)
                mask = col_mask if mask is None else (mask & col_mask)
            subset_index = ds_index.loc[mask].reset_index(drop=True)
            if len(subset_index) == 0:
                raise KeyError(f"No datapoint in the dataset matched the following filter: {cleaned_kwargs}")

            return self._clone_with_overrides(subset_index=subset_index)

        raise ValueError(
            "At least one of `group_labels`, `selected_keys`, `index`, `bool_map` or kwarg must not be None!"
        )

    def _repr_params(self) -> dict[str, Any]:
        """Show the index in the footer instead of repeating subset_index."""
        return {name: value for name, value in super()._repr_params().items() if name != "subset_index"}

    def __repr__(self) -> str:
        """Show constructor parameters followed by the original index table."""
        repr_index = self.index if self.groupby_cols is None else self.grouped_index
        index_table = str(repr_index).replace("\n", "\n   ")
        return f"{super().__repr__()}\n\nIndex [{self.shape[0]} groups/rows]\n\n   {index_table}"

    def __eq__(self, other):
        if not isinstance(other, type(self)):
            return False
        # Note: This fails, if you compare a dataset, for which the index was already generated with an identical one
        #       for which `index` was not called yet.
        #       This might be a bit unexpected, but I consider this correct behaviour and I don't want to trigger the
        #       index creation here, as this might be costly.
        return custom_hash(self.get_params(deep=False)) == custom_hash(other.get_params(deep=False))

    def _repr_html_(self) -> str:
        """Return html representation of the dataset object."""
        repr_index = self.index if self.groupby_cols is None else self.grouped_index

        representation = repr_index._repr_html_()

        # For type checking
        assert isinstance(representation, str)

        df_repr = (
            representation.replace("<div>", '<div style="margin-top: 0em">')
            .replace('<table border="1" class="dataframe"', '<table style="margin-left: 3em;"')
            .replace("<th>", '<th style="text-align: center;">')
            .replace("<td>", '<td style="text-align: center; padding-left: 2em; padding-right: 2em;">')
        )
        return (
            f'<h4 style="margin-bottom: 0.1em;">{self.__class__.__name__} [{self.shape[0]} groups/rows]</h3>\n'
            + df_repr
        )

    def __iter__(self) -> Iterator[Self]:
        """Return generator object containing a subset for every combination up to and including the selected level."""
        index = self.index
        all_columns = self.groupby_cols is None
        cols = index.columns.to_list() if all_columns else _ensure_is_list(self.groupby_cols)
        if not all_columns:
            _validate_groupby_cols_in_index(index, cols, self.groupby_cols)
        groups = _compute_group_dict(index, cols, all_columns=all_columns)
        if groups is not None:
            for rows in groups.values():
                sub_df = (
                    index.iloc[rows[0] : rows[0] + 1].reset_index(drop=True)
                    if len(rows) == 1
                    else index.iloc[rows].reset_index(drop=True)
                )
                yield self._clone_with_overrides(subset_index=sub_df)
            return

        grouped_index = self.grouped_index
        for group_key in grouped_index.index.unique():
            yield self._clone_with_overrides(subset_index=grouped_index.loc[[group_key]].reset_index(drop=True))

    def iter_level(self, level: str) -> Iterator[Self]:
        """Return generator object containing a subset for every category from the selected level.

        Parameters
        ----------
        level
            Optional `str` that sets the level which shall be used for iterating.
            This **must** be one of the columns names of the index.

        Returns
        -------
        subset
            New dataset object containing only one category in the specified `level`.

        """
        if level not in self.index.columns:
            raise ValueError(f"`level` must be one of {list(self.index.columns)}")

        return (self.get_subset(**{level: category}) for category in self.index[level].unique())

    def _has_single_group_for_cols(self, cols: list[str], raw_groupby_cols: Any) -> bool:
        index = self.index
        _validate_groupby_cols_in_index(index, cols, raw_groupby_cols)
        n_rows = len(index)
        if n_rows <= 1:
            return n_rows == 1
        for c in cols:
            s = index[c]
            arr = s._values
            if isinstance(arr, pd.arrays.StringArray) and hasattr(arr, "_ndarray"):
                vals = arr._ndarray.tolist()
                first = vals[0]
                if type(first) is str:
                    if not all(type(v) is str and v == first for v in vals):
                        return False
                    continue
                return len(index[cols].drop_duplicates()) == 1
            if pd.isna(arr).any():
                return len(index[cols].drop_duplicates()) == 1
            vals = arr.tolist()
            first = vals[0]
            if not all(v == first for v in vals):
                return False
        return True

    def is_single(self, groupby_cols: str | list[str] | None) -> bool:
        """Return True if index contains only one row/group with the given groupby settings.

        If `groupby_cols=None` this checks if there is only a single row left.
        If you want to check if there is only a single group within the current grouping, use `is_single_group` instead.

        Parameters
        ----------
        groupby_cols
            None (no grouping) or a valid subset of the columns available in the dataset index.

        """
        index = self.index
        cols = index.columns.to_list() if groupby_cols is None else _ensure_is_list(groupby_cols)
        return self._has_single_group_for_cols(cols, groupby_cols)

    def is_single_group(self) -> bool:
        """Return True if index contains only one group."""
        index = self.index
        cols = index.columns.to_list() if self.groupby_cols is None else _ensure_is_list(self.groupby_cols)
        return self._has_single_group_for_cols(cols, self.groupby_cols)

    def assert_is_single(self, groupby_cols: str | list[str] | None, property_name) -> None:
        """Raise error if index does contain more than one group/row with the given groupby settings.

        This should be used when implementing access to data values, which can only be accessed when only a single
        trail/participant/etc. exist in the dataset.

        Parameters
        ----------
        groupby_cols
            None (no grouping) or a valid subset of the columns available in the dataset index.
        property_name
            Name of the property this check is used in.
            Used to format the error message.

        """
        if not self.is_single(groupby_cols):
            if groupby_cols is None:
                groupby_cols = self.index.columns.to_list()
            raise ValueError(
                f"The attribute `{property_name}` of dataset {self.__class__.__name__} can only be accessed if there "
                f"is only a single combination of the columns {groupby_cols} left in a data subset,"
            )

    def assert_is_single_group(self, property_name) -> None:
        """Raise error if index does contain more than one group/row.

        Note that this is different from `assert_is_single` as it is aware of the current grouping.
        Instead of checking that a certain combination of columns is left in the dataset, it checks that only a
        single group exists with the already selected grouping as defined by `self.groupby_cols`.

        Parameters
        ----------
        property_name
            Name of the property this check is used in.
            Used to format the error message.

        """
        if not self.is_single_group():
            if self.groupby_cols is None:
                group_error_str = (
                    "Currently the dataset is not grouped. "
                    "This means a single group is identical to having only a single row in the "
                    "dataset index."
                )
            else:
                group_error_str = f"Currently the dataset is grouped by {self.groupby_cols}."

            raise ValueError(
                f"The attribute `{property_name}` of dataset {self.__class__.__name__} can only be accessed if there is"
                f" only a single group left in a data subset. " + group_error_str
            )

    def create_group_labels(self, label_cols: str | list[str]) -> list[str]:
        warnings.warn(
            "The method `create_group_labels` is deprecated and will be removed in a future version. "
            "Use `create_string_group_labels` instead.",
            DeprecationWarning,
            stacklevel=1,
        )
        return self.create_string_group_labels(label_cols)

    def create_string_group_labels(self, label_cols: str | list[str]) -> list[str]:
        """Generate a list of string labels for each group/row in the dataset.

        .. note::
            This has a different use case than the dataset-wide groupby.
            Using `groupby` reduces the effective size of the dataset to the number of groups.
            This method produces a group label for each group/row that is already in the dataset, without changing the
            dataset.

        The output of this method can be used in combination with :class:`~sklearn.model_selection.GroupKFold` as
        the group label.

        Parameters
        ----------
        label_cols
            The columns that should be included in the label.
            If the dataset is already grouped, this must be a subset of  `self.groupby_cols`.

        """
        unique_index = self._get_unique_groups().to_frame()
        try:
            return [str(g) for g in unique_index.set_index(label_cols).index.to_list()]
        except KeyError as e:
            if self.groupby_cols is not None:
                raise KeyError(
                    "When using `create_string_group_labels` with a grouped dataset, the selected columns must "
                    f"be a subset of `self.groupby_cols` ({self.groupby_cols}) and not ({label_cols})"
                ) from e
            raise KeyError(
                f"The selected label columns ({label_cols}) are not in the index of the dataset "
                f"({list(self.index.columns)})."
            ) from e

    def create_index(self) -> pd.DataFrame:
        """Create the full index for the dataset.

        This needs to be implemented by the subclass.

        .. warning:: Make absolutely sure that the dataframe you return is deterministic and does not change between
                     runs!
                     This can lead to some nasty bugs!
                     We try to catch them internally, but it is not always possible.
                     As tips, avoid reliance on random numbers and make sure that the order is not depend on things
                     like file system order, when creating an index by scanning a directory.
                     Particularly nasty are cases when using non-sorted container like `set`, that sometimes maintain
                     their order, but sometimes don't.
                     At the very least, we recommend to sort the final dataframe you return in `create_index`.

        """
        raise NotImplementedError()


class Dataset(_Dataset[GroupLabelT], Generic[GroupLabelT]):
    """Baseclass for tpcp Dataset objects.

    This class provides fundamental functionality like iteration, getting subsets, and compatibility with `sklearn`'s
    cross validation helpers.

    For more information check out the examples and user guides on datasets.

    Parameters
    ----------
    groupby_cols
        A column name or a list of column names that should be used to group the index before iterating over it.
        For examples see below.
    subset_index
        For all classes that inherit from this class, subset_index **must** be None by default.
        But the subclasses require a `create_index` method that returns a DataFrame representing the index.

    Examples
    --------
    This class is usually not meant to be used directly, but the following code snippets show some common operations
    that can be expected to work for all dataset subclasses.

    >>> import pandas as pd
    >>> from itertools import product
    >>>
    >>> from tpcp import Dataset
    >>>
    >>> test_index = pd.DataFrame(
    ...     list(
    ...         product(
    ...             ("patient_1", "patient_2", "patient_3"),
    ...             ("test_1", "test_2"),
    ...             ("1", "2"),
    ...         )
    ...     ),
    ...     columns=["patient", "test", "extra"],
    ... )
    >>> # We create a little dummy dataset by passing an index directly to `test_index`
    >>> # Usually we would create a subclass with a `create_index` method that returns a DataFrame representing the
    >>> # index.
    >>> dataset = Dataset(subset_index=test_index)
    >>> dataset
    Dataset()
    <BLANKLINE>
    Index [12 groups/rows]
    <BLANKLINE>
             patient    test extra
       0   patient_1  test_1     1
       1   patient_1  test_1     2
       2   patient_1  test_2     1
       3   patient_1  test_2     2
       4   patient_2  test_1     1
       5   patient_2  test_1     2
       6   patient_2  test_2     1
       7   patient_2  test_2     2
       8   patient_3  test_1     1
       9   patient_3  test_1     2
       10  patient_3  test_2     1
       11  patient_3  test_2     2

    We can loop over the dataset.
    By default, we will loop over each row.

    >>> for r in dataset[:2]:
    ...     print(r)
    Dataset()
    <BLANKLINE>
    Index [1 groups/rows]
    <BLANKLINE>
            patient    test extra
       0  patient_1  test_1     1
    Dataset()
    <BLANKLINE>
    Index [1 groups/rows]
    <BLANKLINE>
            patient    test extra
       0  patient_1  test_1     2

    We can also change `groupby` (either in the init or afterwards), to loop over other combinations.
    If we select the level `test`, we will loop over all `patient`-`test` combinations.

    >>> grouped_dataset = dataset.groupby(["patient", "test"])
    >>> grouped_dataset  # doctest: +NORMALIZE_WHITESPACE
    Dataset(
      groupby_cols=list[2]
        0: 'patient'
        1: 'test'
    )
    <BLANKLINE>
    Index [6 groups/rows]
    <BLANKLINE>
                           patient    test extra
       patient   test
       patient_1 test_1  patient_1  test_1     1
                 test_1  patient_1  test_1     2
                 test_2  patient_1  test_2     1
                 test_2  patient_1  test_2     2
       patient_2 test_1  patient_2  test_1     1
                 test_1  patient_2  test_1     2
                 test_2  patient_2  test_2     1
                 test_2  patient_2  test_2     2
       patient_3 test_1  patient_3  test_1     1
                 test_1  patient_3  test_1     2
                 test_2  patient_3  test_2     1
                 test_2  patient_3  test_2     2

    >>> for r in grouped_dataset[:2]:
    ...     print(r)  # doctest: +NORMALIZE_WHITESPACE
    Dataset(
      groupby_cols=list[2]
        0: 'patient'
        1: 'test'
    )
    <BLANKLINE>
    Index [1 groups/rows]
    <BLANKLINE>
                           patient    test extra
       patient   test
       patient_1 test_1  patient_1  test_1     1
                 test_1  patient_1  test_1     2
    Dataset(
      groupby_cols=list[2]
        0: 'patient'
        1: 'test'
    )
    <BLANKLINE>
    Index [1 groups/rows]
    <BLANKLINE>
                           patient    test extra
       patient   test
       patient_1 test_2  patient_1  test_2     1
                 test_2  patient_1  test_2     2

    To iterate over the unique values of a specific level use the "iter_level" function:

    >>> for r in list(grouped_dataset.iter_level("patient"))[:2]:
    ...     print(r)  # doctest: +NORMALIZE_WHITESPACE
    Dataset(
      groupby_cols=list[2]
        0: 'patient'
        1: 'test'
    )
    <BLANKLINE>
    Index [2 groups/rows]
    <BLANKLINE>
                           patient    test extra
       patient   test
       patient_1 test_1  patient_1  test_1     1
                 test_1  patient_1  test_1     2
                 test_2  patient_1  test_2     1
                 test_2  patient_1  test_2     2
    Dataset(
      groupby_cols=list[2]
        0: 'patient'
        1: 'test'
    )
    <BLANKLINE>
    Index [2 groups/rows]
    <BLANKLINE>
                           patient    test extra
       patient   test
       patient_2 test_1  patient_2  test_1     1
                 test_1  patient_2  test_1     2
                 test_2  patient_2  test_2     1
                 test_2  patient_2  test_2     2

    We can also get arbitary subsets from the dataset:

    >>> subset = grouped_dataset.get_subset(
    ...     patient=["patient_1", "patient_2"], extra="2"
    ... )
    >>> subset  # doctest: +NORMALIZE_WHITESPACE
    Dataset(
      groupby_cols=list[2]
        0: 'patient'
        1: 'test'
    )
    <BLANKLINE>
    Index [4 groups/rows]
    <BLANKLINE>
                           patient    test extra
       patient   test
       patient_1 test_1  patient_1  test_1     2
                 test_2  patient_1  test_2     2
       patient_2 test_1  patient_2  test_1     2
                 test_2  patient_2  test_2     2

    If we want to use datasets in combination with :class:`~sklearn.model_selection.GroupKFold`, we can generate
    valid group labels as follows.
    These grouplabels are strings representing the unique value of the index at the specified levels.

    .. note::
        You usually don't want to use that in combination with `self.groupby`.

    >>> # We are using the ungrouped dataset again!
    >>> group_labels = dataset.create_string_group_labels(["patient", "test"])
    >>> pd.concat([dataset.index, pd.Series(group_labels, name="group_labels")], axis=1)
          patient    test extra             group_labels
    0   patient_1  test_1     1  ('patient_1', 'test_1')
    1   patient_1  test_1     2  ('patient_1', 'test_1')
    2   patient_1  test_2     1  ('patient_1', 'test_2')
    3   patient_1  test_2     2  ('patient_1', 'test_2')
    4   patient_2  test_1     1  ('patient_2', 'test_1')
    5   patient_2  test_1     2  ('patient_2', 'test_1')
    6   patient_2  test_2     1  ('patient_2', 'test_2')
    7   patient_2  test_2     2  ('patient_2', 'test_2')
    8   patient_3  test_1     1  ('patient_3', 'test_1')
    9   patient_3  test_1     2  ('patient_3', 'test_1')
    10  patient_3  test_2     1  ('patient_3', 'test_2')
    11  patient_3  test_2     2  ('patient_3', 'test_2')

    """

    def __init__(
        self,
        *,
        groupby_cols: list[str] | str | None = None,
        subset_index: pd.DataFrame | None = None,
    ) -> None:
        self.groupby_cols = groupby_cols
        self.subset_index = subset_index

    @classmethod
    def as_dataclass(cls):
        """Return a version of the Dataset class that can be subclassed using dataclasses."""
        # You are only allowed to call this method on the base class not the subclass!
        assert cls is Dataset, "You can only call `as_dataclass` on the base class `Dataset`!"

        import dataclasses  # pylint: disable=import-outside-toplevel

        @dataclasses.dataclass(eq=False, repr=False, order=False)
        class DatasetDc(_Dataset[GroupLabelT], Generic[GroupLabelT]):
            """Dataclass version of Dataset."""

            groupby_cols: list[str] | str | None = None
            subset_index: pd.DataFrame | None = None

        return DatasetDc

    @classmethod
    def as_attrs(cls):
        """Return a version of the Dataset class that can be subclassed using `attrs` defined classes.

        Note, this requires `attrs` to be installed!
        """
        assert cls is Dataset, "You can only call `as_attrs` on the base class `Dataset`!"

        from attrs import define  # pylint: disable=import-outside-toplevel

        @define(eq=False, repr=False, order=False, kw_only=True, slots=False)
        class DatasetAt(_Dataset[GroupLabelT], Generic[GroupLabelT]):
            """Attrs version of Dataset."""

            groupby_cols: list[str] | str | None = None
            subset_index: pd.DataFrame | None = None

        return DatasetAt


WrappedDatasetT = TypeVar("WrappedDatasetT", bound="_Dataset")


class DatasetWrapperMixin(Generic[WrappedDatasetT]):
    """Provide common behavior for datasets that wrap another dataset.

    This mixin expands the index of ``wrapped_dataset`` through
    :meth:`_create_wrapped_index`, links the wrapper's initial grouping to the
    wrapped dataset, and resolves the source datapoint represented by a wrapper
    datapoint through :attr:`wrapped_datapoint`.

    The mixin deliberately does not inherit from :class:`Dataset`. A concrete
    wrapper must inherit from both this mixin and the domain-specific dataset
    interface implemented by the wrapped dataset.

    .. important::
        ``DatasetWrapperMixin`` must be listed **before** the dataset base class.
        The order controls Python's method resolution order and ensures that this
        mixin's :meth:`create_index` implementation is used. Reversing the bases
        raises a :class:`TypeError` when the wrapper class is defined.

    Examples
    --------
    The mixin comes first and the shared dataset interface comes second::

        class AugmentedDataset(
            DatasetWrapperMixin[SourceDataset],
            SourceDataset,
        ):
            _wrapper_groupby_cols = ("augmentation",)

            def _create_wrapped_index(self, source_index): ...

    """

    wrapped_dataset: WrappedDatasetT
    _wrapper_groupby_cols: ClassVar[tuple[str, ...]]

    def __init_subclass__(cls, **kwargs) -> None:
        """Validate that the mixin precedes the dataset base in the MRO."""
        super().__init_subclass__(**kwargs)
        mro = cls.__mro__
        if _Dataset in mro and mro.index(DatasetWrapperMixin) > mro.index(_Dataset):
            raise TypeError(
                "DatasetWrapperMixin must be listed before the Dataset base class so its create_index method takes "
                "precedence in the method resolution order."
            )

    def create_index(self) -> pd.DataFrame:
        """Create the wrapper index and link its initial grouping to the wrapped dataset."""
        source_index = self.wrapped_dataset.index.copy()
        dataset = cast("_Dataset", self)

        if dataset.groupby_cols is None:
            dataset.groupby_cols = [*self.wrapped_dataset._get_groupby_columns(), *self._wrapper_groupby_cols]

        return self._create_wrapped_index(source_index)

    def _create_wrapped_index(self, source_index: pd.DataFrame) -> pd.DataFrame:
        """Create the wrapper index from a copy of the wrapped dataset index."""
        raise NotImplementedError

    @property
    def wrapped_datapoint(self) -> WrappedDatasetT:
        """Return the wrapped datapoint represented by the current wrapper group."""
        dataset = cast("_Dataset", self)
        dataset.assert_is_single_group("wrapped_datapoint")

        source_columns = self.wrapped_dataset.index.columns.to_list()
        source_index = pd.DataFrame(dataset.index.loc[:, source_columns]).drop_duplicates().reset_index(drop=True)
        source_groupby = [column for column in dataset._get_groupby_columns() if column in source_columns]

        return self.wrapped_dataset.get_subset(index=source_index).groupby(source_groupby or None)


T = TypeVar("T")


@overload
def _ensure_is_list(x: list[T]) -> list[T]: ...


@overload
def _ensure_is_list(x: T) -> list[T]: ...


def _ensure_is_list(x):
    return x if isinstance(x, list) else [x]


def _assert_all_in_df(df, dic):
    """Check that all values of the dictionary are in the column 'key' of the pandas dataframe."""
    for key, value in dic.items():
        try:
            index_level = df[key]
        except KeyError as e:
            raise KeyError(f"Can not filter by key `{key}`! Key must be one of {list(df.columns)}!") from e
        if not set(value).issubset(index_level):
            raise KeyError(f"At least one of {value} is not in level {key}")
