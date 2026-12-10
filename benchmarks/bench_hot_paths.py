"""Comprehensive benchmark suite for TPCP hot paths and core components.

Usage
-----
Run benchmarks and save JSON results::

    uv run python benchmarks/bench_hot_paths.py --output baseline.json

Compare two saved benchmark runs::

    uv run python benchmarks/bench_hot_paths.py --compare baseline.json optimized.json

Filter benchmarks by substring::

    uv run python benchmarks/bench_hot_paths.py --filter clone
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import statistics
import sys
import time
from collections import namedtuple
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler

from tpcp import (
    Algorithm,
    BaseTpcpObject,
    Dataset,
    HyperPara,
    OptimizablePipeline,
    OptiPara,
    Pipeline,
    PurePara,
    cf,
    clone,
    config_context,
    get_param_names,
    make_action_safe,
    make_optimize_safe,
)
from tpcp._algorithm_utils import get_results, is_action_applied
from tpcp._hash import custom_hash
from tpcp.misc import TypedIterator
from tpcp.optimize import GridSearch
from tpcp.validate import Scorer, validate

# ---------------------------------------------------------------------------
# Benchmark fixtures / helper classes (module-level for normal pickling)
# ---------------------------------------------------------------------------

Point = namedtuple("Point", ["x", "y"])


class GroupLabel(NamedTuple):
    participant: str
    trial: str
    sensor: str


class SimpleAlgo(Algorithm):
    _action_methods = "detect"

    def __init__(
        self,
        a: int = 1,
        b: float = 2.5,
        c: str = "default",
        d: bool = True,
        e: Any = None,
        f: tuple[int, int] = (1, 2),
    ) -> None:
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        self.e = e
        self.f = f

    @make_action_safe
    def detect(self, data: Any) -> SimpleAlgo:
        self.result_ = self.a
        return self


class GrandParentAlgo(Algorithm):
    def __init__(self, a: int = 1, b: float = 2.0) -> None:
        self.a = a
        self.b = b


class ParentAlgo(GrandParentAlgo):
    def __init__(self, a: int = 1, b: float = 2.0, c: str = "x", d: bool = False) -> None:
        super().__init__(a=a, b=b)
        self.c = c
        self.d = d


class ChildAlgo(ParentAlgo):
    def __init__(
        self,
        a: int = 1,
        b: float = 2.0,
        c: str = "x",
        d: bool = False,
        e: int = 5,
        f: float = 6.0,
    ) -> None:
        super().__init__(a=a, b=b, c=c, d=d)
        self.e = e
        self.f = f


@dataclasses.dataclass
class DataclassAlgo(Algorithm):
    a: int = 1
    b: float = 2.5
    c: str = "hello"
    d: bool = True
    e: Any = None


class CfPipeline(Pipeline):
    def __init__(
        self,
        algo: SimpleAlgo = cf(SimpleAlgo()),
        config: dict[str, Any] = cf({"alpha": 0.1, "beta": [1, 2, 3]}),
        weights: np.ndarray = cf(np.arange(16, dtype=np.float64)),
        tag: str = "v1",
    ) -> None:
        self.algo = algo
        self.config = config
        self.weights = weights
        self.tag = tag

    def run(self, datapoint: Any) -> CfPipeline:
        self.result_ = 1.0
        return self


class NestedPipeline(Pipeline):
    def __init__(
        self,
        step1: SimpleAlgo = cf(SimpleAlgo(a=1)),
        step2: SimpleAlgo = cf(SimpleAlgo(a=2)),
        step3: SimpleAlgo = cf(SimpleAlgo(a=3)),
        meta: dict[str, Any] = cf({"k1": 1, "k2": [1, 2, 3], "k3": Point(1, 2)}),
        threshold: float = 0.5,
        label: str = "nested",
    ) -> None:
        self.step1 = step1
        self.step2 = step2
        self.step3 = step3
        self.meta = meta
        self.threshold = threshold
        self.label = label

    @make_action_safe
    def run(self, datapoint: Any) -> NestedPipeline:
        self.result_ = self.threshold
        return self


class CompositePipeline(Pipeline):
    _composite_params = ("steps",)

    def __init__(
        self,
        steps: list[tuple[str, SimpleAlgo]] = cf(
            [("s1", SimpleAlgo(a=1)), ("s2", SimpleAlgo(a=2)), ("s3", SimpleAlgo(a=3))]
        ),
        scale: float = 1.0,
    ) -> None:
        self.steps = steps
        self.scale = scale

    @make_action_safe
    def run(self, datapoint: Any) -> CompositePipeline:
        self.result_ = self.scale
        return self


class DataHolderPipeline(Pipeline):
    def __init__(self, payload: Any, extra: int = 1) -> None:
        self.payload = payload
        self.extra = extra

    @make_action_safe
    def run(self, datapoint: Any) -> DataHolderPipeline:
        self.result_ = self.extra
        return self


class CustomCloneAlgo(BaseTpcpObject):
    def __init__(self, a: int = 1, b: list[int] = cf([1, 2, 3])) -> None:
        self.a = a
        self.b = b

    @classmethod
    def __clone_param__(cls, param_name: str, value: Any) -> Any:
        if param_name == "b":
            return list(value)
        return super().__clone_param__(param_name, value)


class SimpleOptPipeline(OptimizablePipeline):
    opt_val: OptiPara[float]
    hyper_val: HyperPara[float]
    pure_val: PurePara[int]

    def __init__(
        self,
        opt_val: float = 0.0,
        hyper_val: float = 1.0,
        pure_val: int = 2,
        static_arr: np.ndarray = cf(np.arange(1000, dtype=np.float64)),
    ) -> None:
        self.opt_val = opt_val
        self.hyper_val = hyper_val
        self.pure_val = pure_val
        self.static_arr = static_arr

    @make_optimize_safe
    def self_optimize(self, dataset: Any, **kwargs: Any) -> SimpleOptPipeline:
        self.opt_val = self.opt_val + self.hyper_val
        return self

    @make_action_safe
    def run(self, datapoint: Any) -> SimpleOptPipeline:
        self.result_ = self.opt_val
        return self


class NestedOptPipeline(OptimizablePipeline):
    opt_val: OptiPara[float]
    step1__a: OptiPara[int]

    def __init__(
        self,
        opt_val: float = 0.0,
        step1: SimpleAlgo = cf(SimpleAlgo(a=1)),
        step2: SimpleAlgo = cf(SimpleAlgo(a=2)),
        weights: np.ndarray = cf(np.arange(5000, dtype=np.float64)),
        meta: dict[str, Any] = cf({"a": 1, "b": [1, 2, 3]}),
    ) -> None:
        self.opt_val = opt_val
        self.step1 = step1
        self.step2 = step2
        self.weights = weights
        self.meta = meta

    @make_optimize_safe
    def self_optimize(self, dataset: Any, **kwargs: Any) -> NestedOptPipeline:
        self.opt_val = self.opt_val + 1.0
        self.step1.a = self.step1.a + 1
        return self


class BenchDataset(Dataset[GroupLabel]):
    def __init__(
        self,
        n_participants: int = 50,
        n_trials: int = 5,
        n_sensors: int = 2,
        *,
        groupby_cols: list[str] | str | None = None,
        subset_index: pd.DataFrame | None = None,
    ) -> None:
        self.n_participants = n_participants
        self.n_trials = n_trials
        self.n_sensors = n_sensors
        super().__init__(groupby_cols=groupby_cols, subset_index=subset_index)

    def create_index(self) -> pd.DataFrame:
        rows = list(
            product(
                [f"p_{i:03d}" for i in range(self.n_participants)],
                [f"t_{j:02d}" for j in range(self.n_trials)],
                [f"s_{k}" for k in range(self.n_sensors)],
            )
        )
        return pd.DataFrame(rows, columns=["participant", "trial", "sensor"])


@dataclasses.dataclass
class IterResult:
    a: Any = None
    b: Any = None
    c: Any = None


def _make_local_algo():
    class LocalAlgo(Algorithm):
        def __init__(self, x: int = 1, y: str = "abc") -> None:
            self.x = x
            self.y = y

    return LocalAlgo()


def _score_func(pipe: Pipeline, dp: Dataset) -> float:
    return float(pipe.safe_run(dp).result_)


# ---------------------------------------------------------------------------
# Benchmark registration and runner
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class BenchmarkSpec:
    category: str
    name: str
    fn: Callable[[], Any]
    target_seconds: float = 0.08
    repeats: int = 5


def build_benchmarks() -> list[BenchmarkSpec]:
    # Pre-built fixtures
    simple_algo = SimpleAlgo()
    simple_algo_after = SimpleAlgo().detect(None)
    nested_pipe = NestedPipeline()
    composite_pipe = CompositePipeline()
    custom_clone_algo = CustomCloneAlgo()
    local_algo = _make_local_algo()

    arr_small = np.arange(100, dtype=np.float64)
    arr_medium = np.arange(100_000, dtype=np.float64).reshape(1000, 100)
    arr_strided = arr_medium[::2, ::2]

    df_numeric = pd.DataFrame(
        np.arange(10_000, dtype=np.float64).reshape(1000, 10),
        columns=[f"c{i}" for i in range(10)],
    )
    df_mixed = pd.DataFrame(
        {
            "id": [f"row_{i}" for i in range(500)],
            "x": np.arange(500, dtype=np.float64),
            "y": np.arange(500, dtype=np.int64),
            "cat": pd.Categorical(["a", "b", "c", "d", "e"] * 100),
            "flag": [i % 2 == 0 for i in range(500)],
        }
    )

    rng = np.random.default_rng(42)
    X_small = rng.standard_normal((50, 5))
    y_small = (X_small[:, 0] > 0).astype(int)
    fitted_scaler = StandardScaler().fit(X_small)
    fitted_rf = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42).fit(X_small, y_small)

    pipe_arr_small = DataHolderPipeline(arr_small.copy())
    pipe_arr_medium = DataHolderPipeline(arr_medium.copy())
    pipe_df_numeric = DataHolderPipeline(df_numeric.copy())
    pipe_df_mixed = DataHolderPipeline(df_mixed.copy())
    pipe_scaler = DataHolderPipeline(fitted_scaler)
    pipe_rf = DataHolderPipeline(fitted_rf)
    pipe_df_and_scaler = DataHolderPipeline({"df": df_numeric.copy(), "scaler": fitted_scaler})

    scalars_dict = {"a": 1, "b": 2.5, "c": "hello", "d": True, "e": None, "f": (1, 2, 3)}
    simple_params = simple_algo.get_params(deep=False)
    nested_params = nested_pipe.get_params(deep=False)

    # Pre-warm class validation so steady-state hot paths are measured cleanly
    for obj in (
        simple_algo,
        nested_pipe,
        composite_pipe,
        custom_clone_algo,
        pipe_arr_small,
        pipe_df_numeric,
        pipe_scaler,
        pipe_rf,
        pipe_df_and_scaler,
        SimpleOptPipeline(),
        NestedOptPipeline(),
    ):
        obj.get_params(deep=False)

    # Datasets
    ds_500 = BenchDataset(n_participants=50, n_trials=5, n_sensors=2)
    _ = ds_500.index
    ds_500_grouped = ds_500.groupby("participant")
    ds_500_copy = ds_500.clone()
    ds_200 = BenchDataset(n_participants=20, n_trials=5, n_sensors=2)
    _ = ds_200.index
    ds_200_grouped = ds_200.groupby("participant")
    ds_100 = BenchDataset(n_participants=10, n_trials=5, n_sensors=2)
    _ = ds_100.index
    ds_20 = BenchDataset(n_participants=4, n_trials=5, n_sensors=1)
    _ = ds_20.index
    ds_single = ds_500[0]
    ds_single_grouped = ds_500_grouped[0]
    labels_50 = ds_500.group_labels[:50]
    grouped_labels_10 = ds_500_grouped.group_labels[:10]

    # Pre-built Opt pipelines (avoid mutating shared state across iterations by resetting)
    opt_simple = SimpleOptPipeline()
    opt_nested = NestedOptPipeline()

    def run_opt_simple():
        opt_simple.opt_val = 0.0
        return opt_simple.self_optimize(None)

    def run_opt_nested():
        opt_nested.opt_val = 0.0
        opt_nested.step1.a = 1
        return opt_nested.self_optimize(None)

    def run_safe_action_loop():
        for _ in range(50):
            simple_algo.detect(None)

    def run_safe_run_disabled():
        with config_context(action_safety_checks=False):
            return nested_pipe.safe_run(None)

    scorer_100 = Scorer(_score_func, progress_bar=False)
    param_grid_10 = ParameterGrid({"threshold": [0.1 * i for i in range(10)]})
    gs_10 = GridSearch(
        nested_pipe,
        param_grid_10,
        scoring=Scorer(_score_func, progress_bar=False),
        progress_bar=False,
    )
    iter_items = list(range(500))
    nt_obj = DataHolderPipeline(Point(x=[1, 2, 3], y={"k": (4, 5)}))
    complex_container = {
        "ints": list(range(50)),
        "floats": [float(i) * 0.5 for i in range(50)],
        "nested": [{"k": f"v_{i}", "t": (i, i + 1)} for i in range(20)],
        "flags": (True, False, None),
    }

    def run_typed_iter():
        ti = TypedIterator(IterResult)
        for x, res in ti.iterate(iter_items):
            res.a = x
            res.b = x + 1
        return ti.results_

    benchmarks = [
        # --- 1. Init & Parameters ---
        BenchmarkSpec("init_params", "init_simple", lambda: SimpleAlgo(1, 2.5, "x", True, None, (1, 2))),
        BenchmarkSpec("init_params", "init_with_cf", lambda: CfPipeline()),
        BenchmarkSpec("init_params", "init_inheritance_3lvl", lambda: ChildAlgo(1, 2.0, "x", False, 5, 6.0)),
        BenchmarkSpec("init_params", "init_dataclass", lambda: DataclassAlgo(1, 2.5, "x", True, None)),
        BenchmarkSpec("init_params", "get_param_names", lambda: get_param_names(nested_pipe)),
        BenchmarkSpec("init_params", "get_params_shallow_simple", lambda: simple_algo.get_params(deep=False)),
        BenchmarkSpec("init_params", "get_params_shallow_nested", lambda: nested_pipe.get_params(deep=False)),
        BenchmarkSpec("init_params", "get_params_deep_nested", lambda: nested_pipe.get_params(deep=True)),
        BenchmarkSpec("init_params", "get_params_deep_composite", lambda: composite_pipe.get_params(deep=True)),
        BenchmarkSpec("init_params", "set_params_flat", lambda: simple_algo.set_params(a=2, b=3.0)),
        BenchmarkSpec("init_params", "set_params_nested", lambda: nested_pipe.set_params(step1__a=2, threshold=0.7)),
        BenchmarkSpec("init_params", "set_params_composite", lambda: composite_pipe.set_params(steps__s1__a=5)),
        # --- 2. Cloning ---
        BenchmarkSpec("clone", "clone_simple_algo", lambda: simple_algo.clone()),
        BenchmarkSpec("clone", "clone_nested_pipeline", lambda: nested_pipe.clone()),
        BenchmarkSpec("clone", "clone_composite_pipeline", lambda: composite_pipe.clone()),
        BenchmarkSpec("clone", "clone_with_numpy_small", lambda: pipe_arr_small.clone()),
        BenchmarkSpec("clone", "clone_with_numpy_100k", lambda: pipe_arr_medium.clone()),
        BenchmarkSpec("clone", "clone_with_dataframe_numeric", lambda: pipe_df_numeric.clone()),
        BenchmarkSpec("clone", "clone_with_dataframe_mixed", lambda: pipe_df_mixed.clone()),
        BenchmarkSpec("clone", "clone_with_sklearn_scaler", lambda: pipe_scaler.clone()),
        BenchmarkSpec("clone", "clone_with_sklearn_rf", lambda: pipe_rf.clone()),
        BenchmarkSpec("clone", "clone_with_namedtuple", lambda: nt_obj.clone()),
        BenchmarkSpec("clone", "clone_custom_clone_param", lambda: custom_clone_algo.clone()),
        # --- 3. Hashing / Change Detection ---
        BenchmarkSpec("hash", "hash_scalars_dict", lambda: custom_hash(scalars_dict)),
        BenchmarkSpec("hash", "hash_complex_container", lambda: custom_hash(complex_container)),
        BenchmarkSpec("hash", "hash_simple_params", lambda: custom_hash(simple_params)),
        BenchmarkSpec("hash", "hash_nested_params", lambda: custom_hash(nested_params)),
        BenchmarkSpec("hash", "hash_numpy_100", lambda: custom_hash(arr_small)),
        BenchmarkSpec("hash", "hash_numpy_100k", lambda: custom_hash(arr_medium)),
        BenchmarkSpec("hash", "hash_numpy_strided", lambda: custom_hash(arr_strided)),
        BenchmarkSpec("hash", "hash_dataframe_numeric", lambda: custom_hash(df_numeric)),
        BenchmarkSpec("hash", "hash_dataframe_mixed", lambda: custom_hash(df_mixed)),
        BenchmarkSpec("hash", "hash_sklearn_scaler", lambda: custom_hash(fitted_scaler)),
        BenchmarkSpec("hash", "hash_sklearn_rf", lambda: custom_hash(fitted_rf)),
        BenchmarkSpec("hash", "hash_local_class", lambda: custom_hash(local_algo)),
        BenchmarkSpec("hash", "hash_legacy_md5_nested", lambda: custom_hash(nested_params, hash_name="md5")),
        # --- 4. Safety Checks ---
        BenchmarkSpec("safety", "safe_action_simple", lambda: simple_algo.detect(None)),
        BenchmarkSpec("safety", "safe_action_loop_50x", run_safe_action_loop),
        BenchmarkSpec("safety", "safe_run_nested_pipeline", lambda: nested_pipe.safe_run(None)),
        BenchmarkSpec("safety", "safe_run_composite_pipeline", lambda: composite_pipe.safe_run(None)),
        BenchmarkSpec("safety", "safe_run_with_numpy_100k", lambda: pipe_arr_medium.safe_run(None)),
        BenchmarkSpec("safety", "safe_run_with_df_and_scaler", lambda: pipe_df_and_scaler.safe_run(None)),
        BenchmarkSpec("safety", "safe_run_checks_disabled", run_safe_run_disabled),
        BenchmarkSpec("safety", "is_action_applied", lambda: is_action_applied(simple_algo_after)),
        BenchmarkSpec("safety", "get_results", lambda: get_results(simple_algo_after)),
        BenchmarkSpec("safety", "safe_optimize_simple", run_opt_simple),
        BenchmarkSpec("safety", "safe_optimize_nested", run_opt_nested),
        # --- 5. Dataset Operations ---
        BenchmarkSpec("dataset", "dataset_index_access", lambda: ds_500.index),
        BenchmarkSpec("dataset", "dataset_len_ungrouped_500", lambda: len(ds_500)),
        BenchmarkSpec("dataset", "dataset_len_grouped_500", lambda: len(ds_500_grouped)),
        BenchmarkSpec("dataset", "dataset_group_labels_500", lambda: ds_500.group_labels),
        BenchmarkSpec("dataset", "dataset_getitem_single_ungrouped", lambda: ds_500[10]),
        BenchmarkSpec("dataset", "dataset_getitem_single_grouped", lambda: ds_500_grouped[10]),
        BenchmarkSpec("dataset", "dataset_iter_200_ungrouped", lambda: list(ds_200)),
        BenchmarkSpec("dataset", "dataset_iter_20_grouped", lambda: list(ds_200_grouped)),
        BenchmarkSpec("dataset", "dataset_is_single_col", lambda: ds_single.is_single("participant")),
        BenchmarkSpec("dataset", "dataset_is_single_group", lambda: ds_single_grouped.is_single_group()),
        BenchmarkSpec("dataset", "dataset_get_subset_kwargs", lambda: ds_500.get_subset(participant="p_001")),
        BenchmarkSpec("dataset", "dataset_get_subset_labels_50", lambda: ds_500.get_subset(group_labels=labels_50)),
        BenchmarkSpec(
            "dataset",
            "dataset_get_subset_grouped_10",
            lambda: ds_500_grouped.get_subset(group_labels=grouped_labels_10),
        ),
        BenchmarkSpec("dataset", "dataset_eq_500", lambda: ds_500 == ds_500_copy),
        BenchmarkSpec("dataset", "dataset_index_is_unchanged", lambda: ds_500.index_is_unchanged),
        # --- 6. End-to-End Evaluation & Helpers ---
        BenchmarkSpec("e2e", "scorer_serial_100", lambda: scorer_100(nested_pipe, ds_100)),
        BenchmarkSpec(
            "e2e", "validate_serial_100", lambda: validate(nested_pipe, ds_100, scoring=_score_func, progress_bar=False)
        ),
        BenchmarkSpec("e2e", "gridsearch_10x20", lambda: gs_10.optimize(ds_20)),
        BenchmarkSpec("e2e", "typed_iterator_500", run_typed_iter),
    ]
    return benchmarks


def _time_benchmark(spec: BenchmarkSpec) -> dict[str, Any]:
    fn = spec.fn
    # Warmup
    t0 = time.perf_counter()
    fn()
    single_time = time.perf_counter() - t0

    # Calibrate iterations per repeat so each repeat takes ~target_seconds
    if single_time <= 0:
        iters = 1000
    else:
        iters = max(1, min(100_000, int(spec.target_seconds / single_time)))

    # Extra warmup if fast
    if iters > 10:
        for _ in range(min(10, iters)):
            fn()

    per_op_us: list[float] = []
    gc.collect()
    for _ in range(spec.repeats):
        start = time.perf_counter()
        for _ in range(iters):
            fn()
        elapsed = time.perf_counter() - start
        per_op_us.append((elapsed / iters) * 1e6)

    return {
        "category": spec.category,
        "name": spec.name,
        "iters": iters,
        "repeats": spec.repeats,
        "median_us": statistics.median(per_op_us),
        "min_us": min(per_op_us),
        "mean_us": statistics.mean(per_op_us),
        "samples_us": per_op_us,
    }


def _fmt_us(us: float) -> str:
    if us >= 1_000_000:
        return f"{us / 1_000_000:.2f} s"
    if us >= 1_000:
        return f"{us / 1_000:.2f} ms"
    return f"{us:.2f} us"


def print_results(results: list[dict[str, Any]]) -> None:
    print(f"{'Category':<12} {'Benchmark':<34} {'Median':>12} {'Min':>12} {'Iters':>7}")
    print("-" * 81)
    for r in results:
        print(
            f"{r['category']:<12} {r['name']:<34} {_fmt_us(r['median_us']):>12} {_fmt_us(r['min_us']):>12} {r['iters']:>7}"
        )


def compare_results(base_path: Path, new_path: Path) -> None:
    base_data = json.loads(base_path.read_text())
    new_data = json.loads(new_path.read_text())
    base_map = {r["name"]: r for r in base_data["results"]}
    new_map = {r["name"]: r for r in new_data["results"]}

    print(f"{'Category':<12} {'Benchmark':<34} {'Before':>11} {'After':>11} {'Speedup':>9} {'Reduction':>10}")
    print("-" * 92)

    cat_ratios: dict[str, list[float]] = {}
    all_ratios: list[float] = []
    for r in base_data["results"]:
        name = r["name"]
        if name not in new_map:
            continue
        b = base_map[name]["median_us"]
        n = new_map[name]["median_us"]
        speedup = b / n if n > 0 else float("inf")
        reduction = (1.0 - n / b) * 100.0 if b > 0 else 0.0
        cat_ratios.setdefault(r["category"], []).append(speedup)
        all_ratios.append(speedup)
        print(f"{r['category']:<12} {name:<34} {_fmt_us(b):>11} {_fmt_us(n):>11} {speedup:>8.2f}x {reduction:>9.1f}%")

    print("-" * 92)
    if not all_ratios:
        print("\nNo comparable benchmarks found between the two result files.")
        return
    print("\nCategory geometric mean speedups:")
    for cat, ratios in cat_ratios.items():
        gmean = statistics.geometric_mean(ratios)
        red = (1.0 - 1.0 / gmean) * 100.0
        print(f"  {cat:<14} {gmean:>7.2f}x  ({red:>5.1f}% faster)")
    overall = statistics.geometric_mean(all_ratios)
    print(f"  {'OVERALL':<14} {overall:>7.2f}x  ({(1.0 - 1.0 / overall) * 100.0:>5.1f}% faster)")


def build_dl_benchmarks() -> list[BenchmarkSpec]:
    """Optional PyTorch & TensorFlow/Keras benchmarks (enabled via --include-dl)."""
    specs: list[BenchmarkSpec] = []

    class _ModelPipe(Pipeline):
        def __init__(self, model: Any, threshold: float = 0.5) -> None:
            self.model = model
            self.threshold = threshold

        def run(self, datapoint: Any) -> _ModelPipe:
            self.result_ = datapoint
            return self

    try:
        import torch
        from torch import nn
    except ImportError:
        torch = None
        nn = None

    if torch is not None and nn is not None:
        torch_small = nn.Sequential(nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 64))
        torch_large = nn.Sequential(
            nn.Linear(1024, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Linear(2048, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Linear(2048, 2048),
            nn.ReLU(),
            nn.Linear(2048, 128),
        )
        pipe_ts = _ModelPipe(torch_small)
        pipe_tl = _ModelPipe(torch_large)
        specs.extend(
            [
                BenchmarkSpec("dl", "clone_torch_small", lambda: clone(torch_small)),
                BenchmarkSpec("dl", "clone_torch_large_10M", lambda: clone(torch_large)),
                BenchmarkSpec("dl", "hash_torch_small", lambda: custom_hash(torch_small)),
                BenchmarkSpec("dl", "hash_torch_large_10M", lambda: custom_hash(torch_large)),
                BenchmarkSpec("dl", "safe_run_torch_small", lambda: pipe_ts.safe_run(1)),
                BenchmarkSpec("dl", "safe_run_torch_large_10M", lambda: pipe_tl.safe_run(1)),
            ]
        )

    try:
        from tensorflow import keras
    except ImportError:
        keras = None

    if keras is not None:
        keras_small = keras.Sequential(
            [
                keras.layers.Input(shape=(128,)),
                keras.layers.Dense(256, activation="relu"),
                keras.layers.BatchNormalization(),
                keras.layers.Dense(64),
            ]
        )
        keras_small(np.zeros((2, 128), dtype=np.float32))
        keras_large = keras.Sequential(
            [
                keras.layers.Input(shape=(1024,)),
                keras.layers.Dense(2048, activation="relu"),
                keras.layers.BatchNormalization(),
                keras.layers.Dense(2048, activation="relu"),
                keras.layers.Dense(2048, activation="relu"),
                keras.layers.Dense(128),
            ]
        )
        keras_large(np.zeros((2, 1024), dtype=np.float32))
        pipe_ks = _ModelPipe(keras_small)
        pipe_kl = _ModelPipe(keras_large)
        specs.extend(
            [
                BenchmarkSpec("dl", "clone_keras_small", lambda: clone(keras_small)),
                BenchmarkSpec("dl", "clone_keras_large_10M", lambda: clone(keras_large)),
                BenchmarkSpec("dl", "hash_keras_small", lambda: custom_hash(keras_small)),
                BenchmarkSpec("dl", "hash_keras_large_10M", lambda: custom_hash(keras_large)),
                BenchmarkSpec("dl", "safe_run_keras_small", lambda: pipe_ks.safe_run(1)),
                BenchmarkSpec("dl", "safe_run_keras_large_10M", lambda: pipe_kl.safe_run(1)),
            ]
        )

    return specs


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark TPCP hot paths.")
    parser.add_argument("--output", type=Path, help="Write JSON results to this path.")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("BEFORE", "AFTER"), help="Compare two JSON files.")
    parser.add_argument("--filter", type=str, default="", help="Only run benchmarks whose name/category matches.")
    parser.add_argument("--include-dl", action="store_true", help="Include optional PyTorch & Keras benchmarks.")
    parser.add_argument("--repeats", type=int, default=5, help="Number of timing repeats per benchmark.")
    parser.add_argument("--target-seconds", type=float, default=0.06, help="Target time per repeat.")
    args = parser.parse_args()

    if args.compare:
        compare_results(args.compare[0], args.compare[1])
        return 0

    specs = build_benchmarks()
    if args.include_dl:
        specs.extend(build_dl_benchmarks())
    if args.filter:
        flt = args.filter.lower()
        specs = [s for s in specs if flt in s.name.lower() or flt in s.category.lower()]

    results = []
    for spec in specs:
        spec.repeats = args.repeats
        spec.target_seconds = args.target_seconds
        results.append(_time_benchmark(spec))

    print_results(results)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "python": sys.version,
            "results": results,
        }
        args.output.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
