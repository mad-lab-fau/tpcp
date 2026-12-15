# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) (+ the Migration Guide),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

## [3.9.0] - 2026-12-15

### Added

- Measure code blocks with `tpcp.misc.measure_time()` or collect individual calls across algorithm classes
  with `tpcp.time_action_methods(...)`. Each call includes its warning and error context, leaving algorithm
  results unchanged. (https://github.com/mad-lab-fau/tpcp/pull/180)
- Use `tpcp.misc.hash_transparent_wraps` for instrumentation that preserves method behavior.
  The wrapper opts out of `custom_hash` while the original method and algorithm parameters still count.
  (https://github.com/mad-lab-fau/tpcp/pull/180)

### Fixed

- RAM caching on local algorithm classes preserves the original class hash for full results.
  Selecting specific results with `cache_only` still affects the local class hash.
  (https://github.com/mad-lab-fau/tpcp/pull/180)

## [3.8.0] - 2026-12-14

### Added

- `TypedIterator` and `BaseTypedIterator` accept a single `aggregations` callable that receives
  `(data_type, raw_results)` once per aggregation. Return a dictionary with a key for each result field.
  Matching keys populate `results_` and extra keys populate `additional_results_`. Values can have any type.
  Use `tpcp.misc.collect_iterator_results(data_type, raw_results)` to collect a list per field before applying
  your own aggregation. Named aggregations and default list output are unchanged.
  (https://github.com/mad-lab-fau/tpcp/pull/178, https://github.com/mad-lab-fau/tpcp/pull/179)

### Fixed

- When reusing a `TypedIterator` or a `BaseTypedIterator` subclass, reading `additional_results_` before
  `results_` could return values from the previous run. This dictionary holds named aggregations whose names
  are absent from the result dataclass. Starting a new main iteration now clears both caches.
  (https://github.com/mad-lab-fau/tpcp/pull/178)

### Breaking

- **For iterator subclass authors**, `BaseTypedIterator` no longer calls the removed `_get_default_agg` hook.
  If your subclass overrode it, fields without a named aggregation now produce lists. To keep your custom
  behavior, pass an `aggregations` callable that applies the former default to each field in
  `collect_iterator_results(data_type, raw_results)` and returns the resulting dictionary.
  (https://github.com/mad-lab-fau/tpcp/pull/178, https://github.com/mad-lab-fau/tpcp/pull/179)

## [3.7.0] - 2026-12-10

### Added

- Added `BaseTpcpObject.reset()` and `tpcp.reset()` to obtain a fresh copy of an algorithm or pipeline for inference
  with all results and non-parameter attributes removed. With `runtime_safety_checks=True` (the default), `reset()`
  delegates to deep `clone()`; with `runtime_safety_checks=False`, it returns a shallow copy across nested tpcp
  objects without deep-copying non-tpcp parameter objects (such as trained models, arrays, or DataFrames).
  (https://github.com/mad-lab-fau/tpcp/pull/177)

### Changed

- Massive performance improvements across all primitives.
  (https://github.com/mad-lab-fau/tpcp/pull/176)
- `Scorer`, `validate`, and `GridSearch` (when only tuning top-level or tpcp parameters) now use `reset()` semantics
  instead of unconditionally deep-cloning, so disabling `runtime_safety_checks` avoids deep-copying large read-only
  models during inference and grid evaluation while falling back to full `clone()` whenever a grid parameter targets
  a nested non-tpcp estimator, and keeping full deep cloning for optimization and caching.
  (https://github.com/mad-lab-fau/tpcp/pull/177)

### Breaking

- **Approved config flag rename (`action_safety_checks` → `runtime_safety_checks`):** Renamed the runtime configuration
  key and keyword argument in `get_config`, `set_config`, and `config_context` from `action_safety_checks` to
  `runtime_safety_checks`. The unified flag controls both runtime action checks (`make_action_safe` /
  `Pipeline.safe_run`) and whether `reset()` deep-clones (`True`, default) or shallow-copies (`False`). Explicit
  `clone()` calls and optimization checks remain unaffected. Update callers from `action_safety_checks=` to
  `runtime_safety_checks=`.
  (https://github.com/mad-lab-fau/tpcp/pull/177)

### Migration Guide

- **Update `action_safety_checks` to `runtime_safety_checks`:** Replace `action_safety_checks=` in `set_config(...)`
  and `config_context(...)` (and `get_config()["action_safety_checks"]`) with `runtime_safety_checks`.
- **Switch inference `.clone()` calls to `.reset()` (recommended):** In custom `Pipeline.run` and `Algorithm` action
  methods, replace `.clone()` calls that only create a fresh instance for inference (e.g., `self.algorithm.clone()`
  before `.detect(...)`) with `.reset()`. Keep `.clone()` before code that mutates parameters (`self_optimize`,
  `set_params`). Updating existing pipelines is strongly recommended to unlock shallow-copy speedups for large models
  and arrays.
- **Recommended workflow for performance-critical work:** Keep `runtime_safety_checks=True` (the default) during
  development, unit tests, and initial smoke tests to catch parameter mutations and state leaks, then disable it with
  `tpcp.config_context(runtime_safety_checks=False)` or `tpcp.set_config(runtime_safety_checks=False)` for
  performance-critical evaluations, grid searches, and inference runs.
  See the [General Concepts guide](https://tpcp.readthedocs.io/en/latest/guides/general_concepts.html#runtime-safety-checks-and-performance)
  and the [Action Safety & Resetting example](https://tpcp.readthedocs.io/en/latest/auto_examples/recipies/_09_action_safety.html)
  for details.

## [3.6.0] - 2026-12-07

### Added

- Added `tpcp.validate.train_test_split(splitter, dataset)` to return train and test group labels from a
  native splitter configured with exactly one fold.
  (https://github.com/mad-lab-fau/tpcp/pull/170)
- Added optional `train_selector` and `test_selector` callbacks to `DatasetSplitter` to select subsets after
  groupwise fold assignment. Each callback receives only its assigned side, and selecting labels outside that
  side raises `ValueError`. Both default to `None`, preserving the existing assignments.
  (https://github.com/mad-lab-fau/tpcp/pull/171)

- Added a clinical evaluation walkthrough that compares hospital-only and hospital-plus-home training
  on home recordings from held-out participants.
  (https://github.com/mad-lab-fau/tpcp/pull/170)

### Changed

- `GridSearchCV(pure_parameters=True)` now discovers `PureParameter` annotations recursively inside objects
  marked as `OptimizableParameter`, including composite children. Explicit annotations on the containing
  object take precedence, including non-optimizable subtree overrides. Descendants of objects replaced in the
  search grid remain training parameters unless explicitly declared pure on the pipeline or passed by name.
  Existing `True` users whose pipeline training uses a child's pure parameters should override those annotations
  on the pipeline or pass an explicit list to retain top-level-only discovery.
  (https://github.com/mad-lab-fau/tpcp/pull/170)

## [3.5.0] - 2026-10-21

### Added

- Added `get_config`, `set_config`, and `config_context` with `action_safety_checks=True` by default.
  Set it to `False` to disable all checks in `make_action_safe` and `Pipeline.safe_run`, including parameter hashes,
  return-type checks, result checks, and action-registration warnings. Cloning and optimization checks are unaffected.
  Configuration is scoped to the current execution context and propagated through `tpcp.parallel.delayed` to process
  tasks. Use `tpcp.parallel.Parallel` with that wrapper for propagation in serial and thread execution too.
  Each worker task restores its previous settings even on failure; nested `config_context` scopes do the same.
  (https://github.com/mad-lab-fau/tpcp/pull/167)

### Changed

- Action safety checks, dataset equality, and aggregator configuration comparisons now hash shallow parameter
  dictionaries. Hashing already includes each parameter object's serialized nested state, so flattened descendant
  entries were redundant. Public `get_params` behavior, cache implementation, and nested parameter selection for optimization
  checks are unchanged.
  (https://github.com/mad-lab-fau/tpcp/pull/167)
- Hashing local and non-importable classes excludes class annotation metadata and tpcp validation caches without
  evaluating type hints. This applies to tpcp and external classes on all supported Python versions and prevents
  bookkeeping changes from falsely appearing to mutate a parameter. Methods, other class attributes, and serialized
  instance state remain part of the hash.
  (https://github.com/mad-lab-fau/tpcp/pull/167)

### Breaking

- **Approved shallow parameter hashing change:** Action checks, dataset equality, and aggregator configuration
  comparisons now rely on the serialized state of parameter objects, including nested tpcp objects and fitted sklearn
  models. Nested parameters exposed by `get_params` but omitted from custom serialization are no longer compared
  separately. Include all relevant parameter state in custom serializers to retain mutation detection and configuration
  comparisons.
  (https://github.com/mad-lab-fau/tpcp/pull/167)
- **Approved annotation metadata exclusion:** Class annotations and their lazy evaluation caches no longer affect
  fallback class hashes. Editing annotations alone does not invalidate a content key or trigger a parameter mutation
  error. If a setting must affect these checks or cache keys, expose it as ordinary parameter state. Existing keys for
  affected local classes may change once.
  (https://github.com/mad-lab-fau/tpcp/pull/167)

## [3.4.0] - 2026-10-13

### Breaking

- `worker_id` is now reserved for the Optuna objective execution keyword. This is an explicitly approved
  compatibility exception. If an existing custom objective uses that parameter name for another purpose,
  rename it before upgrading. Objectives without `worker_id` keep their original calling convention.

### Added

- Custom Optuna objectives can declare a `worker_id` keyword argument to receive their logical trial-chunk index
  automatically. `worker_id` is reserved for this execution argument; objectives without it keep their original
  calling convention. Serial execution uses ID 0.
  (https://github.com/mad-lab-fau/tpcp/pull/163)
- A multi-GPU Optuna recipe with a configured GPU list, device selection inside each objective,
  CPU/GPU job-count selection, and a separate UUID-named local study database for each run.

### Changed

- Optuna optimization with multiple process workers runs every trial in a worker, including the first trial.
  Worker initializers therefore apply to all trial objectives, and a zero trial budget no longer
  executes an extra trial in the main process. Trial allocation uses the effective joblib worker count
  so negative `n_jobs` values receive the requested trial budget. Final optimization remains in the main process.
  `OptunaSearch` derives its score type from stored trial metadata, including during callbacks and final optimization.
  Result exports preserve rows for running trials whose score metadata is not available yet.
  Parallel sampler sequences can differ from earlier versions because the first trial now uses a worker seed.

## [3.3.0] - 2026-10-09

### Breaking

- `CombinedSplitter.parts` now requires named composite entries. This is an explicitly approved
  breaking change. Replace each `(selector, splitter)` with
  `("name", SubsetSplitter(selector, splitter))`, importing `SubsetSplitter` from `tpcp.validate`.
  `SubsetSplitter` is itself a dataset splitter, usable directly as `cv`. `CombinedSplitter`
  accepts any named `BaseDatasetSplitter`, including `NoSplit` and nested `CombinedSplitter` objects.
  Replace one part with `set_params(parts__name=new_splitter)` or update nested values with
  `set_params(parts__name__splitter__n_splits=3)`. Selectors and splitters can also be replaced
  through `parts__name__selector` and `parts__name__splitter`. Use unique names without `__`.
  Raw sklearn splitters and positional fold lists remain supported inside `SubsetSplitter`.
  Use an explicit `DatasetSplitter` child when grouping or stratification by dataset index
  columns is needed. Raw `KFold` children can be replaced through `parts__name__splitter`.
  (https://github.com/mad-lab-fau/tpcp/pull/161)

## [3.2.0] - 2026-10-08

### Breaking

- `hybrid_cache` now defaults to `evict_before_load=True` for bounded RAM caches, an explicitly approved
  change to the previous default. On a miss at capacity it releases the oldest key and result before
  loading from disk or computing a replacement. Failed loads do not restore the evicted entry.
  Pass `evict_before_load=False` to keep the previous `functools.lru_cache` behavior.
  Disabled, zero-size, and unbounded caches are unaffected. Concurrent and recursive loads run outside
  the bookkeeping lock and can compute the same key more than once. This reduces cache-owned memory
  retention without guaranteeing a process memory limit or forcing garbage collection.
  (https://github.com/mad-lab-fau/tpcp/issues/159, https://github.com/mad-lab-fau/tpcp/pull/160)

## [3.1.0] - 2026-09-28

### Added

- `NoSplit(None)` can take its fold count from another child of `CombinedSplitter`. At least one child must report an
  integer fold count, and all reported counts must match.
  (https://github.com/mad-lab-fau/tpcp/pull/156)
- `BaseDatasetSplitter.split(dataset, n_splits=None)` accepts an optional requested fold count, and
  `get_n_splits(dataset)` can return `None` for splitters that require a count at split time.
  (https://github.com/mad-lab-fau/tpcp/pull/156)

## [3.0.0] - 2026-09-28

### Breaking

- Python 3.11, pandas 3.0, and NumPy 1.26 are now the minimum supported versions. Upgrade these dependencies
  before upgrading tpcp. Projects that must remain on older versions should pin to a release published before
  this change.

### Added

- Added an ECG example showing how `PureParameter` lets `GridSearchCV` reuse training across
  postprocessing parameter values.
  (https://github.com/mad-lab-fau/tpcp/pull/155)
- `GridSearchCV` and the default final optimization of `CustomOptunaOptimize` now expose the information returned by
  `self_optimize_with_info` as `optimization_info_`.
  (https://github.com/mad-lab-fau/tpcp/pull/153)
- Added `hybrid_cache(..., fast_inaccurate_hashing=True)` to opt in to fast, best-effort hashing for
  RAM and disk lookups. Fast RAM keys are computed once per argument per call, and fast disk keys
  are isolated from default cache entries. Default hashing and joblib function-code invalidation
  are retained. Both modes use pickle-based object traversal with different digest algorithms.
  (https://github.com/mad-lab-fau/tpcp/issues/143)
- `NoSplit` repeats one selected train/test assignment for a required positive fold count. `CombinedSplitter` applies
  child splitters to selected dataset parts and combines corresponding folds by group label.
  (https://github.com/mad-lab-fau/tpcp/pull/148)

### Changed

- **Breaking:** Native tpcp splitters now return train and test lists of dataset group labels from `split(dataset)`.
  Replace positional access such as `dataset[train]` with `dataset.get_subset(group_labels=train)`. Raw sklearn
  splitters still work as `cv` arguments to `cross_validate` and `GridSearchCV`.
  (https://github.com/mad-lab-fau/tpcp/pull/148)
- **Breaking:** `Dataset.get_subset(group_labels=...)` now requires group-label tuples with the dataset's grouping
  arity. For one-column datasets, replace scalar labels such as `["alice"]` with `[("alice",)]`.
  (https://github.com/mad-lab-fau/tpcp/pull/148)
- **Breaking:** Positional fold assignments supplied as `cv` must be an explicit list. Convert a generator or other
  iterable with `list(folds)` before passing it to `DatasetSplitter`, `CombinedSplitter`, `cross_validate`, or
  `GridSearchCV`.
  (https://github.com/mad-lab-fau/tpcp/pull/148)

- **Breaking, approved plain representation change:** All tpcp objects now show required and changed constructor
  parameters, with simple values before nested and other complex values. Long representations wrap across lines;
  DataFrame, Series, Index, and array parameters show their structure instead of their contents. Results and other
  instance attributes stay out of the representation. Valued aggregators retain their previous `(value)` suffix.
  Datasets use the same parameter layout, followed by `Index [N groups/rows]` and the index DataFrame, grouped when
  applicable. Use `get_params(deep=False)` to inspect every parameter and `aggregator.get_value()` to inspect a wrapped
  value. The Jupyter dataset HTML representation is unchanged.
  (https://github.com/mad-lab-fau/tpcp/issues/11)
- **Breaking:** `Scorer` now uses `numpy.nanmean` for scores without an explicit aggregator, ignoring NaN scores.
  Pass `default_aggregator=mean_agg` to keep the previous mean behavior.
  (https://github.com/mad-lab-fau/tpcp/pull/145)
- **Breaking, approved hashing default change:** `tpcp.misc.custom_hash` now uses XXH3-128 by default for
  fast, best-effort change detection, including algorithm safety checks. Object traversal and array/
  DataFrame storage representation are preserved, and all values are read. Default digest values change,
  so regenerate stored fingerprints or explicitly pass `hash_name="md5"` to retain the previous behavior.
  Explicit `"sha1"`
  also retains its legacy behavior. Default `hybrid_cache` hashing remains unchanged.
  (https://github.com/mad-lab-fau/tpcp/issues/143)

### Fixed

- `Dataset[NamedTuple]` now checks supplied `subset_index` column names and order against the declared label fields.
  (https://github.com/mad-lab-fau/tpcp/pull/154)
- Fixed `TestAlgorithmMixin` passing the algorithm instance twice when its action method already uses
  `@make_action_safe`.
  (https://github.com/mad-lab-fau/tpcp/pull/146)

## [2.3.0] - 2026-07-22

### Added

- Added `tpcp.parallel.Parallel` and public parallel side-channel registration. Together with
  `tpcp.parallel.delayed`, this restores per-task state and returns side-channel data from successful workers
  without changing task return values.
  (https://github.com/mad-lab-fau/tpcp/pull/138)
- Added an optional `train_dataset_transform` callable to `Optimize` and `GridSearchCV` for fold-local training-data
  augmentation and subsampling.
  (https://github.com/mad-lab-fau/tpcp/pull/137)
- Added `DatasetWrapperMixin` to implement datasets that lazily transform another dataset while preserving a shared
  domain-specific dataset interface.
  (https://github.com/mad-lab-fau/tpcp/pull/137)
- Added an advanced recipe showing how to expose predefined parameters and pretrained models for algorithms.
  (https://github.com/mad-lab-fau/tpcp/pull/133)
- Added `tpcp.misc.warning_error_context`, a stackable context manager for enriching warnings and exceptions with
  structured context metadata.
  Contexts retain warning, error, and `print_with_context` records for later inspection, and an outer record-only mode
  can collect contextual diagnostics without emitting warning or progress output. Contexts can also be started and
  stopped explicitly when a long script should not be indented under a `with` statement.
  This is now used by validation, cross-validation, grid search, scorer datapoint loops, typed iterator warning
  contexts, and Optuna trial evaluation to make failures and warnings identify the active fold, parameter candidate,
  datapoint, trial, or iterator item.
  (https://github.com/mad-lab-fau/tpcp/pull/131)

### Changed

- **Breaking:** Names beginning with `__tpcp_internal__.` are now reserved for TPCP parallel callbacks and side
  channels. `register_global_parallel_callback`, `remove_global_parallel_callback`, and the new side-channel
  registration functions reject names using this prefix. Existing user registrations with this prefix must be
  renamed.
  (https://github.com/mad-lab-fau/tpcp/pull/138)
- All parallel execution inside TPCP now uses the context-aware `tpcp.parallel.Parallel`. Python warning filters,
  warning/error contexts, and global cache setup are restored automatically in workers; successful side-channel data
  is recovered in the parent process.
  (https://github.com/mad-lab-fau/tpcp/pull/138)
- `Scorer` now adds structured iteration context to warnings and errors raised by custom score aggregators and
  single-score callbacks.
  (https://github.com/mad-lab-fau/tpcp/pull/138)
- **Breaking:** Warnings and errors from `validate`, `cross_validate`, `GridSearch`, `GridSearchCV`, `Scorer`,
  `TypedIterator`, and Optuna optimization now use contextualized warning text and exception notes instead of the
  previous ad-hoc error strings.
  Code or tests that match exact warning or exception messages need to be updated.
  (https://github.com/mad-lab-fau/tpcp/pull/131, https://github.com/mad-lab-fau/tpcp/pull/138)
- **Breaking:** The private `_score` and `_optimize_and_score` helpers no longer accept `error_info` or `context`.
  Callers that need diagnostic context must activate `warning_error_context` while constructing the delayed task.
  (https://github.com/mad-lab-fau/tpcp/pull/131, https://github.com/mad-lab-fau/tpcp/pull/138)

## [2.2.1] - 2026-06-15

### Fixed

- Fixed `validate` overwriting multiprocessing parameters configured on explicit `Scorer` instances.
  (https://github.com/mad-lab-fau/tpcp/pull/129)
- Improved snapshot test mismatch reporting to include the snapshot file path and detailed comparator output for
  DataFrame, NumPy array, and string snapshot failures.

## [2.2.0] - 2026-03-09

### Added

- Added distributable tpcp agent skills under `skills/tpcp` together with the `tpcp install-skills` CLI command to
  install them into a project's `.agent` folder.
  (https://github.com/mad-lab-fau/tpcp/pull/126)
- Added a dedicated multiprocessing caveats guide covering process-local state, worker reuse, serialization issues,
  and practical debugging advice.
  (https://github.com/mad-lab-fau/tpcp/pull/126)

### Fixed

- Fixed multiple API docs/docstrings around `Algorithm`, `Pipeline`, and `Dataset` behavior to better reflect the
  actual tpcp interfaces and caveats.
  (https://github.com/mad-lab-fau/tpcp/pull/126)

## [2.1.2] - 2026-02-21

### Fixed

- Fixed the docs build path setup after the `src/` layout migration by adding the repository root to Sphinx's import path, allowing gallery examples to import from the `examples` package again.

## [2.1.1] - 2026-02-21

### Fixed

- Fixed parameter annotation detection on Python 3.14 for `OptiPara` and other parameter marker types.
- Fixed snapshot datetime sanitization to stay compatible with recent pandas behavior and Python 3.14 test runs.
- Fixed test assertions around warning checks to be compatible with pytest 8.

### Changed

- Migrated project tooling from Poetry to uv (locking, CI, docs build, publishing, and developer commands).
- Added Python 3.14 to the CI test matrix.
- Moved the package to `src/tpcp` and switched the build backend to `uv_build`.

## [2.1.0] - 2025-07-24

### Changed

- (Potential Breaking): We now check explicitly, if classes follow the "rules of tpcp" and simply forward or set parameters
  without modifying them. Before, we just "hoped" that this is the case.
  If you had classes that did not follow these rules, you will now get an error.

### Added

- The `DatasetSplitter` now auto selects a proper splitter based on inputs and attempts to validate if the passed 
  splitter supports the features needed.


## [2.0.0] - 2024-10-24

### Added

- The global cache helper now support algorithms with multiple action methods by specifying the name of the action 
  method you want to cache.
  (https://github.com/mad-lab-fau/tpcp/pull/118)
- Global disk cache helper should now be able to cache the action methods of algorithm classes defined in the main 
  script.
  (https://github.com/mad-lab-fau/tpcp/pull/118)
- There are new builtin `FloatAggregator` and `MacroFloatAggregator` that should cover many of the use cases that 
  previously required custom aggregators.
  (https://github.com/mad-lab-fau/tpcp/pull/118)
- Scorers now support passing a `final_aggregator`. This is called after all scoring and aggregation happens and allows
  to implement complicated "meta" aggregation that depends on the results of all scores of all datapoints.
  Note, that we are not sure yet, if this should be used more as an escape hedge and overusing it should be considered
  an anti-pattern, or if it is exactly the other way around.
  We need to experiment in a couple of real-life applications to figure this out.
  (https://github.com/mad-lab-fau/tpcp/pull/120)
- Dataset classes now have a proper `__equals__` implementation.
  (https://github.com/mad-lab-fau/tpcp/pull/120)

### Changed

- Relative major overhall of how aggregator in scoring functions work. Before, aggregators were classes that were 
  initialized with the value of a score. Now they are instances of a class that is called with the value of a score.
  This change allows it to create "configurable" aggregators that get the configuration at initialization time.
  (https://github.com/mad-lab-fau/tpcp/pull/118)
  This comes with a couple of breaking changes:
  - The most "user-facing" one is that the `NoAgg` aggregator is now called `no_agg` indicating that it is an instance 
    of a class and not a class itself.
  - All custom aggregators need to be rewritten, but you will likely find, that they are much simpler now.
    (see the reworked examples for custom aggregators)

### Fixed

- Fixed massive performance regression in version 0.34.1 affecting people that had tensorflow or torch installed, but 
  did not use it in their code.
  The reason for that was, that we imported the two modules in the global scope, which caused importing tpcp to be very
  slow.
  This was particularly noticeable in case of multiprocessing, as the module was imported in every worker process.
  We now only import the module, within the clone function and only, if you had imported it before.
  (https://github.com/mad-lab-fau/tpcp/pull/118)
- The custom hash function now has a different way of hashing functions and classes defined in local scopes.
  This should prevent strange pickling errors from just using "tpcp" normally.
  (https://github.com/mad-lab-fau/tpcp/pull/118)

### Removed

- `score` functions implemented directly as method on the pipeline class are no longer supported.
  Score functions now need to be independent functions that take a pipeline instance as their first argument. 
  For this reason, it is also no longer supported to pass `None` as argument to `scoring` in any validate or optimize 
  method.
  (https://github.com/mad-lab-fau/tpcp/pull/120)


## [1.0.1] - 2024-10-18

Fixes names of optional dependency groups. That should resolve install issues when using uv as package manager.

## [1.0.0] - 2024-07-03

Note: This is a major version bump, because we have quite substantial breaking changes. The 1.0 should not signal that we
are now feature complete. Though the core APIs have been mostly stable for quite some time now.

### BREAKING CHANGE

- Instead of the (annoying) `mock_label` and `group_label` arguments, all functions that take a cv-splitter as input,
  can now take an instance of the new `DatasetSplitter` class, which elegantly handles grouping and stratification and
  also removes the need of forwarding the `mock_label` and `group_label` arguments to the underlying optimizer.
  The use of the `mock_label` and `group_label` arguments has been removed without depreciation.
  (https://github.com/mad-lab-fau/tpcp/pull/114)
- All classes and methods that "grid-search" or "cross-validate" like output (`GridSearch`, `GridSearchCv`, `cross_validate`, `validate`)
  have updated names for all their output attributes.
  In most cases the output naming has switched from a single underscore to a double underscore to separate the different
  parts of the output name to make it easier to programmatically access the output.
  (https://github.com/mad-lab-fau/tpcp/pull/117)

## [0.34.1] - 2024-07-02

### Fixed
- The torch hasher was not working at all. This is hopefully fixed now.
- The tensorflow clone method did not work. Switched to specialized implementation that hopefully works.


## [0.34.0] - 2024-06-28

### Added

- Dataset classes are now generic and allow you to provide the group-label tuple as generic. This allows for better type 
  checking and IDE support. (https://github.com/mad-lab-fau/tpcp/pull/113)

### Changed/Fixed

- The snapshot utilities are much more robust now and rais appropriate errors when the stored dataframes have 
  unsupported properties. (https://github.com/mad-lab-fau/tpcp/pull/112)

## [0.33.1] - 2024-06-14

- Only warning about global caching once.

## [0.33.0] - 2024-05-23

### Added

- ``custom_hash`` the internally used hashing method based on pickle is now part of the public API via ``tpcp.misc``.
- ``DummyOptimize`` allows to ignore the warning that it usually throws.

### Changed

- Relative large rework of the TypedIterator. We recommend to reread the example.

## [0.32.0] - 2024-04-17

- The snapshot plugin now supports a new command line argument `--snapshot-only-check` that will fail the test if no
  snapshot file is found. This is useful for CI/CD pipelines, where you want to ensure that all snapshots are up to 
  date.
- The snapshot plugin is now installed automatically when you install tpcp. There is no need to set it up in the conftest
  file anymore.

## [0.31.2] - 2024-02-01

### Fixed

- TypedIterator does not run into a RecursionError anymore, when attributes with the wrong name are accessed.

## [0.31.1] - 2024-02-01

### Fixed

- TypedIterator now skips aggregation when no values are provided

## [0.31.0] - 2024-01-31

## Changed

- The TypedIterator now has a new `results_` attribute and has improved typing to allow for better IDE integration.

## [0.30.3] - 2024-01-23

### Fixed

- Downgraded minimum version of sklearn to 1.2.0 to avoid version conflicts with other packages.

## [0.30.2] - 2024-01-23

### Changed

- Better typing and Docstrings for the new functions introduced in 0.30.0

## [0.30.0] - 2024-01-23

### Added

- Added a new `classproperty` that allows to define class level properties equivalent to `@property` for instances.
- Added a new `set_defaults` decorator that allows to modify the default values or a function or class init.

## [0.29.0] - 2023-12-19

### Added

- Added a new `hybrid_cache` that allows to cache in RAM and Disk at the same time.

## [0.28.0] - 2023-12-19

### Changed

- The minimal version of pandas was reduced to 1.3. It still seems to work with that minimal version and this avoids 
  version conflicts with other packages.

### Added

- Helper to perform global caching of algorithm actions.
  This can be helpful to cache results of algorithms that are deeply nested within other methods or algorithms that are
  called multiple times withing the same pipeline.
  (https://github.com/mad-lab-fau/tpcp/pull/103)
- Clone now supports recursive cloning of dicts.
  This allows the theoretical use of dictionaries as parameters.

### Removed

- The test that checks if all mutable defaults are wrapped in `CloneFactory` is now removed.
  This check is performed at runtime anyway.

## [0.27.0] - 2023-11-09

### Added

- The TypedIterator (introduced in 0.26.0) now hase a base class (BaseTypedIterator), that can be used to implement 
  custom iterators that can get custom inputs to the `iterate` method, that are then further processed before the actual
  iteration.

## [0.26.2] - 2023-11-05

### Fixed

- Now actually fixed the pytest registration of the testing modules.

## [0.26.1] - 2023-11-05

### Fixed

- The testing modules are now registered as pytest files, which should result in verbose assert statements, making 
  debugging easier.

## [0.26.0] - 2023-11-03

### Added

- TypedIterator (https://github.com/mad-lab-fau/tpcp/pull/100): A new helper that makes iterating over things and accumulating results much easier.

### Changed

- Improved typing of "safe" decorators (https://github.com/mad-lab-fau/tpcp/pull/100).
  This should fix wrong IDE typehints.
- Now using py39 type typehints

## [0.25.1] - 2023-10-25

### Fixed

- Ignored names in the testing mixin are now correctly ignored both-ways.
  I.e. it allows to document additional parameters as well, not just leave out parameters.

## [0.25.0] - 2023-10-24

### Added

- The Scorer class now has the ability to score datapoints in parallel.
  This can be enabled by setting the `n_jobs` parameter of the `Scorer` class to something larger than 1.
  (https://github.com/mad-lab-fau/tpcp/pull/95)
- The `PyTestSnapshotTest` class does now support comparing dataframes with datetime columns.
  (https://github.com/mad-lab-fau/tpcp/pull/97)
- The `validate` function was introduced to enable validation of an algorithm on arbitrary data without parameter 
  optimization.
  (https://github.com/mad-lab-fau/tpcp/pull/99)
- Fixed the bug that the functions `optimize` and `cross_validate` were crashing when `progress_bar` was deactivated.
- New example about caching.
  (https://github.com/mad-lab-fau/tpcp/pull/98)

### Changed

- In line with numpy and some other packages, we drop Python 3.8 support


## [0.24.0] - 2023-09-08

For all changes in this release see: https://github.com/mad-lab-fau/tpcp/pull/85

### Deprecated

- The properties `group` and `groups` of the `Dataset` class are deprecated and will be removed in a future
  release.
  They are replaced by the `group_label` and `group_labels` properties of the `Dataset` class.
  This renaming was done to make it more clear that these properties return the labels of the groups and not the 
  groups themselves.
- The `create_group_labels` method of the `Dataset` class is deprecated and will be removed in a future release.
  It is replaced by the `create_string_group_labels` method of the `Dataset` class.
  This renaming was done to avoid confusion with the new names for `groups` and `group`

### Added

- Added `index_as_tuples` method to the `Dataset` class.
  It returns the full index of the dataset as a list of named tuples regardless of the current grouping.
  This might be helpful to extract the label information of a datapoint, when `group` requires to handle multiple cases,
  as your code expects the dataset in different grouped versions.

### Changed

- **BREAKING CHANGE (with Deprecation)**: The `group` property of the `Dataset` class is now called `group_label`.
- **BREAKING CHANGE**: The `group_label` property now always returns named tuples of strings
  (even for single groups where it used to return strings!).
- **BREAKING CHANGE (with Deprecation)**: The `groups` property of the `Dataset` class is now called `group_labels`.
- **BREAKING CHANGE**: The `group_labels` property always returns a list of named tuples of strings
  (even for single groups where it used to return a list of strings!).
- **BREAKING CHANGE**: The parameter `groups` of the `get_subset` method of the `Dataset` class is now called
  `group_labels` and always expects a list of named tuples of strings.

## [0.23.0] - 2023-08-30

### Added
- We migrated some testing utilities from other libraries to tpcp and exposed some algorithm test helper
  that previously only existed in the tests folder via the actual tpcp API.
  This should make testing algorithms and pipelines developed with tpcp easier.
  These new features are now available in the `tpcp.testing` module.
  (https://github.com/mad-lab-fau/tpcp/pull/89)

## [0.22.1] - 2023-08-30

### Fixed
- The `safe_optimize` parameter of `GridSearchCV` is now correctly used during reoptimization.
  Before, it was only forwarded to the `Optimize` wrapper during the actual Grid-Search, but not during the final
  reoptimization.

## [0.22.0] - 2023-08-25

### Added

- Official support for tensorflow/keras. The custom hash function now manages tensorflow models explicitly.
  This makes it possible again to use the `make_action_safe` and `make_optimize_safe` decorators with algorithms and 
  pipelines that have tensorflow/keras models as parameters.
  (https://github.com/mad-lab-fau/tpcp/pull/87)
- Added a new example for tensorflow/keras models.
  (https://github.com/mad-lab-fau/tpcp/pull/87)

## [0.21.0]

YANKED RELEASE

## [0.20.1] - 2023-07-25

### Fixed

- Fixed regression introduced in 0.19.0, which resulted in optimizers not beeing correctly cloned per fold.
  In result, each CV fold would overwrite the optimizer object of the previous fold.
  This did not affect the reported results, but the returned optimizer object was not the one that was used to calculate
  the results.

## [0.20.0] - 2023-07-24

### Changed

- **BREAKING CHANGE**: The way how all Optuna based optimizer work has been changed.
  Instead of passing a function, that returns a study, you now need to pass a function that returns the parameters of a
  study.
  Creating the study is now handled by tpcp internally to avoid issues with multiprocessing.
  This results in two changes.
  The parameter name for all optuna pipelines has changed from `create_study` to `get_study_params`.
  Further, the expected call signature changed, as `get_study_params` now gets a seed as argument.
  This seed should be used to initialize the random number generator of the sampler and pruner of a study to ensure
  that each process gets a different seed and sampling process.
  (https://github.com/mad-lab-fau/tpcp/pull/80)
  
  To migrate your code, you need to change the following:
  
  OLD:

  ```python
  def create_study():
      return optuna.create_study(sampler=RandomSampler(seed=42))
  
  OptunaSearch(..., create_study=create_study, ...)
  ```
  
  NEW:

  ```python
  def get_study_params(seed: int):
      return dict(sampler=RandomSampler(seed=seed))
  
  OptunaSearch(..., get_study_params=get_study_params, random_seed=42, ...)
  ```
     

## [0.19.0] - 2023-07-06

### Added

- All optimization methods that do complicated loops (over parameters or CV-Folds) now raise new custom error messages
  (OptimizationError and TestError) if they encounter an error.
  These new errors have further information in which iteration of the loop the error occurred and should make it easier
  to debug issues.
- When a scorer fails, we now print the name (i.e. the group) of the datapoint that caused the error.
  This should make it easier to debug issues with the scorer.

### Changed

- We dropped support for joblib<0.13.0. due to some changes in the API. We only support the new API now, which allowed 
  us to simplify some of the multiprocessing code.

## [0.18.0] - 2023-04-13

### Fixed
- When `super().__init__()` is called before all parameters of the child class are initialized, we don't get an error 
  anymore.
  Now all classes remember their parameters when they are defined and don't try to access parameters that are not 
  defined in their own init.
  (https://github.com/mad-lab-fau/tpcp/pull/69)

### Changed
- Validation is now performed recursively on all subclasses. Note like before validation is still only performed once 
  per class.
  But with this change, we can also validate base classes that are not used directly.
  (https://github.com/mad-lab-fau/tpcp/pull/70)

### Added
- We validate now, if a child class implements all the parameters of its parent class.
  While not strictly necessary, this is a sign of bad design, if not done.
  It could also lead to issues with tpcps validation logic.
  (https://github.com/mad-lab-fau/tpcp/pull/70)
- It is now possible to hook into the validation and perform custom validation of classes.
  (https://github.com/mad-lab-fau/tpcp/pull/70)
- The dataset class now activly triggers validation and checks if the dataset subclass implements `groupby_cols` and 
  `subset_index`.


## [0.17.0] - 2023-03-24

### Added
- We now have a workaround for global configuration that should be passed to worker processes when using 
  multiprocessing.
  This is a workaround to a [joblib issue](https://github.com/joblib/joblib/issues/1071) and is quite hacky.
  If you want to use this feature with your own configs you can use `tpcp.parallel.register_global_parallel_callback`.
  If you need to write your own parallel loop using joblib, you need to use `tpcp.parallel.delayed` instead of
  `joblib.delayed`.
  (https://github.com/mad-lab-fau/tpcp/pull/65)

## [0.16.0] - 2023-03-21

### Changed
- We are now raising an explicit ValidationError, if any of the parameters of a class have a trailing underscore, as 
  this syntax is reserved for result objects.
  (https://github.com/mad-lab-fau/tpcp/pull/63)

### Added
- The Optuna search methods have new parameter called `eval_str_paras` that allows to automatically turn categorical 
  string parameters into python objects.
  This can be usefull, if you want to select between complex objects and not just strings in your parameter search.
  To use this in your subclasses, you need to wrap the use of `trial.params` with `self.sanitize_params(trial.params)`.
  (https://github.com/mad-lab-fau/tpcp/pull/64)

## [0.15.0] - 2023-02-07

### Added
- GridSearch and GridSearchCV now have the option to pick the parameters with the lowest score if desired.
  This is useful, if your metric represents an error and you want to pick the parameters that minimize the error.
  To do that, you can set the `return_optimized` parameter of these classes to the name of metric prefixed with a `-`.
  (e.g. `return_optimized="-rmse"`).
  (https://github.com/mad-lab-fau/tpcp/pull/61)
- A new Optimization Algorithm called `OptunaSearch`. This is a (nearly) drop-in replacement for `GridSearch` using 
  Optuna under the hood.
  It can be used to quickly implement parameter searches with different samplers for non-optimizable algorithms.
  (https://github.com/mad-lab-fau/tpcp/pull/57)

### Changed
- In this release we added multiple safe guards against edge cases related to non-deterministic dataset indices.
  Most of these changes are internal and should not require any changes to your code.
  Still, they don't solve all edge cases. Make sure your index is deterministic ;)
  (https://github.com/mad-lab-fau/tpcp/pull/62)
  - The index of datasets objects are now cached
    The first time `create_index` is called, the index is stored in `subset_index` and used for subsequent calls.
    This should avoid the overhead of creating the index every time (in particular if the index creation requires IO).
    It should also help to avoid edge cases, where `create_index` is called multiple times and returns different results.
  - When `create_index` of a dataset is called, we actually call it twice now, to check if the index is deterministic.
    Having a non-deterministic index can lead to hard to debug issues, so we want to make sure that this is not the case.
    It could still be that the index changes when using a different machine/OS (which is not ideal for reproducibility),
    but this should prevent most cases leading to strange issues.
  - Internally, the `_optimize_and_score` method now directly gets the subset of the dataset, instead of the indices of 
    the train and test set.
    This should again help to avoid issues, where the index of the dataset changes between calculating the splits and 
    actually retrieving the data.

## [0.14.0] - 2023-02-01

### Added
- Custom Aggregators can now use the `RETURN_RAW_SCORES` class variable to specify, if their raw input scores should be 
  returned.
  (https://github.com/mad-lab-fau/tpcp/pull/58)

### Fixed
- GridSearch and GridSearchCV now correctly handle custom aggregators that return scores with new names.
  (https://github.com/mad-lab-fau/tpcp/pull/58)
- When using the `create_group_labels` method on dataset with multiple groupby columns, the method returned a list of 
  tuples.
  This caused issues with `GroupKFold`, as the method internally flattens the list of tuples.
  To avoid this, the method now return a list of strings.
  The respective string is simply the string representation of the tuple that was returned before.
  (https://github.com/mad-lab-fau/tpcp/pull/59)
- The fix provided in 0.12.1 to fix hashing of objects defined in the `__main__` module was only partially working.
  When the object in question was nested in another object, the hashing would still fail.
  This is hopefully now fixed for good.
  (https://github.com/mad-lab-fau/tpcp/pull/60)

## [0.13.0] - 2023-01-11

### Changed
- Some improvements to the documentation

### Added
- Added an option to the optuna search to use multiprocessing using the suggestions made in 
  https://github.com/optuna/optuna/issues/2862 .
  This has not been extensively tested in real projects.
  Therefore, use with care and please report any issues you encounter.

### Deprecated
- Fully deprecated the `_skip_validation` parameter for base classes, which was briefly used for some old versions.

## [0.12.2] - 2022-12-14

### Fixed
- The previous for fixing hashing of objects defined in the `__main__` module was not working
  This should now be fixed.

## [0.12.1] - 2022-12-14

### Changed
- The `safe_run` method did unintentionally double-wrap the run method, if it already had a `make_action_safe` 
  decorator. This is now fixed.

### Fixed
- Under certain conditions hashing of an object defined in the `__main__` module failed.
  This release implements a workaround for this issue, that should hopefully resolve most cases.

## [0.12.0] - 2022-11-15

### Added

- Added the concept of the `self_optimize_with_info` method that can be implemented instead or in addition to the 
  `self_optimize` method.
  This method should be used when an optimize method requires to return/output additional information besides the main
  result and is supported by the `Optimize` wrapper.
  (https://github.com/mad-lab-fau/tpcp/pull/49)
- Added a new method called `__clone_param__` that gives a class control over how params are cloned.
  This can be helpful, if for some reason objects don't behave well with deepcopy.
- Added a new method called `__repr_parameters__` that gives a class control over how params are represented.
  This can be used to customize the representation of individual parameters in the `__repr__` method.
- Add proper repr for `CloneFactory`

## [0.11.0] - 2022-10-17

### Added

- Support for Optuna >3.0
- Example on how to use `attrs` and `dataclass` with tpcp
- Added versions for `Dataset` and `CustomOptunaOptimize` that work with dataclasses and attrs. 
- Added first class support for composite objects (e.g. objects that need a list of other objects as parameters).
  This is basically sklearn pipelines with fewer restrictions (https://github.com/mad-lab-fau/tpcp/pull/48).

### Changed

- `CustomOptunaOptimize` now expects a callable to define the study, instead of taking a study object itself. 
  This ensures that the study objects can be independent when the class is called as part of `cross_validate`. 
- Parameters are only validated when `get_params` is called. This reduces the reliance on `__init_subclass__` and that 
  we correctly wrap the init.
  This makes it possible to easier support `attrs` and `dataclass`

## [0.10.0] - 2022-09-09

### Changed

- Reworked once again when and how annotations for tpcp classes are processed.
  Processing is now delayed until you are actually using the annotations (i.e. as part of the "safe wrappers").
  The only user facing change is that the chance of running into edge cases is lower and that `__field_annotations__` is
  now only available on class instances and not the class itself anymore.


## [0.9.1] - 2022-09-08

### Fixed
- Classes without init can now pass the tpcp checks

### Added
- You can nest parameter annotations into `ClassVar` and they will still be processed. 
  This is helpful when using dataclasses and annotating nested parameter values.

## [0.9.0] - 2022-08-11

This release drops Python 3.7 support!

### Added
- Bunch new high-level documentation
- Added submission version of JOSS paper

### Changed
- The `aggregate` methods of custom aggregators now gets the list of datapoints in additions to the scores.
  Both parameters are now passed as keyword only arguments.

## [0.8.0] - 2022-08-09

### Added
- An example on how to use the `dataclass` decorator with tpcp classes. (https://github.com/mad-lab-fau/tpcp/pull/41)
- In case you need complex aggregations of scores across data points, you can now wrap the return values of score 
  functions in custom `Aggregators`.
  The best plac eto learn about this feature is the new "Custom Scorer" example.
  (https://github.com/mad-lab-fau/tpcp/pull/42)
- All cross_validation based methods now have a new parameter called `mock_labels`.
  This can be used to provide a "y" value to the split method of a sklearn-cv splitter.
  This is required e.g. for Stratified KFold splitters.
  (https://github.com/mad-lab-fau/tpcp/pull/43)

### Changed
- Most of the class proccesing and sanity checks now happens in the init (or rather a post init hook) instead of during 
  class initialisation.
  This increases the chance for some edge cases, but allows to post-process classes, before tpcp checks are run.
  Most importantly, it allows the use of the `dataclass` decorator in combination with tpcp classes.
  For the "enduser", this change will have minimal impact.
  Only, if you relied on accessing special tpcp class parameters before the class (e.g. `__field_annotations__`) was 
  initialised, you will get an error now.
  Other than that, you will only notice a very slight overhead on class initialisation, as we know need to run some 
  basic checks when you call the init or `get_params`.
  (https://github.com/mad-lab-fau/tpcp/pull/41)
- The API of the Scorer class was modified.
  In case you used custom Scorer before, they will likely not work anymore.
  Further, we removed the `error_score` parameter from the Scorer and all related methods, that forwarded this parameter
  (e.g. `GridSearch`).
  Error that occur in the score function will now always be raised!
  If you need special handling of error cases, handle them in your error function yourself (i.e. using try-except).
  This gives more granular control and makes the implementation of the expected score function returns much easier on 
  the `tpcp` side.
  (https://github.com/mad-lab-fau/tpcp/pull/42)

## [0.7.0] - 2022-06-23

### Added

- The `Dataset` class now has a new parameter `group`, which will return the group/row information, if there is only a 
  single group/row left in the dataset.
  This parameter returns either a string or a namedtuple to make it easy to access the group/row information.
- The `Dataset.groups` parameter now returns a list of namedtuples when it previously returned a list of normal tuples.
- New `is_single_group` and `assert_is_single_group` methods for the `Dataset` class are added.
  They are shortcuts for calling `self.is_single(groupby_cols=self.groupby_cols)` and 
  `self.assert_is_single(groupby_cols=self.groupby_cols)`.

### Removed

- We removed the `OptimizableAlgorithm` base class, as it is not really useful.
  We recommend implementing your own base class or mixin if you are implementing a set of algorithms that need a normal
  and an optimizable version. 

## [0.6.3] - 2022-05-31

- It is now possible to use namedtuples as parameters and they are correctly cloned
  (https://github.com/mad-lab-fau/tpcp/issues/39)

## [0.6.2] - 2022-04-21

- The lockfiles are now committed to the repository.
- Some dependencies are updated


## [0.6.1] - 2022-04-05

### Changed

- Fixed bug with tensor hashing (https://github.com/mad-lab-fau/tpcp/pull/37)
- Fixed an issue with memoization during hashing (https://github.com/mad-lab-fau/tpcp/pull/37)
- Fixed an issue that the `safe_optimize_wrapper` could not correctly detect changes to mutable objects.
  This is now fixed by pre-calculating all the hashes. (https://github.com/mad-lab-fau/tpcp/pull/38)

## [0.6.0] - 2022-04-04

### Added

- A new class to wrap the optimization framework [Optuna](https://optuna.readthedocs.io/en/stable/).
  `CustomOptunaOptimize` can be used to create custom wrapper classes for various Optuna optimizations, that play 
  nicely with `tpcp` and can be nested within tpcp operations. (https://github.com/mad-lab-fau/tpcp/pull/27)
- A new example for the `CustomOptunaOptimize` wrapper that explains how to create complex custom optimizers using
  `Optuna` and the new Scorer callbacks (see below) (https://github.com/mad-lab-fau/tpcp/pull/27)
- `Scorer` now supports an optional callback function, which will be called after each datapoint is scored.
  (https://github.com/mad-lab-fau/tpcp/pull/29)
- Pipelines, Optimize objects, and `Scorer` are now `Generic`. This improves typing (in particular with VsCode), but 
  means a little bit more typing (pun intended), when creating new Pipelines and Optimizers
  (https://github.com/mad-lab-fau/tpcp/pull/29)
- Added option for scoring function to return arbitrary additional information using the `NoAgg` wrapper
  (https://github.com/mad-lab-fau/tpcp/pull/31)
- (experimental) Torch compatibility for hash based comparisons (e.g. in the `safe_run` wrapper). Before the wrapper 
  would fail, with torch module subclasses, as their pickle based hashes where not consistent.
  We implemented a custom hash function that should solve this.
  For now, we will consider this feature experimental, as we are not sure if it breaks in certain use-cases.
  (https://github.com/mad-lab-fau/tpcp/pull/33)
- `tpcp.types` now exposes a bunch of internal types that might be helpful to type custom Pipelines and Optimizers.
  (https://github.com/mad-lab-fau/tpcp/pull/34)

### Changed

- The return type for the individual values in the `Scorer` class is not `List[float]` instead of `np.ndarray`.
  This also effects the output of `cross_validate`, `GridSearch.gs_results_` and `GridSearchCV.cv_results_`
  (https://github.com/mad-lab-fau/tpcp/pull/29)
- `cf` now has "faked" return type, so that type checkers in the user code, do not complain anymore.
  (https://github.com/mad-lab-fau/tpcp/pull/29)
- All TypeVar Variables are now called `SomethingT` instead of `Something_` (https://github.com/mad-lab-fau/tpcp/pull/34)

## [0.5.0] - 2022-03-15

### Added

- The `make_optimize_safe` decorator (and hence, the `Optimize` method) make use of the parameter annotations to check 
  that **only** parameters marked as `OptimizableParameter` are changed by the `self_optimize` method.
  This check also supports nested parameters, in case the optimization involves optimizing nested objects.
  (https://github.com/mad-lab-fau/tpcp/pull/9)
- All tpcp objects now have a basic representation that is automatically generated based on their parameters
  (https://github.com/mad-lab-fau/tpcp/pull/13)
- Added algo optimization and evaluation guide and improved docs overall
  (https://github.com/mad-lab-fau/tpcp/pull/26)
- Added examples for all fundamental concepts
  (https://github.com/mad-lab-fau/tpcp/pull/23)

## [0.4.0] - 2021-12-13

In this release the entire core of tcpc was rewritten and a lot of the api was reimagened.
This release also has no proper deprecation.
This repo will the wild west until the 1.0 release

There are a multitude of changes, that I do not remember all.
Here is the list of most important things:

- A lot of the import paths have changed. It is likely that you need to update some imports
- A new way to resolve the mutable default issue was introduced. It uses a explicit factory.
  To make that more clear, the name for mutable wrapper has changed from `mdf` -> `cf` or from `default` -> `CloneFactory`
- The overall class API got a lot slimmer. A bunch of methods like `get_attributes`, are now functions that can be 
  called with the class or instance as argument.
  Most methods were further renamed to represent there meaning in the context of `tpcp`.
  For example, `get_attributes` -> `get_results`
- The new concept of Parameter Annotation was added.
  You can add type annotations with the types `Parameter`, `HyperParameter`, `OptimizableParameter`, or `PureParameter`
  to a class parameter to indicate its role for the algorithm.
  This is in particularly helpful for optimizable Pipelines and algorithms.
  Wrapper methods can then use these annotations to run implementation checks and optimizations.
  The only method that uses these at the momement is `GridSearchCV`.
  It now allows to set `pure_parameters` to `True`, which will collect the list of all attributes annotated with
  `PureParameter` and use this information for performance optimization.
  Before, you needed to specify the list of pure parameters manually.
- Some core classes where renamed: `BaseAlgorithm` -> `Algorithm`, `SimplePipeline` -> `Pipeline`
- The decorators to make `run` and `self_optimize` safe are now reimagened and renamed to `make_run_safe` and 
  `make_optimize_safe`
