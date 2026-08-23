# P0 Pipeline Integrity Design

> **Superseded:** This proposal was intentionally reduced after review. The
> implementation follows
> [`2026-08-23-p0-pipeline-integrity-minimal-design.md`](./2026-08-23-p0-pipeline-integrity-minimal-design.md).

## Status and scope

This design covers the first repair phase for the authoritative
`AdaptiveFinancialFraudDetectionSystem` repository. It fixes three defects on
the same execution path:

1. learned preprocessing is currently fitted before the data split;
2. Web training parameters are stored but replaced by hard-coded defaults;
3. cancellation changes task state without stopping the pipeline or training
   subprocess.

The design also includes the minimum shared-service lifetime, state transition,
locking, and atomic-write changes required to make cancellation reliable. It
does not include upload security hardening, Flask secret/CORS policy, a
multi-process task store, CI, or broad module decomposition. Those remain
separate follow-up tasks.

## Goals

- Split raw labelled data reproducibly before any operation learns statistics,
  categories, target relationships, feature rankings, or class distribution.
- Fit all learned transformations on the training split only and reuse the
  fitted state unchanged for validation and test transforms.
- Apply sampling and VAE augmentation only to training data.
- Carry one validated run configuration from the Web form and persisted task
  through the orchestrator to the final training argv.
- Make cancellation cooperative at pipeline boundaries and able to terminate a
  running training subprocess.
- Guarantee that a cancelled task cannot later become completed or failed.
- Preserve the existing CLI and training-script defaults when the new options
  are not supplied.

## Non-goals

- Replacing PyTorch, DevNet, the existing training strategy selector, or the
  complete preprocessing system.
- Claiming improved model quality. Correct removal of leakage may lower reported
  metrics.
- Running VAE or model training on real financial data as part of automated
  tests.
- Synchronizing fixes into `raicom_fintech`.
- Changing GitHub repository settings, visibility, history, or archive state.

## Root cause

`AutoFraudDetectionSystem` currently loads the complete dataframe, calls
`preprocess_data`, sampling, and VAE generation, then calls a training script.
The preprocessor fits label encoders, target encodings, scalers, correlation
filters, and statistical feature selection against the complete dataframe. The
training scripts split only after those values have already been learned.

The upload route persists `network_depth`, `epochs`, `batch_size`, and `use_vae`
on `TaskInfo`, but `DetectionService` does not read them. Both orchestrator
methods pass fixed values `4`, `50`, and `512`, and VAE always runs.

Services are stored on Flask request context `g`, so a cancellation request can
construct a different `DetectionService` from the one that owns the worker
thread. Even when it reaches the original service, cancellation only writes
`cancelled`. Training uses blocking `subprocess.run`, so there is no process
handle to terminate, and later success/error handling can overwrite the
cancelled state.

## Architecture

### Domain run configuration

Add a framework-neutral immutable `DetectionRunConfig` dataclass under the
`adaptive_fraud_detection` package. It contains:

- `network_depth: int`, allowed values `1`, `2`, or `4`;
- `epochs: int`, positive;
- `batch_size: int`, positive;
- `processing_mode: str`, allowed values `auto`, `minimal`, or `full`;
- `use_vae: bool`;
- `random_state: int`, default `42`;
- `validation_size: float`, default `0.10` of the full dataset;
- `test_size: float`, default `0.20` of the full dataset.

Validation rejects configurations where validation and test sizes are not in
`[0, 1)` or their sum is at least `1`. `TaskInfo` remains the persisted Web
model, but exposes a conversion method that constructs the domain config. The
CLI constructs the same config from arguments. No Web-layer type is imported by
the core package.

The flow is:

```text
upload form -> TaskInfo -> DetectionRunConfig -> pipeline -> TrainingConfig
                                            -> final subprocess argv
```

The task's configuration is loaded once when its worker starts. Logs record the
validated non-sensitive values. `use_vae=false` skips VAE and produces an
explicit skipped report rather than a fabricated generation result.

### Dataset split contract

Introduce `DatasetSplits`, containing `train`, `validation`, and `test`
dataframes plus split metadata. Split labelled raw data with the configured
random seed before privacy analysis, preprocessing, sampling, or VAE.

The default split is 70/10/20 of the full dataset and is stratified by the target
when every class has enough samples. If stratification is impossible, the split
remains deterministic and records a warning in its report. The target column is
present in every split and is never transformed as a feature.

Held-out row membership is fixed at this point. Later transforms must not move,
drop, augment, or resample validation/test rows.

Privacy protection runs against the resulting splits. Pure per-value,
configuration-driven masking may be applied independently to each split. If the
privacy manager detects sensitive columns or learns any mapping from data, it
must derive that plan from training data only and apply the frozen plan to
validation and test. The pipeline must not recombine the splits for privacy
analysis.

### Fitted preprocessing contract

Refactor `IntelligentPreprocessor` to expose:

```python
fit(train_df, target_column, processing_mode) -> PreprocessingReport
transform(df, target_column, split_name) -> pd.DataFrame
fit_transform_splits(splits, target_column, processing_mode)
    -> tuple[DatasetSplits, PreprocessingReport]
```

`preprocess_data` remains as a compatibility wrapper that performs a fit and
transform on one dataframe, with documentation that it is not the evaluation
entry point.

Fitted state contains only information learned from the training split:

- dataset/column schema and processing decisions;
- numerical and categorical missing-value fill values;
- categorical encoders and training-only target-encoding maps;
- unknown-category fallback values;
- outlier thresholds;
- scaler type and fitted scaler objects;
- deterministic feature-interaction definitions;
- removed constant/correlated features;
- fitted statistical feature selector and final ordered feature list.

Unknown held-out categories map to a reserved value for ordinal encoding, an
all-zero group for one-hot encoding, or the training target mean for target
encoding. Validation and test columns are reindexed to the fitted training
feature order. Missing learned columns fail with a diagnostic schema error;
extra raw columns not selected by the fitted schema are ignored and reported.

Outlier rules may remove rows only from the training split when existing
configuration requires removal. Validation and test transforms may cap or flag
using training thresholds but never remove rows. Feature selection is fitted
once on training labels and applied by column selection to held-out splits.

The fitted artifact is serializable with the run outputs so inference and
evaluation can reuse exactly the same transformation state. Deserialization is
limited to artifacts produced locally by this application; accepting untrusted
pickle/joblib artifacts is outside this phase.

### Train-only sampling and VAE

`IntelligentSamplingManager` receives only the transformed training dataframe.
Its output replaces only `DatasetSplits.train`.

When enabled, VAE receives only the sampled training split. Generated rows are
added only to training data. Validation and test checksums and row identifiers
must remain unchanged across both stages. When disabled, no temporary VAE input
file is created.

### Pre-split training artifacts

The orchestrator writes run-scoped train, validation, and test artifacts after
preprocessing/augmentation. Training scripts gain an optional `--split_dir`
argument. When supplied, they load those fixed artifacts and must not call
`train_test_split`; when absent, legacy dataset-name behavior remains available.

`TrainingScheduler` adds `--split_dir` to the final argv and continues to pass
`network_depth`, `epochs`, `batch_size`, and `nb_batch`. Strategy selection uses
the training labels rather than rereading a full normalized dataset. Reports
record split sizes, seed, configuration, and the fitted preprocessing artifact
path.

### Cancellation and service lifetime

Add a small `CancellationToken` backed by `threading.Event` and a dedicated
`PipelineCancelled` exception. The token is checked:

- before and after every top-level pipeline stage;
- inside iterative sampling/VAE entry points where a natural batch or epoch
  boundary already exists;
- while waiting for the training subprocess.

Replace `subprocess.run` with `subprocess.Popen`. The scheduler polls with a
short bounded interval. On cancellation it requests graceful termination,
waits for a configured grace period, then kills the process if necessary and
raises `PipelineCancelled`. Captured stdout/stderr is retained for diagnostics
without logging secrets or full input data.

Store the process-local `FileManager`, `TaskManager`, and `DetectionService` in
`current_app.extensions` rather than request-local `g`. `DetectionService`
protects its worker/token/process registries with a lock. This provides shared
state across requests in one Flask process without claiming multi-process
support.

### Task state transitions and persistence

`TaskManager` serializes in-memory mutation and file persistence with an
`RLock`. Task/progress JSON files are written to a same-directory temporary file
and atomically replaced.

Allowed terminal transitions are:

```text
pending -> running | cancelled | failed
running -> completed | cancelled | failed
completed, cancelled, failed -> no further state change
```

`cancel_task` is idempotent for an already cancelled task and rejects completed
or failed tasks. Pipeline success and error handlers use the guarded transition
API; they cannot overwrite cancellation. Cancellation produces a final progress
message but never a success report.

## Unified orchestration

The two currently duplicated pipeline methods become thin adapters around one
internal execution method accepting:

- input path and target column;
- `DetectionRunConfig`;
- progress reporter;
- cancellation token.

CLI and Web adapters select different progress reporters but execute the same
stage sequence and configuration. Temporary files are run-scoped and removed in
`finally` blocks on success, failure, or cancellation.

## Error handling

- Invalid run configuration fails before a worker thread starts and is returned
  as a user-readable validation error.
- Missing target columns and split/schema failures mark the task failed with a
  concise message and preserve diagnostic logs.
- `PipelineCancelled` is handled separately from operational exceptions and
  preserves `cancelled`.
- Training non-zero exit remains a failed task unless cancellation was requested
  first.
- Cleanup failures are logged as warnings and do not overwrite the primary task
  outcome.

## Testing strategy

Create a `pytest` suite using small in-memory dataframes and short helper
subprocesses. Tests do not perform real model training.

Required groups:

1. **Split and leakage tests**
   - identical seed produces identical split membership;
   - a category present only in test is absent from fitted category state;
   - a test-only extreme does not change training scaler statistics;
   - feature selection is fitted only on training rows;
   - validation/test row membership and count survive preprocessing, sampling,
     and VAE stages unchanged.
2. **Configuration propagation tests**
   - non-default depth, epochs, batch size, and VAE flag survive
     form/task/domain conversion;
   - final training argv contains those values;
   - `use_vae=false` bypasses the VAE entry point and temporary-file creation.
3. **Cancellation tests**
   - cancellation before a stage prevents that stage from starting;
   - cancellation terminates a long-running helper subprocess within the grace
     bound;
   - a worker returning after cancellation cannot set completed or failed;
   - cancellation requested through a second Flask request reaches the shared
     service instance.
4. **Task-store tests**
   - terminal states cannot be overwritten;
   - concurrent progress/status writes leave valid JSON;
   - repeated cancellation is idempotent.
5. **Compatibility tests**
   - CLI defaults remain `4`, `50`, `512`, VAE enabled;
   - the legacy training-script path remains valid when `--split_dir` is absent.

Each behavior follows red-green-refactor: the regression test must fail for the
expected pre-fix reason before production code is changed.

## Delivery phases

1. Establish the test harness, domain configuration, cancellation primitive,
   shared service lifetime, and guarded task-state persistence.
2. Add deterministic dataset splitting and fitted train-only preprocessing.
3. Restrict sampling/VAE to training data and emit fixed split artifacts.
4. Pass configuration and split artifacts into training; add cancellable
   subprocess execution.
5. Unify orchestrator adapters, run focused and full tests, and update README
   only where shipped behavior changed.

Every phase is independently reviewable. Only explicitly related files are
staged; no broad formatting, generated data, model outputs, logs, or cache files
are committed.

## Acceptance criteria

- Regression tests prove that test-only categories and extreme values are not
  learned by training preprocessing.
- Split membership is reproducible and held-out rows are never resampled or
  augmented.
- A Web task configured with non-default depth, epochs, batch size, and VAE flag
  produces matching core configuration and final training argv.
- Cancelling a running helper subprocess stops it within the configured bound,
  and the persisted terminal state remains `cancelled`.
- Existing CLI defaults and the legacy no-`--split_dir` training path remain
  available.
- The authoritative repository contains all fixes and tests; `raicom_fintech`
  remains unchanged.
