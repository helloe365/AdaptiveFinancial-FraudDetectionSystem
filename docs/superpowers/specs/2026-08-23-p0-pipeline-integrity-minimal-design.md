# P0 Pipeline Integrity Minimal Design

## Scope

Fix only three confirmed defects in the existing execution path:

1. Web training parameters do not reach training;
2. cancelling a task does not stop its worker/training process;
3. preprocessing learns from validation/test data.

No new framework, generic artifact platform, repository synchronization,
upload-security work, CI, or broad refactor is included.

## Existing root causes

- `TaskInfo` already stores `network_depth`, `epochs`, `batch_size`,
  `processing_mode`, and `use_vae`, but `DetectionService` ignores them.
- Both pipeline entry points hard-code `4`, `50`, and `512`; VAE always runs.
- Flask services are request-local, so a cancel request may not reach the service
  that owns the worker.
- Cancellation only writes a status; training uses blocking `subprocess.run`.
- `IntelligentPreprocessor.preprocess_data` fits encoders, scalers, target
  encoding, and feature selection on the full dataframe before the training
  script performs its split.

## Minimal implementation

### Pass the existing task configuration

Do not add another configuration model. `DetectionService` loads `TaskInfo` once
when starting a worker and passes its existing settings as named arguments to
`AutoFraudDetectionSystem`. The pipeline passes depth, epochs, and batch size to
the existing training manager. `use_vae=False` skips the existing VAE call and
`processing_mode` selects the existing preprocessing level. CLI defaults stay
unchanged.

### Make cancellation real

Keep one `threading.Event` per running task in `DetectionService`. Store the
process-local services in `current_app.extensions` so start, progress, and cancel
requests share them. Check the event between existing stages. Replace
`subprocess.run` with `subprocess.Popen`; terminate the child on cancellation and
kill it only if it does not exit during a short grace period.

Protect task status mutation with one `RLock`. A terminal
`cancelled/completed/failed` task cannot be overwritten. Do not redesign storage
for multiple processes.

### Fit preprocessing on training data only

Split labelled input deterministically before learned preprocessing, sampling,
or VAE: seed `42`, test size `0.20`, validation size `0.10`, stratified when
class counts allow it.

Add `fit(train_df, target_column)` and `transform(df, target_column)` to the
existing `IntelligentPreprocessor`. Store only current learned values: missing
fill values, category/target maps, scalers, and selected feature order. Keep
`preprocess_data` as a compatibility wrapper. Fit once on train and transform
validation/test without refitting. Sampling and VAE receive only training data.

For this P0 repair, the split path is intentionally limited to deterministic
datetime expansion plus train-fitted imputation, encoding, and scaling. The
legacy monolithic outlier, interaction, and feature-selection path remains
available through `preprocess_data`; moving those stages safely is outside this
minimal leakage fix.

Give the existing training scripts one optional pre-split input. Preserve their
current dataset-name path when it is absent; do not redesign model/result files.

## Tests

Use `pytest` with small dataframes and a short helper process; never run real
model training.

- Non-default task parameters reach the training call/argv; disabling VAE means
  its entry point is not called.
- A test-only category and extreme value are absent from fitted training state.
- Seed `42` produces identical split membership.
- Sampling/VAE do not alter validation/test membership.
- Cancelling a helper process stops it and the final state stays `cancelled`.

Every production edit starts with a regression test that fails for the expected
pre-fix reason.

## Boundaries

- Existing CLI/API defaults remain available.
- Metrics may decrease after leakage removal; no improvement claim is made.
- `raicom_fintech` remains unchanged and unarchived.
