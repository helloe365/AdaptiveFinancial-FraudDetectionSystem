# P0 Pipeline Integrity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix configuration loss, ineffective cancellation, and preprocessing
data leakage with focused changes to the existing pipeline.

**Architecture:** Reuse `TaskInfo`, the existing orchestrator, preprocessor, and
training scheduler. Add only shared cancellation state and train-fitted
preprocessing behavior; preserve legacy CLI/training entry points.

**Tech Stack:** Python, pandas, scikit-learn, Flask, pytest

**Spec:** `docs/superpowers/specs/2026-08-23-p0-pipeline-integrity-minimal-design.md`

## Global Constraints

- Work only in `AdaptiveFinancialFraudDetectionSystem`; do not modify
  `raicom_fintech`.
- Do not run real model training in automated tests.
- Preserve CLI defaults `4`, `50`, `512`, `auto`, and VAE enabled.
- Stage only explicitly listed files; never use `git add .`.

---

### Task 1: Propagate existing task configuration

**Files:**
- Create: `tests/test_configuration_flow.py`
- Modify: `web_app/services/detection_service.py`
- Modify: `auto_fraud_detection.py`

**Interfaces:**
- Consumes: existing `TaskInfo` fields.
- Produces: named pipeline arguments `network_depth`, `epochs`, `batch_size`,
  `processing_mode`, and `use_vae`.

- [ ] Write a test that runs `DetectionService._run_detection_pipeline` with a
  lightweight fake detection system and asserts literal non-default values
  `2`, `3`, `64`, `minimal`, and `False` reach the system.
- [ ] Run `python -m pytest tests/test_configuration_flow.py -q`; verify failure
  because the service does not pass those values.
- [ ] Read the task once in the service and pass its existing fields as named
  arguments. Add matching optional parameters to both public pipeline methods.
- [ ] Add a focused test proving `use_vae=False` bypasses the VAE call and the
  training manager receives the literal depth/epoch/batch values.
- [ ] Run the focused test file and then `python -m pytest -q`.

### Task 2: Stop cancelled work and preserve cancelled state

**Files:**
- Create: `tests/test_cancellation.py`
- Modify: `web_app/routes/detection.py`
- Modify: `web_app/routes/upload.py`
- Modify: `web_app/services/detection_service.py`
- Modify: `web_app/services/task_manager.py`
- Modify: `adaptive_fraud_detection/training_strategy.py`
- Modify: `auto_fraud_detection.py`

**Interfaces:**
- Consumes: one `threading.Event` per task.
- Produces: cooperative pipeline checks and cancellable subprocess waiting.

- [ ] Write a real `TaskManager` test proving `cancelled` cannot transition to
  `completed` or `failed`; run it and verify the current implementation fails.
- [ ] Add one `RLock` and guarded terminal-state transitions; rerun to green.
- [ ] Write a service test where cancellation is requested while a controlled
  worker is running; assert the event is set and final state remains cancelled.
- [ ] Store the three services in `current_app.extensions`, keep an event per
  task, and check it between current pipeline stages.
- [ ] Write a scheduler test using a short Python helper subprocess; assert a
  set cancellation event terminates it within the configured bound.
- [ ] Replace blocking `subprocess.run` with minimal `Popen` polling,
  terminate/kill handling, and a dedicated cancellation exception.
- [ ] Run `python -m pytest tests/test_cancellation.py -q`, then the full suite.

### Task 3: Fit preprocessing on training rows only

**Files:**
- Create: `tests/test_preprocessing_leakage.py`
- Modify: `adaptive_fraud_detection/data_preprocessing.py`
- Modify: `auto_fraud_detection.py`
- Modify: `adaptive_fraud_detection/training_strategy.py`
- Modify: only the active training scripts selected by `TrainingStrategyManager`
  if pre-split loading cannot be kept in the scheduler.

**Interfaces:**
- Produces: deterministic train/validation/test splits and preprocessor
  `fit`/`transform` methods.

- [ ] Write a deterministic split test with literal expected row IDs and run it
  to verify the split API is absent.
- [ ] Add the smallest split helper using seed `42`, `0.20` test, and `0.10`
  validation.
- [ ] Write a leakage test with a category and extreme value only in test;
  assert fitted mappings/scaler statistics contain training values only, and
  run it to verify failure.
- [ ] Refactor current learned preprocessing operations into `fit` and
  `transform`; keep `preprocess_data` as the compatibility wrapper.
- [ ] Write and satisfy a test that sampling/VAE changes only the training
  split.
- [ ] Pass pre-split arrays through the existing scheduler with one optional
  argument; keep the legacy path when absent.
- [ ] Run `python -m pytest tests/test_preprocessing_leakage.py -q`, then the
  full suite and `python -m compileall` on modified Python modules.

### Final verification

- [ ] Run `python -m pytest -q` and record pass/fail counts and exit code.
- [ ] Run `git diff --check` and inspect the exact changed-file list.
- [ ] Confirm `raicom_fintech` status and HEAD are unchanged.
- [ ] Commit each completed task with an explicit allowlist; do not push without
  separate authorization.
