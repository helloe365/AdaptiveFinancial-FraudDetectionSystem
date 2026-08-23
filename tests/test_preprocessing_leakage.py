import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd

from orchestrator_loader import load_orchestrator_without_heavy_managers
from preprocessing_loader import load_preprocessing_without_package_side_effects


def test_train_validation_test_split_is_reproducible_and_disjoint(monkeypatch):
    """Moving or duplicating held-out rows must fail this test."""
    preprocessing = load_preprocessing_without_package_side_effects(monkeypatch)
    frame = pd.DataFrame(
        {
            "row_id": list(range(40)),
            "amount": [float(value) for value in range(40)],
            "Class": [0, 1] * 20,
        }
    )

    first = preprocessing.split_train_validation_test(frame, "Class")
    second = preprocessing.split_train_validation_test(frame, "Class")

    assert len(first["train"]) == 28
    assert len(first["validation"]) == 4
    assert len(first["test"]) == 8

    first_ids = {
        name: set(split["row_id"].tolist()) for name, split in first.items()
    }
    second_ids = {
        name: set(split["row_id"].tolist()) for name, split in second.items()
    }
    assert first_ids == second_ids
    assert first_ids["train"].isdisjoint(first_ids["validation"])
    assert first_ids["train"].isdisjoint(first_ids["test"])
    assert first_ids["validation"].isdisjoint(first_ids["test"])
    assert set().union(*first_ids.values()) == set(range(40))


def test_preprocessor_does_not_fit_test_only_category_or_extreme(monkeypatch):
    """Refitting encoders or scalers on held-out data must fail this test."""
    preprocessing = load_preprocessing_without_package_side_effects(monkeypatch)
    train = pd.DataFrame(
        {
            "amount": [1.0, 2.0, 3.0, 4.0],
            "merchant": ["a", "b", "a", "b"],
            "Class": [0, 1, 0, 1],
        }
    )
    test = pd.DataFrame(
        {
            "amount": [1000.0],
            "merchant": ["test-only"],
            "Class": [1],
        }
    )

    preprocessor = preprocessing.IntelligentPreprocessor({})
    preprocessor.fit(train, "Class")
    transformed = preprocessor.transform(test, "Class")

    merchant_columns = [
        column for column in transformed.columns if column.startswith("merchant_")
    ]
    assert merchant_columns == ["merchant_a", "merchant_b"]
    assert transformed.loc[test.index[0], merchant_columns].sum() == 0
    assert transformed.loc[test.index[0], "amount"] > 100
    assert transformed.loc[test.index[0], "Class"] == 1


def test_pipeline_fits_samples_and_runs_vae_on_training_rows_only(
    monkeypatch, tmp_path
):
    """Passing held-out rows to fit, sampling, or VAE must fail this test."""
    AutoFraudDetectionSystem = load_orchestrator_without_heavy_managers(monkeypatch)
    frame = pd.DataFrame(
        {
            "row_id": list(range(40)),
            "amount": [float(value) for value in range(40)],
            "Class": [0, 1] * 20,
        }
    )
    seen = {}

    class RecordingPreprocessor:
        def __init__(self):
            self.strategy_config = {}

        def fit(self, train, target_column):
            seen["fit"] = set(train["row_id"])
            return self

        def transform(self, split, target_column):
            return split.copy()

    def sample_train(train, target_column):
        seen["sampling"] = set(train["row_id"])
        return train, {"status": "ok"}

    def run_vae(**kwargs):
        vae_input = pd.read_csv(kwargs["input_file"])
        seen["vae"] = set(vae_input["row_id"])
        return {"status": "ok"}

    def save_splits(
        dataset_name, train, validation, test, save_train, target_column
    ):
        seen["saved_train"] = set(train["row_id"])
        seen["validation"] = set(validation["row_id"])
        seen["test"] = set(test["row_id"])

    system = AutoFraudDetectionSystem.__new__(AutoFraudDetectionSystem)
    system.logger = logging.getLogger("test.train_only_pipeline")
    system._print_system_device_info = lambda: None
    system.data_loader = SimpleNamespace(
        load_single_file=lambda input_file, target_column: (
            frame.copy(),
            SimpleNamespace(row_count=40, column_count=3),
        )
    )
    system.privacy_manager = SimpleNamespace(
        protect_data=lambda split: (split, {"status": "ok"})
    )
    system.preprocessor = RecordingPreprocessor()
    system.sampling_manager = SimpleNamespace(
        optimize_data_for_training=sample_train
    )
    system.vae_manager = SimpleNamespace(process_complete_pipeline=run_vae)
    system.training_manager = SimpleNamespace(
        auto_train_model=lambda **kwargs: {"success": True}
    )
    system._save_fixed_splits = save_splits

    result = system.run_complete_pipeline_with_web_progress(
        str(tmp_path / "fixture.csv"),
        "Class",
        SimpleNamespace(update_step=lambda step=None: None, close=lambda: None),
    )

    assert result["success"] is True
    assert len(seen["fit"]) == 28
    assert seen["fit"] == seen["sampling"] == seen["vae"] == seen["saved_train"]
    assert seen["fit"].isdisjoint(seen["validation"])
    assert seen["fit"].isdisjoint(seen["test"])
    assert seen["validation"].isdisjoint(seen["test"])
    assert set().union(seen["fit"], seen["validation"], seen["test"]) == set(
        range(40)
    )


def test_fixed_split_writer_preserves_held_out_arrays(monkeypatch, tmp_path):
    """Dropping or replacing the fixed held-out NPZ files must fail this test."""
    AutoFraudDetectionSystem = load_orchestrator_without_heavy_managers(monkeypatch)
    monkeypatch.chdir(tmp_path)
    system = AutoFraudDetectionSystem.__new__(AutoFraudDetectionSystem)

    train = pd.DataFrame({"amount": [1.0, 2.0], "Class": [0, 1]})
    validation = pd.DataFrame({"amount": [10.0], "Class": [0]})
    test = pd.DataFrame({"amount": [1000.0], "Class": [1]})

    system._save_fixed_splits(
        "fixture_normalize",
        train,
        validation,
        test,
        save_train=True,
        target_column="Class",
    )

    dataset_dir = tmp_path / "dataset" / "fixture_normalize"
    saved_train = np.load(dataset_dir / "train" / "train_data_run1.npz")
    saved_validation = np.load(
        dataset_dir / "validation" / "validation_data_run1.npz"
    )
    saved_test = np.load(dataset_dir / "test" / "test_data_run1.npz")

    assert saved_train["x_train"].tolist() == [[1.0], [2.0]]
    assert saved_train["y_train"].tolist() == [0, 1]
    assert saved_validation["x_validation"].tolist() == [[10.0]]
    assert saved_validation["y_validation"].tolist() == [0]
    assert saved_test["x_test"].tolist() == [[1000.0]]
    assert saved_test["y_test"].tolist() == [1]
