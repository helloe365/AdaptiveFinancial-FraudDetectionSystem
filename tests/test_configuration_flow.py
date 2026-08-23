import importlib.util
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from web_app.models.task_models import TaskStatus
from web_app.services.detection_service import DetectionService


class RecordingTaskManager:
    def __init__(self, task):
        self.task = task
        self.status = task.status

    def get_task(self, task_id):
        return self.task if task_id == self.task.task_id else None

    def update_task_status(self, task_id, status, error_message=None):
        self.status = status
        return True

    def update_progress(self, task_id, step_index, message, logs=None):
        return True


def test_detection_service_passes_persisted_task_configuration(monkeypatch, tmp_path):
    """Dropping task options at the Web/service boundary must fail this test."""
    received = {}

    class RecordingSystem:
        def __init__(self, config_path):
            self.config_path = config_path

        def run_complete_pipeline_with_web_progress(
            self, input_file, target_column, progress_tracker, **options
        ):
            received.update(options)
            return {"success": True, "dataset_name": "fixture"}

    fake_module = types.ModuleType("auto_fraud_detection")
    fake_module.AutoFraudDetectionSystem = RecordingSystem
    monkeypatch.setitem(sys.modules, "auto_fraud_detection", fake_module)

    task = SimpleNamespace(
        task_id="task-1",
        status=TaskStatus.RUNNING,
        network_depth=2,
        epochs=3,
        batch_size=64,
        processing_mode="minimal",
        use_vae=False,
    )
    task_manager = RecordingTaskManager(task)
    service = DetectionService({}, task_manager, file_manager=None)
    service._create_task_logger = lambda task_id: logging.getLogger(
        "test.configuration_flow"
    )

    input_file = tmp_path / "transactions.csv"
    input_file.write_text("Class,amount\n0,1\n1,2\n", encoding="utf-8")

    service._run_detection_pipeline("task-1", str(input_file), "Class")

    assert received == {
        "network_depth": 2,
        "epochs": 3,
        "batch_size": 64,
        "processing_mode": "minimal",
        "use_vae": False,
    }
    assert task_manager.status is TaskStatus.COMPLETED


class ProgressRecorder:
    def __init__(self):
        self.steps = []

    def update_step(self, step_name=None):
        self.steps.append(step_name)

    def close(self):
        return None


def load_orchestrator_without_heavy_managers(monkeypatch):
    package = types.ModuleType("adaptive_fraud_detection")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "adaptive_fraud_detection", package)

    module_types = {
        "data_input": ("UniversalDataLoader", "DataValidator"),
        "privacy_protection": ("PrivacyProtectionManager",),
        "data_preprocessing": ("IntelligentPreprocessor",),
        "intelligent_sampling": ("IntelligentSamplingManager",),
        "vae_auto_generation": ("VAEAutoGenerationManager",),
        "training_strategy": ("TrainingStrategyManager",),
    }
    for module_name, class_names in module_types.items():
        module = types.ModuleType(f"adaptive_fraud_detection.{module_name}")
        for class_name in class_names:
            setattr(module, class_name, type(class_name, (), {}))
        monkeypatch.setitem(sys.modules, module.__name__, module)

    source = Path(__file__).parents[1] / "auto_fraud_detection.py"
    spec = importlib.util.spec_from_file_location("orchestrator_under_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AutoFraudDetectionSystem


def test_pipeline_uses_non_default_training_options_and_skips_disabled_vae(
    monkeypatch,
):
    """Hard-coded training defaults or unconditional VAE must fail this test."""
    AutoFraudDetectionSystem = load_orchestrator_without_heavy_managers(monkeypatch)
    frame = pd.DataFrame({"amount": [1.0, 2.0], "Class": [0, 1]})
    data_info = SimpleNamespace(row_count=2, column_count=2)
    training_options = {}

    system = AutoFraudDetectionSystem.__new__(AutoFraudDetectionSystem)
    system.logger = logging.getLogger("test.pipeline_options")
    system._print_system_device_info = lambda: None
    system.data_loader = SimpleNamespace(
        load_single_file=lambda input_file, target_column: (frame.copy(), data_info)
    )
    system.privacy_manager = SimpleNamespace(
        protect_data=lambda df: (df, {"status": "ok"})
    )

    class Preprocessor:
        def __init__(self):
            self.strategy_config = {}

        def preprocess_data(self, df, target_column):
            return df, {"status": "ok"}

    system.preprocessor = Preprocessor()
    system.sampling_manager = SimpleNamespace(
        optimize_data_for_training=lambda df, target_column: (
            df,
            {"status": "ok"},
        )
    )

    def fail_if_vae_runs(**kwargs):
        raise AssertionError("VAE must not run when use_vae is false")

    system.vae_manager = SimpleNamespace(process_complete_pipeline=fail_if_vae_runs)

    def record_training(**kwargs):
        training_options.update(kwargs)
        return {"success": True}

    system.training_manager = SimpleNamespace(auto_train_model=record_training)

    result = system.run_complete_pipeline_with_web_progress(
        "transactions.csv",
        "Class",
        ProgressRecorder(),
        network_depth=2,
        epochs=3,
        batch_size=64,
        processing_mode="minimal",
        use_vae=False,
    )

    assert result["success"] is True
    assert training_options["network_depth"] == 2
    assert training_options["epochs"] == 3
    assert training_options["batch_size"] == 64
    assert system.preprocessor.strategy_config["preprocessing_level"] == "minimal"
