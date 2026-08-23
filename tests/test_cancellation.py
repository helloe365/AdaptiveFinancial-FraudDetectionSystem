import logging
import sys
import threading
import time
import types
from types import SimpleNamespace

import pandas as pd
import pytest
from flask import Flask

import web_app.services as services_module
from web_app.models.task_models import TaskStatus
from web_app.routes import detection as detection_routes
from web_app.routes import upload as upload_routes
from web_app.services.detection_service import DetectionService
from web_app.services.task_manager import TaskManager

from orchestrator_loader import load_orchestrator_without_heavy_managers
from training_strategy_loader import load_training_strategy_without_package_side_effects


def test_cancelled_task_cannot_be_overwritten_by_worker_completion(tmp_path):
    """A late worker result must not replace the user's cancellation."""
    manager = TaskManager(
        {
            "web_app": {
                "task_management": {
                    "status_dir": str(tmp_path),
                    "storage_type": "file",
                }
            }
        }
    )
    task_id = manager.create_task("fixture.csv", "Class")

    assert manager.update_task_status(task_id, TaskStatus.RUNNING) is True
    assert manager.update_task_status(task_id, TaskStatus.CANCELLED) is True

    assert manager.update_task_status(task_id, TaskStatus.COMPLETED) is False
    assert manager.update_task_status(task_id, TaskStatus.FAILED, "late error") is False
    assert manager.get_task(task_id).status is TaskStatus.CANCELLED


def test_detection_service_signals_running_worker_on_cancel(monkeypatch, tmp_path):
    """Cancellation must notify the worker, not only edit persisted status."""
    worker_started = threading.Event()
    release_worker = threading.Event()
    received = {}

    class WaitingSystem:
        def __init__(self, config_path):
            pass

        def run_complete_pipeline_with_web_progress(
            self, input_file, target_column, progress_tracker, **options
        ):
            received["cancel_event"] = options.get("cancel_event")
            worker_started.set()
            release_worker.wait(timeout=2)
            if received["cancel_event"].is_set():
                raise InterruptedError("任务已取消")
            return {"success": True, "dataset_name": "fixture"}

    fake_module = types.ModuleType("auto_fraud_detection")
    fake_module.AutoFraudDetectionSystem = WaitingSystem
    monkeypatch.setitem(sys.modules, "auto_fraud_detection", fake_module)

    manager = TaskManager(
        {
            "web_app": {
                "task_management": {
                    "status_dir": str(tmp_path / "tasks"),
                    "storage_type": "file",
                }
            }
        }
    )
    task_id = manager.create_task("fixture.csv", "Class")
    input_file = tmp_path / "fixture.csv"
    input_file.write_text("Class,amount\n0,1\n1,2\n", encoding="utf-8")

    service = DetectionService({}, manager, file_manager=None)
    service._create_task_logger = lambda task_id: logging.getLogger(
        "test.cancellation"
    )

    assert service.start_detection_async(task_id, str(input_file), "Class") is True
    worker = service._running_threads[task_id]
    assert worker_started.wait(timeout=1)

    assert service.cancel_task(task_id) is True
    cancel_event = received["cancel_event"]
    assert isinstance(cancel_event, threading.Event)
    assert cancel_event.is_set()

    release_worker.set()
    worker.join(timeout=1)
    assert worker.is_alive() is False
    assert manager.get_task(task_id).status is TaskStatus.CANCELLED
    assert manager.get_progress(task_id).message == "任务已取消"


def test_cancel_during_startup_reaches_worker(monkeypatch, tmp_path):
    """Cancellation between RUNNING and event registration must not be lost."""
    running_transition = threading.Event()
    release_transition = threading.Event()
    worker_received = threading.Event()
    worker_stopped = threading.Event()

    class RacingTaskManager:
        def __init__(self):
            self.task = SimpleNamespace(
                task_id="race-task", status=TaskStatus.PENDING,
                network_depth=4, epochs=50, batch_size=512,
                processing_mode="auto", use_vae=True,
            )

        def can_start_new_task(self):
            return True

        def update_task_status(self, task_id, status, error_message=None):
            if status is TaskStatus.RUNNING:
                self.task.status = status
                running_transition.set()
                release_transition.wait(timeout=2)
                return True
            if self.task.status in {
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            }:
                return False
            self.task.status = status
            return True

        def get_task(self, task_id):
            return self.task

        def update_progress(self, *args, **kwargs):
            return True

        def get_progress(self, task_id):
            return None

    class WaitingSystem:
        def __init__(self, config_path):
            pass

        def run_complete_pipeline_with_web_progress(self, *args, **options):
            event = options["cancel_event"]
            worker_received.set()
            event.wait(timeout=2)
            if event.is_set():
                worker_stopped.set()
                raise InterruptedError("任务已取消")
            return {"success": True}

    fake_module = types.ModuleType("auto_fraud_detection")
    fake_module.AutoFraudDetectionSystem = WaitingSystem
    monkeypatch.setitem(sys.modules, "auto_fraud_detection", fake_module)

    manager = RacingTaskManager()
    service = DetectionService({}, manager, file_manager=None)
    service._create_task_logger = lambda task_id: logging.getLogger("test.startup_race")
    input_file = tmp_path / "fixture.csv"
    input_file.write_text("Class,amount\n0,1\n", encoding="utf-8")

    starter = threading.Thread(
        target=service.start_detection_async,
        args=("race-task", str(input_file), "Class"),
    )
    starter.start()
    assert running_transition.wait(timeout=1)
    canceller = threading.Thread(target=service.cancel_task, args=("race-task",))
    canceller.start()
    release_transition.set()
    starter.join(timeout=2)
    canceller.join(timeout=2)

    assert worker_received.wait(timeout=1)
    assert worker_stopped.wait(timeout=1)
    assert manager.task.status is TaskStatus.CANCELLED


def test_pipeline_stops_at_next_stage_boundary_after_cancel(monkeypatch):
    """Removing a stage-boundary cancellation check must fail this test."""
    AutoFraudDetectionSystem = load_orchestrator_without_heavy_managers(monkeypatch)
    cancel_event = threading.Event()
    frame = pd.DataFrame({"amount": [1.0, 2.0], "Class": [0, 1]})

    def load_and_cancel(input_file, target_column):
        cancel_event.set()
        return frame, SimpleNamespace(row_count=2, column_count=2)

    def privacy_must_not_start(df):
        raise AssertionError("privacy stage started after cancellation")

    system = AutoFraudDetectionSystem.__new__(AutoFraudDetectionSystem)
    system.logger = logging.getLogger("test.pipeline_cancel_boundary")
    system._print_system_device_info = lambda: None
    system.data_loader = SimpleNamespace(load_single_file=load_and_cancel)
    system.privacy_manager = SimpleNamespace(protect_data=privacy_must_not_start)

    with pytest.raises(InterruptedError, match="任务已取消"):
        system.run_complete_pipeline_with_web_progress(
            "fixture.csv",
            "Class",
            progress_tracker := SimpleNamespace(
                update_step=lambda step_name=None: None,
                close=lambda: None,
            ),
            cancel_event=cancel_event,
        )


def test_training_scheduler_terminates_subprocess_when_cancelled(
    monkeypatch, tmp_path
):
    """Returning to blocking subprocess.run must fail this test."""
    training = load_training_strategy_without_package_side_effects(monkeypatch)
    script = tmp_path / "wait_for_cancel.py"
    script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")

    scheduler = training.TrainingScheduler({})
    scheduler.train_model_dir = tmp_path
    strategy = training.TrainingStrategy(
        strategy_name="test",
        use_ensemble=False,
        model_name="test",
        script_name=script.name,
        reasoning="controlled helper",
    )
    config = training.TrainingConfig(network_depth=2, epochs=1, batch_size=8)
    cancel_event = threading.Event()
    timer = threading.Timer(0.2, cancel_event.set)

    started = time.monotonic()
    timer.start()
    try:
        with pytest.raises(InterruptedError, match="训练已取消"):
            scheduler._call_training_script(
                "fixture",
                strategy,
                config,
                str(tmp_path / "models"),
                str(tmp_path / "results"),
                cancel_event=cancel_event,
            )
    finally:
        timer.cancel()

    assert time.monotonic() - started < 3


def test_flask_requests_share_detection_service_instance(tmp_path, monkeypatch):
    """Request-local services cannot deliver cancellation to the worker owner."""
    config_path = tmp_path / "system_config.yaml"
    config_path.write_text(
        "web_app:\n  task_management:\n    status_dir: '"
        + str(tmp_path / "tasks").replace("\\", "/")
        + "'\n",
        encoding="utf-8",
    )
    app = Flask(__name__)
    app.config["SYSTEM_CONFIG_PATH"] = str(config_path)
    with app.test_request_context("/upload"):
        upload_services = upload_routes.get_services()
    with app.test_request_context("/detection"):
        detection_services = detection_routes.get_services()

    assert upload_services["task_manager"] is detection_services["task_manager"]
    assert (
        upload_services["detection_service"]
        is detection_services["detection_service"]
    )


def test_concurrent_first_requests_initialize_services_once(tmp_path, monkeypatch):
    """Concurrent first requests must not create competing service owners."""
    config_path = tmp_path / "system_config.yaml"
    config_path.write_text(
        "web_app:\n  task_management:\n    status_dir: '"
        + str(tmp_path / "tasks").replace("\\", "/")
        + "'\n",
        encoding="utf-8",
    )
    app = Flask(__name__)
    app.config["SYSTEM_CONFIG_PATH"] = str(config_path)
    start = threading.Barrier(2)
    parse_count = 0
    count_lock = threading.Lock()
    original_safe_load = services_module.yaml.safe_load

    def slow_safe_load(stream):
        nonlocal parse_count
        with count_lock:
            parse_count += 1
        time.sleep(0.05)
        return original_safe_load(stream)

    monkeypatch.setattr(services_module.yaml, "safe_load", slow_safe_load)
    results = []

    def load_services():
        start.wait(timeout=1)
        with app.test_request_context("/"):
            results.append(services_module.get_services())

    workers = [threading.Thread(target=load_services) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=2)

    assert len(results) == 2
    assert results[0] is results[1]
    assert parse_count == 1
