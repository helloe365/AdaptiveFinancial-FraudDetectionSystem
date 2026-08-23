import importlib.util
import sys
import types
from pathlib import Path


def load_training_strategy_without_package_side_effects(monkeypatch):
    package = types.ModuleType("adaptive_fraud_detection")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "adaptive_fraud_detection", package)

    utils = types.ModuleType("adaptive_fraud_detection.utils")
    utils.TrainingLogParser = type("TrainingLogParser", (), {})
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    source = (
        Path(__file__).parents[1]
        / "adaptive_fraud_detection"
        / "training_strategy.py"
    )
    spec = importlib.util.spec_from_file_location(
        "adaptive_fraud_detection.training_strategy", source
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
