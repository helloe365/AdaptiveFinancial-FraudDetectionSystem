import importlib.util
import logging
import sys
import types
from dataclasses import dataclass
from pathlib import Path


def load_preprocessing_without_package_side_effects(monkeypatch):
    package = types.ModuleType("adaptive_fraud_detection")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "adaptive_fraud_detection", package)

    @dataclass
    class BaseReport:
        success: bool = True

        def __post_init__(self):
            pass

    class BaseManager:
        def __init__(self, config):
            self.config = config
            self.logger = logging.getLogger(self.__class__.__name__)

    utils = types.ModuleType("adaptive_fraud_detection.utils")
    utils.BaseManager = BaseManager
    utils.BaseReport = BaseReport
    utils.validate_dataframe = lambda func: func
    utils.validate_column_exists = lambda func: func
    utils.handle_exceptions = lambda func: func
    utils.log_performance = lambda func: func
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    source = (
        Path(__file__).parents[1]
        / "adaptive_fraud_detection"
        / "data_preprocessing.py"
    )
    spec = importlib.util.spec_from_file_location(
        "adaptive_fraud_detection.data_preprocessing", source
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
