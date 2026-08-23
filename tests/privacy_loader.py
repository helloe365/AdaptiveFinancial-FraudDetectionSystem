import importlib.util
import logging
import sys
import types
from dataclasses import dataclass
from pathlib import Path


def load_privacy_without_package_side_effects(monkeypatch):
    package = types.ModuleType("adaptive_fraud_detection")
    package.__path__ = []
    monkeypatch.setitem(sys.modules, "adaptive_fraud_detection", package)

    @dataclass
    class BaseReport:
        timestamp: str = ""
        processing_time: float = 0.0
        success: bool = True
        error_message: str = None

        def __post_init__(self):
            pass

        @classmethod
        def create_success_report(cls, **kwargs):
            return cls(timestamp="test", success=True, **kwargs)

    class BaseManager:
        def __init__(self, config):
            self.config = config
            self.logger = logging.getLogger(self.__class__.__name__)

    def passthrough_decorator(*args, **kwargs):
        return lambda func: func

    utils = types.ModuleType("adaptive_fraud_detection.utils")
    utils.BaseManager = BaseManager
    utils.BaseReport = BaseReport
    utils.validate_dataframe = lambda df: None
    utils.validate_column_exists = lambda *args, **kwargs: None
    utils.handle_exceptions = passthrough_decorator
    utils.log_performance = passthrough_decorator
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    source = Path(__file__).parents[1] / "adaptive_fraud_detection" / "privacy_protection.py"
    spec = importlib.util.spec_from_file_location(
        "adaptive_fraud_detection.privacy_protection", source
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
