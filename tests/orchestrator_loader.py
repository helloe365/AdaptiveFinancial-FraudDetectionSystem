import importlib.util
import sys
import types
from pathlib import Path


def load_orchestrator_without_heavy_managers(monkeypatch):
    """Load the real orchestrator while excluding unavailable ML runtimes."""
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
