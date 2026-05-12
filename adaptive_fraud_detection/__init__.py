"""
自适应金融诈骗检测系统
Adaptive Fraud Detection System

基于DevNet的智能化、自适应金融诈骗检测平台
"""

__version__ = "1.0.0"
__author__ = "Adaptive Fraud Detection Team"
__description__ = "智能化、自适应的金融诈骗检测系统"

# 导入核心管理器类（主要使用的类）
from .data_input import UniversalDataLoader, DataValidator
from .privacy_protection import PrivacyProtectionManager
from .data_preprocessing import IntelligentPreprocessor
from .intelligent_sampling import IntelligentSamplingManager
from .vae_auto_generation import VAEAutoGenerationManager
from .training_strategy import TrainingStrategyManager

__all__ = [
    # 核心管理器类
    'UniversalDataLoader',
    'DataValidator',
    'PrivacyProtectionManager',
    'IntelligentPreprocessor',
    'IntelligentSamplingManager',
    'VAEAutoGenerationManager',
    'TrainingStrategyManager'
]
