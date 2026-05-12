"""
公共工具模块
提供基类、工具函数和异常处理
"""

from .base_classes import BaseManager, BaseReport
from .file_utils import ensure_directory, save_json, load_json
from .validation_utils import validate_dataframe, validate_numeric_column, validate_column_exists, validate_file_path
from .exceptions import FraudDetectionError, DataValidationError, ConfigurationError
from .decorators import handle_exceptions, log_performance
from .log_parser import TrainingLogParser

__all__ = [
    # 基类
    'BaseManager',
    'BaseReport',

    # 文件工具
    'ensure_directory',
    'save_json',
    'load_json',

    # 验证工具
    'validate_dataframe',
    'validate_numeric_column',
    'validate_column_exists',
    'validate_file_path',

    # 异常类
    'FraudDetectionError',
    'DataValidationError',
    'ConfigurationError',

    # 装饰器
    'handle_exceptions',
    'log_performance',

    # 日志解析器
    'TrainingLogParser'
]
