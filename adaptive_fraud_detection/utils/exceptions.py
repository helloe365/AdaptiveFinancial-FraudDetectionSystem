"""
自定义异常类
提供统一的异常处理机制
"""


class FraudDetectionError(Exception):
    """基础异常类"""
    pass


class DataValidationError(FraudDetectionError):
    """数据验证异常"""
    pass


class ConfigurationError(FraudDetectionError):
    """配置异常"""
    pass


class ModelTrainingError(FraudDetectionError):
    """模型训练异常"""
    pass


class DataProcessingError(FraudDetectionError):
    """数据处理异常"""
    pass


class FileOperationError(FraudDetectionError):
    """文件操作异常"""
    pass
