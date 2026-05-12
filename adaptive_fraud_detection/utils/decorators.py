"""
装饰器工具
提供统一的异常处理和性能监控装饰器
"""

import time
import functools
import logging
from typing import Callable, Any
from .exceptions import FraudDetectionError


def handle_exceptions(operation_name: str = None):
    """异常处理装饰器"""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs) -> Any:
            op_name = operation_name or func.__name__
            logger = getattr(self, 'logger', logging.getLogger(__name__))
            
            try:
                logger.info(f"开始{op_name}")
                result = func(self, *args, **kwargs)
                logger.info(f"{op_name}完成")
                return result
            except FraudDetectionError:
                # 重新抛出自定义异常
                raise
            except Exception as e:
                logger.error(f"{op_name}失败: {str(e)}")
                raise FraudDetectionError(f"{op_name}失败: {str(e)}") from e
        
        return wrapper
    return decorator


def log_performance(operation_name: str = None):
    """性能监控装饰器"""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(self, *args, **kwargs) -> Any:
            op_name = operation_name or func.__name__
            logger = getattr(self, 'logger', logging.getLogger(__name__))
            
            start_time = time.time()
            try:
                result = func(self, *args, **kwargs)
                processing_time = time.time() - start_time
                logger.info(f"{op_name}完成，耗时: {processing_time:.2f}秒")
                return result
            except Exception as e:
                processing_time = time.time() - start_time
                logger.error(f"{op_name}失败，耗时: {processing_time:.2f}秒，错误: {str(e)}")
                raise
        
        return wrapper
    return decorator


def validate_inputs(**validators):
    """输入验证装饰器"""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # 获取函数参数名
            import inspect
            sig = inspect.signature(func)
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()
            
            # 执行验证
            for param_name, validator in validators.items():
                if param_name in bound_args.arguments:
                    value = bound_args.arguments[param_name]
                    if callable(validator):
                        validator(value)
                    elif isinstance(validator, type):
                        if not isinstance(value, validator):
                            raise TypeError(f"参数 {param_name} 必须是 {validator.__name__} 类型")
            
            return func(*args, **kwargs)
        
        return wrapper
    return decorator
