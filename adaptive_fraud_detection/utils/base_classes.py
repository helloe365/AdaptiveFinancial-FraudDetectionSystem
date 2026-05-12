"""
基础类定义
提供所有管理器类的公共基类和报告基类
"""

import os
import json
import time
import logging
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime


class BaseManager:
    """所有管理器类的基类"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def _ensure_directory(self, path: str):
        """确保目录存在"""
        os.makedirs(path, exist_ok=True)
    
    def _save_json(self, data: Dict, file_path: str):
        """保存JSON文件"""
        self._ensure_directory(os.path.dirname(file_path))
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def _load_json(self, file_path: str) -> Dict:
        """加载JSON文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _validate_column_exists(self, df, column: str):
        """验证列是否存在"""
        if column not in df.columns:
            raise ValueError(f"列 {column} 不存在于数据中")
    
    def _log_operation_start(self, operation_name: str):
        """记录操作开始"""
        self.logger.info(f"开始{operation_name}")
    
    def _log_operation_complete(self, operation_name: str, processing_time: float = None):
        """记录操作完成"""
        if processing_time:
            self.logger.info(f"{operation_name}完成，耗时: {processing_time:.2f}秒")
        else:
            self.logger.info(f"{operation_name}完成")
    
    def _log_error(self, operation_name: str, error: Exception):
        """记录错误"""
        self.logger.error(f"{operation_name}失败: {str(error)}")


@dataclass
class BaseReport:
    """所有报告类的基类"""
    timestamp: str
    processing_time: float
    success: bool
    error_message: Optional[str] = None
    
    def __post_init__(self):
        """初始化后处理"""
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
    
    @classmethod
    def create_success_report(cls, processing_time: float, **kwargs):
        """创建成功报告"""
        return cls(
            timestamp=datetime.now().isoformat(),
            processing_time=processing_time,
            success=True,
            **kwargs
        )
    
    @classmethod
    def create_error_report(cls, error: Exception, processing_time: float = 0.0, **kwargs):
        """创建错误报告"""
        return cls(
            timestamp=datetime.now().isoformat(),
            processing_time=processing_time,
            success=False,
            error_message=str(error),
            **kwargs
        )


@dataclass
class ProcessingReport(BaseReport):
    """通用处理报告"""
    operation_name: str = ""
    input_shape: Optional[tuple] = None
    output_shape: Optional[tuple] = None
    parameters: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, Any]] = None
    
    @classmethod
    def create_processing_report(cls, operation_name: str, processing_time: float, 
                               input_shape: tuple = None, output_shape: tuple = None,
                               parameters: Dict = None, metrics: Dict = None,
                               success: bool = True, error: Exception = None):
        """创建处理报告"""
        return cls(
            timestamp=datetime.now().isoformat(),
            processing_time=processing_time,
            success=success,
            error_message=str(error) if error else None,
            operation_name=operation_name,
            input_shape=input_shape,
            output_shape=output_shape,
            parameters=parameters or {},
            metrics=metrics or {}
        )
