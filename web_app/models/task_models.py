"""
任务状态和数据模型
定义任务相关的数据结构
"""

from enum import Enum
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any
import json
import time
from datetime import datetime

class TaskStatus(Enum):
    """任务状态枚举"""
    PENDING = "pending"          # 等待中
    RUNNING = "running"          # 运行中
    COMPLETED = "completed"      # 已完成
    FAILED = "failed"           # 失败
    CANCELLED = "cancelled"      # 已取消

@dataclass
class TaskInfo:
    """任务信息"""
    task_id: str
    filename: str
    target_column: str
    status: TaskStatus
    created_at: float
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    error_message: Optional[str] = None
    
    # 配置参数
    network_depth: int = 4
    epochs: int = 50
    batch_size: int = 512
    processing_mode: str = "auto"
    use_vae: bool = True
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        data = asdict(self)
        data['status'] = self.status.value
        return data
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'TaskInfo':
        """从字典创建实例"""
        data['status'] = TaskStatus(data['status'])
        return cls(**data)
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'TaskInfo':
        """从JSON字符串创建实例"""
        data = json.loads(json_str)
        return cls.from_dict(data)

@dataclass
class ProgressInfo:
    """进度信息"""
    task_id: str
    current_step: str
    step_index: int
    total_steps: int
    progress_percent: float
    message: str
    timestamp: float
    logs: List[str]
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return asdict(self)
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

@dataclass
class ResultSummary:
    """结果摘要"""
    task_id: str
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    auc_roc: Optional[float] = None
    auc_pr: Optional[float] = None
    
    # 文件路径
    model_files: List[str] = None
    report_files: List[str] = None
    log_files: List[str] = None
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return asdict(self)
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

# 步骤定义
DETECTION_STEPS = [
    "数据加载",
    "隐私保护", 
    "数据预处理",
    "智能采样",
    "VAE数据生成",
    "模型训练",
    "性能评估",
    "报告生成"
]
