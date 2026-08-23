"""
任务管理器
负责任务的创建、状态管理和进度跟踪
"""

import os
import json
import threading
import uuid
import time
from typing import Dict, List, Optional
from pathlib import Path

from ..models.task_models import TaskInfo, TaskStatus, ProgressInfo, DETECTION_STEPS

class TaskManager:
    """任务管理器"""
    
    def __init__(self, config: Dict):
        self.config = config
        task_config = config.get('web_app', {}).get('task_management', {})
        
        self.storage_type = task_config.get('storage_type', 'file')
        self.status_dir = task_config.get('status_dir', 'temp/tasks')
        self.retention_hours = task_config.get('retention_hours', 24)
        self.max_concurrent_tasks = task_config.get('max_concurrent_tasks', 3)
        
        # 确保状态目录存在
        os.makedirs(self.status_dir, exist_ok=True)
        
        # 内存存储（用于快速访问）
        self._tasks: Dict[str, TaskInfo] = {}
        self._progress: Dict[str, ProgressInfo] = {}
        self._lock = threading.RLock()
        
        # 加载现有任务
        self._load_existing_tasks()
    
    def create_task(self, filename: str, target_column: str, **kwargs) -> str:
        """创建新任务"""
        task_id = str(uuid.uuid4())
        
        task_info = TaskInfo(
            task_id=task_id,
            filename=filename,
            target_column=target_column,
            status=TaskStatus.PENDING,
            created_at=time.time(),
            **kwargs
        )
        
        # 保存任务信息
        self._tasks[task_id] = task_info
        self._save_task(task_info)
        
        # 初始化进度信息
        progress = ProgressInfo(
            task_id=task_id,
            current_step="等待开始",
            step_index=0,
            total_steps=len(DETECTION_STEPS),
            progress_percent=0.0,
            message="任务已创建，等待开始处理",
            timestamp=time.time(),
            logs=[]
        )
        
        self._progress[task_id] = progress
        self._save_progress(progress)
        
        return task_id
    
    def get_task(self, task_id: str) -> Optional[TaskInfo]:
        """获取任务信息"""
        return self._tasks.get(task_id)
    
    def update_task_status(self, task_id: str, status: TaskStatus, error_message: str = None):
        """更新任务状态"""
        with self._lock:
            if task_id not in self._tasks:
                return False

            task = self._tasks[task_id]
            terminal_statuses = {
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.CANCELLED,
            }
            if task.status in terminal_statuses:
                return task.status == status

            task.status = status

            current_time = time.time()
            if status == TaskStatus.RUNNING and task.started_at is None:
                task.started_at = current_time
            elif status in terminal_statuses:
                task.completed_at = current_time

            if error_message:
                task.error_message = error_message

            self._save_task(task)
            return True
    
    def get_progress(self, task_id: str) -> Optional[ProgressInfo]:
        """获取任务进度"""
        return self._progress.get(task_id)
    
    def update_progress(self, task_id: str, step_index: int, message: str, logs: List[str] = None):
        """更新任务进度"""
        if task_id not in self._progress:
            return False

        progress = self._progress[task_id]

        # 确保step_index在有效范围内
        step_index = max(0, min(step_index, len(DETECTION_STEPS) - 1))

        progress.step_index = step_index
        progress.current_step = DETECTION_STEPS[step_index] if step_index < len(DETECTION_STEPS) else "完成"

        # 修正进度计算逻辑，确保不超过100%
        if step_index >= len(DETECTION_STEPS) - 1:
            progress.progress_percent = 100.0
        else:
            progress.progress_percent = (step_index / (len(DETECTION_STEPS) - 1)) * 100

        progress.message = message
        progress.timestamp = time.time()

        if logs:
            progress.logs.extend(logs)
            # 限制日志数量
            max_logs = self.config.get('web_app', {}).get('progress', {}).get('log_cache_size', 1000)
            if len(progress.logs) > max_logs:
                progress.logs = progress.logs[-max_logs:]

        self._save_progress(progress)
        return True
    
    def list_tasks(self, limit: int = 50) -> List[TaskInfo]:
        """获取任务列表"""
        tasks = list(self._tasks.values())
        # 按创建时间倒序排列
        tasks.sort(key=lambda x: x.created_at, reverse=True)
        return tasks[:limit]
    
    def get_running_tasks(self) -> List[TaskInfo]:
        """获取正在运行的任务"""
        return [task for task in self._tasks.values() if task.status == TaskStatus.RUNNING]
    
    def can_start_new_task(self) -> bool:
        """检查是否可以启动新任务"""
        running_count = len(self.get_running_tasks())
        return running_count < self.max_concurrent_tasks
    
    def cleanup_old_tasks(self):
        """清理过期任务"""
        current_time = time.time()
        retention_seconds = self.retention_hours * 3600
        
        expired_tasks = []
        for task_id, task in self._tasks.items():
            if task.completed_at and (current_time - task.completed_at) > retention_seconds:
                expired_tasks.append(task_id)
        
        for task_id in expired_tasks:
            self._remove_task(task_id)
    
    def _load_existing_tasks(self):
        """加载现有任务"""
        if self.storage_type != 'file':
            return
        
        try:
            for file_path in Path(self.status_dir).glob('task_*.json'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    task = TaskInfo.from_dict(data)
                    self._tasks[task.task_id] = task
            
            for file_path in Path(self.status_dir).glob('progress_*.json'):
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    progress = ProgressInfo(**data)
                    self._progress[progress.task_id] = progress
        except Exception as e:
            print(f"加载任务失败: {e}")
    
    def _save_task(self, task: TaskInfo):
        """保存任务信息"""
        if self.storage_type != 'file':
            return
        
        try:
            file_path = os.path.join(self.status_dir, f'task_{task.task_id}.json')
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(task.to_dict(), f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存任务失败: {e}")
    
    def _save_progress(self, progress: ProgressInfo):
        """保存进度信息"""
        if self.storage_type != 'file':
            return
        
        try:
            file_path = os.path.join(self.status_dir, f'progress_{progress.task_id}.json')
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(progress.to_dict(), f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"保存进度失败: {e}")
    
    def _remove_task(self, task_id: str):
        """移除任务"""
        # 从内存中移除
        self._tasks.pop(task_id, None)
        self._progress.pop(task_id, None)
        
        # 从文件中移除
        if self.storage_type == 'file':
            try:
                task_file = os.path.join(self.status_dir, f'task_{task_id}.json')
                progress_file = os.path.join(self.status_dir, f'progress_{task_id}.json')
                
                if os.path.exists(task_file):
                    os.remove(task_file)
                if os.path.exists(progress_file):
                    os.remove(progress_file)
            except Exception as e:
                print(f"删除任务文件失败: {e}")
