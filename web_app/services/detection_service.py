"""
检测服务
封装现有的auto_fraud_detection.py功能，提供Web接口
"""

import sys
import threading
from typing import Dict, Optional

# 添加项目路径
sys.path.append('.')
sys.path.append('./adaptive_fraud_detection')

from ..models.task_models import TaskStatus, DETECTION_STEPS

class DetectionService:
    """检测服务封装类"""
    
    def __init__(self, config: Dict, task_manager, file_manager):
        self.config = config
        self.task_manager = task_manager
        self.file_manager = file_manager
        self.config_path = 'config/system_config.yaml'
        
        # 运行中的任务线程
        self._running_threads: Dict[str, threading.Thread] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._lock = threading.RLock()
    
    def start_detection_async(self, task_id: str, input_file: str, target_column: str = 'Class') -> bool:
        """异步启动检测任务"""
        try:
            # 检查是否可以启动新任务
            if not self.task_manager.can_start_new_task():
                return False
            
            with self._lock:
                cancel_event = threading.Event()
                if not self.task_manager.update_task_status(task_id, TaskStatus.RUNNING):
                    return False
                thread = threading.Thread(
                    target=self._run_detection_pipeline,
                    args=(task_id, input_file, target_column),
                    daemon=True
                )
                self._running_threads[task_id] = thread
                self._cancel_events[task_id] = cancel_event
                thread.start()
            
            return True
            
        except Exception as e:
            self.task_manager.update_task_status(task_id, TaskStatus.FAILED, str(e))
            return False
    
    def cancel_task(self, task_id: str) -> bool:
        """取消检测任务"""
        try:
            with self._lock:
                if not self.task_manager.update_task_status(task_id, TaskStatus.CANCELLED):
                    return False
                cancel_event = self._cancel_events.get(task_id)
                if cancel_event:
                    cancel_event.set()

            progress = self.task_manager.get_progress(task_id)
            step_index = progress.step_index if progress else 0
            self.task_manager.update_progress(
                task_id,
                step_index,
                "任务已取消",
                ["用户请求取消，正在停止后台任务"],
            )
            
            return True
            
        except Exception as e:
            print(f"取消任务失败: {e}")
            return False
    
    def _run_detection_pipeline(self, task_id: str, input_file: str, target_column: str):
        """运行检测流水线（在后台线程中执行）"""
        import logging
        import traceback

        # 创建任务专用的日志记录器
        logger = self._create_task_logger(task_id)

        try:
            logger.info(f"开始执行检测任务: {task_id}")
            logger.info(f"输入文件: {input_file}")
            logger.info(f"目标列: {target_column}")

            # 更新进度：开始处理
            self.task_manager.update_progress(
                task_id, 0, "初始化检测系统...",
                ["开始执行自适应金融诈骗检测流水线", f"任务ID: {task_id}"]
            )

            # 验证输入文件
            if not self._validate_input_file(input_file, task_id):
                return

            # 导入现有的检测系统
            try:
                from auto_fraud_detection import AutoFraudDetectionSystem
                logger.info("成功导入AutoFraudDetectionSystem")
            except ImportError as e:
                error_msg = f"导入检测系统失败: {str(e)}"
                logger.error(error_msg)
                self._handle_task_error(task_id, error_msg, logger)
                return

            # 创建检测系统实例
            try:
                system = AutoFraudDetectionSystem(self.config_path)
                logger.info("检测系统实例创建成功")
            except Exception as e:
                error_msg = f"创建检测系统实例失败: {str(e)}"
                logger.error(error_msg)
                self._handle_task_error(task_id, error_msg, logger)
                return

            # 创建Web进度跟踪器
            web_progress_tracker = self._create_web_progress_tracker(task_id)

            task = self.task_manager.get_task(task_id)
            if task is None:
                self._handle_task_error(task_id, "任务不存在", logger)
                return
            with self._lock:
                cancel_event = self._cancel_events.get(task_id)

            # 运行完整流水线，使用Web进度跟踪器
            logger.info("开始运行完整检测流水线")
            result = system.run_complete_pipeline_with_web_progress(
                input_file,
                target_column,
                web_progress_tracker,
                network_depth=task.network_depth,
                epochs=task.epochs,
                batch_size=task.batch_size,
                processing_mode=task.processing_mode,
                use_vae=task.use_vae,
                cancel_event=cancel_event,
            )

            # 处理结果
            if isinstance(result, dict) and result.get('success', False):
                logger.info("检测流水线执行成功")
                if self.task_manager.update_task_status(task_id, TaskStatus.COMPLETED):
                    self.task_manager.update_progress(
                        task_id, len(DETECTION_STEPS) - 1, "检测完成！",
                        ["流水线执行完成", "所有模块报告已保存到专用目录", f"数据集: {result.get('dataset_name', 'unknown')}"]
                    )
                else:
                    logger.info("任务已取消，忽略迟到的成功结果")
            else:
                error_msg = "检测流程执行失败：未返回成功结果"
                logger.error(error_msg)
                self._handle_task_error(task_id, error_msg, logger)

        except InterruptedError:
            logger.info("任务已取消，后台流水线已停止")

        except FileNotFoundError as e:
            error_msg = f"文件未找到: {str(e)}"
            logger.error(error_msg)
            self._handle_task_error(task_id, error_msg, logger)

        except PermissionError as e:
            error_msg = f"文件权限错误: {str(e)}"
            logger.error(error_msg)
            self._handle_task_error(task_id, error_msg, logger)

        except MemoryError as e:
            error_msg = "内存不足，请尝试使用较小的数据集"
            logger.error(f"内存错误: {str(e)}")
            self._handle_task_error(task_id, error_msg, logger)

        except Exception as e:
            error_msg = f"检测流程执行失败: {str(e)}"
            logger.error(error_msg)
            logger.error(f"详细错误信息: {traceback.format_exc()}")
            self._handle_task_error(task_id, error_msg, logger)

        finally:
            # 清理线程引用
            with self._lock:
                self._running_threads.pop(task_id, None)
                self._cancel_events.pop(task_id, None)

            logger.info(f"任务 {task_id} 执行完成，清理资源")

    def _validate_input_file(self, input_file: str, task_id: str) -> bool:
        """验证输入文件"""
        import os

        if not os.path.exists(input_file):
            error_msg = f"输入文件不存在: {input_file}"
            self._handle_task_error(task_id, error_msg)
            return False

        if not os.access(input_file, os.R_OK):
            error_msg = f"无法读取输入文件: {input_file}"
            self._handle_task_error(task_id, error_msg)
            return False

        # 检查文件大小
        file_size = os.path.getsize(input_file)
        if file_size == 0:
            error_msg = "输入文件为空"
            self._handle_task_error(task_id, error_msg)
            return False

        return True

    def _handle_task_error(self, task_id: str, error_msg: str, logger=None):
        """统一的错误处理"""
        if logger:
            logger.error(error_msg)

        self.task_manager.update_task_status(task_id, TaskStatus.FAILED, error_msg)
        self.task_manager.update_progress(
            task_id, -1, "执行失败", [error_msg, "任务已终止"]
        )

    def _create_task_logger(self, task_id: str):
        """为任务创建专用的日志记录器"""
        import logging
        import os

        # 创建日志目录
        log_dir = 'logs'
        os.makedirs(log_dir, exist_ok=True)

        # 创建日志记录器
        logger = logging.getLogger(f'task_{task_id}')
        logger.setLevel(logging.INFO)

        # 清除已有的处理器
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)

        # 文件处理器
        log_file = os.path.join(log_dir, f'task_{task_id}.log')
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)

        # 格式化器
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        return logger
    
    def _create_web_progress_tracker(self, task_id: str):
        """创建Web进度跟踪器"""
        class WebProgressTracker:
            def __init__(self, task_manager, task_id):
                self.task_manager = task_manager
                self.task_id = task_id
                self.current_step = 0
                self.step_names = [
                    "数据加载",
                    "隐私保护",
                    "数据预处理",
                    "智能采样",
                    "VAE数据生成",
                    "模型训练",
                    "性能评估",
                    "报告生成"
                ]

            def update_step(self, step_name: str = None):
                """更新步骤进度"""
                if step_name:
                    # 查找步骤索引
                    try:
                        step_index = self.step_names.index(step_name)
                    except ValueError:
                        step_index = self.current_step

                    # 更新进度
                    self.task_manager.update_progress(
                        self.task_id, step_index, f"正在执行: {step_name}",
                        [f"开始步骤: {step_name}"]
                    )
                    self.current_step = step_index + 1
                else:
                    # 如果没有指定步骤名，使用当前步骤
                    if self.current_step < len(self.step_names):
                        step_name = self.step_names[self.current_step]
                        self.task_manager.update_progress(
                            self.task_id, self.current_step, f"正在执行: {step_name}",
                            [f"开始步骤: {step_name}"]
                        )
                        self.current_step += 1

            def close(self):
                """完成所有步骤"""
                pass

        return WebProgressTracker(self.task_manager, task_id)
    
    def get_task_status(self, task_id: str) -> Optional[Dict]:
        """获取任务状态"""
        task = self.task_manager.get_task(task_id)
        progress = self.task_manager.get_progress(task_id)
        
        if not task:
            return None
        
        status_data = {
            'task_id': task_id,
            'status': task.status.value,
            'filename': task.filename,
            'created_at': task.created_at,
            'started_at': task.started_at,
            'completed_at': task.completed_at,
            'error_message': task.error_message
        }
        
        if progress:
            status_data.update({
                'current_step': progress.current_step,
                'step_index': progress.step_index,
                'total_steps': progress.total_steps,
                'progress_percent': progress.progress_percent,
                'message': progress.message,
                'logs': progress.logs[-50:] if progress.logs else []  # 只返回最近50条日志
            })
        
        return status_data
    
    def is_task_running(self, task_id: str) -> bool:
        """检查任务是否正在运行"""
        return task_id in self._running_threads and self._running_threads[task_id].is_alive()
    
    def get_running_tasks_count(self) -> int:
        """获取正在运行的任务数量"""
        return len([t for t in self._running_threads.values() if t.is_alive()])
