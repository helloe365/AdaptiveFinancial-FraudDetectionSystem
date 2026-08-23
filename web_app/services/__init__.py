"""
服务层模块
封装业务逻辑和与现有系统的集成
"""

import threading

import yaml
from flask import current_app

from .task_manager import TaskManager
from .file_manager import FileManager
from .detection_service import DetectionService


_services_lock = threading.Lock()


def get_services():
    """获取同一进程内跨请求共享的服务实例。"""
    extension_key = 'fraud_detection_services'
    services = current_app.extensions.get(extension_key)
    if services is None:
        with _services_lock:
            services = current_app.extensions.get(extension_key)
            if services is None:
                config_path = current_app.config.get(
                    'SYSTEM_CONFIG_PATH', 'config/system_config.yaml'
                )
                with open(config_path, 'r', encoding='utf-8') as config_file:
                    config = yaml.safe_load(config_file)

                services = {
                    'file_manager': FileManager(config),
                    'task_manager': TaskManager(config),
                }
                services['detection_service'] = DetectionService(
                    config,
                    services['task_manager'],
                    services['file_manager'],
                )
                current_app.extensions[extension_key] = services

    return services
