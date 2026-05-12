"""
文件操作工具函数
提供统一的文件操作接口
"""

import os
import json
from typing import Dict, Any


def ensure_directory(path: str):
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)


def save_json(data: Dict[str, Any], file_path: str):
    """保存JSON文件"""
    ensure_directory(os.path.dirname(file_path))
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(file_path: str) -> Dict[str, Any]:
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def file_exists(file_path: str) -> bool:
    """检查文件是否存在"""
    return os.path.exists(file_path)


def get_file_size(file_path: str) -> int:
    """获取文件大小（字节）"""
    return os.path.getsize(file_path)


def create_file_info(file_path: str) -> Dict[str, Any]:
    """创建文件信息字典"""
    return {
        'file_path': file_path,
        'file_name': os.path.basename(file_path),
        'file_size': get_file_size(file_path),
        'exists': file_exists(file_path)
    }
