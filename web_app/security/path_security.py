"""
路径安全模块
实现文件路径的安全验证和防护，防止路径遍历攻击
"""

import os
import re
from pathlib import Path
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class PathSecurityError(Exception):
    """路径安全异常"""
    pass

class PathSecurity:
    """路径安全验证器"""
    
    # Windows保留文件名
    WINDOWS_RESERVED_NAMES = {
        'CON', 'PRN', 'AUX', 'NUL',
        'COM1', 'COM2', 'COM3', 'COM4', 'COM5', 'COM6', 'COM7', 'COM8', 'COM9',
        'LPT1', 'LPT2', 'LPT3', 'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9'
    }
    
    # 危险字符
    DANGEROUS_CHARS = {
        '\x00',  # NULL字符
        '\r', '\n',  # 换行符
        '\t',  # 制表符
    }
    
    # 路径遍历模式
    PATH_TRAVERSAL_PATTERNS = [
        r'\.\./',  # ../
        r'\.\.\.',  # ...
        r'\.\.\\',  # ..\
        r'%2e%2e%2f',  # URL编码的../
        r'%2e%2e%5c',  # URL编码的..\
        r'%252e%252e%252f',  # 双重URL编码
    ]
    
    def __init__(self, allowed_base_paths=None):
        """
        初始化路径安全验证器
        
        Args:
            allowed_base_paths: 允许的基础路径列表
        """
        self.allowed_base_paths = allowed_base_paths or []
        # 转换为绝对路径
        self.allowed_base_paths = [
            Path(path).resolve() for path in self.allowed_base_paths
        ]
    
    def sanitize_filename(self, filename: str) -> str:
        """
        清理文件名，移除危险字符
        
        Args:
            filename: 原始文件名
            
        Returns:
            清理后的安全文件名
        """
        if not filename:
            return "unnamed_file"
        
        # 移除路径分隔符
        filename = os.path.basename(filename)
        
        # 移除危险字符
        for char in self.DANGEROUS_CHARS:
            filename = filename.replace(char, '_')
        
        # 只保留安全字符 (字母、数字、点、下划线、连字符)
        filename = re.sub(r'[^a-zA-Z0-9._-]', '_', filename)
        
        # 移除连续的下划线
        filename = re.sub(r'_+', '_', filename)
        
        # 移除开头和结尾的下划线和点
        filename = filename.strip('_.')
        
        # 检查Windows保留名
        name_without_ext = Path(filename).stem.upper()
        if name_without_ext in self.WINDOWS_RESERVED_NAMES:
            filename = f"safe_{filename}"
        
        # 确保文件名不为空
        if not filename or filename == '.':
            filename = "unnamed_file"
        
        # 限制文件名长度
        if len(filename) > 100:
            name, ext = os.path.splitext(filename)
            filename = name[:95] + ext
        
        return filename
    
    def validate_path_traversal(self, path: str) -> Tuple[bool, str]:
        """
        检查路径遍历攻击
        
        Args:
            path: 要检查的路径
            
        Returns:
            (is_safe, error_message)
        """
        # 检查路径遍历模式
        for pattern in self.PATH_TRAVERSAL_PATTERNS:
            if re.search(pattern, path, re.IGNORECASE):
                return False, f"检测到路径遍历攻击模式: {pattern}"
        
        # 检查绝对路径
        if os.path.isabs(path):
            return False, "不允许使用绝对路径"
        
        # 检查路径组件
        path_parts = Path(path).parts
        for part in path_parts:
            if part == '..':
                return False, "路径中包含上级目录引用"
            if part.startswith('.') and part != '.':
                return False, f"路径中包含隐藏文件/目录: {part}"
        
        return True, "路径安全"
    
    def validate_file_path(self, file_path: str, base_path: str = None) -> Tuple[bool, str]:
        """
        验证文件路径的安全性
        
        Args:
            file_path: 文件路径
            base_path: 基础路径（可选）
            
        Returns:
            (is_safe, error_message)
        """
        try:
            # 1. 检查路径遍历
            is_safe, message = self.validate_path_traversal(file_path)
            if not is_safe:
                return False, message
            
            # 2. 如果提供了基础路径，检查是否在允许范围内
            if base_path:
                base_path = Path(base_path).resolve()
                full_path = (base_path / file_path).resolve()
                
                # 检查解析后的路径是否在基础路径内
                try:
                    full_path.relative_to(base_path)
                except ValueError:
                    return False, "文件路径超出允许范围"
            
            # 3. 检查是否在允许的基础路径内
            if self.allowed_base_paths:
                if base_path:
                    base_path = Path(base_path).resolve()
                    if not any(self._is_path_within_base(base_path, allowed) 
                              for allowed in self.allowed_base_paths):
                        return False, "基础路径不在允许范围内"
            
            return True, "路径验证通过"
            
        except Exception as e:
            logger.error(f"路径验证失败: {e}")
            return False, f"路径验证错误: {e}"
    
    def _is_path_within_base(self, path: Path, base: Path) -> bool:
        """检查路径是否在基础路径内"""
        try:
            path.resolve().relative_to(base.resolve())
            return True
        except ValueError:
            return False
    
    def secure_join(self, base_path: str, *paths) -> str:
        """
        安全地连接路径
        
        Args:
            base_path: 基础路径
            *paths: 要连接的路径组件
            
        Returns:
            安全的完整路径
        """
        try:
            base = Path(base_path).resolve()
            
            # 清理和验证每个路径组件
            safe_parts = []
            for path in paths:
                # 清理路径
                clean_path = str(path).replace('\\', '/').strip('/')
                
                # 验证路径安全性
                is_safe, message = self.validate_path_traversal(clean_path)
                if not is_safe:
                    raise PathSecurityError(f"不安全的路径组件: {path} - {message}")
                
                safe_parts.append(clean_path)
            
            # 连接路径
            if safe_parts:
                result_path = base / Path(*safe_parts)
            else:
                result_path = base
            
            # 确保结果路径在基础路径内
            result_path = result_path.resolve()
            try:
                result_path.relative_to(base)
            except ValueError:
                raise PathSecurityError("连接后的路径超出基础路径范围")
            
            return str(result_path)
            
        except Exception as e:
            logger.error(f"安全路径连接失败: {e}")
            raise PathSecurityError(f"路径连接失败: {e}")
    
    def validate_filename_security(self, filename: str) -> Tuple[bool, str]:
        """
        验证文件名安全性
        
        Args:
            filename: 文件名
            
        Returns:
            (is_safe, error_message)
        """
        if not filename:
            return False, "文件名不能为空"
        
        # 检查文件名长度
        if len(filename) > 255:
            return False, "文件名过长"
        
        # 检查危险字符
        for char in self.DANGEROUS_CHARS:
            if char in filename:
                return False, f"文件名包含危险字符: {repr(char)}"
        
        # 检查路径分隔符
        if '/' in filename or '\\' in filename:
            return False, "文件名不能包含路径分隔符"
        
        # 检查Windows保留名
        name_without_ext = Path(filename).stem.upper()
        if name_without_ext in self.WINDOWS_RESERVED_NAMES:
            return False, f"文件名是Windows保留名: {name_without_ext}"
        
        # 检查是否以点开头（隐藏文件）
        if filename.startswith('.'):
            return False, "不允许隐藏文件"
        
        # 检查是否包含连续的点
        if '..' in filename:
            return False, "文件名包含连续的点"
        
        return True, "文件名安全"
    
    def get_safe_path_info(self, path: str) -> dict:
        """
        获取路径的安全信息
        
        Args:
            path: 路径
            
        Returns:
            路径安全信息字典
        """
        try:
            path_obj = Path(path)
            
            info = {
                'original_path': path,
                'sanitized_filename': self.sanitize_filename(path_obj.name),
                'is_absolute': path_obj.is_absolute(),
                'parts': path_obj.parts,
                'parent': str(path_obj.parent),
                'name': path_obj.name,
                'stem': path_obj.stem,
                'suffix': path_obj.suffix,
            }
            
            # 安全性检查
            info['filename_safe'], info['filename_message'] = self.validate_filename_security(path_obj.name)
            info['path_safe'], info['path_message'] = self.validate_path_traversal(path)
            
            return info
            
        except Exception as e:
            return {
                'original_path': path,
                'error': str(e),
                'filename_safe': False,
                'path_safe': False
            }


# 全局路径安全验证器实例
path_security = PathSecurity()
