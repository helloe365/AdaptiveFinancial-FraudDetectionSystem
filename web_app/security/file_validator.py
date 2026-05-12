"""
文件上传安全验证模块
实现多层文件验证机制，防止恶意文件上传攻击
"""

import os
import mimetypes
from pathlib import Path
from typing import Tuple
import logging

logger = logging.getLogger(__name__)

class SecurityError(Exception):
    """安全相关异常"""
    pass

class FileValidator:
    """文件安全验证器"""
    
    # 允许的文件扩展名
    ALLOWED_EXTENSIONS = {'.csv', '.xlsx', '.xls', '.json', '.parquet'}
    
    # 禁止的文件扩展名
    FORBIDDEN_EXTENSIONS = {
        '.exe', '.bat', '.sh', '.py', '.js', '.php', '.jsp', '.asp', '.aspx',
        '.cmd', '.com', '.scr', '.vbs', '.jar', '.war', '.ear', '.dll', '.so'
    }
    
    # 允许的MIME类型
    ALLOWED_MIME_TYPES = {
        'text/csv',
        'application/csv',
        'application/vnd.ms-excel',
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        'application/json',
        'application/octet-stream',  # parquet文件
    }
    
    # 文件头魔数签名
    FILE_SIGNATURES = {
        # CSV文件（文本文件，检查前几个字符）
        'csv': [b''],  # CSV没有固定魔数，通过其他方式验证
        # Excel文件
        'xlsx': [b'PK\x03\x04'],  # ZIP格式
        'xls': [b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'],  # OLE格式
        # JSON文件
        'json': [b'{', b'['],  # JSON开始字符
        # Parquet文件
        'parquet': [b'PAR1'],
    }
    
    def __init__(self, max_file_size: int = 100 * 1024 * 1024):  # 100MB
        self.max_file_size = max_file_size
        
    def validate_file_extension(self, filename: str) -> bool:
        """验证文件扩展名"""
        if not filename:
            return False
            
        ext = Path(filename).suffix.lower()
        
        # 检查是否在禁止列表中
        if ext in self.FORBIDDEN_EXTENSIONS:
            logger.warning(f"禁止的文件扩展名: {ext}")
            return False
            
        # 检查是否在允许列表中
        if ext not in self.ALLOWED_EXTENSIONS:
            logger.warning(f"不允许的文件扩展名: {ext}")
            return False
            
        return True
    
    def validate_mime_type(self, file_path: str) -> bool:
        """验证MIME类型"""
        try:
            # 使用mimetypes模块检测
            mime_type, _ = mimetypes.guess_type(file_path)
            
            if mime_type and mime_type in self.ALLOWED_MIME_TYPES:
                return True
                
            # 对于某些文件类型，MIME检测可能不准确，进行额外检查
            ext = Path(file_path).suffix.lower()
            if ext == '.csv':
                # CSV文件可能被识别为text/plain
                return mime_type in ['text/csv', 'text/plain', 'application/csv']
            elif ext == '.parquet':
                # Parquet文件通常被识别为application/octet-stream
                return mime_type == 'application/octet-stream'
                
            logger.warning(f"不允许的MIME类型: {mime_type}")
            return False
            
        except Exception as e:
            logger.error(f"MIME类型检测失败: {e}")
            return False
    
    def validate_file_signature(self, file_path: str) -> bool:
        """验证文件头魔数"""
        try:
            ext = Path(file_path).suffix.lower().lstrip('.')
            
            if ext not in self.FILE_SIGNATURES:
                logger.warning(f"未知文件类型: {ext}")
                return False
            
            with open(file_path, 'rb') as f:
                file_header = f.read(16)  # 读取前16字节
                
            signatures = self.FILE_SIGNATURES[ext]
            
            # 特殊处理CSV和JSON文件
            if ext == 'csv':
                # CSV文件检查是否包含可打印字符
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        first_line = f.readline(1000)  # 读取前1000字符
                    return all(ord(c) < 128 and (c.isprintable() or c in '\r\n\t') 
                              for c in first_line)
                except UnicodeDecodeError:
                    return False
                    
            elif ext == 'json':
                # JSON文件检查开始字符
                return any(file_header.startswith(sig) for sig in signatures)
            else:
                # 其他文件类型检查魔数
                return any(file_header.startswith(sig) for sig in signatures)
                
        except Exception as e:
            logger.error(f"文件签名验证失败: {e}")
            return False
    
    def validate_file_size(self, file_path: str) -> bool:
        """验证文件大小"""
        try:
            file_size = os.path.getsize(file_path)
            if file_size > self.max_file_size:
                logger.warning(f"文件过大: {file_size} bytes > {self.max_file_size} bytes")
                return False
            return True
        except Exception as e:
            logger.error(f"文件大小检查失败: {e}")
            return False
    
    def validate_file_content(self, file_path: str) -> bool:
        """验证文件内容安全性"""
        try:
            ext = Path(file_path).suffix.lower()
            
            if ext == '.csv':
                return self._validate_csv_content(file_path)
            elif ext == '.json':
                return self._validate_json_content(file_path)
            elif ext in ['.xlsx', '.xls']:
                return self._validate_excel_content(file_path)
            elif ext == '.parquet':
                return self._validate_parquet_content(file_path)
                
            return True
            
        except Exception as e:
            logger.error(f"文件内容验证失败: {e}")
            return False
    
    def _validate_csv_content(self, file_path: str) -> bool:
        """验证CSV文件内容"""
        try:
            import pandas as pd
            # 尝试读取CSV文件的前几行
            df = pd.read_csv(file_path, nrows=5)
            
            # 检查是否有数据
            if df.empty:
                logger.warning("CSV文件为空")
                return False
                
            # 检查列数是否合理（防止恶意构造的超宽表格）
            if len(df.columns) > 1000:
                logger.warning(f"CSV文件列数过多: {len(df.columns)}")
                return False
                
            return True
            
        except Exception as e:
            logger.warning(f"CSV文件格式验证失败: {e}")
            return False
    
    def _validate_json_content(self, file_path: str) -> bool:
        """验证JSON文件内容"""
        try:
            import json
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 检查JSON结构是否合理
            if isinstance(data, (dict, list)):
                return True
            else:
                logger.warning("JSON文件结构不正确")
                return False
                
        except json.JSONDecodeError as e:
            logger.warning(f"JSON文件格式错误: {e}")
            return False
        except Exception as e:
            logger.error(f"JSON文件验证失败: {e}")
            return False
    
    def _validate_excel_content(self, file_path: str) -> bool:
        """验证Excel文件内容"""
        try:
            import pandas as pd
            # 尝试读取Excel文件的第一个工作表
            df = pd.read_excel(file_path, nrows=5)
            
            # 检查是否有数据
            if df.empty:
                logger.warning("Excel文件为空")
                return False
                
            return True
            
        except Exception as e:
            logger.warning(f"Excel文件格式验证失败: {e}")
            return False
    
    def _validate_parquet_content(self, file_path: str) -> bool:
        """验证Parquet文件内容"""
        try:
            import pandas as pd
            # 尝试读取Parquet文件
            df = pd.read_parquet(file_path)
            
            # 检查是否有数据
            if df.empty:
                logger.warning("Parquet文件为空")
                return False
                
            return True
            
        except Exception as e:
            logger.warning(f"Parquet文件格式验证失败: {e}")
            return False
    
    def validate_file(self, file_path: str, filename: str = None) -> Tuple[bool, str]:
        """
        完整的文件验证流程
        
        Args:
            file_path: 文件路径
            filename: 原始文件名（可选）
            
        Returns:
            (is_valid, error_message)
        """
        if filename is None:
            filename = os.path.basename(file_path)
            
        # 1. 扩展名验证
        if not self.validate_file_extension(filename):
            return False, f"不允许的文件类型: {Path(filename).suffix}"
        
        # 2. 文件大小验证
        if not self.validate_file_size(file_path):
            file_size = os.path.getsize(file_path)
            return False, f"文件过大: {file_size / (1024*1024):.1f}MB > {self.max_file_size / (1024*1024):.1f}MB"
        
        # 3. MIME类型验证
        if not self.validate_mime_type(file_path):
            mime_type, _ = mimetypes.guess_type(file_path)
            return False, f"不允许的文件格式: {mime_type}"
        
        # 4. 文件签名验证
        if not self.validate_file_signature(file_path):
            return False, "文件格式验证失败，可能是伪造的文件类型"
        
        # 5. 文件内容验证
        if not self.validate_file_content(file_path):
            return False, "文件内容格式错误或损坏"
        
        logger.info(f"文件验证通过: {filename}")
        return True, "文件验证通过"


# 全局文件验证器实例
file_validator = FileValidator()
