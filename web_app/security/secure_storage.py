"""
安全文件存储模块
实现文件的安全存储、隔离和管理机制
"""

import os
import shutil
import tempfile
import time
import hashlib
from pathlib import Path
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class SecureFileStorage:
    """安全文件存储管理器"""
    
    def __init__(self, config=None):
        """
        初始化安全存储管理器
        
        Args:
            config: 配置字典，包含存储路径等信息
        """
        self.config = config or {}
        
        # 存储目录配置
        self.upload_dir = Path(self.config.get('upload_dir', 'uploads'))
        self.temp_dir = Path(self.config.get('temp_dir', 'temp'))
        self.quarantine_dir = Path(self.config.get('quarantine_dir', 'temp/quarantine'))
        
        # 文件大小限制 (默认100MB)
        self.max_file_size = self.config.get('max_file_size', 100 * 1024 * 1024)
        
        # 创建必要的目录
        self._setup_directories()
    
    def _setup_directories(self):
        """设置安全的目录结构"""
        directories = [
            self.upload_dir,
            self.temp_dir,
            self.quarantine_dir
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            
            # 设置目录权限 (仅限当前用户访问)
            try:
                if os.name != 'nt':  # 非Windows系统
                    os.chmod(directory, 0o750)  # rwxr-x---
            except Exception as e:
                logger.warning(f"无法设置目录权限: {e}")
    
    def generate_secure_filename(self, original_filename: str) -> str:
        """
        生成安全的文件名
        
        Args:
            original_filename: 原始文件名
            
        Returns:
            安全的文件名
        """
        # 获取文件扩展名
        file_path = Path(original_filename)
        name = file_path.stem
        ext = file_path.suffix
        
        # 清理文件名，只保留安全字符
        import re
        safe_name = re.sub(r'[^a-zA-Z0-9._-]', '_', name)
        
        # 限制文件名长度
        if len(safe_name) > 50:
            safe_name = safe_name[:50]
        
        # 添加时间戳和哈希避免冲突
        timestamp = int(time.time())
        hash_suffix = hashlib.md5(original_filename.encode()).hexdigest()[:8]
        
        secure_filename = f"{safe_name}_{timestamp}_{hash_suffix}{ext}"
        
        logger.info(f"生成安全文件名: {original_filename} -> {secure_filename}")
        return secure_filename
    
    def validate_file_size(self, file_path: str) -> Tuple[bool, str]:
        """
        验证文件大小
        
        Args:
            file_path: 文件路径
            
        Returns:
            (is_valid, message)
        """
        try:
            file_size = os.path.getsize(file_path)
            
            if file_size == 0:
                return False, "文件为空"
            
            if file_size > self.max_file_size:
                size_mb = file_size / (1024 * 1024)
                limit_mb = self.max_file_size / (1024 * 1024)
                return False, f"文件过大: {size_mb:.1f}MB > {limit_mb:.1f}MB"
            
            return True, f"文件大小正常: {file_size / (1024 * 1024):.1f}MB"
            
        except Exception as e:
            logger.error(f"文件大小验证失败: {e}")
            return False, f"无法读取文件大小: {e}"
    
    def store_file_securely(self, source_file, original_filename: str) -> Tuple[bool, str, Optional[str]]:
        """
        安全存储文件
        
        Args:
            source_file: 源文件对象或路径
            original_filename: 原始文件名
            
        Returns:
            (success, message, stored_file_path)
        """
        try:
            # 1. 生成安全文件名
            secure_filename = self.generate_secure_filename(original_filename)
            
            # 2. 先存储到隔离区
            quarantine_path = self.quarantine_dir / secure_filename
            
            # 保存文件到隔离区
            if hasattr(source_file, 'save'):
                # Flask文件对象
                source_file.save(str(quarantine_path))
            elif isinstance(source_file, (str, Path)):
                # 文件路径
                shutil.copy2(source_file, quarantine_path)
            else:
                # 文件对象
                with open(quarantine_path, 'wb') as f:
                    shutil.copyfileobj(source_file, f)
            
            # 3. 验证文件大小
            is_valid, size_message = self.validate_file_size(str(quarantine_path))
            if not is_valid:
                self._cleanup_file(quarantine_path)
                return False, size_message, None
            
            # 4. 从隔离区移动到正式存储区
            final_path = self.upload_dir / secure_filename
            shutil.move(str(quarantine_path), str(final_path))
            
            # 5. 设置文件权限
            try:
                if os.name != 'nt':  # 非Windows系统
                    os.chmod(final_path, 0o640)  # rw-r-----
            except Exception as e:
                logger.warning(f"无法设置文件权限: {e}")
            
            logger.info(f"文件安全存储成功: {original_filename} -> {final_path}")
            return True, f"文件存储成功: {secure_filename}", str(final_path)
            
        except Exception as e:
            logger.error(f"文件存储失败: {e}")
            # 清理可能的临时文件
            if 'quarantine_path' in locals():
                self._cleanup_file(quarantine_path)
            return False, f"文件存储失败: {e}", None
    
    def _cleanup_file(self, file_path: Path):
        """安全删除文件"""
        try:
            if file_path.exists():
                file_path.unlink()
                logger.info(f"清理文件: {file_path}")
        except Exception as e:
            logger.warning(f"清理文件失败: {e}")
    
    def get_file_info(self, file_path: str) -> dict:
        """
        获取文件信息
        
        Args:
            file_path: 文件路径
            
        Returns:
            文件信息字典
        """
        try:
            path = Path(file_path)
            stat = path.stat()
            
            return {
                'filename': path.name,
                'size': stat.st_size,
                'size_mb': stat.st_size / (1024 * 1024),
                'created_time': stat.st_ctime,
                'modified_time': stat.st_mtime,
                'extension': path.suffix,
                'exists': path.exists(),
                'is_file': path.is_file(),
            }
        except Exception as e:
            logger.error(f"获取文件信息失败: {e}")
            return {'error': str(e)}
    
    def cleanup_old_files(self, max_age_hours: int = 24):
        """
        清理过期文件
        
        Args:
            max_age_hours: 文件最大保留时间（小时）
        """
        current_time = time.time()
        cutoff_time = current_time - (max_age_hours * 3600)
        
        directories_to_clean = [self.temp_dir, self.quarantine_dir]
        
        for directory in directories_to_clean:
            if not directory.exists():
                continue
                
            try:
                for file_path in directory.rglob('*'):
                    if file_path.is_file():
                        file_mtime = file_path.stat().st_mtime
                        if file_mtime < cutoff_time:
                            self._cleanup_file(file_path)
                            logger.info(f"清理过期文件: {file_path}")
                            
            except Exception as e:
                logger.error(f"清理目录失败 {directory}: {e}")
    
    def get_storage_stats(self) -> dict:
        """获取存储统计信息"""
        try:
            stats = {}
            
            for name, directory in [
                ('upload', self.upload_dir),
                ('temp', self.temp_dir),
                ('quarantine', self.quarantine_dir)
            ]:
                if directory.exists():
                    files = list(directory.rglob('*'))
                    file_count = sum(1 for f in files if f.is_file())
                    total_size = sum(f.stat().st_size for f in files if f.is_file())
                    
                    stats[name] = {
                        'file_count': file_count,
                        'total_size': total_size,
                        'total_size_mb': total_size / (1024 * 1024),
                        'directory': str(directory)
                    }
                else:
                    stats[name] = {
                        'file_count': 0,
                        'total_size': 0,
                        'total_size_mb': 0,
                        'directory': str(directory)
                    }
            
            return stats
            
        except Exception as e:
            logger.error(f"获取存储统计失败: {e}")
            return {'error': str(e)}


# 全局安全存储管理器实例
secure_storage = SecureFileStorage()
