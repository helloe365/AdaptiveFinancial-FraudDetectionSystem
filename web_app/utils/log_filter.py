"""
日志安全过滤器
过滤日志中的敏感信息
"""

import re
import logging
from typing import List, Pattern

class SensitiveDataFilter(logging.Filter):
    """敏感数据过滤器"""
    
    def __init__(self):
        super().__init__()
        # 定义敏感信息的正则表达式模式
        self.sensitive_patterns: List[Pattern] = [
            # 文件路径（保留文件名，隐藏完整路径）
            re.compile(r'[A-Za-z]:\\[^\\]+\\[^\\]+\\([^\\]+)'),
            # 可能的密钥或令牌
            re.compile(r'(key|token|password|secret)["\']?\s*[:=]\s*["\']?([^"\'\s,}]+)', re.IGNORECASE),
            # IP地址（保留本地地址）
            re.compile(r'(?<!127\.0\.0\.1)(?<!localhost)\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b'),
        ]
    
    def filter(self, record):
        """过滤日志记录中的敏感信息"""
        if hasattr(record, 'msg') and isinstance(record.msg, str):
            # 过滤消息内容
            record.msg = self._filter_sensitive_data(record.msg)
        
        # 过滤参数
        if hasattr(record, 'args') and record.args:
            filtered_args = []
            for arg in record.args:
                if isinstance(arg, str):
                    filtered_args.append(self._filter_sensitive_data(arg))
                else:
                    filtered_args.append(arg)
            record.args = tuple(filtered_args)
        
        return True
    
    def _filter_sensitive_data(self, text: str) -> str:
        """过滤文本中的敏感数据"""
        filtered_text = text
        
        # 应用所有过滤模式
        for pattern in self.sensitive_patterns:
            if pattern.groups > 0:
                # 有捕获组的模式，保留部分信息
                filtered_text = pattern.sub(self._replace_with_mask, filtered_text)
            else:
                # 无捕获组的模式，完全替换
                filtered_text = pattern.sub('[FILTERED]', filtered_text)
        
        return filtered_text
    
    def _replace_with_mask(self, match) -> str:
        """替换匹配的敏感信息"""
        groups = match.groups()
        if len(groups) >= 2:
            # 保留键名，隐藏值
            return f"{groups[0]}=***"
        elif len(groups) == 1:
            # 保留文件名等
            return f".../{groups[0]}"
        else:
            return "[FILTERED]"

def setup_secure_logging(logger: logging.Logger):
    """为日志记录器设置安全过滤"""
    sensitive_filter = SensitiveDataFilter()
    
    # 为所有处理器添加过滤器
    for handler in logger.handlers:
        handler.addFilter(sensitive_filter)
    
    return logger
