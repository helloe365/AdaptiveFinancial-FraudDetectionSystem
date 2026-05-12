"""
输入验证模块
实现表单输入的验证、清理和XSS防护
"""

import re
import html
from typing import Dict, Tuple, Any
import logging

# 尝试导入bleach，如果没有则使用基础HTML转义
try:
    import bleach
    HAS_BLEACH = True
except ImportError:
    HAS_BLEACH = False

logger = logging.getLogger(__name__)

class InputValidationError(Exception):
    """输入验证异常"""
    pass

class InputValidator:
    """输入验证器"""
    
    # 危险的HTML标签
    DANGEROUS_TAGS = {
        'script', 'iframe', 'object', 'embed', 'form', 'input', 'button',
        'textarea', 'select', 'option', 'link', 'meta', 'style', 'base'
    }
    
    # 危险的HTML属性
    DANGEROUS_ATTRS = {
        'onclick', 'onload', 'onerror', 'onmouseover', 'onfocus', 'onblur',
        'onchange', 'onsubmit', 'onreset', 'onselect', 'onunload', 'onbeforeunload',
        'javascript:', 'vbscript:', 'data:', 'about:'
    }
    
    # 允许的HTML标签（用于富文本）
    ALLOWED_TAGS = {
        'p', 'br', 'strong', 'em', 'u', 'i', 'b', 'span', 'div',
        'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'ul', 'ol', 'li'
    }
    
    # 允许的HTML属性
    ALLOWED_ATTRS = {
        'class', 'id', 'title', 'style'
    }
    
    def __init__(self):
        """初始化输入验证器"""
        self.patterns = self._load_validation_patterns()
    
    def _load_validation_patterns(self) -> Dict[str, str]:
        """加载验证模式"""
        return {
            'email': r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
            'phone': r'^1[3-9]\d{9}$',
            'username': r'^[a-zA-Z0-9_]{3,20}$',
            'filename': r'^[a-zA-Z0-9._-]{1,100}$',
            'column_name': r'^[a-zA-Z0-9_]{1,50}$',
            'safe_string': r'^[a-zA-Z0-9\s._-]{1,200}$',
            'number': r'^\d+$',
            'float': r'^\d+\.?\d*$',
        }
    
    def sanitize_html(self, text: str, allow_tags: bool = False) -> str:
        """
        清理HTML内容，防止XSS攻击
        
        Args:
            text: 输入文本
            allow_tags: 是否允许安全的HTML标签
            
        Returns:
            清理后的安全文本
        """
        if not text:
            return ""
        
        if allow_tags and HAS_BLEACH:
            # 使用bleach库清理HTML，只保留安全标签
            clean_text = bleach.clean(
                text,
                tags=self.ALLOWED_TAGS,
                attributes=self.ALLOWED_ATTRS,
                strip=True
            )
        elif allow_tags:
            # 没有bleach库时，简单移除危险标签
            clean_text = self._simple_html_clean(text)
        else:
            # 完全转义HTML
            clean_text = html.escape(text, quote=True)
        
        return clean_text

    def _simple_html_clean(self, text: str) -> str:
        """
        简单的HTML清理（当没有bleach库时使用）

        Args:
            text: 输入文本

        Returns:
            清理后的文本
        """
        # 移除危险标签
        for tag in self.DANGEROUS_TAGS:
            pattern = f'<{tag}[^>]*>.*?</{tag}>'
            text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.DOTALL)
            pattern = f'<{tag}[^>]*/?>'
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)

        # 移除危险属性
        for attr in self.DANGEROUS_ATTRS:
            pattern = f'{attr}\\s*=\\s*["\'][^"\']*["\']'
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)

        return text
    
    def validate_string_length(self, text: str, min_length: int = 0, max_length: int = 1000) -> Tuple[bool, str]:
        """
        验证字符串长度
        
        Args:
            text: 输入文本
            min_length: 最小长度
            max_length: 最大长度
            
        Returns:
            (is_valid, error_message)
        """
        if not isinstance(text, str):
            return False, "输入必须是字符串"
        
        length = len(text)
        
        if length < min_length:
            return False, f"输入长度不能少于{min_length}个字符"
        
        if length > max_length:
            return False, f"输入长度不能超过{max_length}个字符"
        
        return True, "长度验证通过"
    
    def validate_pattern(self, text: str, pattern_name: str) -> Tuple[bool, str]:
        """
        使用预定义模式验证输入
        
        Args:
            text: 输入文本
            pattern_name: 模式名称
            
        Returns:
            (is_valid, error_message)
        """
        if pattern_name not in self.patterns:
            return False, f"未知的验证模式: {pattern_name}"
        
        pattern = self.patterns[pattern_name]
        
        if re.match(pattern, text):
            return True, "模式验证通过"
        else:
            return False, f"输入格式不正确（{pattern_name}）"
    
    def validate_no_dangerous_content(self, text: str) -> Tuple[bool, str]:
        """
        检查是否包含危险内容
        
        Args:
            text: 输入文本
            
        Returns:
            (is_valid, error_message)
        """
        if not text:
            return True, "内容安全"
        
        text_lower = text.lower()
        
        # 检查危险的脚本模式
        dangerous_patterns = [
            r'<script[^>]*>',
            r'javascript:',
            r'vbscript:',
            r'on\w+\s*=',
            r'<iframe[^>]*>',
            r'<object[^>]*>',
            r'<embed[^>]*>',
            r'eval\s*\(',
            r'document\.',
            r'window\.',
            r'alert\s*\(',
            r'confirm\s*\(',
            r'prompt\s*\(',
        ]
        
        for pattern in dangerous_patterns:
            if re.search(pattern, text_lower):
                return False, f"检测到危险内容: {pattern}"
        
        # 检查SQL注入模式
        sql_patterns = [
            r'union\s+select',
            r'drop\s+table',
            r'delete\s+from',
            r'insert\s+into',
            r'update\s+set',
            r'--\s*$',
            r'/\*.*\*/',
            r';\s*--',
        ]
        
        for pattern in sql_patterns:
            if re.search(pattern, text_lower):
                return False, f"检测到SQL注入尝试: {pattern}"
        
        return True, "内容安全"
    
    def sanitize_input(self, text: str, max_length: int = 1000) -> str:
        """
        清理输入文本
        
        Args:
            text: 输入文本
            max_length: 最大长度
            
        Returns:
            清理后的文本
        """
        if not text:
            return ""
        
        # 1. 移除控制字符
        text = ''.join(char for char in text if ord(char) >= 32 or char in '\n\r\t')
        
        # 2. 限制长度
        if len(text) > max_length:
            text = text[:max_length]
        
        # 3. HTML转义
        text = html.escape(text, quote=True)
        
        # 4. 移除多余的空白字符
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def validate_form_field(self, field_name: str, value: Any, rules: Dict) -> Tuple[bool, str, Any]:
        """
        验证表单字段
        
        Args:
            field_name: 字段名称
            value: 字段值
            rules: 验证规则
            
        Returns:
            (is_valid, error_message, cleaned_value)
        """
        try:
            # 转换为字符串
            if value is None:
                str_value = ""
            else:
                str_value = str(value).strip()
            
            # 1. 必填验证
            if rules.get('required', False) and not str_value:
                return False, f"{field_name}是必填字段", None
            
            # 如果字段为空且非必填，直接返回
            if not str_value and not rules.get('required', False):
                return True, "验证通过", ""
            
            # 2. 长度验证
            min_length = rules.get('min_length', 0)
            max_length = rules.get('max_length', 1000)
            is_valid, message = self.validate_string_length(str_value, min_length, max_length)
            if not is_valid:
                return False, f"{field_name}: {message}", None
            
            # 3. 模式验证
            if 'pattern' in rules:
                is_valid, message = self.validate_pattern(str_value, rules['pattern'])
                if not is_valid:
                    return False, f"{field_name}: {message}", None
            
            # 4. 危险内容检查
            if rules.get('check_dangerous', True):
                is_valid, message = self.validate_no_dangerous_content(str_value)
                if not is_valid:
                    return False, f"{field_name}: {message}", None
            
            # 5. 清理输入
            if rules.get('sanitize', True):
                cleaned_value = self.sanitize_input(str_value, max_length)
            else:
                cleaned_value = str_value
            
            return True, "验证通过", cleaned_value
            
        except Exception as e:
            logger.error(f"字段验证失败 {field_name}: {e}")
            return False, f"{field_name}: 验证过程出错", None
    
    def validate_form(self, form_data: Dict, validation_rules: Dict) -> Tuple[bool, Dict, Dict]:
        """
        验证整个表单
        
        Args:
            form_data: 表单数据
            validation_rules: 验证规则
            
        Returns:
            (is_valid, errors, cleaned_data)
        """
        errors = {}
        cleaned_data = {}
        
        # 验证每个字段
        for field_name, rules in validation_rules.items():
            value = form_data.get(field_name)
            is_valid, error_message, cleaned_value = self.validate_form_field(field_name, value, rules)
            
            if not is_valid:
                errors[field_name] = error_message
            else:
                cleaned_data[field_name] = cleaned_value
        
        # 检查是否有未定义的字段
        for field_name in form_data:
            if field_name not in validation_rules:
                logger.warning(f"未定义的表单字段: {field_name}")
        
        is_form_valid = len(errors) == 0
        
        return is_form_valid, errors, cleaned_data


# 预定义的验证规则
UPLOAD_FORM_RULES = {
    'filename': {
        'required': True,
        'min_length': 1,
        'max_length': 100,
        'pattern': 'filename',
        'sanitize': True,
        'check_dangerous': True
    },
    'target_column': {
        'required': True,
        'min_length': 1,
        'max_length': 50,
        'pattern': 'column_name',
        'sanitize': True,
        'check_dangerous': True
    },
    'description': {
        'required': False,
        'min_length': 0,
        'max_length': 500,
        'sanitize': True,
        'check_dangerous': True
    }
}

LOGIN_FORM_RULES = {
    'username': {
        'required': True,
        'min_length': 3,
        'max_length': 20,
        'pattern': 'username',
        'sanitize': True,
        'check_dangerous': True
    },
    'password': {
        'required': True,
        'min_length': 6,
        'max_length': 100,
        'sanitize': False,  # 密码不清理，保持原样
        'check_dangerous': False  # 密码不检查危险内容
    }
}

# 全局输入验证器实例
input_validator = InputValidator()
