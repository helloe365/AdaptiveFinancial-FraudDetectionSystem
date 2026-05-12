"""
输出编码保护模块
实现HTML输出的自动转义和编码，防止XSS攻击
"""

import html
import json
import urllib.parse
import re
from typing import Any, Dict, Optional
import logging

logger = logging.getLogger(__name__)

class OutputEncoder:
    """输出编码器"""
    
    def __init__(self):
        """初始化输出编码器"""
        pass
    
    def html_escape(self, text: Any) -> str:
        """
        HTML转义
        
        Args:
            text: 要转义的文本
            
        Returns:
            转义后的HTML安全文本
        """
        if text is None:
            return ""
        
        text_str = str(text)
        return html.escape(text_str, quote=True)
    
    def html_attribute_escape(self, text: Any) -> str:
        """
        HTML属性转义
        
        Args:
            text: 要转义的文本
            
        Returns:
            转义后的属性安全文本
        """
        if text is None:
            return ""
        
        text_str = str(text)
        
        # HTML属性需要额外转义单引号
        escaped = html.escape(text_str, quote=True)
        escaped = escaped.replace("'", "&#x27;")
        
        return escaped
    
    def javascript_escape(self, text: Any) -> str:
        """
        JavaScript字符串转义
        
        Args:
            text: 要转义的文本
            
        Returns:
            转义后的JavaScript安全文本
        """
        if text is None:
            return ""
        
        text_str = str(text)
        
        # 使用JSON编码来安全转义JavaScript字符串
        return json.dumps(text_str)[1:-1]  # 移除外层引号
    
    def url_encode(self, text: Any) -> str:
        """
        URL编码
        
        Args:
            text: 要编码的文本
            
        Returns:
            URL编码后的文本
        """
        if text is None:
            return ""
        
        text_str = str(text)
        return urllib.parse.quote(text_str, safe='')
    
    def css_escape(self, text: Any) -> str:
        """
        CSS转义
        
        Args:
            text: 要转义的文本
            
        Returns:
            转义后的CSS安全文本
        """
        if text is None:
            return ""
        
        text_str = str(text)
        
        # CSS转义：转义特殊字符
        escaped = ""
        for char in text_str:
            if char.isalnum():
                escaped += char
            else:
                escaped += f"\\{ord(char):x} "
        
        return escaped.strip()
    
    def json_encode(self, data: Any) -> str:
        """
        JSON编码
        
        Args:
            data: 要编码的数据
            
        Returns:
            JSON编码后的字符串
        """
        try:
            return json.dumps(data, ensure_ascii=True, separators=(',', ':'))
        except (TypeError, ValueError) as e:
            logger.error(f"JSON编码失败: {e}")
            return json.dumps(str(data))
    
    def safe_format(self, template: str, **kwargs) -> str:
        """
        安全的字符串格式化
        
        Args:
            template: 模板字符串
            **kwargs: 格式化参数
            
        Returns:
            安全格式化后的字符串
        """
        # 对所有参数进行HTML转义
        safe_kwargs = {}
        for key, value in kwargs.items():
            safe_kwargs[key] = self.html_escape(value)
        
        try:
            return template.format(**safe_kwargs)
        except (KeyError, ValueError) as e:
            logger.error(f"字符串格式化失败: {e}")
            return template
    
    def sanitize_filename_for_display(self, filename: str) -> str:
        """
        清理文件名用于显示
        
        Args:
            filename: 原始文件名
            
        Returns:
            安全的显示文件名
        """
        if not filename:
            return "未知文件"
        
        # HTML转义
        safe_filename = self.html_escape(filename)
        
        # 限制显示长度
        if len(safe_filename) > 50:
            safe_filename = safe_filename[:47] + "..."
        
        return safe_filename
    
    def format_error_message(self, error: str, context: Optional[str] = None) -> str:
        """
        格式化错误消息用于安全显示
        
        Args:
            error: 错误消息
            context: 上下文信息
            
        Returns:
            安全的错误消息
        """
        safe_error = self.html_escape(error)
        
        if context:
            safe_context = self.html_escape(context)
            return f"错误: {safe_error} (上下文: {safe_context})"
        else:
            return f"错误: {safe_error}"
    
    def format_success_message(self, message: str, details: Optional[str] = None) -> str:
        """
        格式化成功消息用于安全显示
        
        Args:
            message: 成功消息
            details: 详细信息
            
        Returns:
            安全的成功消息
        """
        safe_message = self.html_escape(message)
        
        if details:
            safe_details = self.html_escape(details)
            return f"{safe_message} - {safe_details}"
        else:
            return safe_message
    
    def create_safe_link(self, url: str, text: str, title: Optional[str] = None) -> str:
        """
        创建安全的HTML链接
        
        Args:
            url: 链接URL
            text: 链接文本
            title: 链接标题（可选）
            
        Returns:
            安全的HTML链接
        """
        # 验证URL安全性
        if not self._is_safe_url(url):
            logger.warning(f"不安全的URL: {url}")
            return self.html_escape(text)
        
        safe_url = self.html_attribute_escape(url)
        safe_text = self.html_escape(text)
        
        if title:
            safe_title = self.html_attribute_escape(title)
            return f'<a href="{safe_url}" title="{safe_title}">{safe_text}</a>'
        else:
            return f'<a href="{safe_url}">{safe_text}</a>'
    
    def _is_safe_url(self, url: str) -> bool:
        """
        检查URL是否安全
        
        Args:
            url: 要检查的URL
            
        Returns:
            是否安全
        """
        if not url:
            return False
        
        url_lower = url.lower().strip()
        
        # 检查危险协议
        dangerous_protocols = [
            'javascript:', 'vbscript:', 'data:', 'about:',
            'file:', 'ftp:', 'jar:', 'mailto:'
        ]
        
        for protocol in dangerous_protocols:
            if url_lower.startswith(protocol):
                return False
        
        # 只允许HTTP、HTTPS和相对URL
        if url_lower.startswith(('http://', 'https://', '/', './', '../')):
            return True
        
        # 相对路径（不以协议开头）
        if '://' not in url_lower:
            return True
        
        return False
    
    def create_pagination_links(self, current_page: int, total_pages: int, base_url: str) -> str:
        """
        创建安全的分页链接
        
        Args:
            current_page: 当前页码
            total_pages: 总页数
            base_url: 基础URL
            
        Returns:
            安全的分页HTML
        """
        if total_pages <= 1:
            return ""
        
        links = []
        
        # 上一页
        if current_page > 1:
            prev_url = f"{base_url}?page={current_page - 1}"
            links.append(self.create_safe_link(prev_url, "上一页"))
        
        # 页码链接
        start_page = max(1, current_page - 2)
        end_page = min(total_pages, current_page + 2)
        
        for page in range(start_page, end_page + 1):
            page_url = f"{base_url}?page={page}"
            if page == current_page:
                links.append(f'<span class="current-page">{page}</span>')
            else:
                links.append(self.create_safe_link(page_url, str(page)))
        
        # 下一页
        if current_page < total_pages:
            next_url = f"{base_url}?page={current_page + 1}"
            links.append(self.create_safe_link(next_url, "下一页"))
        
        return ' | '.join(links)


# Flask模板过滤器
def create_template_filters(app):
    """
    为Flask应用创建安全的模板过滤器
    
    Args:
        app: Flask应用实例
    """
    encoder = OutputEncoder()
    
    @app.template_filter('safe_html')
    def safe_html_filter(text):
        """HTML转义过滤器"""
        return encoder.html_escape(text)
    
    @app.template_filter('safe_attr')
    def safe_attr_filter(text):
        """HTML属性转义过滤器"""
        return encoder.html_attribute_escape(text)
    
    @app.template_filter('safe_js')
    def safe_js_filter(text):
        """JavaScript转义过滤器"""
        return encoder.javascript_escape(text)
    
    @app.template_filter('safe_url')
    def safe_url_filter(text):
        """URL编码过滤器"""
        return encoder.url_encode(text)
    
    @app.template_filter('safe_json')
    def safe_json_filter(data):
        """JSON编码过滤器"""
        return encoder.json_encode(data)
    
    @app.template_filter('safe_filename')
    def safe_filename_filter(filename):
        """安全文件名过滤器"""
        return encoder.sanitize_filename_for_display(filename)


# 全局输出编码器实例
output_encoder = OutputEncoder()
