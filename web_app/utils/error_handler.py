"""
全局错误处理器
提供统一的错误处理和用户友好的错误消息
"""

import logging
import traceback
from typing import Dict, Optional, Tuple
from flask import request, jsonify, render_template

class ErrorHandler:
    """错误处理器"""
    
    # 安全的错误消息映射（不泄露系统信息）
    ERROR_MESSAGES = {
        'FileNotFoundError': '文件不存在或无法访问',
        'PermissionError': '文件访问权限不足',
        'MemoryError': '内存不足，请尝试使用较小的数据集',
        'ValueError': '输入数据格式不正确',
        'KeyError': '数据字段缺失或不匹配',
        'ImportError': '系统模块加载失败',
        'ConnectionError': '连接失败，请检查网络',
        'TimeoutError': '操作超时，请稍后重试',
        'OSError': '系统资源不足或操作失败',
        'UnicodeDecodeError': '文件编码格式不支持',
        'pandas.errors.EmptyDataError': '文件内容为空',
        'pandas.errors.ParserError': '文件格式解析失败'
    }
    
    @staticmethod
    def get_user_friendly_message(error: Exception) -> str:
        """获取用户友好的错误消息"""
        error_type = type(error).__name__
        
        # 检查是否有预定义的错误消息
        if error_type in ErrorHandler.ERROR_MESSAGES:
            base_message = ErrorHandler.ERROR_MESSAGES[error_type]

            # 安全处理特定错误类型（不泄露敏感信息）
            if error_type == 'FileNotFoundError':
                return base_message  # 不显示文件路径
            elif error_type == 'ValueError':
                # 检查是否为列相关错误，但不显示具体列名
                if 'column' in str(error).lower():
                    return "数据列名不正确，请检查目标列设置"
                return base_message
            elif error_type == 'KeyError':
                return "数据字段不存在，请检查字段名称"
            elif error_type == 'PermissionError':
                return base_message  # 不显示具体路径
            elif error_type == 'OSError':
                return base_message  # 不显示系统详细信息
            else:
                return base_message
        
        # 对于未知错误，返回安全的通用消息（不泄露错误详情）
        return "系统处理出现问题，请稍后重试或联系管理员"
    
    @staticmethod
    def log_error(error: Exception, context: Dict = None, logger: logging.Logger = None):
        """记录错误信息"""
        if logger is None:
            logger = logging.getLogger(__name__)
        
        # 记录基本错误信息（安全处理）
        error_type = type(error).__name__
        error_message = ErrorHandler._sanitize_error_message(str(error))

        logger.error(f"错误类型: {error_type}")
        logger.error(f"错误消息: {error_message}")

        # 记录过滤后的上下文信息
        if context:
            safe_context = ErrorHandler._sanitize_context(context)
            logger.error(f"上下文信息: {safe_context}")

        # 记录安全的请求信息（如果在Flask上下文中）
        try:
            if request:
                # 只记录必要的请求信息，不记录完整URL避免参数泄露
                logger.error(f"请求路径: {request.path}")
                logger.error(f"请求方法: {request.method}")
                # 不记录User-Agent等可能包含敏感信息的头部
        except:
            pass  # 不在Flask上下文中

        # 记录时间戳而不是完整堆栈跟踪（避免路径泄露）
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.error(f"错误发生时间: {timestamp}")

    @staticmethod
    def _sanitize_error_message(message: str) -> str:
        """清理错误消息中的敏感信息"""
        import re
        # 移除Windows路径
        message = re.sub(r'[A-Za-z]:\\[^\\]+\\[^\\]+\\([^\\]+)', r'...\\\\1', message)
        # 移除Unix路径
        message = re.sub(r'/[^/\s]+/[^/\s]+/([^/\s]+)', r'.../\\1', message)
        # 限制消息长度
        if len(message) > 200:
            message = message[:200] + "..."
        return message

    @staticmethod
    def _sanitize_context(context: Dict) -> Dict:
        """清理上下文信息中的敏感数据"""
        safe_context = {}
        for key, value in context.items():
            if key.lower() in ['file_path', 'path', 'filename']:
                # 只保留文件名，不保留路径
                import os
                safe_context[key] = os.path.basename(str(value)) if value else 'unknown'
            elif key.lower() in ['task_id', 'operation']:
                safe_context[key] = str(value)
            else:
                # 其他信息进行长度限制
                str_value = str(value)
                safe_context[key] = str_value[:50] + "..." if len(str_value) > 50 else str_value
        return safe_context
    
    @staticmethod
    def handle_api_error(error: Exception, context: Dict = None) -> Tuple[Dict, int]:
        """处理API错误，返回JSON响应"""
        # 记录错误
        ErrorHandler.log_error(error, context)
        
        # 获取用户友好的错误消息
        user_message = ErrorHandler.get_user_friendly_message(error)
        
        # 确定HTTP状态码
        status_code = ErrorHandler.get_http_status_code(error)
        
        # 构建响应
        response = {
            'success': False,
            'error': user_message,
            'error_type': type(error).__name__
        }
        
        # 在开发模式下添加详细信息
        if logging.getLogger().level <= logging.DEBUG:
            response['debug_info'] = {
                'original_error': str(error),
                'traceback': traceback.format_exc()
            }
        
        return response, status_code
    
    @staticmethod
    def handle_web_error(error: Exception, context: Dict = None) -> str:
        """处理Web页面错误，返回错误页面"""
        # 记录错误
        ErrorHandler.log_error(error, context)
        
        # 获取用户友好的错误消息
        user_message = ErrorHandler.get_user_friendly_message(error)
        
        # 确定HTTP状态码
        status_code = ErrorHandler.get_http_status_code(error)
        
        # 渲染错误页面
        return render_template('error.html', 
                             error_code=status_code,
                             error_message=user_message)
    
    @staticmethod
    def get_http_status_code(error: Exception) -> int:
        """根据错误类型确定HTTP状态码"""
        error_type = type(error).__name__
        
        status_map = {
            'FileNotFoundError': 404,
            'PermissionError': 403,
            'ValueError': 400,
            'KeyError': 400,
            'TimeoutError': 408,
            'ConnectionError': 503,
            'MemoryError': 507,
            'ImportError': 500,
            'OSError': 500
        }
        
        return status_map.get(error_type, 500)
    
    @staticmethod
    def create_error_context(task_id: str = None, file_path: str = None, 
                           operation: str = None, **kwargs) -> Dict:
        """创建错误上下文信息"""
        context = {}
        
        if task_id:
            context['task_id'] = task_id
        if file_path:
            context['file_path'] = file_path
        if operation:
            context['operation'] = operation
        
        # 添加其他上下文信息
        context.update(kwargs)
        
        return context

class TaskErrorHandler:
    """任务专用错误处理器"""
    
    @staticmethod
    def handle_task_error(task_manager, task_id: str, error: Exception, 
                         operation: str = None, logger: logging.Logger = None):
        """处理任务执行中的错误"""
        # 创建上下文
        context = ErrorHandler.create_error_context(
            task_id=task_id,
            operation=operation
        )
        
        # 记录错误
        ErrorHandler.log_error(error, context, logger)
        
        # 获取用户友好的错误消息
        user_message = ErrorHandler.get_user_friendly_message(error)
        
        # 更新任务状态
        from ..models.task_models import TaskStatus
        task_manager.update_task_status(task_id, TaskStatus.FAILED, user_message)
        
        # 更新进度信息
        task_manager.update_progress(
            task_id, -1, "执行失败", 
            [f"错误: {user_message}", "任务已终止"]
        )
        
        return user_message

def setup_error_handlers(app):
    """为Flask应用设置错误处理器"""
    
    @app.errorhandler(404)
    def not_found_error(error):
        if request.path.startswith('/api/'):
            return jsonify({
                'success': False,
                'error': '请求的资源不存在',
                'error_type': 'NotFound'
            }), 404
        return render_template('error.html', 
                             error_code=404, 
                             error_message='页面未找到')
    
    @app.errorhandler(500)
    def internal_error(error):
        if request.path.startswith('/api/'):
            return jsonify({
                'success': False,
                'error': '服务器内部错误',
                'error_type': 'InternalServerError'
            }), 500
        return render_template('error.html', 
                             error_code=500, 
                             error_message='服务器内部错误')
    
    @app.errorhandler(403)
    def forbidden_error(error):
        if request.path.startswith('/api/'):
            return jsonify({
                'success': False,
                'error': '访问被拒绝',
                'error_type': 'Forbidden'
            }), 403
        return render_template('error.html', 
                             error_code=403, 
                             error_message='访问被拒绝')
    
    @app.errorhandler(413)
    def request_entity_too_large(error):
        if request.path.startswith('/api/'):
            return jsonify({
                'success': False,
                'error': '上传的文件过大',
                'error_type': 'RequestEntityTooLarge'
            }), 413
        return render_template('error.html', 
                             error_code=413, 
                             error_message='上传的文件过大')
    
    return app
