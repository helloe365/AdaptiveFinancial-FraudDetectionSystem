#!/usr/bin/env python3
"""
Flask Web应用主入口
自适应金融诈骗检测系统Web界面
"""

import os
import sys
import yaml
from flask import Flask
from flask_cors import CORS
import secrets

# 添加项目路径
sys.path.append('.')
sys.path.append('./adaptive_fraud_detection')

# 导入Web应用模块
from web_app.routes import register_blueprints
from web_app.utils import setup_error_handlers

def create_app(config_path='config/system_config.yaml'):
    """创建Flask应用实例"""
    app = Flask(__name__, 
                template_folder='web_app/templates',
                static_folder='web_app/static')
    
    # 加载配置
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
            web_config = config.get('web_app', {})
            flask_config = web_config.get('flask', {})
            
            # 设置Flask配置
            app.config['SECRET_KEY'] = flask_config.get('secret_key', 'fallback-key-should-not-be-used')
            app.config['MAX_CONTENT_LENGTH'] = None  # 不限制文件大小
            app.config['UPLOAD_FOLDER'] = web_config.get('upload', {}).get('upload_dir', 'uploads')
            app.config['TEMP_FOLDER'] = web_config.get('upload', {}).get('temp_dir', 'temp')

            # 会话安全配置
            app.config['SESSION_COOKIE_SECURE'] = False  # 开发环境HTTP，生产环境HTTPS应设为True
            app.config['SESSION_COOKIE_HTTPONLY'] = True  # 防止XSS攻击访问Cookie
            app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'  # CSRF保护
            app.config['PERMANENT_SESSION_LIFETIME'] = 3600  # 1小时会话超时
    else:
        # 默认配置（应避免在生产环境中使用）
        app.config['SECRET_KEY'] = 'AFD2024_DefaultKey_NotForProduction_ChangeInDeployment'
        app.config['MAX_CONTENT_LENGTH'] = None
        app.config['UPLOAD_FOLDER'] = 'uploads'
        app.config['TEMP_FOLDER'] = 'temp'

        # 默认会话安全配置
        app.config['SESSION_COOKIE_SECURE'] = False
        app.config['SESSION_COOKIE_HTTPONLY'] = True
        app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
        app.config['PERMANENT_SESSION_LIFETIME'] = 3600
    
    # 启用CORS
    CORS(app)
    
    # 确保上传目录存在
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['TEMP_FOLDER'], exist_ok=True)
    os.makedirs(os.path.join(app.config['TEMP_FOLDER'], 'tasks'), exist_ok=True)
    
    # 注册蓝图
    register_blueprints(app)

    # 设置错误处理器
    setup_error_handlers(app)

    # 添加模板过滤器
    @app.template_filter('timestamp_to_datetime')
    def timestamp_to_datetime(timestamp):
        """将时间戳转换为可读的日期时间格式"""
        if timestamp:
            from datetime import datetime
            return datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')
        return '未知'

    @app.template_filter('file_size')
    def format_file_size(size_bytes):
        """格式化文件大小"""
        if size_bytes == 0:
            return "0 B"
        size_names = ["B", "KB", "MB", "GB"]
        import math
        i = int(math.floor(math.log(size_bytes, 1024)))
        p = math.pow(1024, i)
        s = round(size_bytes / p, 2)
        return f"{s} {size_names[i]}"

    return app

def main():
    """主函数"""
    # 加载配置
    config_path = 'config/system_config.yaml'
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
            web_config = config.get('web_app', {})
            flask_config = web_config.get('flask', {})
            
            host = flask_config.get('host', '127.0.0.1')
            port = flask_config.get('port', 5000)
            debug = flask_config.get('debug', True)
    else:
        host = '127.0.0.1'
        port = 5000
        debug = True
    
    # 创建应用
    app = create_app(config_path)
    
    print(f"[STARTUP] 启动自适应金融诈骗检测系统Web界面")
    print(f"[ACCESS] 访问地址: http://{host}:{port}")
    print(f"[DEBUG] 调试模式: {'开启' if debug else '关闭'}")
    
    # 运行应用
    app.run(host=host, port=port, debug=debug)

if __name__ == '__main__':
    main()
