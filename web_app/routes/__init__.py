"""
路由模块
定义Flask应用的所有路由
"""

from .main import main_bp
from .upload import upload_bp
from .detection import detection_bp
from .results import results_bp

def register_blueprints(app):
    """注册所有蓝图"""
    app.register_blueprint(main_bp)
    app.register_blueprint(upload_bp)
    app.register_blueprint(detection_bp)
    app.register_blueprint(results_bp)
