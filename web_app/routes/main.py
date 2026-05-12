"""
主页路由
处理首页和基础页面的路由
"""

from flask import Blueprint, render_template, current_app
import os

main_bp = Blueprint('main', __name__)

@main_bp.route('/')
def index():
    """主页"""
    return render_template('index.html')

@main_bp.route('/about')
def about():
    """关于页面"""
    return render_template('about.html')

@main_bp.route('/health')
def health_check():
    """健康检查接口"""
    return {
        'status': 'healthy',
        'service': 'Adaptive Fraud Detection System',
        'version': '1.0.0'
    }
