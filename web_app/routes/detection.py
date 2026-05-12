"""
检测任务路由
处理检测任务的启动、进度查询和管理
"""

from flask import Blueprint, render_template, jsonify, redirect, url_for, g, flash
import yaml

# 导入服务模块
from ..services.file_manager import FileManager
from ..services.task_manager import TaskManager
from ..services.detection_service import DetectionService

detection_bp = Blueprint('detection', __name__, url_prefix='/detection')

def get_services():
    """获取服务实例"""
    if not hasattr(g, 'services'):
        # 加载配置
        config_path = 'config/system_config.yaml'
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        # 创建服务实例
        g.services = {
            'file_manager': FileManager(config),
            'task_manager': TaskManager(config),
        }
        g.services['detection_service'] = DetectionService(
            config,
            g.services['task_manager'],
            g.services['file_manager']
        )

    return g.services

@detection_bp.route('/progress/<task_id>')
def progress(task_id):
    """显示任务进度页面"""
    try:
        services = get_services()
        task_manager = services['task_manager']

        # 检查任务是否存在
        task = task_manager.get_task(task_id)
        if not task:
            flash('任务不存在', 'error')
            return redirect(url_for('main.index'))

        return render_template('progress.html', task_id=task_id, task=task)

    except Exception as e:
        flash(f'获取任务信息失败: {str(e)}', 'error')
        return redirect(url_for('main.index'))

@detection_bp.route('/api/progress/<task_id>')
def api_progress(task_id):
    """获取任务进度API"""
    try:
        services = get_services()
        detection_service = services['detection_service']

        # 获取任务状态
        status_data = detection_service.get_task_status(task_id)

        if not status_data:
            return jsonify({
                'error': '任务不存在',
                'task_id': task_id
            }), 404

        return jsonify(status_data)

    except Exception as e:
        return jsonify({
            'error': f'获取进度失败: {str(e)}',
            'task_id': task_id
        }), 500

@detection_bp.route('/cancel/<task_id>', methods=['POST'])
def cancel_task(task_id):
    """取消检测任务"""
    try:
        services = get_services()
        detection_service = services['detection_service']

        success = detection_service.cancel_task(task_id)

        if success:
            return jsonify({
                'success': True,
                'message': '任务已取消'
            })
        else:
            return jsonify({
                'success': False,
                'message': '取消任务失败'
            }), 400

    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'取消任务失败: {str(e)}'
        }), 500
