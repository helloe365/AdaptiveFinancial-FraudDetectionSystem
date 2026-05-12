"""
结果查看路由
处理检测结果的展示和下载
"""

from flask import Blueprint, render_template, send_file, abort, jsonify, g, flash, redirect, url_for
import yaml
import os
import tempfile
from datetime import datetime

# 导入服务模块
from ..services.file_manager import FileManager
from ..services.task_manager import TaskManager
from ..services.detection_service import DetectionService

results_bp = Blueprint('results', __name__, url_prefix='/results')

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

@results_bp.route('/tasks')
def task_list():
    """任务列表页面"""
    try:
        services = get_services()
        task_manager = services['task_manager']

        # 清理过期任务
        task_manager.cleanup_old_tasks()

        # 获取任务列表
        tasks = task_manager.list_tasks(limit=50)

        # 格式化任务数据
        formatted_tasks = []
        for task in tasks:
            formatted_task = {
                'id': task.task_id,
                'filename': task.filename,
                'status': task.status.value,
                'created_at': datetime.fromtimestamp(task.created_at).strftime('%Y-%m-%d %H:%M:%S'),
                'started_at': datetime.fromtimestamp(task.started_at).strftime('%Y-%m-%d %H:%M:%S') if task.started_at else None,
                'completed_at': datetime.fromtimestamp(task.completed_at).strftime('%Y-%m-%d %H:%M:%S') if task.completed_at else None,
                'target_column': task.target_column,
                'error_message': task.error_message
            }
            formatted_tasks.append(formatted_task)

        return render_template('task_list.html', tasks=formatted_tasks)

    except Exception as e:
        flash(f'获取任务列表失败: {str(e)}', 'error')
        return render_template('task_list.html', tasks=[])

@results_bp.route('/<task_id>')
def view_results(task_id):
    """查看特定任务的结果"""
    try:
        services = get_services()
        task_manager = services['task_manager']
        file_manager = services['file_manager']

        # 获取任务信息
        task = task_manager.get_task(task_id)
        if not task:
            flash('任务不存在', 'error')
            return redirect(url_for('results.task_list'))

        # 推断数据集名称
        dataset_name = file_manager._infer_dataset_name(task_id)

        # 获取结果文件
        result_files = file_manager.get_result_files(task_id, dataset_name)

        return render_template('results.html',
                             task_id=task_id,
                             task=task,
                             dataset_name=dataset_name,
                             result_files=result_files)

    except Exception as e:
        flash(f'获取任务结果失败: {str(e)}', 'error')
        return redirect(url_for('results.task_list'))

@results_bp.route('/download/<task_id>/<file_type>')
def download_file(task_id, file_type):
    """下载结果文件"""
    try:
        services = get_services()
        file_manager = services['file_manager']

        # 验证文件类型
        allowed_types = ['models', 'reports', 'data']
        if file_type not in allowed_types:
            abort(404)

        # 推断数据集名称
        dataset_name = file_manager._infer_dataset_name(task_id)
        if not dataset_name:
            abort(404)

        # 获取结果文件
        result_files = file_manager.get_result_files(task_id, dataset_name)

        if file_type not in result_files or not result_files[file_type]:
            abort(404)

        # 处理不同类型的下载
        if file_type == 'data':
            # 数据文件直接下载单个CSV文件
            files = result_files[file_type]
            if files:
                data_file = files[0]  # 应该只有一个CSV文件
                if os.path.exists(data_file):
                    return send_file(data_file,
                                   as_attachment=True,
                                   download_name=f'{task_id}_{dataset_name}.csv')
            abort(404)
        else:
            # 模型和报告文件创建ZIP包
            try:
                zip_path = file_manager.create_download_package(task_id, file_type, dataset_name)
                return send_file(zip_path,
                               as_attachment=True,
                               download_name=f'{task_id}_{file_type}.zip',
                               mimetype='application/zip')
            except Exception as e:
                print(f"创建下载包失败: {e}")
                abort(500)

    except Exception as e:
        print(f"下载文件失败: {e}")
        abort(500)

@results_bp.route('/api/<task_id>/summary')
def api_task_summary(task_id):
    """获取任务结果摘要API"""
    try:
        services = get_services()
        task_manager = services['task_manager']
        file_manager = services['file_manager']

        # 获取任务信息
        task = task_manager.get_task(task_id)
        if not task:
            return jsonify({'error': '任务不存在'}), 404

        # 推断数据集名称
        dataset_name = file_manager._infer_dataset_name(task_id)

        # 获取结果文件
        result_files = file_manager.get_result_files(task_id, dataset_name)

        # 构建响应数据
        summary = {
            'task_id': task_id,
            'status': task.status.value,
            'filename': task.filename,
            'dataset_name': dataset_name,
            'created_at': task.created_at,
            'completed_at': task.completed_at,
            'files': {
                'models': len(result_files.get('models', [])),
                'reports': len(result_files.get('reports', [])),
                'data': len(result_files.get('data', []))
            }
        }

        # 如果任务完成，获取性能指标
        if task.status.value == 'completed' and dataset_name:
            metrics = file_manager.get_performance_metrics(task_id, dataset_name)
            if 'error' not in metrics:
                summary['performance_metrics'] = metrics

        # 如果任务失败，包含错误信息
        if task.error_message:
            summary['error_message'] = task.error_message

        return jsonify(summary)

    except Exception as e:
        return jsonify({'error': f'获取任务摘要失败: {str(e)}'}), 500

@results_bp.route('/api/<task_id>/metrics')
def api_task_metrics(task_id):
    """获取任务性能指标API"""
    try:
        services = get_services()
        task_manager = services['task_manager']
        file_manager = services['file_manager']

        # 获取任务信息
        task = task_manager.get_task(task_id)
        if not task:
            return jsonify({'error': '任务不存在'}), 404

        # 推断数据集名称
        dataset_name = file_manager._infer_dataset_name(task_id)
        if not dataset_name:
            return jsonify({'error': '无法找到数据集名称'}), 404

        # 获取性能指标
        metrics = file_manager.get_performance_metrics(task_id, dataset_name)

        if 'error' in metrics:
            return jsonify(metrics), 404

        return jsonify({
            'task_id': task_id,
            'dataset_name': dataset_name,
            'metrics': metrics
        })

    except Exception as e:
        return jsonify({'error': f'获取性能指标失败: {str(e)}'}), 500
