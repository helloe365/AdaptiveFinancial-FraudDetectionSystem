"""
文件上传路由
处理文件上传和验证
"""

from flask import Blueprint, render_template, request, flash, redirect, url_for, g, jsonify
import yaml
import pandas as pd
import numpy as np
import os
import tempfile
from werkzeug.utils import secure_filename

# 导入服务模块
from ..services.file_manager import FileManager
from ..services.task_manager import TaskManager
from ..services.detection_service import DetectionService

upload_bp = Blueprint('upload', __name__, url_prefix='/upload')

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

@upload_bp.route('/')
def upload_page():
    """上传页面"""
    return render_template('upload.html')

@upload_bp.route('/debug')
def upload_debug_page():
    """调试上传页面"""
    return render_template('upload_debug.html')

@upload_bp.route('/test-ui')
def upload_test_page():
    """测试上传页面"""
    return render_template('upload_test.html')

@upload_bp.route('/simple')
def upload_simple_page():
    """简化上传页面"""
    return render_template('upload_simple.html')

@upload_bp.route('/minimal')
def upload_minimal_page():
    """最小化上传页面"""
    return render_template('upload_minimal.html')

@upload_bp.route('/demo')
def upload_demo_page():
    """演示智能列名识别功能"""
    return '''
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>智能列名识别演示</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    </head>
    <body>
        <div class="container mt-5">
            <div class="row">
                <div class="col-md-8 mx-auto">
                    <div class="card">
                        <div class="card-header bg-primary text-white">
                            <h4><i class="fas fa-robot me-2"></i>智能列名识别演示</h4>
                        </div>
                        <div class="card-body">
                            <div class="alert alert-info">
                                <h6><i class="fas fa-info-circle me-2"></i>功能说明</h6>
                                <ul class="mb-0">
                                    <li>上传文件后，系统会自动分析列名</li>
                                    <li>智能识别可能的目标列（Class, label, target等）</li>
                                    <li>支持二分类检测（0/1, True/False值）</li>
                                    <li>提供置信度评估</li>
                                </ul>
                            </div>

                            <form id="demo-form">
                                <div class="mb-3">
                                    <label for="demo-file" class="form-label">选择测试文件</label>
                                    <input type="file" class="form-control" id="demo-file" accept=".csv,.json,.xlsx,.xls">
                                </div>

                                <div class="mb-3">
                                    <label class="form-label">分析结果</label>
                                    <div id="analysis-result" class="border rounded p-3 bg-light">
                                        <em class="text-muted">请先选择文件</em>
                                    </div>
                                </div>

                                <div class="mb-3" id="column-select-container" style="display: none;">
                                    <label for="demo-target-column" class="form-label">目标列选择</label>
                                    <select class="form-select" id="demo-target-column">
                                        <option value="">请选择目标列</option>
                                    </select>
                                </div>
                            </form>

                            <div class="mt-3">
                                <a href="/upload/" class="btn btn-success">
                                    <i class="fas fa-arrow-right me-2"></i>前往完整上传页面
                                </a>
                                <a href="/" class="btn btn-outline-secondary">
                                    <i class="fas fa-home me-2"></i>返回首页
                                </a>
                            </div>
                        </div>
                    </div>

                    <div class="card mt-4">
                        <div class="card-header">
                            <h5><i class="fas fa-download me-2"></i>测试文件下载</h5>
                        </div>
                        <div class="card-body">
                            <p>您可以下载以下测试文件来体验智能识别功能：</p>
                            <div class="row">
                                <div class="col-md-6">
                                    <div class="card border-success">
                                        <div class="card-body text-center">
                                            <h6>标准数据集</h6>
                                            <p class="small text-muted">包含'Class'目标列</p>
                                            <a href="/static/test_data.csv" class="btn btn-sm btn-success" download>
                                                <i class="fas fa-download me-1"></i>下载
                                            </a>
                                        </div>
                                    </div>
                                </div>
                                <div class="col-md-6">
                                    <div class="card border-info">
                                        <div class="card-body text-center">
                                            <h6>标签数据集</h6>
                                            <p class="small text-muted">包含'label'目标列</p>
                                            <a href="/static/test_data_label.csv" class="btn btn-sm btn-info" download>
                                                <i class="fas fa-download me-1"></i>下载
                                            </a>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <script>
        document.getElementById('demo-file').addEventListener('change', function() {
            const file = this.files[0];
            if (!file) return;

            const resultDiv = document.getElementById('analysis-result');
            const selectContainer = document.getElementById('column-select-container');
            const targetSelect = document.getElementById('demo-target-column');

            resultDiv.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>正在分析...';

            const formData = new FormData();
            formData.append('file', file);

            fetch('/upload/api/analyze-columns', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.error) {
                    resultDiv.innerHTML = `<div class="text-danger"><i class="fas fa-exclamation-triangle me-2"></i>${data.error}</div>`;
                    selectContainer.style.display = 'none';
                } else {
                    const { columns, suggested_target, confidence } = data;

                    let confidenceClass = 'success';
                    let confidenceText = '高';
                    if (confidence < 0.8) {
                        confidenceClass = 'warning';
                        confidenceText = '中';
                    }
                    if (confidence < 0.6) {
                        confidenceClass = 'danger';
                        confidenceText = '低';
                    }

                    resultDiv.innerHTML = `
                        <div class="row">
                            <div class="col-md-6">
                                <strong>总列数:</strong> ${columns.length}<br>
                                <strong>建议目标列:</strong> <code>${suggested_target || '无'}</code><br>
                                <strong>置信度:</strong> <span class="badge bg-${confidenceClass}">${confidenceText} (${(confidence * 100).toFixed(0)}%)</span>
                            </div>
                            <div class="col-md-6">
                                <strong>所有列名:</strong><br>
                                <small class="text-muted">${columns.join(', ')}</small>
                            </div>
                        </div>
                    `;

                    // 更新下拉选择
                    targetSelect.innerHTML = '<option value="">请选择目标列</option>';
                    columns.forEach(col => {
                        const option = document.createElement('option');
                        option.value = col;
                        option.textContent = col;
                        if (col === suggested_target) {
                            option.selected = true;
                        }
                        targetSelect.appendChild(option);
                    });

                    selectContainer.style.display = 'block';
                }
            })
            .catch(error => {
                resultDiv.innerHTML = `<div class="text-danger"><i class="fas fa-exclamation-triangle me-2"></i>请求失败: ${error.message}</div>`;
                selectContainer.style.display = 'none';
            });
        });
        </script>
    </body>
    </html>
    '''

@upload_bp.route('/debug-form', methods=['GET', 'POST'])
def debug_form():
    """调试表单提交"""
    if request.method == 'GET':
        return '''
        <!DOCTYPE html>
        <html>
        <head>
            <title>调试表单</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <div class="container mt-5">
                <h2>调试表单提交</h2>
                <form method="POST" enctype="multipart/form-data" action="/upload/debug-form">
                    <div class="mb-3">
                        <label for="file" class="form-label">选择文件</label>
                        <input type="file" class="form-control" name="file" id="file" required accept=".csv,.json,.parquet,.xlsx,.xls">
                    </div>
                    <div class="mb-3">
                        <label for="target_column" class="form-label">目标列</label>
                        <input type="text" class="form-control" name="target_column" id="target_column" value="Class">
                    </div>
                    <button type="submit" class="btn btn-primary">提交测试</button>
                </form>
            </div>
        </body>
        </html>
        '''
    else:
        print("=== 调试表单提交 ===")
        print(f"Files: {request.files}")
        print(f"Form: {request.form}")

        file = request.files.get('file')
        if file and file.filename:
            # 模拟成功，重定向到主页
            flash('调试提交成功！', 'success')
            return redirect(url_for('main.index'))
        else:
            flash('调试提交失败：没有文件', 'error')
            return redirect(url_for('upload.debug_form'))

class ColumnAnalyzer:
    """列名分析器 - 智能识别目标列"""

    @staticmethod
    def analyze_columns(file_path):
        """
        分析文件列名，识别可能的目标列

        返回:
        {
            'columns': ['col1', 'col2', ...],  # 所有列名
            'suggested_target': 'Class',        # 建议的目标列
            'confidence': 0.9                   # 置信度
        }
        """
        try:
            # 读取文件头部数据
            df = ColumnAnalyzer._read_file_sample(file_path)

            if df is None or df.empty:
                return {'error': '无法读取文件或文件为空'}

            columns = df.columns.tolist()

            # 智能识别目标列
            suggested_target, confidence = ColumnAnalyzer._identify_target_column(df)

            return {
                'columns': columns,
                'suggested_target': suggested_target,
                'confidence': confidence,
                'total_columns': len(columns),
                'sample_rows': min(len(df), 5)
            }

        except Exception as e:
            return {'error': f'分析文件时发生错误: {str(e)}'}

    @staticmethod
    def _read_file_sample(file_path, max_rows=1000):
        """读取文件样本数据"""
        file_ext = os.path.splitext(file_path)[1].lower()

        try:
            if file_ext == '.csv':
                # 尝试不同的编码
                for encoding in ['utf-8', 'gbk', 'gb2312', 'latin1']:
                    try:
                        return pd.read_csv(file_path, nrows=max_rows, encoding=encoding)
                    except UnicodeDecodeError:
                        continue
                # 如果所有编码都失败，使用默认编码
                return pd.read_csv(file_path, nrows=max_rows)

            elif file_ext == '.json':
                return pd.read_json(file_path).head(max_rows)

            elif file_ext in ['.xlsx', '.xls']:
                return pd.read_excel(file_path, nrows=max_rows)

            elif file_ext == '.parquet':
                return pd.read_parquet(file_path).head(max_rows)

            else:
                return None

        except Exception as e:
            print(f"读取文件失败: {e}")
            return None

    @staticmethod
    def _identify_target_column(df):
        """智能识别目标列"""
        columns = df.columns.tolist()

        # 常见的目标列名称（按优先级排序）
        common_target_names = [
            'class', 'label', 'target', 'y', 'output', 'result',
            'classification', 'category', 'type', 'status', 'outcome'
        ]

        # 1. 精确匹配常见名称
        for col in columns:
            if col.lower() in common_target_names:
                return col, 0.9

        # 2. 模糊匹配（包含关键词）
        for col in columns:
            col_lower = col.lower()
            for target_name in common_target_names:
                if target_name in col_lower:
                    return col, 0.8

        # 3. 分析列的数据特征
        for col in columns:
            try:
                # 检查是否为二分类列（0/1, True/False等）
                unique_values = df[col].dropna().unique()

                if len(unique_values) == 2:
                    # 检查是否为二分类标签
                    if set(unique_values) <= {0, 1} or \
                       set(unique_values) <= {True, False} or \
                       set(unique_values) <= {'0', '1'} or \
                       set(unique_values) <= {'true', 'false'} or \
                       set(unique_values) <= {'True', 'False'}:
                        return col, 0.7

                # 检查是否为多分类标签（少量离散值）
                if len(unique_values) <= 10 and df[col].dtype in ['object', 'category']:
                    # 如果是字符串类型且值较少，可能是分类标签
                    return col, 0.6

            except Exception:
                continue

        # 4. 位置启发式：最后一列通常是目标列
        if columns:
            return columns[-1], 0.5

        return None, 0.0

@upload_bp.route('/api/analyze-columns', methods=['POST'])
def analyze_columns():
    """分析上传文件的列名API"""
    try:
        # 检查文件
        if 'file' not in request.files:
            return jsonify({'error': '没有文件'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400

        # 保存临时文件
        filename = secure_filename(file.filename)
        temp_dir = tempfile.gettempdir()
        temp_path = os.path.join(temp_dir, f"temp_analysis_{filename}")

        try:
            file.save(temp_path)

            # 分析列名
            result = ColumnAnalyzer.analyze_columns(temp_path)

            return jsonify(result)

        finally:
            # 清理临时文件
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except Exception:
                pass

    except Exception as e:
        return jsonify({'error': f'分析失败: {str(e)}'}), 500

@upload_bp.route('/test', methods=['GET', 'POST'])
def test_upload():
    """测试上传功能"""
    if request.method == 'GET':
        return '''
        <!DOCTYPE html>
        <html>
        <head><title>上传测试</title></head>
        <body>
            <h2>简单上传测试</h2>
            <form method="POST" enctype="multipart/form-data" action="/upload/test">
                <p>
                    <label>选择文件:</label><br>
                    <input type="file" name="file" required accept=".csv,.json,.parquet,.xlsx,.xls">
                </p>
                <p>
                    <label>目标列:</label><br>
                    <input type="text" name="target_column" value="Class">
                </p>
                <p>
                    <button type="submit">测试上传</button>
                </p>
            </form>
        </body>
        </html>
        '''
    else:
        print("=== 测试上传 ===")
        print(f"文件: {request.files}")
        print(f"表单: {request.form}")

        file = request.files.get('file')
        target_column = request.form.get('target_column', '无')

        if file and file.filename:
            return f'''
            <h2>测试结果</h2>
            <p>✅ 收到文件: {file.filename}</p>
            <p>📊 目标列: {target_column}</p>
            <p>📏 文件大小: {len(file.read())} bytes</p>
            <p><a href="/upload/test">返回测试</a></p>
            '''
        else:
            return f'''
            <h2>测试结果</h2>
            <p>❌ 没有收到文件</p>
            <p>📊 目标列: {target_column}</p>
            <p><a href="/upload/test">返回测试</a></p>
            '''

@upload_bp.route('/file', methods=['GET', 'POST'])
def upload_file():
    """处理文件上传"""

    # 如果是GET请求，重定向到上传页面
    if request.method == 'GET':
        print("收到GET请求，重定向到上传页面")
        return redirect(url_for('upload.upload_page'))

    print("=== 文件上传请求开始 ===")
    print(f"请求方法: {request.method}")
    print(f"请求文件: {request.files}")
    print(f"表单数据: {request.form}")

    try:
        # 检查文件
        if 'file' not in request.files:
            print("错误: 没有找到文件字段")
            flash('没有选择文件', 'error')
            return redirect(url_for('upload.upload_page'))

        file = request.files['file']
        print(f"文件对象: {file}")
        print(f"文件名: {file.filename}")

        if file.filename == '':
            print("错误: 文件名为空")
            flash('没有选择文件', 'error')
            return redirect(url_for('upload.upload_page'))

        # 获取表单参数
        target_column = request.form.get('target_column', 'Class')
        processing_mode = request.form.get('processing_mode', 'auto')
        network_depth = int(request.form.get('network_depth', 4))
        epochs = int(request.form.get('epochs', 50))
        batch_size = int(request.form.get('batch_size', 512))
        use_vae = 'use_vae' in request.form

        print(f"参数 - 目标列: {target_column}")
        print(f"参数 - 处理模式: {processing_mode}")
        print(f"参数 - 网络深度: {network_depth}")
        print(f"参数 - 训练轮数: {epochs}")
        print(f"参数 - 批次大小: {batch_size}")
        print(f"参数 - 使用VAE: {use_vae}")

        # 初始化服务
        print("初始化服务...")
        services = get_services()
        file_manager = services['file_manager']
        task_manager = services['task_manager']
        detection_service = services['detection_service']
        print("服务初始化完成")

        # 检查是否可以启动新任务
        if not task_manager.can_start_new_task():
            print("错误: 无法启动新任务，系统忙碌")
            flash('系统正在处理其他任务，请稍后再试', 'warning')
            return redirect(url_for('upload.upload_page'))

        # 创建任务
        print("创建任务...")
        task_id = task_manager.create_task(
            filename=file.filename,
            target_column=target_column,
            processing_mode=processing_mode,
            network_depth=network_depth,
            epochs=epochs,
            batch_size=batch_size,
            use_vae=use_vae
        )
        print(f"任务创建成功，ID: {task_id}")

        # 保存文件
        print("保存文件...")
        success, message, file_path = file_manager.save_uploaded_file(file, task_id)
        print(f"文件保存结果: {success}, 消息: {message}, 路径: {file_path}")

        if success:
            # 启动检测任务
            print("启动检测任务...")
            try:
                if detection_service.start_detection_async(task_id, file_path, target_column):
                    print("检测任务启动成功")
                    print(f"准备重定向到进度页面，task_id: {task_id}")

                    # 生成重定向URL并打印调试信息
                    progress_url = url_for('detection.progress', task_id=task_id)
                    print(f"重定向URL: {progress_url}")

                    flash(f'文件上传成功，检测任务已启动！', 'success')
                    return redirect(progress_url)
                else:
                    print("错误: 检测任务启动失败")
                    flash('启动检测任务失败，请重试', 'error')
                    return redirect(url_for('upload.upload_page'))
            except Exception as detection_error:
                print(f"启动检测任务时发生异常: {detection_error}")
                import traceback
                print(f"检测任务异常详情: {traceback.format_exc()}")
                flash(f'启动检测任务失败: {str(detection_error)}', 'error')
                return redirect(url_for('upload.upload_page'))
        else:
            print(f"错误: 文件保存失败 - {message}")
            flash(message, 'error')
            return redirect(url_for('upload.upload_page'))

    except Exception as e:
        print(f"异常: {str(e)}")
        import traceback
        print(f"详细错误: {traceback.format_exc()}")
        flash(f'处理文件时发生错误: {str(e)}', 'error')
        return redirect(url_for('upload.upload_page'))
