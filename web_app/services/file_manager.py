"""
文件管理器
负责文件的上传、存储、验证和清理
"""

import os
import shutil
import hashlib
import json
import zipfile
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from werkzeug.utils import secure_filename
from werkzeug.datastructures import FileStorage

class FileManager:
    """文件管理器"""
    
    def __init__(self, config: Dict):
        self.config = config
        upload_config = config.get('web_app', {}).get('upload', {})
        
        self.upload_dir = upload_config.get('upload_dir', 'uploads')
        self.temp_dir = upload_config.get('temp_dir', 'temp')
        self.allowed_extensions = set(upload_config.get('allowed_extensions', ['.csv', '.json', '.parquet', '.xlsx', '.xls']))
        self.size_warning_threshold = upload_config.get('size_warning_threshold', 100) * 1024 * 1024  # 转换为字节
        
        # 确保目录存在
        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.temp_dir, exist_ok=True)
    
    def validate_file(self, file: FileStorage) -> Tuple[bool, str]:
        """验证上传的文件"""
        if not file or not file.filename:
            return False, "没有选择文件"
        
        # 检查文件扩展名
        filename = file.filename.lower()
        file_ext = '.' + filename.split('.')[-1] if '.' in filename else ''
        
        if file_ext not in self.allowed_extensions:
            return False, f"不支持的文件格式 {file_ext}。支持的格式: {', '.join(self.allowed_extensions)}"
        
        # 检查文件大小（如果可以获取）
        try:
            file.seek(0, 2)  # 移动到文件末尾
            file_size = file.tell()
            file.seek(0)  # 重置到文件开头
            
            if file_size > self.size_warning_threshold:
                size_mb = file_size / (1024 * 1024)
                return True, f"文件大小为 {size_mb:.1f}MB，较大的文件可能会影响处理效率"
        except:
            pass  # 无法获取文件大小，继续处理
        
        return True, "文件验证通过"
    
    def save_uploaded_file(self, file: FileStorage, task_id: str) -> Tuple[bool, str, str]:
        """保存上传的文件"""
        try:
            # 验证文件
            is_valid, message = self.validate_file(file)
            if not is_valid:
                return False, message, ""
            
            # 生成安全的文件名
            original_filename = file.filename
            secure_name = secure_filename(original_filename)
            
            # 添加任务ID前缀避免冲突
            filename = f"{task_id}_{secure_name}"
            file_path = os.path.join(self.upload_dir, filename)
            
            # 保存文件
            file.save(file_path)
            
            # 验证文件是否成功保存
            if not os.path.exists(file_path):
                return False, "文件保存失败", ""
            
            file_size = os.path.getsize(file_path)
            size_mb = file_size / (1024 * 1024)
            
            success_message = f"文件 {original_filename} 上传成功 ({size_mb:.1f}MB)"
            if file_size > self.size_warning_threshold:
                success_message += "，文件较大可能会影响处理效率"
            
            return True, success_message, file_path
            
        except Exception as e:
            return False, f"文件上传失败: {str(e)}", ""
    
    def get_file_info(self, file_path: str) -> Dict:
        """获取文件信息"""
        if not os.path.exists(file_path):
            return {}
        
        stat = os.stat(file_path)
        return {
            'path': file_path,
            'filename': os.path.basename(file_path),
            'size': stat.st_size,
            'size_mb': stat.st_size / (1024 * 1024),
            'modified_time': stat.st_mtime,
            'extension': os.path.splitext(file_path)[1].lower()
        }
    
    def create_task_directory(self, task_id: str) -> str:
        """为任务创建专用目录"""
        task_dir = os.path.join(self.temp_dir, task_id)
        os.makedirs(task_dir, exist_ok=True)
        return task_dir
    
    def get_result_files(self, task_id: str, dataset_name: str = None) -> Dict[str, List[str]]:
        """获取任务的结果文件"""
        result_files = {
            'models': [],
            'reports': [],
            'data': []
        }

        # 如果没有提供dataset_name，尝试从现有目录中推断
        if not dataset_name:
            dataset_name = self._infer_dataset_name(task_id)

        if not dataset_name:
            return result_files

        # 构建目录名称
        dir_name = f"{task_id}_{dataset_name}"

        # 检查模型目录：model/{task_id}_{dataset_name}/
        model_dir = os.path.join('model', dir_name)
        if os.path.exists(model_dir):
            for file_path in Path(model_dir).rglob('*'):
                if file_path.is_file():
                    result_files['models'].append(str(file_path))

        # 检查结果目录：results/{task_id}_{dataset_name}/
        results_dir = os.path.join('results', dir_name)
        if os.path.exists(results_dir):
            for file_path in Path(results_dir).rglob('*'):
                if file_path.is_file():
                    result_files['reports'].append(str(file_path))

        # 检查数据文件：dataset/{task_id}_{dataset_name}.csv
        data_file = os.path.join('dataset', f"{dir_name}.csv")
        if os.path.exists(data_file):
            result_files['data'].append(data_file)

        return result_files

    def _infer_dataset_name(self, task_id: str) -> str:
        """从现有目录推断数据集名称"""
        # 检查results目录
        results_base = 'results'
        if os.path.exists(results_base):
            for item in os.listdir(results_base):
                if item.startswith(task_id + '_'):
                    # 提取数据集名称
                    return item[len(task_id) + 1:]

        # 检查model目录
        model_base = 'model'
        if os.path.exists(model_base):
            for item in os.listdir(model_base):
                if item.startswith(task_id + '_'):
                    return item[len(task_id) + 1:]

        # 检查dataset目录
        dataset_base = 'dataset'
        if os.path.exists(dataset_base):
            for item in os.listdir(dataset_base):
                if item.startswith(task_id + '_') and item.endswith('.csv'):
                    return item[len(task_id) + 1:-4]  # 移除.csv扩展名

        return None

    def get_performance_metrics(self, task_id: str, dataset_name: str = None) -> Dict:
        """从comprehensive_report.json读取性能指标，支持集成模型和单模型"""
        try:
            # 如果没有提供dataset_name，尝试推断
            if not dataset_name:
                dataset_name = self._infer_dataset_name(task_id)

            if not dataset_name:
                return {'error': '无法找到数据集名称'}

            # 构建目录名称
            dir_name = f"{task_id}_{dataset_name}"

            # 尝试读取集成模型报告
            ensemble_report_path = os.path.join('results', dir_name, 'ensemble_train_5models', 'comprehensive_report.json')
            single_report_path = os.path.join('results', dir_name, 'single_model', 'comprehensive_report.json')

            report_data = None
            model_type = None

            # 优先尝试集成模型
            if os.path.exists(ensemble_report_path):
                with open(ensemble_report_path, 'r', encoding='utf-8') as f:
                    report_data = json.load(f)
                model_type = 'ensemble'
            elif os.path.exists(single_report_path):
                with open(single_report_path, 'r', encoding='utf-8') as f:
                    report_data = json.load(f)
                model_type = 'single'
            else:
                return {'error': f'报告文件不存在: {ensemble_report_path} 或 {single_report_path}'}

            # 提取8个性能指标
            metrics = {
                'model_type': model_type,
                'report_path': ensemble_report_path if model_type == 'ensemble' else single_report_path
            }

            # 从final_results提取指标
            if 'performance_metrics' in report_data and 'final_results' in report_data['performance_metrics']:
                final_results = report_data['performance_metrics']['final_results']

                # 8个指标按照要求提取
                metrics.update({
                    's_auc_roc': final_results.get('mean_auc_roc'),           # S-AUCROC
                    's_auc_pr': final_results.get('mean_auc_pr'),             # S-AUCPR
                    'e_auc_roc': final_results.get('ensemble_auc_roc'),       # E-AUCROC
                    'e_auc_pr': final_results.get('ensemble_auc_pr'),         # E-AUCPR
                    'accuracy': final_results.get('accuracy_percent'),        # Accuracy
                    'precision': final_results.get('precision_percent'),      # Precision
                    'f1_score': final_results.get('f1_score_percent'),       # F1 Score
                })

            # 从summary提取训练时间
            if 'summary' in report_data:
                metrics['training_time'] = report_data['summary'].get('training_time')  # Train Time

            # 如果summary中没有training_time，尝试从model_training中获取
            if not metrics.get('training_time') and 'model_training' in report_data and 'result' in report_data['model_training']:
                training_result = report_data['model_training']['result']
                training_time_seconds = training_result.get('training_time', 0)
                metrics['training_time'] = f"{training_time_seconds:.2f}秒"

            # 添加训练成功状态
            if 'model_training' in report_data and 'result' in report_data['model_training']:
                training_result = report_data['model_training']['result']
                metrics['training_success'] = training_result.get('success', False)

            return metrics

        except Exception as e:
            return {'error': f'读取性能指标失败: {str(e)}'}

    def create_download_package(self, task_id: str, file_type: str, dataset_name: str = None) -> str:
        """创建下载包"""
        try:
            if not dataset_name:
                dataset_name = self._infer_dataset_name(task_id)

            if not dataset_name:
                raise Exception('无法找到数据集名称')

            dir_name = f"{task_id}_{dataset_name}"

            # 创建临时文件
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
            temp_file.close()

            with zipfile.ZipFile(temp_file.name, 'w', zipfile.ZIP_DEFLATED) as zipf:
                if file_type == 'models':
                    # 打包模型文件
                    model_dir = os.path.join('model', dir_name)
                    if os.path.exists(model_dir):
                        for file_path in Path(model_dir).rglob('*'):
                            if file_path.is_file():
                                arcname = os.path.relpath(file_path, 'model')
                                zipf.write(file_path, arcname)

                elif file_type == 'reports':
                    # 打包报告文件
                    results_dir = os.path.join('results', dir_name)
                    if os.path.exists(results_dir):
                        for file_path in Path(results_dir).rglob('*'):
                            if file_path.is_file():
                                arcname = os.path.relpath(file_path, 'results')
                                zipf.write(file_path, arcname)

                elif file_type == 'data':
                    # 打包数据文件
                    data_file = os.path.join('dataset', f"{dir_name}.csv")
                    if os.path.exists(data_file):
                        zipf.write(data_file, f"{dir_name}.csv")

                else:
                    raise Exception(f'不支持的文件类型: {file_type}')

            return temp_file.name

        except Exception as e:
            raise Exception(f'创建下载包失败: {str(e)}')
    
    def cleanup_task_files(self, task_id: str):
        """清理任务相关文件"""
        try:
            # 清理上传文件
            for file_path in Path(self.upload_dir).glob(f"{task_id}_*"):
                if file_path.is_file():
                    os.remove(file_path)
            
            # 清理临时目录
            task_temp_dir = os.path.join(self.temp_dir, task_id)
            if os.path.exists(task_temp_dir):
                shutil.rmtree(task_temp_dir)
            
            # 可选：清理结果文件（根据配置决定）
            results_config = self.config.get('web_app', {}).get('results', {})
            if results_config.get('auto_cleanup', False):
                # 清理模型文件
                model_dir = os.path.join('model', task_id)
                if os.path.exists(model_dir):
                    shutil.rmtree(model_dir)
                
                # 清理结果文件
                results_dir = os.path.join('results', task_id)
                if os.path.exists(results_dir):
                    shutil.rmtree(results_dir)
        
        except Exception as e:
            print(f"清理任务文件失败: {e}")
    
    def get_file_hash(self, file_path: str) -> str:
        """计算文件哈希值"""
        try:
            hash_md5 = hashlib.md5()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except:
            return ""
    
    def compress_files(self, file_paths: List[str], output_path: str) -> bool:
        """压缩文件"""
        try:
            import zipfile
            
            with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for file_path in file_paths:
                    if os.path.exists(file_path):
                        # 使用相对路径作为压缩包内的路径
                        arcname = os.path.relpath(file_path)
                        zipf.write(file_path, arcname)
            
            return True
        except Exception as e:
            print(f"压缩文件失败: {e}")
            return False
