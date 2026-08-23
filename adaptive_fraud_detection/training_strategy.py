"""
训练策略自动选择模块 - 核心调度器
根据类别不平衡比例自动选择训练策略并调用相应的训练脚本
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging
from dataclasses import dataclass
import os
import time
import json
import argparse
import subprocess
from pathlib import Path
from .utils import TrainingLogParser

@dataclass
class TrainingStrategy:
    """训练策略"""
    strategy_name: str
    use_ensemble: bool
    model_name: str  # 'ensemble_train_5models' 或 'single_model'
    script_name: str  # 对应的训练脚本名称
    reasoning: str

@dataclass
class TrainingConfig:
    """训练配置"""
    network_depth: int = 4
    batch_size: int = 512
    epochs: int = 50
    nb_batch: int = 20

@dataclass
class TrainingResult:
    """训练结果"""
    success: bool
    strategy: TrainingStrategy
    config: TrainingConfig
    model_paths: List[str]
    result_paths: Dict[str, str]
    training_time: float
    error_message: Optional[str] = None

class StrategySelector:
    """训练策略选择器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def select_training_strategy(self, minority_ratio: float) -> TrainingStrategy:
        """
        根据类别不平衡比例选择训练策略
        
        参数:
        minority_ratio: 少数类比例
        
        返回:
        训练策略
        """
        self.logger.info(f"分析类别不平衡比例: {minority_ratio:.4f}")
        
        # 策略选择逻辑：
        # 类别不平衡比例 ≤ 10%：使用集成学习
        # 类别不平衡比例 > 10%：使用单模型训练
        
        if minority_ratio <= 0.1:
            strategy = TrainingStrategy(
                strategy_name='ensemble_training',
                use_ensemble=True,
                model_name='ensemble_train_5models',
                script_name='ensemble_train_5models.py',
                reasoning=f'类别不平衡比例{minority_ratio:.2%} ≤ 10%，使用集成学习策略'
            )
        else:
            strategy = TrainingStrategy(
                strategy_name='single_model_training',
                use_ensemble=False,
                model_name='single_model',
                script_name='train.py',
                reasoning=f'类别不平衡比例{minority_ratio:.2%} > 10%，使用单模型训练策略'
            )

        self.logger.info(f"选择训练策略: {strategy.strategy_name}")
        self.logger.info(f"策略说明: {strategy.reasoning}")

        return strategy

class TrainingScheduler:
    """训练调度器 - 核心调度器类"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.strategy_selector = StrategySelector(config)
        
        # 训练脚本路径
        self.train_model_dir = Path('./adaptive_fraud_detection/train_model')

    def _print_device_info(self):
        """输出设备信息"""
        try:
            import torch
            import platform
            import psutil

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

            if device.type == 'cuda':
                # GPU信息
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
                gpu_memory_allocated = torch.cuda.memory_allocated(0) / (1024**3)  # GB
                gpu_memory_cached = torch.cuda.memory_reserved(0) / (1024**3)  # GB

                device_info = f"[DEVICE] 训练策略管理器使用GPU加速: {gpu_name} (显存: {gpu_memory:.1f}GB)"
                detail_info = f"[DEVICE] GPU详细信息: 已分配显存 {gpu_memory_allocated:.1f}GB, 缓存显存 {gpu_memory_cached:.1f}GB"

                self.logger.info(device_info)
                self.logger.info(detail_info)
                print(device_info)
                print(detail_info)
            else:
                # CPU信息
                cpu_name = platform.processor() or "Unknown CPU"
                cpu_cores = psutil.cpu_count(logical=False)
                cpu_threads = psutil.cpu_count(logical=True)
                memory_info = psutil.virtual_memory()
                total_memory = memory_info.total / (1024**3)  # GB

                device_info = f"[DEVICE] 训练策略管理器使用CPU计算: {cpu_cores}核{cpu_threads}线程 (内存: {total_memory:.1f}GB)"

                self.logger.info(device_info)
                print(device_info)

        except ImportError:
            # 如果PyTorch未安装，输出基本信息
            import platform
            import psutil

            cpu_name = platform.processor() or "Unknown CPU"
            cpu_cores = psutil.cpu_count(logical=False)
            cpu_threads = psutil.cpu_count(logical=True)
            memory_info = psutil.virtual_memory()
            total_memory = memory_info.total / (1024**3)  # GB

            device_info = f"[DEVICE] 训练策略管理器使用CPU计算: {cpu_cores}核{cpu_threads}线程 (内存: {total_memory:.1f}GB) [PyTorch未检测到]"

            self.logger.info(device_info)
            print(device_info)
        except Exception as e:
            self.logger.warning(f"获取设备信息失败: {e}")
            print("[DEVICE] 无法获取设备信息")
        
    def analyze_data_imbalance(self, dataset_name: str) -> float:
        """分析数据集的类别不平衡比例"""
        try:
            # 尝试从训练数据中读取
            train_data_path = f'./dataset/{dataset_name}/train/train_data_run1.npz'
            if os.path.exists(train_data_path):
                data = np.load(train_data_path)
                y_train = data['y_train']
                minority_count = np.sum(y_train == 1)
                total_count = len(y_train)
                minority_ratio = minority_count / total_count
                
                self.logger.info(f"从训练数据分析: 少数类样本={minority_count}, 总样本={total_count}, 比例={minority_ratio:.4f}")
                return minority_ratio
            
            # 如果训练数据不存在，尝试从标准化数据读取
            normalized_data_path = f'./dataset/{dataset_name}.csv'
            if os.path.exists(normalized_data_path):
                df = pd.read_csv(normalized_data_path)
                target_column = 'Class' if 'Class' in df.columns else 'class'
                minority_count = (df[target_column] == 1).sum()
                total_count = len(df)
                minority_ratio = minority_count / total_count
                
                self.logger.info(f"从标准化数据分析: 少数类样本={minority_count}, 总样本={total_count}, 比例={minority_ratio:.4f}")
                return minority_ratio
                
        except Exception as e:
            self.logger.warning(f"无法分析数据不平衡比例: {e}")
        
        # 默认返回中等不平衡比例
        return 0.08
    
    def execute_training(self, dataset_name: str, config: TrainingConfig,
                         cancel_event=None) -> TrainingResult:
        """执行训练流程"""
        start_time = time.time()

        # 0. 输出设备信息
        self._print_device_info()

        # 1. 分析数据不平衡比例
        minority_ratio = self.analyze_data_imbalance(dataset_name)

        # 2. 选择训练策略
        strategy = self.strategy_selector.select_training_strategy(minority_ratio)
        
        # 3. 设置文件路径
        model_dir = f'./model/{dataset_name}/{strategy.model_name}'
        result_dir = f'./results/{dataset_name}/{strategy.model_name}'
        
        # 4. 调用训练脚本
        success, model_paths, result_paths, error_msg = self._call_training_script(
            dataset_name, strategy, config, model_dir, result_dir, cancel_event
        )
        
        training_time = time.time() - start_time
        
        # 5. 生成训练结果
        result = TrainingResult(
            success=success,
            strategy=strategy,
            config=config,
            model_paths=model_paths,
            result_paths=result_paths,
            training_time=training_time,
            error_message=error_msg
        )
        
        return result
    
    def _call_training_script(self, dataset_name: str, strategy: TrainingStrategy, 
                             config: TrainingConfig, model_dir: str, result_dir: str,
                             cancel_event=None) -> tuple:
        """调用训练脚本"""
        try:
            # 创建输出目录
            os.makedirs(model_dir, exist_ok=True)
            os.makedirs(result_dir, exist_ok=True)
            
            # 构建命令
            script_path = self.train_model_dir / strategy.script_name
            cmd = [
                'python', str(script_path),
                '--data_set', dataset_name,
                '--network_depth', str(config.network_depth),
                '--epochs', str(config.epochs),
                '--batch_size', str(config.batch_size),
                '--nb_batch', str(config.nb_batch)
            ]

            # 只有train.py需要data_format参数
            if strategy.script_name == 'train.py':
                cmd.extend(['--data_format', '0'])
            
            self.logger.info(f"执行训练命令: {' '.join(cmd)}")
            
            # 执行训练，并在等待期间响应取消请求
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd='.'
            )
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    process.terminate()
                    try:
                        process.communicate(timeout=1)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.communicate()
                    raise InterruptedError("训练已取消")

                try:
                    stdout, stderr = process.communicate(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    continue

            if process.returncode == 0:
                self.logger.info("训练脚本执行成功")
                
                # 查找生成的文件
                model_paths = self._find_model_files(model_dir, strategy)
                result_paths = self._find_result_files(result_dir, dataset_name, strategy)
                
                return True, model_paths, result_paths, None
            else:
                error_msg = f"训练脚本执行失败: {stderr}"
                self.logger.error(error_msg)
                return False, [], {}, error_msg

        except InterruptedError:
            raise
        except Exception as e:
            error_msg = f"调用训练脚本时出错: {e}"
            self.logger.error(error_msg)
            return False, [], {}, error_msg
    
    def _find_model_files(self, model_dir: str, strategy: TrainingStrategy) -> List[str]:
        """查找生成的模型文件"""
        model_paths = []
        try:
            if strategy.use_ensemble:
                # 集成模型：查找5个模型文件
                for i in range(1, 6):
                    model_path = os.path.join(model_dir, f'ensemble_model_{i}.pt')
                    if os.path.exists(model_path):
                        model_paths.append(model_path)
            else:
                # 单模型：查找单个模型文件
                for pattern in ['devnet_model_run1.pt', 'devnet_model.pt', 'model.pt']:
                    model_path = os.path.join(model_dir, pattern)
                    if os.path.exists(model_path):
                        model_paths.append(model_path)
                        break
        except Exception as e:
            self.logger.warning(f"查找模型文件时出错: {e}")
        
        return model_paths
    
    def _find_result_files(self, result_dir: str, dataset_name: str, strategy: TrainingStrategy) -> Dict[str, str]:
        """查找生成的结果文件"""
        result_paths = {}
        try:
            # 按照要求的文件命名格式查找
            expected_files = {
                'training_log': f'{dataset_name}_training_log.txt',
                'performance_csv': 'devnet_auc_performance_4depth_ensemble.csv',
                'comprehensive_report': 'comprehensive_report.json',
                'html_report': 'report.html'
            }
            
            if strategy.use_ensemble:
                expected_files['ensemble_result'] = f'{dataset_name}_vote4.npz'
            
            for key, filename in expected_files.items():
                file_path = os.path.join(result_dir, filename)
                if os.path.exists(file_path):
                    result_paths[key] = file_path
                    
        except Exception as e:
            self.logger.warning(f"查找结果文件时出错: {e}")
        
        return result_paths


class TrainingStrategyManager:
    """训练策略管理器 - 主要接口类"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.scheduler = TrainingScheduler(config)
    
    def auto_train_model(self, dataset_name: str, network_depth: int = 4,
                        epochs: int = 50, batch_size: int = 512,
                        data_info: Optional[Dict] = None,
                        privacy_report: Optional[Dict] = None,
                        preprocessing_report: Optional[Dict] = None,
                        sampling_report: Optional[Dict] = None,
                        generation_report: Optional[Dict] = None,
                        cancel_event=None) -> TrainingResult:
        """
        自动模型训练主流程
        
        参数:
        dataset_name: 数据集名称 (如 'creditcard_normalize')
        network_depth: 网络深度
        epochs: 训练轮数
        batch_size: 批次大小
        
        返回:
        训练结果
        """
        self.logger.info(f"开始自动模型训练: {dataset_name}")
        
        # 创建训练配置
        config = TrainingConfig(
            network_depth=network_depth,
            batch_size=batch_size,
            epochs=epochs,
            nb_batch=self.config.get('model_training', {}).get('devnet_params', {}).get('nb_batch', 20)
        )
        
        # 执行训练
        result = self.scheduler.execute_training(dataset_name, config, cancel_event)
        
        # 保存训练报告
        if result.success:
            self._save_training_report(result, dataset_name, data_info, privacy_report,
                                     preprocessing_report, sampling_report, generation_report)
        
        return result
    
    def _save_training_report(self, result: TrainingResult, dataset_name: str,
                             data_info: Optional[Dict] = None,
                             privacy_report: Optional[Dict] = None,
                             preprocessing_report: Optional[Dict] = None,
                             sampling_report: Optional[Dict] = None,
                             generation_report: Optional[Dict] = None):
        """保存详细的训练报告"""
        try:
            result_dir = f'./results/{dataset_name}/{result.strategy.model_name}'
            os.makedirs(result_dir, exist_ok=True)

            # 构建详细的综合报告
            report_data = {
                'run_info': {
                    'run_id': f"training_{dataset_name}_{int(time.time())}",
                    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'dataset_name': dataset_name,
                    'strategy_selected': result.strategy.strategy_name
                },
                'data_analysis': self._convert_to_dict(data_info) if data_info else {
                    'status': '数据分析信息未提供',
                    'note': '请在调用训练模块时传入data_info参数'
                },
                'privacy_protection': self._convert_to_dict(privacy_report) if privacy_report else {
                    'status': '隐私保护信息未提供',
                    'note': '请在调用训练模块时传入privacy_report参数'
                },
                'data_preprocessing': self._convert_to_dict(preprocessing_report) if preprocessing_report else {
                    'status': '数据预处理信息未提供',
                    'note': '请在调用训练模块时传入preprocessing_report参数'
                },
                'intelligent_sampling': self._convert_to_dict(sampling_report) if sampling_report else {
                    'status': '智能采样信息未提供',
                    'note': '请在调用训练模块时传入sampling_report参数'
                },
                'vae_generation': self._convert_to_dict(generation_report) if generation_report else {
                    'status': 'VAE生成信息未提供',
                    'note': '请在调用训练模块时传入generation_report参数'
                },
                'model_training': {
                    'strategy': {
                        'name': result.strategy.strategy_name,
                        'use_ensemble': result.strategy.use_ensemble,
                        'model_name': result.strategy.model_name,
                        'reasoning': result.strategy.reasoning,
                        'script_name': result.strategy.script_name
                    },
                    'config': {
                        'network_depth': result.config.network_depth,
                        'batch_size': result.config.batch_size,
                        'epochs': result.config.epochs,
                        'nb_batch': result.config.nb_batch
                    },
                    'result': {
                        'success': result.success,
                        'training_time': result.training_time,
                        'model_paths': result.model_paths,
                        'result_paths': result.result_paths,
                        'error_message': result.error_message
                    }
                },
                'summary': self._generate_summary(result)
            }

            report_file = os.path.join(result_dir, 'comprehensive_report.json')
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False)

            self.logger.info(f"详细训练报告已保存到: {report_file}")

            # 解析训练日志并添加性能指标到JSON报告
            self._parse_and_update_performance_metrics(result, report_file)

        except Exception as e:
            self.logger.error(f"保存训练报告失败: {e}")

    def _parse_and_update_performance_metrics(self, result: TrainingResult, report_file: str):
        """解析训练日志并更新JSON报告中的性能指标"""
        try:
            # 查找训练日志文件
            training_log_path = result.result_paths.get('training_log')
            if not training_log_path or not os.path.exists(training_log_path):
                self.logger.warning("未找到训练日志文件，跳过性能指标解析")
                return

            # 创建日志解析器
            log_parser = TrainingLogParser()

            # 解析日志文件
            self.logger.info(f"开始解析训练日志: {training_log_path}")
            performance_metrics = log_parser.parse_log_file(training_log_path)

            if performance_metrics:
                # 更新JSON报告
                success = log_parser.update_json_report(report_file, performance_metrics)
                if success:
                    self.logger.info("性能指标已成功添加到JSON报告中")
                else:
                    self.logger.error("更新JSON报告中的性能指标失败")
            else:
                self.logger.warning("日志解析失败，无法提取性能指标")

        except Exception as e:
            self.logger.error(f"解析性能指标时出错: {e}")

    def _convert_to_dict(self, obj):
        """将对象转换为字典，处理复杂对象的序列化"""
        if obj is None:
            return None

        if isinstance(obj, dict):
            # 递归处理字典中的值
            result = {}
            for key, value in obj.items():
                try:
                    result[key] = self._convert_to_dict(value)
                except Exception:
                    result[key] = str(value)  # 如果无法转换，转为字符串
            return result

        elif isinstance(obj, (list, tuple)):
            # 处理列表和元组
            return [self._convert_to_dict(item) for item in obj]

        elif hasattr(obj, '__dict__'):
            # 处理有__dict__属性的对象
            try:
                result = {}
                for key, value in obj.__dict__.items():
                    if not key.startswith('_'):  # 跳过私有属性
                        try:
                            result[key] = self._convert_to_dict(value)
                        except Exception:
                            result[key] = str(value)
                return result
            except Exception:
                return str(obj)

        elif isinstance(obj, (str, int, float, bool)):
            # 基本类型直接返回
            return obj

        else:
            # 其他类型转为字符串
            return str(obj)

    def _generate_summary(self, result: TrainingResult) -> Dict:
        """生成训练摘要"""
        if not result.success:
            return {
                'status': '训练失败',
                'error': result.error_message,
                'recommendation': '请检查错误信息并重新训练'
            }

        return {
            'status': '训练成功',
            'strategy': result.strategy.strategy_name,
            'model_count': len(result.model_paths),
            'training_time': f"{result.training_time:.2f}秒",
            'model_files': [os.path.basename(path) for path in result.model_paths],
            'recommendation': '训练完成，请查看详细结果文件获取性能指标。建议查看训练日志和性能CSV文件了解模型表现。'
        }


def main():
    """主函数，支持命令行调用"""
    parser = argparse.ArgumentParser(description='训练策略自动选择模块')
    parser.add_argument('--dataset_name', type=str, required=True, 
                        help='数据集名称 (如 creditcard_normalize)')
    parser.add_argument('--network_depth', type=int, default=4,
                        help='网络深度，默认为4')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数，默认为50')
    parser.add_argument('--batch_size', type=int, default=512,
                        help='批次大小，默认为512')
    
    args = parser.parse_args()
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 默认配置
    config = {
        'model_training': {
            'strategy_thresholds': {
                'extreme_imbalance': 0.01,
                'moderate_imbalance': 0.1
            },
            'devnet_params': {
                'learning_rate': 0.001,
                'weight_decay': 0.01,
                'nb_batch': 20
            },
            'ensemble_params': {
                'n_models': 5,
                'vote_threshold': 4
            }
        }
    }
    
    # 创建管理器并执行训练
    manager = TrainingStrategyManager(config)
    
    try:
        result = manager.auto_train_model(
            dataset_name=args.dataset_name,
            network_depth=args.network_depth,
            epochs=args.epochs,
            batch_size=args.batch_size
        )
        
        print("\n" + "="*50)
        print("模型训练完成!")
        print(f"训练策略: {result.strategy.strategy_name}")
        print(f"策略说明: {result.strategy.reasoning}")
        print(f"训练时间: {result.training_time:.2f}秒")
        print(f"训练成功: {'是' if result.success else '否'}")
        if result.model_paths:
            print(f"模型文件: {result.model_paths}")
        if result.error_message:
            print(f"错误信息: {result.error_message}")
        print("="*50)
        
        return result.success
        
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
