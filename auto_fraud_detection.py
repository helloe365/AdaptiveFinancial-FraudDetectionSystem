#!/usr/bin/env python3
"""
自适应金融诈骗检测系统主控脚本
整合所有模块，提供完整的端到端处理流程
"""

import os
import sys
import argparse
import logging
import yaml
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
from tqdm import tqdm

# 添加项目路径
sys.path.append('.')
sys.path.append('./adaptive_fraud_detection')

# 导入自定义模块
from adaptive_fraud_detection.data_input import UniversalDataLoader, DataValidator
from adaptive_fraud_detection.privacy_protection import PrivacyProtectionManager
from adaptive_fraud_detection.data_preprocessing import IntelligentPreprocessor
from adaptive_fraud_detection.intelligent_sampling import IntelligentSamplingManager
from adaptive_fraud_detection.vae_auto_generation import VAEAutoGenerationManager
from adaptive_fraud_detection.training_strategy import TrainingStrategyManager

class LoggerSetup:
    """日志设置器"""
    
    @staticmethod
    def setup_logger(config: Dict, run_id: str) -> logging.Logger:
        """设置日志系统"""
        log_config = config.get('logging', {})
        
        # 创建日志目录
        log_dir = log_config.get('log_dir', 'logs')
        os.makedirs(log_dir, exist_ok=True)
        
        # 配置日志格式
        log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        
        # 创建logger
        logger = logging.getLogger('AutoFraudDetection')
        logger.setLevel(log_level)
        
        # 清除已有的处理器
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        
        # 文件处理器
        if log_config.get('file_handler', True):
            log_file = os.path.join(log_dir, f'auto_fraud_detection_{run_id}.log')
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(log_level)
            file_formatter = logging.Formatter(log_format)
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)
        
        # 控制台处理器
        if log_config.get('console_handler', True):
            console_handler = logging.StreamHandler()
            console_handler.setLevel(log_level)
            console_formatter = logging.Formatter(log_format)
            console_handler.setFormatter(console_formatter)
            logger.addHandler(console_handler)
        
        return logger

class ProgressTracker:
    """进度跟踪器"""
    
    def __init__(self, total_steps: int = 8):
        self.total_steps = total_steps
        self.current_step = 0
        self.step_names = [
            "数据加载",
            "隐私保护",
            "数据预处理", 
            "智能采样",
            "VAE数据生成",
            "模型训练",
            "性能评估",
            "报告生成"
        ]
        self.pbar = tqdm(total=total_steps, desc="总体进度", unit="步骤")
    
    def update_step(self, step_name: str = None):
        """更新进度"""
        if step_name:
            self.pbar.set_description(f"当前: {step_name}")
        self.current_step += 1
        self.pbar.update(1)
    
    def close(self):
        """关闭进度条"""
        self.pbar.close()


class AutoFraudDetectionSystem:
    """自适应金融诈骗检测系统主类"""

    @staticmethod
    def _check_cancelled(cancel_event):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("任务已取消")
    
    def __init__(self, config_path: str):
        # 加载配置
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 生成运行ID
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 设置日志
        self.logger = LoggerSetup.setup_logger(self.config, self.run_id)
        
        # 创建输出目录
        self.output_dir = self.config.get('output', {}).get('results_dir', 'results')
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 初始化各模块
        self.data_loader = UniversalDataLoader(self.config)
        self.privacy_manager = PrivacyProtectionManager(self.config)
        self.preprocessor = IntelligentPreprocessor(self.config)
        self.sampling_manager = IntelligentSamplingManager(self.config)
        self.vae_manager = VAEAutoGenerationManager(self.config)
        self.training_manager = TrainingStrategyManager(self.config)
        
        self.logger.info(f"自适应金融诈骗检测系统初始化完成，运行ID: {self.run_id}")

    def _print_system_device_info(self):
        """输出系统设备信息"""
        try:
            import torch
            import platform
            import psutil

            print("\n" + "="*60)
            print("🖥️  系统设备信息")
            print("="*60)

            # 系统基本信息
            system_info = f"操作系统: {platform.system()} {platform.release()}"
            python_info = f"Python版本: {platform.python_version()}"

            print(system_info)
            print(python_info)
            self.logger.info(system_info)
            self.logger.info(python_info)

            # CPU信息
            cpu_name = platform.processor() or "Unknown CPU"
            cpu_cores = psutil.cpu_count(logical=False)
            cpu_threads = psutil.cpu_count(logical=True)
            memory_info = psutil.virtual_memory()
            total_memory = memory_info.total / (1024**3)  # GB
            available_memory = memory_info.available / (1024**3)  # GB

            cpu_info = f"CPU: {cpu_cores}核{cpu_threads}线程"
            memory_info_str = f"内存: {available_memory:.1f}GB可用 / {total_memory:.1f}GB总计"

            print(cpu_info)
            print(memory_info_str)
            self.logger.info(cpu_info)
            self.logger.info(memory_info_str)

            # GPU信息
            if torch.cuda.is_available():
                gpu_count = torch.cuda.device_count()
                for i in range(gpu_count):
                    gpu_name = torch.cuda.get_device_name(i)
                    gpu_memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)  # GB
                    gpu_memory_allocated = torch.cuda.memory_allocated(i) / (1024**3)  # GB
                    gpu_memory_cached = torch.cuda.memory_reserved(i) / (1024**3)  # GB

                    gpu_info = f"GPU {i}: {gpu_name} (显存: {gpu_memory:.1f}GB)"
                    gpu_detail = f"  已分配: {gpu_memory_allocated:.1f}GB, 缓存: {gpu_memory_cached:.1f}GB"

                    print(gpu_info)
                    print(gpu_detail)
                    self.logger.info(gpu_info)
                    self.logger.info(gpu_detail)

                device_choice = f"[DEVICE] 系统将使用GPU加速进行深度学习计算"
            else:
                device_choice = f"[DEVICE] 系统将使用CPU进行计算（未检测到可用GPU）"

            print(device_choice)
            print("="*60 + "\n")
            self.logger.info(device_choice)

        except ImportError:
            # 如果PyTorch未安装
            import platform
            import psutil

            print("\n" + "="*60)
            print("🖥️  系统设备信息")
            print("="*60)

            system_info = f"操作系统: {platform.system()} {platform.release()}"
            python_info = f"Python版本: {platform.python_version()}"

            cpu_cores = psutil.cpu_count(logical=False)
            cpu_threads = psutil.cpu_count(logical=True)
            memory_info = psutil.virtual_memory()
            total_memory = memory_info.total / (1024**3)  # GB
            available_memory = memory_info.available / (1024**3)  # GB

            cpu_info = f"CPU: {cpu_cores}核{cpu_threads}线程"
            memory_info_str = f"内存: {available_memory:.1f}GB可用 / {total_memory:.1f}GB总计"
            device_choice = f"[DEVICE] 系统将使用CPU进行计算（PyTorch未安装）"

            print(system_info)
            print(python_info)
            print(cpu_info)
            print(memory_info_str)
            print(device_choice)
            print("="*60 + "\n")

            self.logger.info(system_info)
            self.logger.info(python_info)
            self.logger.info(cpu_info)
            self.logger.info(memory_info_str)
            self.logger.info(device_choice)

        except Exception as e:
            error_msg = f"获取系统设备信息失败: {e}"
            print(f"[WARNING] {error_msg}")
            self.logger.warning(error_msg)

    def run_complete_pipeline_with_web_progress(
        self,
        input_file: str,
        target_column: str = 'Class',
        web_progress_tracker=None,
        network_depth: int = 4,
        epochs: int = 50,
        batch_size: int = 512,
        processing_mode: str = 'auto',
        use_vae: bool = True,
        cancel_event=None,
    ) -> str:
        """运行完整的处理流水线（支持Web进度跟踪）"""
        self.logger.info("="*80)
        self.logger.info("开始执行自适应金融诈骗检测完整流水线")
        self.logger.info("="*80)

        # 输出系统设备信息
        self._print_system_device_info()

        # 使用Web进度跟踪器或默认进度跟踪器
        progress = web_progress_tracker if web_progress_tracker else ProgressTracker()

        try:
            self._check_cancelled(cancel_event)

            # 1. 数据加载
            progress.update_step("数据加载")
            self.logger.info("步骤1: 数据加载和验证")
            df, data_info = self.data_loader.load_single_file(input_file, target_column)
            self.logger.info(f"成功加载数据: {data_info.row_count}行, {data_info.column_count}列")
            self._check_cancelled(cancel_event)

            # 2. 隐私保护
            progress.update_step("隐私保护")
            self.logger.info("步骤2: 隐私信息保护")
            df, privacy_report = self.privacy_manager.protect_data(df)
            self._check_cancelled(cancel_event)

            # 3. 数据预处理
            progress.update_step("数据预处理")
            self.logger.info("步骤3: 智能数据预处理")
            self.preprocessor.strategy_config['preprocessing_level'] = processing_mode
            df, preprocessing_report = self.preprocessor.preprocess_data(df, target_column)
            self._check_cancelled(cancel_event)

            # 4. 智能采样
            progress.update_step("智能采样")
            self.logger.info("步骤4: 智能采样优化")
            df, sampling_report = self.sampling_manager.optimize_data_for_training(df, target_column)
            self._check_cancelled(cancel_event)

            # 5. VAE数据生成
            progress.update_step("VAE数据生成")
            self.logger.info("步骤5: VAE自动数据生成")
            if use_vae:
                # 创建临时文件供VAE模块使用，处理完成后立即删除
                import tempfile
                with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as temp_file:
                    df.to_csv(temp_file.name, index=False)
                    temp_file_path = temp_file.name

                try:
                    # 从输入文件路径提取数据集名称
                    dataset_name = Path(input_file).stem
                    if not dataset_name.endswith('_normalize'):
                        dataset_name += '_normalize'

                    # 使用新的完整流程方法
                    generation_report = self.vae_manager.process_complete_pipeline(
                        input_file=temp_file_path,
                        dataset_name=dataset_name,
                        normalization_method='minmax',
                        skip_columns=[target_column],
                        drop_columns=[],
                        runs=1,
                        data_format=0
                    )
                    self._check_cancelled(cancel_event)
                finally:
                    # 立即清理临时文件
                    try:
                        if os.path.exists(temp_file_path):
                            os.remove(temp_file_path)
                            self.logger.info("临时文件已清理")
                    except Exception as e:
                        self.logger.warning(f"清理临时文件失败: {e}")
            else:
                generation_report = {'status': 'skipped', 'reason': 'disabled'}
                self.logger.info("已按任务配置跳过VAE数据生成")

            # 6. 模型训练
            progress.update_step("模型训练")
            self.logger.info("步骤6: 自适应模型训练")

            # 从输入文件路径提取数据集名称
            dataset_name = Path(input_file).stem
            if not dataset_name.endswith('_normalize'):
                dataset_name += '_normalize'

            self.logger.info(f"使用数据集名称: {dataset_name}")
            self._check_cancelled(cancel_event)
            training_report = self.training_manager.auto_train_model(
                dataset_name=dataset_name,
                network_depth=network_depth,
                epochs=epochs,
                batch_size=batch_size,
                data_info=data_info,
                privacy_report=privacy_report,
                preprocessing_report=preprocessing_report,
                sampling_report=sampling_report,
                generation_report=generation_report,
                cancel_event=cancel_event,
            )
            self._check_cancelled(cancel_event)

            # 7. 性能评估
            progress.update_step("性能评估")
            self.logger.info("步骤7: 性能评估完成")

            # 8. 报告生成
            progress.update_step("报告生成")
            self.logger.info("步骤8: 报告生成完成")

            progress.close()

            self.logger.info("="*80)
            self.logger.info("自适应金融诈骗检测流水线执行完成!")
            self.logger.info("各模块报告已保存到相应的专用目录中")
            self.logger.info("="*80)

            # 返回训练报告信息，不再生成全局报告
            return {
                'success': True,
                'training_report': training_report,
                'dataset_name': dataset_name,
                'message': '流水线执行完成，各模块报告已保存到专用目录'
            }

        except Exception as e:
            progress.close()
            self.logger.error(f"流水线执行失败: {str(e)}", exc_info=True)
            raise

    def run_complete_pipeline(self, input_file: str, target_column: str = 'Class') -> str:
        """运行完整的处理流水线"""
        self.logger.info("="*80)
        self.logger.info("开始执行自适应金融诈骗检测完整流水线")
        self.logger.info("="*80)

        # 输出系统设备信息
        self._print_system_device_info()

        progress = ProgressTracker()
        
        try:
            # 1. 数据加载
            progress.update_step("数据加载")
            self.logger.info("步骤1: 数据加载和验证")
            df, data_info = self.data_loader.load_single_file(input_file, target_column)
            self.logger.info(f"成功加载数据: {data_info.row_count}行, {data_info.column_count}列")
            
            # 2. 隐私保护
            progress.update_step("隐私保护")
            self.logger.info("步骤2: 隐私信息保护")
            df, privacy_report = self.privacy_manager.protect_data(df)
            
            # 3. 数据预处理
            progress.update_step("数据预处理")
            self.logger.info("步骤3: 智能数据预处理")
            df, preprocessing_report = self.preprocessor.preprocess_data(df, target_column)
            
            # 4. 智能采样
            progress.update_step("智能采样")
            self.logger.info("步骤4: 智能采样优化")
            df, sampling_report = self.sampling_manager.optimize_data_for_training(df, target_column)
            
            # 5. VAE数据生成
            progress.update_step("VAE数据生成")
            self.logger.info("步骤5: VAE自动数据生成")

            # 创建临时文件供VAE模块使用，处理完成后立即删除
            import tempfile
            with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as temp_file:
                df.to_csv(temp_file.name, index=False)
                temp_file_path = temp_file.name

            try:
                # 从输入文件路径提取数据集名称
                dataset_name = Path(input_file).stem
                if not dataset_name.endswith('_normalize'):
                    dataset_name += '_normalize'

                # 使用新的完整流程方法
                generation_report = self.vae_manager.process_complete_pipeline(
                    input_file=temp_file_path,
                    dataset_name=dataset_name,
                    normalization_method='minmax',
                    skip_columns=[target_column],
                    drop_columns=[],
                    runs=1,
                    data_format=0
                )
            finally:
                # 立即清理临时文件
                try:
                    if os.path.exists(temp_file_path):
                        os.remove(temp_file_path)
                        self.logger.info("临时文件已清理")
                except Exception as e:
                    self.logger.warning(f"清理临时文件失败: {e}")
            
            # 6. 模型训练
            progress.update_step("模型训练")
            self.logger.info("步骤6: 自适应模型训练")

            # 从输入文件路径提取数据集名称
            dataset_name = Path(input_file).stem
            if not dataset_name.endswith('_normalize'):
                dataset_name += '_normalize'

            self.logger.info(f"使用数据集名称: {dataset_name}")
            training_report = self.training_manager.auto_train_model(
                dataset_name=dataset_name,
                network_depth=4,
                epochs=50,
                batch_size=512,
                data_info=data_info,
                privacy_report=privacy_report,
                preprocessing_report=preprocessing_report,
                sampling_report=sampling_report,
                generation_report=generation_report
            )
            
            # 7. 性能评估
            progress.update_step("性能评估")
            self.logger.info("步骤7: 性能评估完成")
            
            progress.close()

            self.logger.info("="*80)
            self.logger.info("自适应金融诈骗检测流水线执行完成!")
            self.logger.info("各模块报告已保存到相应的专用目录中")
            self.logger.info("="*80)

            # 返回训练报告信息，不再生成全局报告
            return {
                'success': True,
                'training_report': training_report,
                'dataset_name': dataset_name,
                'message': '流水线执行完成，各模块报告已保存到专用目录'
            }
            
        except Exception as e:
            progress.close()
            self.logger.error(f"流水线执行失败: {str(e)}", exc_info=True)
            raise

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='自适应金融诈骗检测系统')
    parser.add_argument('--input', '-i', required=True, help='输入数据文件路径')
    parser.add_argument('--config', '-c', default='config/system_config.yaml', help='配置文件路径')
    parser.add_argument('--target', '-t', default='Class', help='目标列名称')
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not os.path.exists(args.input):
        print(f"错误: 输入文件不存在: {args.input}")
        sys.exit(1)
    
    # 检查配置文件
    if not os.path.exists(args.config):
        print(f"错误: 配置文件不存在: {args.config}")
        sys.exit(1)
    
    try:
        # 创建系统实例
        system = AutoFraudDetectionSystem(args.config)
        
        # 运行完整流水线
        report_path = system.run_complete_pipeline(args.input, args.target)
        
        print(f"\n处理完成!")
        print(f"报告路径: {report_path}")
        print(f"输出目录: {system.output_dir}")
        
    except Exception as e:
        print(f"\n处理失败: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
