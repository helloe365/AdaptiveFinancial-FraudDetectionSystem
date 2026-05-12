"""
智能采样策略模块
硬件配置检测，最优batch_size计算，多种采样策略实现
"""

import psutil
import torch
import pandas as pd
import numpy as np
import time
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
import math

@dataclass
class HardwareInfo:
    """硬件信息"""
    cpu_count: int
    memory_total: float  # GB
    memory_available: float  # GB
    gpu_available: bool
    gpu_memory: float  # GB
    gpu_count: int

@dataclass
class SamplingStrategy:
    """采样策略"""
    strategy_name: str
    sample_size: int
    batch_size: int
    memory_usage_estimate: float
    reasoning: str

@dataclass
class SamplingReport:
    """采样报告"""
    hardware_info: HardwareInfo
    original_data_size: Tuple[int, int]
    sampled_data_size: Tuple[int, int]
    sampling_strategy: SamplingStrategy
    sampling_ratio: float
    processing_time: float

class HardwareDetector:
    """硬件配置检测器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def detect_hardware(self) -> HardwareInfo:
        """检测硬件配置"""
        # CPU信息
        cpu_count = psutil.cpu_count(logical=True)
        
        # 内存信息
        memory = psutil.virtual_memory()
        memory_total = memory.total / (1024**3)  # 转换为GB
        memory_available = memory.available / (1024**3)
        
        # GPU信息
        gpu_available = torch.cuda.is_available()
        gpu_count = 0
        gpu_memory = 0.0
        
        if gpu_available:
            gpu_count = torch.cuda.device_count()
            if gpu_count > 0:
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        
        hardware_info = HardwareInfo(
            cpu_count=cpu_count,
            memory_total=memory_total,
            memory_available=memory_available,
            gpu_available=gpu_available,
            gpu_memory=gpu_memory,
            gpu_count=gpu_count
        )
        
        self.logger.info(f"硬件检测完成: CPU={cpu_count}核, 内存={memory_total:.1f}GB, GPU={gpu_count}个")
        
        return hardware_info

class BatchSizeOptimizer:
    """批次大小优化器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
    
    def calculate_optimal_batch_size(self, data_shape: Tuple[int, int], hardware_info: HardwareInfo, model_complexity: str = 'medium') -> int:
        """计算最优批次大小"""
        n_samples, n_features = data_shape
        
        # 基础内存需求估算（每个样本的内存使用量）
        base_memory_per_sample = self._estimate_memory_per_sample(n_features, model_complexity)
        
        # 可用内存（保留20%作为系统缓冲）
        if hardware_info.gpu_available and hardware_info.gpu_memory > 0:
            available_memory = hardware_info.gpu_memory * 0.8
            self.logger.info(f"使用GPU内存: {available_memory:.1f}GB")
        else:
            available_memory = hardware_info.memory_available * 0.8
            self.logger.info(f"使用CPU内存: {available_memory:.1f}GB")
        
        # 计算理论最大批次大小
        max_batch_size = int(available_memory * 1024 / base_memory_per_sample)
        
        # 应用约束条件
        min_batch_size = 32
        max_batch_size = min(max_batch_size, 2048, n_samples)
        
        # 选择2的幂次，便于GPU优化
        optimal_batch_size = self._round_to_power_of_2(max(min_batch_size, max_batch_size))
        
        self.logger.info(f"计算得出最优批次大小: {optimal_batch_size}")
        
        return optimal_batch_size
    
    def _estimate_memory_per_sample(self, n_features: int, model_complexity: str) -> float:
        """估算每个样本的内存使用量（MB）"""
        # 基础特征内存（float32）
        feature_memory = n_features * 4 / (1024 * 1024)
        
        # 模型复杂度系数
        complexity_multiplier = {
            'simple': 2.0,
            'medium': 4.0,
            'complex': 8.0
        }.get(model_complexity, 4.0)
        
        # 考虑前向传播、反向传播、优化器状态等
        total_memory = feature_memory * complexity_multiplier
        
        return total_memory
    
    def _round_to_power_of_2(self, n: int) -> int:
        """向下舍入到最近的2的幂次"""
        if n <= 0:
            return 32
        return 2 ** int(math.log2(n))

class DataSampler:
    """数据采样器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.sampling_config = config.get('intelligent_sampling', {})
    
    def determine_sampling_strategy(self, df: pd.DataFrame, hardware_info: HardwareInfo, target_column: str = None) -> SamplingStrategy:
        """确定采样策略"""
        n_samples, n_features = df.shape
        
        # 估算数据内存使用量
        memory_usage = self._estimate_data_memory_usage(df)
        memory_threshold = hardware_info.memory_available * self.sampling_config.get('memory_threshold', 80) / 100
        
        self.logger.info(f"数据内存使用量: {memory_usage:.2f}GB, 阈值: {memory_threshold:.2f}GB")
        
        # 确定是否需要采样
        if memory_usage <= memory_threshold:
            # 不需要采样
            batch_size = BatchSizeOptimizer(self.config).calculate_optimal_batch_size(
                (n_samples, n_features), hardware_info
            )
            
            return SamplingStrategy(
                strategy_name='no_sampling',
                sample_size=n_samples,
                batch_size=batch_size,
                memory_usage_estimate=memory_usage,
                reasoning='数据量适中，无需采样'
            )
        
        # 需要采样
        target_memory = memory_threshold * 0.9  # 留10%缓冲
        sampling_ratio = target_memory / memory_usage
        target_samples = int(n_samples * sampling_ratio)
        
        # 应用采样限制
        min_samples = self.sampling_config.get('min_samples', 1000)
        max_samples = self.sampling_config.get('max_samples', 100000)
        target_samples = max(min_samples, min(target_samples, max_samples))
        
        # 选择采样策略
        if target_column and target_column in df.columns:
            strategy_name = 'stratified_sampling'
            reasoning = f'保持类别分布的分层采样，目标样本数: {target_samples}'
        else:
            strategy_name = 'random_sampling'
            reasoning = f'随机采样，目标样本数: {target_samples}'
        
        batch_size = BatchSizeOptimizer(self.config).calculate_optimal_batch_size(
            (target_samples, n_features), hardware_info
        )
        
        return SamplingStrategy(
            strategy_name=strategy_name,
            sample_size=target_samples,
            batch_size=batch_size,
            memory_usage_estimate=target_memory,
            reasoning=reasoning
        )
    
    def apply_sampling(self, df: pd.DataFrame, strategy: SamplingStrategy, target_column: str = None) -> pd.DataFrame:
        """应用采样策略"""
        if strategy.strategy_name == 'no_sampling':
            return df
        
        n_samples = len(df)
        sample_size = min(strategy.sample_size, n_samples)
        
        if strategy.strategy_name == 'random_sampling':
            return df.sample(n=sample_size, random_state=42)
        
        elif strategy.strategy_name == 'stratified_sampling' and target_column:
            try:
                # 分层采样
                _, sampled_df = train_test_split(
                    df, 
                    test_size=sample_size/n_samples,
                    stratify=df[target_column],
                    random_state=42
                )
                return sampled_df
            except ValueError:
                # 如果分层采样失败，回退到随机采样
                self.logger.warning("分层采样失败，回退到随机采样")
                return df.sample(n=sample_size, random_state=42)
        
        elif strategy.strategy_name == 'time_window_sampling':
            # 时间窗口采样（假设有时间列）
            return self._time_window_sampling(df, sample_size)
        
        else:
            # 默认随机采样
            return df.sample(n=sample_size, random_state=42)
    
    def _estimate_data_memory_usage(self, df: pd.DataFrame) -> float:
        """估算数据内存使用量（GB）"""
        memory_usage = df.memory_usage(deep=True).sum()
        return memory_usage / (1024**3)
    
    def _time_window_sampling(self, df: pd.DataFrame, sample_size: int) -> pd.DataFrame:
        """时间窗口采样"""
        # 寻找可能的时间列
        time_columns = df.select_dtypes(include=['datetime64']).columns.tolist()
        
        if not time_columns:
            # 如果没有时间列，回退到随机采样
            return df.sample(n=sample_size, random_state=42)
        
        time_column = time_columns[0]
        
        # 按时间排序并取最近的数据
        df_sorted = df.sort_values(time_column, ascending=False)
        return df_sorted.head(sample_size)

class IntelligentSamplingManager:
    """智能采样管理器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        self.hardware_detector = HardwareDetector()
        self.data_sampler = DataSampler(config)
    
    def optimize_data_for_training(self, df: pd.DataFrame, target_column: str = None) -> Tuple[pd.DataFrame, SamplingReport]:
        """为训练优化数据"""
        start_time = time.time()
        
        self.logger.info("开始智能采样优化")
        
        # 检测硬件配置
        hardware_info = self.hardware_detector.detect_hardware()
        
        # 确定采样策略
        strategy = self.data_sampler.determine_sampling_strategy(df, hardware_info, target_column)
        
        self.logger.info(f"采样策略: {strategy.strategy_name}, {strategy.reasoning}")
        
        # 应用采样
        original_shape = df.shape
        df_sampled = self.data_sampler.apply_sampling(df, strategy, target_column)
        sampled_shape = df_sampled.shape
        
        processing_time = time.time() - start_time
        sampling_ratio = sampled_shape[0] / original_shape[0]
        
        # 生成报告
        report = SamplingReport(
            hardware_info=hardware_info,
            original_data_size=original_shape,
            sampled_data_size=sampled_shape,
            sampling_strategy=strategy,
            sampling_ratio=sampling_ratio,
            processing_time=processing_time
        )
        
        self.logger.info(f"采样完成: {original_shape} -> {sampled_shape} (比例: {sampling_ratio:.2%})")
        
        return df_sampled, report
