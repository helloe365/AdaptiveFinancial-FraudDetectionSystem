"""
VAE数据生成自动决策模块
集成数据标准化、VAE数据生成和自动决策功能
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, List, Tuple, Optional, Any
import logging
import time
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler, MinMaxScaler, QuantileTransformer
from sklearn.model_selection import train_test_split
import os
import argparse

@dataclass
class ImbalanceAnalysis:
    """类别不平衡分析结果"""
    total_samples: int
    minority_samples: int
    majority_samples: int
    imbalance_ratio: float
    minority_ratio: float
    imbalance_level: str
    recommendation: str

@dataclass
class VAEGenerationConfig:
    """VAE生成配置"""
    use_vae: bool
    generation_ratio: int
    target_samples: int
    reasoning: str

@dataclass
class NormalizationConfig:
    """数据标准化配置"""
    method: str
    skip_columns: List[str]
    drop_columns: List[str]
    decimal_places: int

@dataclass
class GenerationReport:
    """数据生成报告"""
    imbalance_analysis: ImbalanceAnalysis
    vae_config: VAEGenerationConfig
    normalization_config: NormalizationConfig
    original_distribution: Dict[str, int]
    final_distribution: Dict[str, int]
    generation_time: float
    model_performance: Dict[str, float]
    output_paths: Dict[str, str]

class ImbalanceDetector:
    """类别不平衡检测器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.thresholds = config.get('vae_generation', {}).get('imbalance_thresholds', {})
    
    def analyze_imbalance(self, df: pd.DataFrame, target_column: str) -> ImbalanceAnalysis:
        """分析类别不平衡情况"""
        if target_column not in df.columns:
            raise ValueError(f"目标列 {target_column} 不存在")
        
        # 计算类别分布
        value_counts = df[target_column].value_counts()
        total_samples = len(df)
        
        # 假设少数类是标签为1的类别（诈骗）
        minority_samples = value_counts.get(1, 0)
        majority_samples = value_counts.get(0, total_samples - minority_samples)
        
        minority_ratio = minority_samples / total_samples
        imbalance_ratio = majority_samples / minority_samples if minority_samples > 0 else float('inf')
        
        # 确定不平衡级别
        extreme_threshold = self.thresholds.get('extreme', 0.01)
        moderate_threshold = self.thresholds.get('moderate', 0.1)
        
        if minority_ratio < extreme_threshold:
            imbalance_level = 'extreme'
            recommendation = 'strongly_recommend_vae'
        elif minority_ratio < moderate_threshold:
            imbalance_level = 'moderate'
            recommendation = 'recommend_vae'
        else:
            imbalance_level = 'balanced'
            recommendation = 'no_vae_needed'
        
        analysis = ImbalanceAnalysis(
            total_samples=total_samples,
            minority_samples=minority_samples,
            majority_samples=majority_samples,
            imbalance_ratio=imbalance_ratio,
            minority_ratio=minority_ratio,
            imbalance_level=imbalance_level,
            recommendation=recommendation
        )
        
        self.logger.info(f"类别不平衡分析: 少数类比例={minority_ratio:.4f}, 级别={imbalance_level}")
        
        return analysis

class DataNormalizer:
    """数据标准化处理器"""

    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def normalize_data(self, input_file: str, output_file: str, method: str = 'minmax',
                      skip_columns: List[str] = None, drop_columns: List[str] = None,
                      decimal_places: int = 6) -> Tuple[pd.DataFrame, NormalizationConfig]:
        """
        对CSV文件进行标准化处理

        参数:
        input_file: 输入CSV文件路径
        output_file: 输出CSV文件路径
        method: 标准化方法，可选 'minmax', 'zscore', 'log', 'quantile'
        skip_columns: 需要跳过标准化的列名列表
        drop_columns: 需要删除的列名列表
        decimal_places: 保留的小数位数

        返回:
        标准化后的DataFrame和配置信息
        """
        self.logger.info(f"开始数据标准化: {input_file} -> {output_file}")

        # 读取CSV文件
        df = pd.read_csv(input_file)
        self.logger.info(f"原始数据形状: {df.shape}")

        # 删除指定列（若有）
        if drop_columns:
            existing_columns = [col for col in drop_columns if col in df.columns]
            if existing_columns:
                df = df.drop(columns=existing_columns)
                self.logger.info(f"已删除列: {existing_columns}")

        # 确定需要标准化的列
        all_columns = df.columns.tolist()

        if skip_columns:
            selected_columns = [col for col in all_columns if col not in skip_columns]
        else:
            # 默认跳过标签列
            label_columns = ['Class', 'class', 'label', 'Label']
            skip_columns = [col for col in label_columns if col in all_columns]
            selected_columns = [col for col in all_columns if col not in skip_columns]

        self.logger.info(f"将对以下列进行{method}标准化: {selected_columns}")

        # 根据选择的方法进行标准化
        if method == 'minmax':
            scaler = MinMaxScaler()
            df[selected_columns] = scaler.fit_transform(df[selected_columns])
        elif method == 'zscore':
            scaler = StandardScaler()
            df[selected_columns] = scaler.fit_transform(df[selected_columns])
        elif method == 'log':
            for col in selected_columns:
                if df[col].min() <= 0:
                    df[col] = np.log(df[col] + abs(df[col].min()) + 1)
                else:
                    df[col] = np.log(df[col])
        elif method == 'quantile':
            scaler = QuantileTransformer(output_distribution='normal')
            df[selected_columns] = scaler.fit_transform(df[selected_columns])
        else:
            raise ValueError(f"不支持的标准化方法: {method}")

        # 保留指定小数位数（仅对数值列生效）
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].round(decimal_places)

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        # 保存结果
        df.to_csv(output_file, index=False)
        self.logger.info(f"标准化后的数据已保存至: {output_file}")
        self.logger.info(f"数值列已保留{decimal_places}位小数")

        # 创建配置信息
        norm_config = NormalizationConfig(
            method=method,
            skip_columns=skip_columns or [],
            drop_columns=drop_columns or [],
            decimal_places=decimal_places
        )

        return df, norm_config

class VAEDecisionMaker:
    """VAE决策器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.generation_ratios = config.get('vae_generation', {}).get('generation_ratios', {})
    
    def make_generation_decision(self, analysis: ImbalanceAnalysis) -> VAEGenerationConfig:
        """做出VAE生成决策"""
        
        if analysis.imbalance_level == 'extreme':
            use_vae = True
            generation_ratio = self.generation_ratios.get('extreme_imbalance', 9)
            target_samples = analysis.majority_samples // generation_ratio
            reasoning = f"极度不平衡(少数类比例{analysis.minority_ratio:.4f})，使用VAE生成1:{generation_ratio}比例数据"
            
        elif analysis.imbalance_level == 'moderate':
            use_vae = True
            generation_ratio = self.generation_ratios.get('moderate_imbalance', 4)
            target_samples = analysis.majority_samples // generation_ratio
            reasoning = f"中度不平衡(少数类比例{analysis.minority_ratio:.4f})，使用VAE生成1:{generation_ratio}比例数据"
            
        else:
            use_vae = False
            generation_ratio = 1
            target_samples = analysis.minority_samples
            reasoning = f"数据相对平衡(少数类比例{analysis.minority_ratio:.4f})，无需VAE生成"
        
        config = VAEGenerationConfig(
            use_vae=use_vae,
            generation_ratio=generation_ratio,
            target_samples=target_samples,
            reasoning=reasoning
        )
        
        self.logger.info(f"VAE决策: {reasoning}")
        
        return config

class AdaptiveFraudVAE(nn.Module):
    """自适应诈骗VAE模型"""
    
    def __init__(self, input_dim: int, latent_dim: int = 20, hidden_dim: int = 128):
        super(AdaptiveFraudVAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, input_dim)
        )
    
    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

class FraudVAE(nn.Module):
    """诈骗数据VAE模型"""

    def __init__(self, input_dim, latent_dim=20, hidden_dim=128):
        super(FraudVAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        # 编码器
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )

        # 均值和方差
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

    def generate_samples(self, n_samples, device):
        """生成样本"""
        self.eval()
        with torch.no_grad():
            z = torch.randn(n_samples, self.latent_dim).to(device)
            generated = self.decode(z)
        return generated.cpu().numpy()

class FraudDataGenerator:
    """诈骗数据生成器（兼容原有接口）"""

    def __init__(self, input_dim, device='cpu'):
        self.device = device
        self.vae = FraudVAE(input_dim).to(device)
        self.scaler = StandardScaler()
        self.is_fitted = False

        # 输出设备信息
        self._print_device_info()

    def _print_device_info(self):
        """输出设备信息"""
        import platform
        import psutil

        if self.device.type == 'cuda':
            # GPU信息
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
            gpu_memory_allocated = torch.cuda.memory_allocated(0) / (1024**3)  # GB
            gpu_memory_cached = torch.cuda.memory_reserved(0) / (1024**3)  # GB

            print(f"[DEVICE] FraudDataGenerator使用GPU加速: {gpu_name} (显存: {gpu_memory:.1f}GB)")
            print(f"[DEVICE] GPU详细信息: 已分配显存 {gpu_memory_allocated:.1f}GB, 缓存显存 {gpu_memory_cached:.1f}GB")
        else:
            # CPU信息
            cpu_name = platform.processor() or "Unknown CPU"
            cpu_cores = psutil.cpu_count(logical=False)
            cpu_threads = psutil.cpu_count(logical=True)
            memory_info = psutil.virtual_memory()
            total_memory = memory_info.total / (1024**3)  # GB

            print(f"[DEVICE] FraudDataGenerator使用CPU计算: {cpu_cores}核{cpu_threads}线程 (内存: {total_memory:.1f}GB)")

    def fit(self, fraud_data, epochs=300, batch_size=32, lr=1e-3):
        """训练VAE模型学习诈骗数据分布"""
        print(f"开始训练VAE模型，诈骗样本数: {len(fraud_data)}")

        # 数据标准化
        fraud_data_scaled = self.scaler.fit_transform(fraud_data)

        # 创建数据加载器
        dataset = TensorDataset(torch.FloatTensor(fraud_data_scaled))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # 优化器
        optimizer = torch.optim.Adam(self.vae.parameters(), lr=lr)

        # 训练循环
        self.vae.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_idx, (data,) in enumerate(dataloader):
                data = data.to(self.device)

                optimizer.zero_grad()
                recon_data, mu, logvar = self.vae(data)
                loss = self._vae_loss(recon_data, data, mu, logvar)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            if epoch % 50 == 0:
                avg_loss = total_loss / len(dataloader)
                print(f'Epoch {epoch}, Average Loss: {avg_loss:.4f}')

        self.is_fitted = True
        print("VAE模型训练完成")

    def _vae_loss(self, recon_x, x, mu, logvar, beta=1.0):
        """VAE损失函数"""
        # 重构损失
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')

        # KL散度损失
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        return recon_loss + beta * kl_loss

    def generate_fraud_samples(self, n_samples):
        """生成指定数量的诈骗样本"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练，请先调用fit方法")

        print(f"生成 {n_samples} 个合成诈骗样本")
        generated_scaled = self.vae.generate_samples(n_samples, self.device)

        # 反标准化
        generated_samples = self.scaler.inverse_transform(generated_scaled)

        return generated_samples

class AdaptiveVAEGenerator:
    """自适应VAE生成器"""

    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vae_params = config.get('vae_generation', {}).get('model_params', {})

        # 输出设备信息
        self._print_device_info()

        self.vae = None
        self.scaler = StandardScaler()
        self.is_fitted = False

    def _print_device_info(self):
        """输出设备信息"""
        import platform
        import psutil

        if self.device.type == 'cuda':
            # GPU信息
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
            gpu_memory_allocated = torch.cuda.memory_allocated(0) / (1024**3)  # GB
            gpu_memory_cached = torch.cuda.memory_reserved(0) / (1024**3)  # GB

            self.logger.info(f"[DEVICE] VAE使用GPU加速: {gpu_name} (显存: {gpu_memory:.1f}GB)")
            self.logger.info(f"[DEVICE] GPU详细信息: 已分配显存 {gpu_memory_allocated:.1f}GB, 缓存显存 {gpu_memory_cached:.1f}GB")
            print(f"[DEVICE] VAE使用GPU加速: {gpu_name} (显存: {gpu_memory:.1f}GB)")
        else:
            # CPU信息
            cpu_name = platform.processor() or "Unknown CPU"
            cpu_cores = psutil.cpu_count(logical=False)
            cpu_threads = psutil.cpu_count(logical=True)
            memory_info = psutil.virtual_memory()
            total_memory = memory_info.total / (1024**3)  # GB

            self.logger.info(f"[DEVICE] VAE使用CPU计算: {cpu_cores}核{cpu_threads}线程 (内存: {total_memory:.1f}GB)")
            print(f"[DEVICE] VAE使用CPU计算: {cpu_cores}核{cpu_threads}线程 (内存: {total_memory:.1f}GB)")
    
    def fit(self, fraud_data: np.ndarray) -> Dict[str, float]:
        """训练VAE模型"""
        self.logger.info(f"开始训练VAE模型，诈骗样本数: {len(fraud_data)}")
        
        if len(fraud_data) < 10:
            raise ValueError("诈骗样本数量太少，无法训练VAE模型")
        
        # 数据标准化
        fraud_data_scaled = self.scaler.fit_transform(fraud_data)
        
        # 初始化模型
        input_dim = fraud_data.shape[1]
        latent_dim = self.vae_params.get('latent_dim', 20)
        hidden_dim = self.vae_params.get('hidden_dim', 128)
        
        self.vae = FraudVAE(input_dim, latent_dim, hidden_dim).to(self.device)
        
        # 训练参数
        epochs = self.vae_params.get('epochs', 300)
        batch_size = min(self.vae_params.get('batch_size', 32), len(fraud_data))
        lr = self.vae_params.get('learning_rate', 0.001)
        
        # 创建数据加载器
        dataset = TensorDataset(torch.FloatTensor(fraud_data_scaled))
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # 优化器
        optimizer = torch.optim.Adam(self.vae.parameters(), lr=lr)
        
        # 训练循环
        self.vae.train()
        total_losses = []
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            batch_count = 0
            
            for (data,) in dataloader:
                data = data.to(self.device)
                
                optimizer.zero_grad()
                recon_data, mu, logvar = self.vae(data)
                loss = self._vae_loss(recon_data, data, mu, logvar)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                batch_count += 1
            
            avg_loss = epoch_loss / batch_count
            total_losses.append(avg_loss)
            
            if epoch % 50 == 0:
                self.logger.info(f'VAE训练 Epoch {epoch}, Loss: {avg_loss:.4f}')
        
        self.is_fitted = True
        
        # 返回训练性能指标
        performance = {
            'final_loss': total_losses[-1],
            'min_loss': min(total_losses),
            'loss_reduction': (total_losses[0] - total_losses[-1]) / total_losses[0]
        }
        
        self.logger.info(f"VAE训练完成，最终损失: {performance['final_loss']:.4f}")
        
        return performance
    
    def generate_samples(self, n_samples: int) -> np.ndarray:
        """生成合成样本"""
        if not self.is_fitted:
            raise ValueError("模型未训练，请先调用fit方法")
        
        self.vae.eval()
        generated_samples = []
        
        with torch.no_grad():
            # 分批生成以避免内存问题
            batch_size = min(1000, n_samples)
            n_batches = (n_samples + batch_size - 1) // batch_size
            
            for i in range(n_batches):
                current_batch_size = min(batch_size, n_samples - i * batch_size)
                
                # 从潜在空间采样
                z = torch.randn(current_batch_size, self.vae.latent_dim).to(self.device)
                
                # 生成数据
                generated = self.vae.decode(z)
                generated_samples.append(generated.cpu().numpy())
        
        # 合并所有批次
        all_generated = np.vstack(generated_samples)
        
        # 反标准化
        generated_original_scale = self.scaler.inverse_transform(all_generated)
        
        self.logger.info(f"成功生成 {len(generated_original_scale)} 个合成诈骗样本")
        
        return generated_original_scale
    
    def _vae_loss(self, recon_x, x, mu, logvar, beta=1.0):
        """VAE损失函数"""
        # 重构损失
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')
        
        # KL散度损失
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        return recon_loss + beta * kl_loss
    
    def save_model(self, save_path: str):
        """保存模型"""
        if not self.is_fitted:
            raise ValueError("模型未训练，无法保存")
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        torch.save({
            'model_state_dict': self.vae.state_dict(),
            'scaler': self.scaler,
            'model_params': {
                'input_dim': self.vae.input_dim,
                'latent_dim': self.vae.latent_dim,
                'hidden_dim': self.vae.encoder[0].in_features
            }
        }, save_path)
        
        self.logger.info(f"VAE模型已保存到: {save_path}")
    
    def load_model(self, load_path: str):
        """加载模型"""
        checkpoint = torch.load(load_path, map_location=self.device)
        
        # 重建模型
        params = checkpoint['model_params']
        self.vae = FraudVAE(
            params['input_dim'],
            params['latent_dim'],
            params['hidden_dim']
        ).to(self.device)
        
        # 加载权重和标准化器
        self.vae.load_state_dict(checkpoint['model_state_dict'])
        self.scaler = checkpoint['scaler']
        self.is_fitted = True
        
        self.logger.info(f"VAE模型已从 {load_path} 加载")

class VAEAutoGenerationManager:
    """VAE自动生成管理器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)

        self.data_normalizer = DataNormalizer(config)
        self.imbalance_detector = ImbalanceDetector(config)
        self.decision_maker = VAEDecisionMaker(config)
        self.vae_generator = AdaptiveVAEGenerator(config)
    
    def auto_generate_data(self, df: pd.DataFrame, target_column: str) -> Tuple[pd.DataFrame, GenerationReport]:
        """自动数据生成主流程"""
        start_time = time.time()
        
        self.logger.info("开始VAE自动数据生成分析")
        
        # 1. 分析类别不平衡
        imbalance_analysis = self.imbalance_detector.analyze_imbalance(df, target_column)
        
        # 2. 做出生成决策
        vae_config = self.decision_maker.make_generation_decision(imbalance_analysis)
        
        original_distribution = df[target_column].value_counts().to_dict()
        
        # 3. 执行数据生成（如果需要）
        if vae_config.use_vae:
            df_augmented, model_performance = self._execute_vae_generation(df, target_column, vae_config)
        else:
            df_augmented = df.copy()
            model_performance = {'message': 'VAE generation not needed'}
        
        final_distribution = df_augmented[target_column].value_counts().to_dict()
        generation_time = time.time() - start_time
        
        # 4. 生成报告
        report = GenerationReport(
            imbalance_analysis=imbalance_analysis,
            vae_config=vae_config,
            normalization_config=NormalizationConfig('none', [], [], 6),  # 占位符
            original_distribution=original_distribution,
            final_distribution=final_distribution,
            generation_time=generation_time,
            model_performance=model_performance,
            output_paths={}  # 占位符
        )
        
        self.logger.info(f"VAE自动生成完成，耗时 {generation_time:.2f}秒")
        
        return df_augmented, report
    
    def _execute_vae_generation(self, df: pd.DataFrame, target_column: str, vae_config: VAEGenerationConfig) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """执行VAE数据生成"""
        # 提取诈骗样本
        fraud_data = df[df[target_column] == 1].drop(columns=[target_column]).values
        normal_data = df[df[target_column] == 0]
        
        # 训练VAE
        model_performance = self.vae_generator.fit(fraud_data)
        
        # 生成合成样本
        generated_fraud = self.vae_generator.generate_samples(vae_config.target_samples)
        
        # 创建生成数据的DataFrame
        feature_columns = df.drop(columns=[target_column]).columns
        generated_df = pd.DataFrame(generated_fraud, columns=feature_columns)
        generated_df[target_column] = 1
        
        # 合并数据
        df_augmented = pd.concat([normal_data, generated_df], ignore_index=True)
        
        self.logger.info(f"生成了 {len(generated_df)} 个合成诈骗样本")
        
        return df_augmented, model_performance

    def process_complete_pipeline(self, input_file: str, dataset_name: str,
                                 normalization_method: str = 'minmax',
                                 skip_columns: List[str] = None,
                                 drop_columns: List[str] = None,
                                 runs: int = 1,
                                 data_format: int = 0) -> GenerationReport:
        """
        完整的数据处理流程：标准化 -> VAE生成 -> 保存训练数据

        参数:
        input_file: 原始数据文件路径
        dataset_name: 数据集名称
        normalization_method: 标准化方法
        skip_columns: 跳过标准化的列
        drop_columns: 删除的列
        runs: 生成数据的轮数
        data_format: 数据格式 (0: CSV, 1: SVM)

        返回:
        生成报告
        """
        start_time = time.time()
        self.logger.info(f"开始完整数据处理流程: {input_file}")

        # 1. 数据标准化
        normalized_file = f"./dataset/{dataset_name}.csv"
        df_normalized, norm_config = self.data_normalizer.normalize_data(
            input_file, normalized_file, normalization_method,
            skip_columns, drop_columns
        )

        # 2. 分析类别不平衡
        target_column = 'Class' if 'Class' in df_normalized.columns else 'class'
        imbalance_analysis = self.imbalance_detector.analyze_imbalance(df_normalized, target_column)

        # 3. 做出生成决策
        vae_config = self.decision_maker.make_generation_decision(imbalance_analysis)

        # 4. 生成训练数据
        output_paths = self._generate_training_data(
            df_normalized, dataset_name, target_column, vae_config, runs, data_format
        )

        generation_time = time.time() - start_time

        # 5. 生成报告
        report = GenerationReport(
            imbalance_analysis=imbalance_analysis,
            vae_config=vae_config,
            normalization_config=norm_config,
            original_distribution=df_normalized[target_column].value_counts().to_dict(),
            final_distribution=df_normalized[target_column].value_counts().to_dict(),
            generation_time=generation_time,
            model_performance={'message': 'Training data generated successfully'},
            output_paths=output_paths
        )

        self.logger.info(f"完整数据处理流程完成，耗时 {generation_time:.2f}秒")

        return report

    def _generate_training_data(self, df: pd.DataFrame, dataset_name: str,
                               target_column: str, vae_config: VAEGenerationConfig,
                               runs: int, data_format: int) -> Dict[str, str]:
        """生成训练数据"""
        output_paths = {}

        # 创建输出目录
        train_data_dir = f'./dataset/{dataset_name}/train'
        test_data_dir = f'./dataset/{dataset_name}/test'
        os.makedirs(train_data_dir, exist_ok=True)
        os.makedirs(test_data_dir, exist_ok=True)

        # 提取特征和标签
        X = df.drop(columns=[target_column]).values
        y = df[target_column].values

        # 分离诈骗和正常样本
        fraud_indices = np.where(y == 1)[0]
        normal_indices = np.where(y == 0)[0]

        fraud_data = X[fraud_indices]
        normal_data = X[normal_indices]

        self.logger.info(f"原始数据: 诈骗样本 {len(fraud_indices)}, 正常样本 {len(normal_indices)}")

        for run in range(runs):
            self.logger.info(f"生成第 {run+1} 轮数据")

            # 分割正常数据为训练集和测试集
            normal_train, normal_test, _, _ = train_test_split(
                normal_data, np.zeros(len(normal_data)),
                test_size=0.2, random_state=42
            )

            # 分割诈骗数据为训练集和测试集
            fraud_train, fraud_test, _, _ = train_test_split(
                fraud_data, np.ones(len(fraud_data)),
                test_size=0.2, random_state=42
            )

            # 构建测试集
            x_test = np.vstack([fraud_test, normal_test])
            y_test = np.hstack([np.ones(len(fraud_test)), np.zeros(len(normal_test))])

            # 保存测试数据
            test_filename = f"test_data_run{run+1}.npz"
            test_path = os.path.join(test_data_dir, test_filename)

            np.savez(test_path,
                    x_test=x_test,
                    y_test=y_test,
                    fraud_indices=np.where(y_test == 1)[0],
                    normal_indices=np.where(y_test == 0)[0])

            output_paths[f'test_run_{run+1}'] = test_path
            self.logger.info(f"测试数据已保存到: {test_path}")

            # 根据VAE配置决定是否生成数据
            if vae_config.use_vae and len(fraud_train) > 0:
                # 使用VAE生成数据
                self.logger.info("训练诈骗数据生成器...")

                # 训练VAE生成器
                from .train_model.model import get_device
                device = get_device()
                generator = FraudDataGenerator(X.shape[1], device)
                generator.fit(fraud_train, epochs=300, batch_size=32)

                # 计算需要生成的诈骗样本数量
                n_normal_train = len(normal_train)
                if vae_config.generation_ratio == 9:  # 1:9比例
                    n_generated_fraud = n_normal_train // 9
                elif vae_config.generation_ratio == 4:  # 1:4比例
                    n_generated_fraud = n_normal_train // 4
                else:
                    n_generated_fraud = vae_config.target_samples

                self.logger.info(f"生成 {n_generated_fraud} 个合成诈骗样本用于训练")
                generated_fraud = generator.generate_fraud_samples(n_generated_fraud)

                # 构建训练集：生成的诈骗数据 + 正常数据
                x_train = np.vstack([generated_fraud, normal_train])
                y_train = np.hstack([np.ones(n_generated_fraud), np.zeros(len(normal_train))])

                self.logger.info(f"训练集: 生成诈骗样本 {n_generated_fraud}, 正常样本 {len(normal_train)}")
            else:
                # 不使用VAE生成数据
                self.logger.info("使用原始数据，不进行数据均衡...")
                x_train = np.vstack([fraud_train, normal_train])
                y_train = np.hstack([np.ones(len(fraud_train)), np.zeros(len(normal_train))])

                self.logger.info(f"训练集: 诈骗样本 {len(fraud_train)}, 正常样本 {len(normal_train)}")

            # 保存训练数据
            train_filename = f"train_data_run{run+1}.npz"
            train_path = os.path.join(train_data_dir, train_filename)

            np.savez(train_path,
                    x_train=x_train,
                    y_train=y_train,
                    fraud_indices=np.where(y_train == 1)[0],
                    normal_indices=np.where(y_train == 0)[0])

            output_paths[f'train_run_{run+1}'] = train_path
            self.logger.info(f"训练数据已保存到: {train_path}")

            self.logger.info(f"第 {run+1} 轮数据生成完成")
            self.logger.info("=" * 50)

        return output_paths

def main():
    """主函数，支持命令行调用"""
    parser = argparse.ArgumentParser(description='VAE数据生成自动决策模块')
    parser.add_argument('--input_file', type=str, required=True, help='输入CSV文件路径')
    parser.add_argument('--dataset_name', type=str, required=True, help='数据集名称')
    parser.add_argument('--method', type=str, default='minmax',
                        choices=['minmax', 'zscore', 'log', 'quantile'],
                        help='标准化方法，默认为minmax')
    parser.add_argument('--skip_columns', nargs='+', type=str, default=['Class'],
                        help='需要跳过标准化的列名列表，用空格分隔')
    parser.add_argument('--drop_columns', nargs='+', type=str, default=[],
                        help='需要删除的列名列表，用空格分隔')
    parser.add_argument('--decimal_places', type=int, default=6,
                        help='保留的小数位数，默认为6位')
    parser.add_argument('--runs', type=int, default=1, help='生成数据的轮数')
    parser.add_argument('--data_format', type=int, choices=[0, 1], default=0,
                        help='数据格式 (0: CSV, 1: SVM)')

    args = parser.parse_args()

    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # 默认配置
    config = {
        'vae_generation': {
            'imbalance_thresholds': {
                'extreme': 0.01,
                'moderate': 0.1
            },
            'model_params': {
                'latent_dim': 20,
                'hidden_dim': 128,
                'epochs': 300,
                'batch_size': 32,
                'learning_rate': 0.001
            },
            'generation_ratios': {
                'extreme_imbalance': 9,
                'moderate_imbalance': 4
            }
        }
    }

    # 创建管理器并执行完整流程
    manager = VAEAutoGenerationManager(config)

    try:
        report = manager.process_complete_pipeline(
            input_file=args.input_file,
            dataset_name=args.dataset_name,
            normalization_method=args.method,
            skip_columns=args.skip_columns,
            drop_columns=args.drop_columns,
            runs=args.runs,
            data_format=args.data_format
        )

        print("\n" + "="*50)
        print("数据处理完成!")
        print(f"类别不平衡级别: {report.imbalance_analysis.imbalance_level}")
        print(f"是否使用VAE: {report.vae_config.use_vae}")
        print(f"处理时间: {report.generation_time:.2f}秒")
        print(f"输出文件: {list(report.output_paths.values())}")
        print("="*50)

    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        raise

if __name__ == "__main__":
    main()
