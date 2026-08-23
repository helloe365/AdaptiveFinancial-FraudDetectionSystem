"""
隐私信息保护模块
自动识别敏感字段，实现多种脱敏策略，生成处理报告
"""

import re
import hashlib
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime
import json
import random
import string

from .utils import BaseManager, BaseReport, validate_dataframe, validate_column_exists
from .utils import handle_exceptions, log_performance

@dataclass
class SensitiveField:
    """敏感字段信息"""
    column_name: str
    field_type: str
    confidence: float
    sample_values: List[str]
    anonymization_method: str

@dataclass
class AnonymizationReport(BaseReport):
    """脱敏处理报告"""
    total_columns: int = 0
    sensitive_columns: int = 0
    anonymized_columns: int = 0
    sensitive_fields: List[SensitiveField] = None
    processing_summary: Dict[str, Any] = None

    def __post_init__(self):
        super().__post_init__()
        if self.sensitive_fields is None:
            self.sensitive_fields = []
        if self.processing_summary is None:
            self.processing_summary = {}

class SensitiveFieldDetector(BaseManager):
    """敏感字段检测器"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.patterns = self._load_patterns()
    
    def _load_patterns(self) -> Dict[str, List[str]]:
        """加载敏感字段识别模式"""
        return self.config.get('privacy_protection', {}).get('sensitive_field_patterns', {})
    
    def detect_sensitive_fields(self, df: pd.DataFrame) -> List[SensitiveField]:
        """检测敏感字段"""
        sensitive_fields = []
        
        for column in df.columns:
            field_type, confidence = self._classify_column(column, df[column])
            
            if field_type != 'normal' and confidence > 0.5:
                sample_values = self._get_sample_values(df[column])
                
                sensitive_field = SensitiveField(
                    column_name=column,
                    field_type=field_type,
                    confidence=confidence,
                    sample_values=sample_values,
                    anonymization_method=self._recommend_method(field_type)
                )
                sensitive_fields.append(sensitive_field)
                
                self.logger.info(f"检测到敏感字段: {column} (类型: {field_type}, 置信度: {confidence:.2f})")
        
        return sensitive_fields
    
    def _classify_column(self, column_name: str, series: pd.Series) -> Tuple[str, float]:
        """分类列类型"""
        column_lower = column_name.lower()
        
        # 基于列名的模式匹配
        for field_type, patterns in self.patterns.items():
            for pattern in patterns:
                if pattern.lower() in column_lower:
                    return field_type, 0.9
        
        # 基于数据内容的模式匹配
        sample_data = series.dropna().astype(str).head(100).tolist()
        
        # 身份证号检测
        if self._is_id_card(sample_data):
            return 'id_card', 0.8
        
        # 手机号检测
        if self._is_phone_number(sample_data):
            return 'phone', 0.8
        
        # 银行卡号检测
        if self._is_bank_card(sample_data):
            return 'bank_card', 0.8
        
        # 邮箱检测
        if self._is_email(sample_data):
            return 'email', 0.8
        
        return 'normal', 0.0
    
    def _is_id_card(self, sample_data: List[str]) -> bool:
        """检测是否为身份证号"""
        id_pattern = re.compile(r'^\d{15}$|^\d{17}[\dXx]$')
        matches = sum(1 for value in sample_data if id_pattern.match(value))
        return matches / len(sample_data) > 0.7 if sample_data else False
    
    def _is_phone_number(self, sample_data: List[str]) -> bool:
        """检测是否为手机号"""
        phone_pattern = re.compile(r'^1[3-9]\d{9}$')
        matches = sum(1 for value in sample_data if phone_pattern.match(value))
        return matches / len(sample_data) > 0.7 if sample_data else False
    
    def _is_bank_card(self, sample_data: List[str]) -> bool:
        """检测是否为银行卡号"""
        card_pattern = re.compile(r'^\d{16,19}$')
        matches = sum(1 for value in sample_data if card_pattern.match(value))
        return matches / len(sample_data) > 0.7 if sample_data else False
    
    def _is_email(self, sample_data: List[str]) -> bool:
        """检测是否为邮箱"""
        email_pattern = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
        matches = sum(1 for value in sample_data if email_pattern.match(value))
        return matches / len(sample_data) > 0.7 if sample_data else False
    
    def _get_sample_values(self, series: pd.Series, n: int = 3) -> List[str]:
        """获取样本值"""
        sample_values = series.dropna().astype(str).head(n).tolist()
        return sample_values
    
    def _recommend_method(self, field_type: str) -> str:
        """推荐脱敏方法"""
        recommendations = {
            'name': 'mask',
            'id_card': 'hash',
            'phone': 'mask',
            'bank_card': 'hash',
            'email': 'mask',
            'address': 'pseudonymize'
        }
        return recommendations.get(field_type, 'hash')

class DataAnonymizer(BaseManager):
    """数据脱敏器"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.salt = self._generate_salt()
        self._pseudonym_mappings = {}
    
    def _generate_salt(self) -> str:
        """生成随机盐值"""
        return ''.join(random.choices(string.ascii_letters + string.digits, k=16))
    
    def anonymize_dataframe(
        self,
        df: pd.DataFrame,
        sensitive_fields: List[SensitiveField],
        fit: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """对DataFrame进行脱敏处理"""
        df_anonymized = df.copy()
        processing_summary = {}
        
        for field in sensitive_fields:
            column = field.column_name
            method = field.anonymization_method
            
            self.logger.info(f"对字段 {column} 应用 {method} 脱敏方法")
            
            original_values = df_anonymized[column].dropna().nunique()
            
            if method == 'hash':
                df_anonymized[column] = self._hash_anonymize(df_anonymized[column])
            elif method == 'mask':
                df_anonymized[column] = self._mask_anonymize(df_anonymized[column], field.field_type)
            elif method == 'pseudonymize':
                df_anonymized[column] = self._pseudonymize(
                    df_anonymized[column], column, fit
                )
            elif method == 'differential_privacy':
                df_anonymized[column] = self._differential_privacy_anonymize(df_anonymized[column])
            
            anonymized_values = df_anonymized[column].dropna().nunique()
            
            processing_summary[column] = {
                'method': method,
                'field_type': field.field_type,
                'original_unique_values': original_values,
                'anonymized_unique_values': anonymized_values
            }
        
        return df_anonymized, processing_summary
    
    def _hash_anonymize(self, series: pd.Series) -> pd.Series:
        """哈希脱敏"""
        def hash_value(value):
            if pd.isna(value):
                return value
            hash_input = str(value) + self.salt
            return hashlib.sha256(hash_input.encode()).hexdigest()[:16]
        
        return series.apply(hash_value)
    
    def _mask_anonymize(self, series: pd.Series, field_type: str) -> pd.Series:
        """掩码脱敏"""
        def mask_value(value):
            if pd.isna(value):
                return value
            
            value_str = str(value)
            
            if field_type == 'phone':
                # 手机号：保留前3位和后4位
                if len(value_str) == 11:
                    return value_str[:3] + '****' + value_str[-4:]
            elif field_type == 'id_card':
                # 身份证：保留前6位和后4位
                if len(value_str) in [15, 18]:
                    return value_str[:6] + '*' * (len(value_str) - 10) + value_str[-4:]
            elif field_type == 'bank_card':
                # 银行卡：保留前4位和后4位
                if len(value_str) >= 16:
                    return value_str[:4] + '*' * (len(value_str) - 8) + value_str[-4:]
            elif field_type == 'email':
                # 邮箱：保留@前的第一个字符和@后的域名
                if '@' in value_str:
                    local, domain = value_str.split('@', 1)
                    return local[0] + '*' * (len(local) - 1) + '@' + domain
            elif field_type == 'name':
                # 姓名：保留第一个字符
                return value_str[0] + '*' * (len(value_str) - 1)
            
            # 默认掩码：保留前后各1个字符
            if len(value_str) > 2:
                return value_str[0] + '*' * (len(value_str) - 2) + value_str[-1]
            else:
                return '*' * len(value_str)
        
        return series.apply(mask_value)
    
    def _pseudonymize(
        self,
        series: pd.Series,
        column: str = '_default',
        fit: bool = True,
    ) -> pd.Series:
        """伪随机化"""
        if fit:
            self._pseudonym_mappings[column] = {
                value: f"PSEUDO_{i:06d}"
                for i, value in enumerate(series.dropna().unique())
            }
        mapping = self._pseudonym_mappings.get(column, {})
        result = series.map(mapping)
        unknown = series.notna() & result.isna()
        result.loc[unknown] = "PSEUDO_UNKNOWN"
        return result
    
    def _differential_privacy_anonymize(self, series: pd.Series) -> pd.Series:
        """差分隐私脱敏（仅适用于数值型数据）"""
        if not pd.api.types.is_numeric_dtype(series):
            self.logger.warning("差分隐私仅适用于数值型数据，回退到哈希脱敏")
            return self._hash_anonymize(series)
        
        # 添加拉普拉斯噪声
        epsilon = 1.0  # 隐私预算
        sensitivity = series.std()  # 敏感度
        scale = sensitivity / epsilon
        
        noise = np.random.laplace(0, scale, size=len(series))
        return series + noise
    
    def process_amount_fields(self, df: pd.DataFrame, amount_columns: List[str]) -> pd.DataFrame:
        """处理金额字段"""
        df_processed = df.copy()
        
        amount_config = self.config.get('privacy_protection', {}).get('amount_processing', {})
        
        for column in amount_columns:
            if column not in df_processed.columns:
                continue
            
            self.logger.info(f"处理金额字段: {column}")
            
            # 对数变换
            if amount_config.get('log_transform', False):
                df_processed[f"{column}_log"] = np.log1p(df_processed[column].clip(lower=0))
            
            # 分桶处理
            if amount_config.get('binning', False):
                bin_count = amount_config.get('bin_count', 10)
                df_processed[f"{column}_bin"] = pd.cut(df_processed[column], bins=bin_count, labels=False)
        
        return df_processed

class PrivacyProtectionManager(BaseManager):
    """隐私保护管理器"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.detector = SensitiveFieldDetector(config)
        self.anonymizer = DataAnonymizer(config)
        self._fitted_sensitive_fields = None
    
    @handle_exceptions("数据隐私保护")
    @log_performance("数据隐私保护")
    def protect_data(
        self,
        df: pd.DataFrame,
        amount_columns: List[str] = None,
        fit: bool = True,
    ) -> Tuple[pd.DataFrame, AnonymizationReport]:
        """数据隐私保护主流程"""
        validate_dataframe(df)

        # 检测敏感字段
        if fit:
            sensitive_fields = self.detector.detect_sensitive_fields(df)
            self._fitted_sensitive_fields = sensitive_fields
        else:
            if self._fitted_sensitive_fields is None:
                raise RuntimeError("隐私保护器尚未在训练集上拟合")
            sensitive_fields = [
                field for field in self._fitted_sensitive_fields
                if field.column_name in df.columns
            ]

        # 脱敏处理
        df_anonymized, processing_summary = self.anonymizer.anonymize_dataframe(
            df, sensitive_fields, fit=fit
        )

        # 处理金额字段
        if amount_columns:
            df_anonymized = self.anonymizer.process_amount_fields(df_anonymized, amount_columns)

        # 生成报告
        report = AnonymizationReport.create_success_report(
            processing_time=0.0,  # 将由装饰器设置
            total_columns=len(df.columns),
            sensitive_columns=len(sensitive_fields),
            anonymized_columns=len([f for f in sensitive_fields if f.anonymization_method != 'none']),
            sensitive_fields=sensitive_fields,
            processing_summary=processing_summary
        )

        return df_anonymized, report
    
    def save_report(self, report: AnonymizationReport, output_path: str):
        """保存脱敏报告"""
        self._save_json(report.to_dict(), output_path)
        self.logger.info(f"脱敏报告已保存到: {output_path}")
