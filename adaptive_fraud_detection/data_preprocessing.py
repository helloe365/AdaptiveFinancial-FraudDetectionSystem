"""
智能数据预处理模块
自动处理缺失值、异常值，特征工程，标准化方法自动选择
支持数据集类型识别和性能优化
"""

import pandas as pd
import numpy as np
import re
import time
import logging
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, QuantileTransformer,
    LabelEncoder, OneHotEncoder, TargetEncoder
)
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from .utils import BaseManager, BaseReport, validate_dataframe, validate_column_exists
from .utils import handle_exceptions, log_performance
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


def split_train_validation_test(
    df: pd.DataFrame,
    target_column: str,
    validation_size: float = 0.1,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, pd.DataFrame]:
    """Split labelled data before any learned preprocessing."""
    if target_column not in df.columns:
        raise ValueError(f"目标列不存在: {target_column}")
    if validation_size < 0 or test_size <= 0 or validation_size + test_size >= 1:
        raise ValueError("验证集和测试集比例无效")

    stratify = df[target_column]
    try:
        train_validation, test = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify,
        )
    except ValueError:
        train_validation, test = train_test_split(
            df,
            test_size=test_size,
            random_state=random_state,
        )

    relative_validation_size = validation_size / (1 - test_size)
    try:
        train, validation = train_test_split(
            train_validation,
            test_size=relative_validation_size,
            random_state=random_state,
            stratify=train_validation[target_column],
        )
    except ValueError:
        train, validation = train_test_split(
            train_validation,
            test_size=relative_validation_size,
            random_state=random_state,
        )

    return {
        'train': train.copy(),
        'validation': validation.copy(),
        'test': test.copy(),
    }

def _calculate_iqr_bounds(series: pd.Series, threshold: float = 1.5) -> Tuple[float, float]:
    """计算IQR边界的工具函数"""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - threshold * IQR
    upper_bound = Q3 + threshold * IQR
    return lower_bound, upper_bound

@dataclass
class DatasetTypeInfo:
    """数据集类型信息"""
    dataset_type: str
    confidence: float
    characteristics: Dict[str, Any]
    recommended_steps: List[str]
    skip_steps: List[str]

@dataclass
class PreprocessingReport(BaseReport):
    """预处理报告"""
    dataset_type_info: Optional[DatasetTypeInfo] = None
    missing_value_handling: Dict[str, str] = None
    outlier_detection: Dict[str, Any] = None
    feature_engineering: Dict[str, Any] = None
    normalization: Dict[str, str] = None
    feature_selection: Dict[str, Any] = None
    final_feature_count: int = 0
    skipped_steps: List[str] = None
    performance_optimization: Dict[str, Any] = None

    def __post_init__(self):
        super().__post_init__()
        if self.missing_value_handling is None:
            self.missing_value_handling = {}
        if self.outlier_detection is None:
            self.outlier_detection = {}
        if self.feature_engineering is None:
            self.feature_engineering = {}
        if self.normalization is None:
            self.normalization = {}
        if self.feature_selection is None:
            self.feature_selection = {}
        if self.skipped_steps is None:
            self.skipped_steps = []
        if self.performance_optimization is None:
            self.performance_optimization = {}

class DatasetTypeDetector:
    """数据集类型检测器"""

    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.known_datasets = config.get('data_preprocessing', {}).get('known_datasets', {})

    def detect_dataset_type(self, df: pd.DataFrame, target_column: str = None) -> DatasetTypeInfo:
        """检测数据集类型"""
        self.logger.info("开始检测数据集类型...")

        # 检查是否为信用卡诈骗检测数据集
        creditcard_info = self._check_creditcard_fraud_dataset(df, target_column)
        if creditcard_info.confidence > 0.8:
            self.logger.info(f"检测到信用卡诈骗数据集，置信度: {creditcard_info.confidence:.2f}")
            return creditcard_info

        # 检查其他已知数据集类型
        # 可以在这里添加更多数据集类型的检测

        # 默认为未知数据集
        return DatasetTypeInfo(
            dataset_type='unknown',
            confidence=0.0,
            characteristics={
                'requires_full_preprocessing': True,
                'data_quality_unknown': True
            },
            recommended_steps=['missing_values', 'outlier_detection', 'feature_engineering', 'normalization', 'feature_selection'],
            skip_steps=[]
        )

    def _check_creditcard_fraud_dataset(self, df: pd.DataFrame, target_column: str = None) -> DatasetTypeInfo:
        """检查是否为信用卡诈骗检测数据集"""
        creditcard_config = self.known_datasets.get('creditcard_fraud', {})
        feature_patterns = creditcard_config.get('feature_patterns', [])
        min_feature_match = creditcard_config.get('min_feature_match', 25)
        characteristics = creditcard_config.get('characteristics', {})
        skip_steps = creditcard_config.get('skip_steps', [])

        columns = df.columns.tolist()
        matched_features = 0

        # 检查特征模式匹配
        for pattern in feature_patterns:
            pattern_matches = len([col for col in columns if re.match(pattern, col)])
            matched_features += pattern_matches

        # 计算置信度
        confidence = min(matched_features / min_feature_match, 1.0)

        # 额外验证
        extra_checks = []

        # 检查是否有PCA特征（V1-V28）
        v_features = [col for col in columns if re.match(r'^V[0-9]+$', col)]
        if len(v_features) >= 20:
            extra_checks.append('has_pca_features')
            confidence += 0.1

        # 检查目标变量是否为二元
        if target_column and target_column in df.columns:
            unique_values = df[target_column].nunique()
            if unique_values == 2:
                extra_checks.append('binary_target')
                confidence += 0.1

        # 检查是否缺少缺失值（已预处理的标志）
        if df.isnull().sum().sum() == 0:
            extra_checks.append('no_missing_values')
            confidence += 0.1

        # 检查数值特征的分布（是否已标准化）
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_column in numerical_cols:
            numerical_cols.remove(target_column)

        if len(numerical_cols) > 0:
            # 检查是否接近标准正态分布
            sample_cols = numerical_cols[:5]  # 采样检查
            normalized_count = 0
            for col in sample_cols:
                mean_val = df[col].mean()
                std_val = df[col].std()
                if abs(mean_val) < 0.1 and 0.8 < std_val < 1.2:
                    normalized_count += 1

            if normalized_count >= len(sample_cols) * 0.6:
                extra_checks.append('appears_normalized')
                confidence += 0.1

        confidence = min(confidence, 1.0)

        return DatasetTypeInfo(
            dataset_type='creditcard_fraud' if confidence > 0.8 else 'unknown',
            confidence=confidence,
            characteristics={
                **characteristics,
                'matched_features': matched_features,
                'total_features': len(columns),
                'extra_checks': extra_checks,
                'v_features_count': len(v_features)
            },
            recommended_steps=['missing_values', 'basic_validation'] if confidence > 0.8 else ['missing_values', 'outlier_detection', 'feature_engineering', 'normalization', 'feature_selection'],
            skip_steps=skip_steps if confidence > 0.8 else []
        )

class MissingValueHandler:
    """缺失值处理器"""

    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.strategies = config.get('data_preprocessing', {}).get('missing_value_strategies', {})

    def handle_missing_values(self, df: pd.DataFrame, target_column: str = None, fast_mode: bool = False) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """处理缺失值"""
        start_time = time.time()

        # 快速检查是否有缺失值
        total_missing = df.isnull().sum().sum()
        if total_missing == 0:
            self.logger.info("数据无缺失值，跳过缺失值处理")
            return df, {'status': 'no_missing_values', 'processing_time': time.time() - start_time}

        self.logger.info(f"检测到 {total_missing} 个缺失值，开始处理...")

        df_processed = df.copy()
        handling_report = {}

        for column in df.columns:
            if column == target_column:
                continue

            missing_ratio = df[column].isnull().sum() / len(df)

            if missing_ratio == 0:
                handling_report[column] = 'no_missing'
                continue

            if missing_ratio > 0.5:
                # 缺失值超过50%，考虑删除列
                self.logger.warning(f"列 {column} 缺失值比例 {missing_ratio:.2%}，建议删除")
                handling_report[column] = 'high_missing_ratio'
                continue

            # 根据数据类型选择处理策略
            if pd.api.types.is_numeric_dtype(df[column]):
                if fast_mode:
                    strategy = self.strategies.get('default_numerical', 'median')
                else:
                    strategy = self._select_numerical_strategy(df[column])
                df_processed[column] = self._apply_numerical_strategy(df_processed[column], strategy)
            else:
                if fast_mode:
                    strategy = self.strategies.get('default_categorical', 'mode')
                else:
                    strategy = self._select_categorical_strategy(df[column])
                df_processed[column] = self._apply_categorical_strategy(df_processed[column], strategy)

            handling_report[column] = strategy
            if not fast_mode:
                self.logger.info(f"列 {column} 使用 {strategy} 策略处理缺失值")

        processing_time = time.time() - start_time
        handling_report['processing_time'] = processing_time

        return df_processed, handling_report
    
    def _select_numerical_strategy(self, series: pd.Series) -> str:
        """选择数值型缺失值处理策略"""
        # 检查数据分布
        if self._is_normal_distributed(series):
            return 'mean'
        elif self._has_outliers(series):
            return 'median'
        else:
            return self.strategies.get('default_numerical', 'median')
    
    def _select_categorical_strategy(self, series: pd.Series) -> str:
        """选择类别型缺失值处理策略"""
        return self.strategies.get('default_categorical', 'mode')
    
    def _is_normal_distributed(self, series: pd.Series) -> bool:
        """检查是否正态分布"""
        try:
            _, p_value = stats.normaltest(series.dropna())
            return p_value > 0.05
        except:
            return False
    
    def _has_outliers(self, series: pd.Series) -> bool:
        """检查是否有异常值"""
        lower_bound, upper_bound = _calculate_iqr_bounds(series, 1.5)
        outliers = ((series < lower_bound) | (series > upper_bound)).sum()
        return outliers > len(series) * 0.05
    
    def _apply_numerical_strategy(self, series: pd.Series, strategy: str) -> pd.Series:
        """应用数值型处理策略"""
        if strategy == 'mean':
            return series.fillna(series.mean())
        elif strategy == 'median':
            return series.fillna(series.median())
        elif strategy == 'mode':
            return series.fillna(series.mode().iloc[0] if not series.mode().empty else 0)
        elif strategy == 'interpolate':
            return series.interpolate()
        else:
            return series.fillna(series.median())
    
    def _apply_categorical_strategy(self, series: pd.Series, strategy: str) -> pd.Series:
        """应用类别型处理策略"""
        if strategy == 'mode':
            mode_value = series.mode().iloc[0] if not series.mode().empty else 'unknown'
            return series.fillna(mode_value)
        elif strategy == 'unknown':
            return series.fillna('unknown')
        else:
            return series.fillna('unknown')

class OutlierDetector:
    """异常值检测器"""

    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.outlier_config = config.get('data_preprocessing', {}).get('outlier_detection', {})

    def detect_and_handle_outliers(self, df: pd.DataFrame, target_column: str = None, fast_mode: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """检测和处理异常值"""
        start_time = time.time()

        if fast_mode:
            self.logger.info("快速模式：跳过异常值检测")
            return df, {'status': 'skipped_fast_mode', 'processing_time': time.time() - start_time}

        df_processed = df.copy()
        outlier_report = {}

        numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_column in numerical_columns:
            numerical_columns.remove(target_column)

        # 性能优化：对于大数据集，采样检测
        sample_size = self.outlier_config.get('sample_size_for_detection', 10000)
        use_sampling = len(df) > sample_size

        if use_sampling:
            self.logger.info(f"数据集较大({len(df)}行)，使用采样检测异常值")
            sample_df = df.sample(n=sample_size, random_state=42)
        else:
            sample_df = df

        for column in numerical_columns:
            if use_sampling:
                # 在采样数据上检测异常值模式
                outliers_iqr = self._detect_outliers_iqr(sample_df[column])
                outlier_ratio_sample = outliers_iqr.sum() / len(sample_df)

                # 如果采样中异常值比例很低，跳过该列的处理
                if outlier_ratio_sample < 0.005:  # 0.5%
                    outlier_report[column] = {
                        'outlier_count': 0,
                        'outlier_ratio': 0,
                        'status': 'low_outlier_ratio_in_sample'
                    }
                    continue

            # 完整检测
            outliers_iqr = self._detect_outliers_iqr(df[column])
            outliers_zscore = self._detect_outliers_zscore(df[column])

            # 对于大数据集，跳过计算密集的孤立森林
            if not use_sampling:
                outliers_isolation = self._detect_outliers_isolation_forest(df[[column]])
                outliers_combined = outliers_iqr | outliers_zscore | outliers_isolation
            else:
                outliers_combined = outliers_iqr | outliers_zscore

            outlier_count = outliers_combined.sum()
            outlier_ratio = outlier_count / len(df)

            outlier_report[column] = {
                'outlier_count': outlier_count,
                'outlier_ratio': outlier_ratio,
                'detection_methods': {
                    'iqr': outliers_iqr.sum(),
                    'zscore': outliers_zscore.sum(),
                    'isolation_forest': outliers_isolation.sum() if not use_sampling else 'skipped'
                }
            }

            # 处理异常值
            if outlier_ratio > 0.01:  # 异常值比例超过1%时处理
                df_processed.loc[outliers_combined, column] = self._handle_outliers(df[column], outliers_combined)
                self.logger.info(f"列 {column} 检测到 {outlier_count} 个异常值 ({outlier_ratio:.2%})")

        processing_time = time.time() - start_time
        outlier_report['processing_time'] = processing_time
        outlier_report['used_sampling'] = use_sampling

        return df_processed, outlier_report
    
    def _detect_outliers_iqr(self, series: pd.Series) -> pd.Series:
        """IQR方法检测异常值"""
        threshold = self.outlier_config.get('iqr_threshold', 1.5)
        lower_bound, upper_bound = _calculate_iqr_bounds(series, threshold)
        return (series < lower_bound) | (series > upper_bound)
    
    def _detect_outliers_zscore(self, series: pd.Series) -> pd.Series:
        """Z-score方法检测异常值"""
        threshold = self.outlier_config.get('zscore_threshold', 3.0)
        z_scores = np.abs(stats.zscore(series.dropna()))
        outliers = pd.Series(False, index=series.index)
        outliers.loc[series.dropna().index] = z_scores > threshold
        return outliers
    
    def _detect_outliers_isolation_forest(self, df: pd.DataFrame) -> pd.Series:
        """孤立森林方法检测异常值"""
        contamination = self.outlier_config.get('isolation_contamination', 0.1)
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        outliers = iso_forest.fit_predict(df.fillna(df.mean())) == -1
        return pd.Series(outliers, index=df.index)
    
    def _handle_outliers(self, series: pd.Series, outliers: pd.Series) -> pd.Series:
        """处理异常值"""
        # 使用中位数替换异常值
        median_value = series.median()
        result = series.copy()
        result.loc[outliers] = median_value
        return result

class FeatureEngineer:
    """特征工程器"""

    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.feature_config = config.get('data_preprocessing', {}).get('feature_engineering', {})

    def engineer_features(self, df: pd.DataFrame, target_column: str = None, fast_mode: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """特征工程"""
        start_time = time.time()

        if fast_mode:
            self.logger.info("快速模式：跳过特征工程")
            return df, {'status': 'skipped_fast_mode', 'processing_time': time.time() - start_time}

        df_processed = df.copy()
        engineering_report = {}

        # 类别编码
        categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if target_column in categorical_columns:
            categorical_columns.remove(target_column)

        if categorical_columns:
            # 性能优化：检查高基数类别特征
            max_unique = self.feature_config.get('max_categorical_unique', 50)
            filtered_categorical = []

            for col in categorical_columns:
                unique_count = df[col].nunique()
                if unique_count <= max_unique:
                    filtered_categorical.append(col)
                else:
                    self.logger.warning(f"列 {col} 有 {unique_count} 个唯一值，跳过编码")

            if filtered_categorical:
                df_processed, encoding_report = self._encode_categorical_features(df_processed, filtered_categorical, target_column)
                engineering_report['categorical_encoding'] = encoding_report

        # 时间特征提取
        datetime_columns = df.select_dtypes(include=['datetime64']).columns.tolist()
        if datetime_columns:
            df_processed, time_report = self._extract_time_features(df_processed, datetime_columns)
            engineering_report['time_features'] = time_report

        # 特征交互（仅在非快速模式下）
        if self.feature_config.get('feature_interactions', False) and not fast_mode:
            # 性能优化：限制特征交互的数量
            numerical_columns = df_processed.select_dtypes(include=[np.number]).columns.tolist()
            if target_column in numerical_columns:
                numerical_columns.remove(target_column)

            # 只对前10个数值特征进行交互
            if len(numerical_columns) > 10:
                self.logger.info(f"特征数量较多({len(numerical_columns)})，限制交互特征数量")
                numerical_columns = numerical_columns[:10]

            df_processed, interaction_report = self._create_feature_interactions(df_processed, target_column, numerical_columns)
            engineering_report['feature_interactions'] = interaction_report

        processing_time = time.time() - start_time
        engineering_report['processing_time'] = processing_time

        return df_processed, engineering_report
    
    def _encode_categorical_features(self, df: pd.DataFrame, categorical_columns: List[str], target_column: str = None) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """编码类别特征"""
        df_encoded = df.copy()
        encoding_report = {}
        
        for column in categorical_columns:
            unique_count = df[column].nunique()
            
            if unique_count <= 2:
                # 二元类别：使用标签编码
                le = LabelEncoder()
                df_encoded[column] = le.fit_transform(df[column].astype(str))
                encoding_report[column] = 'label_encoding'
            elif unique_count <= 10:
                # 低基数类别：使用独热编码
                df_encoded = pd.get_dummies(df_encoded, columns=[column], prefix=column)
                encoding_report[column] = 'onehot_encoding'
            else:
                # 高基数类别：使用目标编码（如果有目标变量）
                if target_column and target_column in df.columns:
                    target_mean = df.groupby(column)[target_column].mean()
                    df_encoded[column] = df[column].map(target_mean)
                    encoding_report[column] = 'target_encoding'
                else:
                    # 否则使用标签编码
                    le = LabelEncoder()
                    df_encoded[column] = le.fit_transform(df[column].astype(str))
                    encoding_report[column] = 'label_encoding'
        
        return df_encoded, encoding_report
    
    def _extract_time_features(self, df: pd.DataFrame, datetime_columns: List[str]) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
        """提取时间特征"""
        df_time = df.copy()
        time_report = {}
        
        time_features = self.feature_config.get('time_features', ['hour', 'day', 'month', 'weekday'])
        
        for column in datetime_columns:
            extracted_features = []
            
            if 'hour' in time_features:
                df_time[f'{column}_hour'] = df_time[column].dt.hour
                extracted_features.append(f'{column}_hour')
            
            if 'day' in time_features:
                df_time[f'{column}_day'] = df_time[column].dt.day
                extracted_features.append(f'{column}_day')
            
            if 'month' in time_features:
                df_time[f'{column}_month'] = df_time[column].dt.month
                extracted_features.append(f'{column}_month')
            
            if 'weekday' in time_features:
                df_time[f'{column}_weekday'] = df_time[column].dt.weekday
                extracted_features.append(f'{column}_weekday')
            
            if 'is_weekend' in time_features:
                df_time[f'{column}_is_weekend'] = (df_time[column].dt.weekday >= 5).astype(int)
                extracted_features.append(f'{column}_is_weekend')
            
            time_report[column] = extracted_features
            
            # 删除原始时间列
            df_time = df_time.drop(columns=[column])
        
        return df_time, time_report
    
    def _create_feature_interactions(self, df: pd.DataFrame, target_column: str = None, numerical_columns: List[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """创建特征交互"""
        df_interaction = df.copy()
        interaction_report = {'created_features': []}

        if numerical_columns is None:
            numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            if target_column in numerical_columns:
                numerical_columns.remove(target_column)
        
        max_degree = self.feature_config.get('max_interaction_degree', 2)
        
        if max_degree >= 2 and len(numerical_columns) >= 2:
            # 创建二阶交互特征
            for i in range(len(numerical_columns)):
                for j in range(i + 1, len(numerical_columns)):
                    col1, col2 = numerical_columns[i], numerical_columns[j]
                    
                    # 乘积特征
                    feature_name = f'{col1}_x_{col2}'
                    df_interaction[feature_name] = df_interaction[col1] * df_interaction[col2]
                    interaction_report['created_features'].append(feature_name)
                    
                    # 比值特征（避免除零）
                    if (df_interaction[col2] != 0).all():
                        feature_name = f'{col1}_div_{col2}'
                        df_interaction[feature_name] = df_interaction[col1] / df_interaction[col2]
                        interaction_report['created_features'].append(feature_name)
        
        interaction_report['total_created'] = len(interaction_report['created_features'])
        
        return df_interaction, interaction_report

class NormalizationSelector:
    """标准化方法选择器"""

    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.normalization_config = config.get('data_preprocessing', {}).get('normalization', {})

    def select_and_apply_normalization(self, df: pd.DataFrame, target_column: str = None, fast_mode: bool = False) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """选择并应用标准化方法"""
        start_time = time.time()

        if fast_mode:
            self.logger.info("快速模式：跳过标准化")
            return df, {'status': 'skipped_fast_mode', 'processing_time': time.time() - start_time}

        df_normalized = df.copy()
        normalization_report = {}

        numerical_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_column in numerical_columns:
            numerical_columns.remove(target_column)

        # 性能优化：对于大数据集，采样分析分布
        sample_size = self.normalization_config.get('sample_size_for_analysis', 5000)
        use_sampling = len(df) > sample_size

        if use_sampling:
            self.logger.info(f"数据集较大({len(df)}行)，使用采样分析分布")
            sample_df = df.sample(n=sample_size, random_state=42)
        else:
            sample_df = df

        for column in numerical_columns:
            if self.normalization_config.get('auto_select', True) and not fast_mode:
                # 在采样数据上分析分布
                analysis_data = sample_df[column] if use_sampling else df[column]
                method = self._select_best_method(analysis_data)
            else:
                method = self.normalization_config.get('methods', ['minmax'])[0]

            df_normalized[column] = self._apply_normalization(df[column], method)
            normalization_report[column] = method

        processing_time = time.time() - start_time
        normalization_report['processing_time'] = processing_time
        normalization_report['used_sampling'] = use_sampling

        return df_normalized, normalization_report
    
    def _select_best_method(self, series: pd.Series) -> str:
        """选择最佳标准化方法"""
        # 检查数据分布特征
        skewness = abs(series.skew())
        has_outliers = self._has_outliers(series)
        
        if has_outliers:
            return 'robust'
        elif skewness > 2:
            return 'quantile'
        elif series.min() >= 0:
            return 'minmax'
        else:
            return 'zscore'
    
    def _has_outliers(self, series: pd.Series) -> bool:
        """检查是否有异常值"""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = ((series < lower_bound) | (series > upper_bound)).sum()
        return outliers > len(series) * 0.05
    
    def _apply_normalization(self, series: pd.Series, method: str) -> pd.Series:
        """应用标准化方法"""
        if method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'zscore':
            scaler = StandardScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        elif method == 'quantile':
            scaler = QuantileTransformer(output_distribution='normal')
        else:
            scaler = StandardScaler()
        
        return pd.Series(
            scaler.fit_transform(series.values.reshape(-1, 1)).flatten(),
            index=series.index
        )

class FeatureSelector:
    """特征选择器"""

    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def select_features(self, df: pd.DataFrame, target_column: str, max_features: int = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """特征选择"""
        if target_column not in df.columns:
            self.logger.warning("目标列不存在，跳过特征选择")
            return df, {'method': 'none', 'selected_features': df.columns.tolist()}

        X = df.drop(columns=[target_column])
        y = df[target_column]

        # 移除常数特征
        constant_features = [col for col in X.columns if X[col].nunique() <= 1]
        if constant_features:
            X = X.drop(columns=constant_features)
            self.logger.info(f"移除常数特征: {constant_features}")

        # 移除高相关性特征
        correlation_threshold = 0.95
        corr_matrix = X.corr().abs()
        upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        high_corr_features = [column for column in upper_triangle.columns if any(upper_triangle[column] > correlation_threshold)]

        if high_corr_features:
            X = X.drop(columns=high_corr_features)
            self.logger.info(f"移除高相关性特征: {high_corr_features}")

        # 统计特征选择
        if max_features and len(X.columns) > max_features:
            if pd.api.types.is_numeric_dtype(y):
                # 回归任务
                selector = SelectKBest(score_func=f_classif, k=max_features)
            else:
                # 分类任务
                selector = SelectKBest(score_func=mutual_info_classif, k=max_features)

            X_selected = selector.fit_transform(X, y)
            selected_features = X.columns[selector.get_support()].tolist()
            X = pd.DataFrame(X_selected, columns=selected_features, index=X.index)

            self.logger.info(f"统计特征选择保留 {len(selected_features)} 个特征")

        # 重新组合数据
        df_selected = pd.concat([X, y], axis=1)

        selection_report = {
            'method': 'statistical_selection',
            'removed_constant_features': constant_features,
            'removed_high_corr_features': high_corr_features,
            'selected_features': X.columns.tolist(),
            'final_feature_count': len(X.columns)
        }

        return df_selected, selection_report

class IntelligentPreprocessor(BaseManager):
    """智能预处理器主类"""

    def __init__(self, config: Dict):
        super().__init__(config)

        self.dataset_detector = DatasetTypeDetector(config)
        self.missing_handler = MissingValueHandler(config)
        self.outlier_detector = OutlierDetector(config)
        self.feature_engineer = FeatureEngineer(config)
        self.normalizer = NormalizationSelector(config)
        self.feature_selector = FeatureSelector(config)

        self._split_transformer = None
        self._fitted_feature_names = None
        self._fitted_target_column = None
        self._datetime_columns = []

        # 预处理策略配置
        self.strategy_config = config.get('data_preprocessing', {}).get('strategy_control', {})

    def fit(
        self,
        train_df: pd.DataFrame,
        target_column: str,
        processing_level: str = 'auto',
    ):
        """Fit learned preprocessing state on training rows only."""
        if target_column not in train_df.columns:
            raise ValueError(f"目标列不存在: {target_column}")

        features = train_df.drop(columns=[target_column])
        self._datetime_columns = [
            column for column in features.columns
            if pd.api.types.is_datetime64_any_dtype(features[column])
        ]
        features = self._expand_datetime_features(features)
        numerical_columns = features.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = [
            column for column in features.columns if column not in numerical_columns
        ]

        normalized_level = 'minimal' if processing_level == 'fast' else processing_level
        if normalized_level == 'auto':
            normalized_level = 'standard'

        transformers = []
        if numerical_columns:
            scaler = MinMaxScaler() if normalized_level == 'minimal' else StandardScaler()
            transformers.append((
                'numeric',
                Pipeline([
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', scaler),
                ]),
                numerical_columns,
            ))
        if categorical_columns:
            transformers.append((
                'categorical',
                Pipeline([
                    ('imputer', SimpleImputer(strategy='most_frequent')),
                    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
                ]),
                categorical_columns,
            ))

        self._split_transformer = ColumnTransformer(
            transformers,
            remainder='drop',
            verbose_feature_names_out=False,
        )
        self._split_transformer.fit(features)
        self._fitted_feature_names = self._split_transformer.get_feature_names_out().tolist()
        self._fitted_target_column = target_column
        self._fitted_processing_level = normalized_level
        return self

    def _expand_datetime_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Expand known datetime columns without learning from held-out rows."""
        prepared = features.copy()
        for column in self._datetime_columns:
            values = pd.to_datetime(prepared.pop(column), errors='coerce')
            prepared[f'{column}_year'] = values.dt.year
            prepared[f'{column}_month'] = values.dt.month
            prepared[f'{column}_day'] = values.dt.day
            prepared[f'{column}_weekday'] = values.dt.weekday
            prepared[f'{column}_hour'] = values.dt.hour
        return prepared

    def transform(self, df: pd.DataFrame, target_column: str = None) -> pd.DataFrame:
        """Apply the frozen training transformation without refitting."""
        if self._split_transformer is None:
            raise RuntimeError("预处理器尚未拟合")

        target_column = target_column or self._fitted_target_column
        if target_column not in df.columns:
            raise ValueError(f"目标列不存在: {target_column}")

        features = self._expand_datetime_features(df.drop(columns=[target_column]))
        transformed = self._split_transformer.transform(features)
        result = pd.DataFrame(
            transformed,
            columns=self._fitted_feature_names,
            index=df.index,
        )
        result[target_column] = df[target_column]
        return result

    def preprocess_data(self, df: pd.DataFrame, target_column: str = None) -> Tuple[pd.DataFrame, PreprocessingReport]:
        """智能数据预处理主流程"""
        start_time = time.time()

        self.logger.info("开始智能数据预处理")
        original_shape = df.shape

        # 1. 数据集类型检测
        self.logger.info("步骤1: 数据集类型检测")
        dataset_info = None
        if self.strategy_config.get('auto_detect_dataset_type', True):
            dataset_info = self.dataset_detector.detect_dataset_type(df, target_column)
            self.logger.info(f"检测到数据集类型: {dataset_info.dataset_type} (置信度: {dataset_info.confidence:.2f})")

        # 2. 确定预处理策略
        preprocessing_level = self._determine_preprocessing_level(dataset_info)
        fast_mode = preprocessing_level == 'minimal'
        skip_steps = dataset_info.skip_steps if dataset_info else []

        self.logger.info(f"预处理级别: {preprocessing_level}")
        if skip_steps:
            self.logger.info(f"跳过步骤: {skip_steps}")

        df_processed = df.copy()
        skipped_steps = []
        performance_optimization = {
            'dataset_type': dataset_info.dataset_type if dataset_info else 'unknown',
            'preprocessing_level': preprocessing_level,
            'fast_mode': fast_mode
        }

        # 3. 处理缺失值
        if 'missing_values' not in skip_steps:
            self.logger.info("步骤3: 处理缺失值")
            df_processed, missing_report = self.missing_handler.handle_missing_values(df_processed, target_column, fast_mode)
        else:
            self.logger.info("跳过: 缺失值处理")
            missing_report = {'status': 'skipped'}
            skipped_steps.append('missing_values')

        # 4. 异常值检测和处理
        if 'outlier_detection' not in skip_steps:
            self.logger.info("步骤4: 异常值检测和处理")
            df_processed, outlier_report = self.outlier_detector.detect_and_handle_outliers(df_processed, target_column, fast_mode)
        else:
            self.logger.info("跳过: 异常值检测")
            outlier_report = {'status': 'skipped'}
            skipped_steps.append('outlier_detection')

        # 5. 特征工程
        if 'feature_engineering' not in skip_steps:
            self.logger.info("步骤5: 特征工程")
            df_processed, engineering_report = self.feature_engineer.engineer_features(df_processed, target_column, fast_mode)
        else:
            self.logger.info("跳过: 特征工程")
            engineering_report = {'status': 'skipped'}
            skipped_steps.append('feature_engineering')

        # 6. 标准化
        if 'normalization' not in skip_steps:
            self.logger.info("步骤6: 数据标准化")
            df_processed, normalization_report = self.normalizer.select_and_apply_normalization(df_processed, target_column, fast_mode)
        else:
            self.logger.info("跳过: 数据标准化")
            normalization_report = {'status': 'skipped'}
            skipped_steps.append('normalization')

        # 7. 特征选择
        if 'feature_selection' not in skip_steps and not fast_mode:
            self.logger.info("步骤7: 特征选择")
            max_features = min(1000, len(df_processed.columns) - 1) if target_column else 1000
            df_processed, selection_report = self.feature_selector.select_features(df_processed, target_column, max_features)
        else:
            self.logger.info("跳过: 特征选择")
            selection_report = {'status': 'skipped'}
            skipped_steps.append('feature_selection')

        processing_time = time.time() - start_time
        final_shape = df_processed.shape

        # 生成预处理报告
        report = PreprocessingReport.create_success_report(
            processing_time=processing_time,
            dataset_type_info=dataset_info or DatasetTypeInfo('unknown', 0.0, {}, [], []),
            missing_value_handling=missing_report,
            outlier_detection=outlier_report,
            feature_engineering=engineering_report,
            normalization=normalization_report,
            feature_selection=selection_report,
            final_feature_count=final_shape[1] - (1 if target_column else 0),
            skipped_steps=skipped_steps,
            performance_optimization=performance_optimization
        )

        self.logger.info(f"预处理完成: {original_shape} -> {final_shape}, 耗时 {processing_time:.2f}秒")
        if skipped_steps:
            self.logger.info(f"跳过的步骤: {skipped_steps}")

        return df_processed, report

    def _determine_preprocessing_level(self, dataset_info: DatasetTypeInfo = None) -> str:
        """确定预处理级别"""
        # 检查配置中的设置
        if self.strategy_config.get('force_full_preprocessing', False):
            return 'full'

        if self.strategy_config.get('fast_mode', False):
            return 'minimal'

        preprocessing_level = self.strategy_config.get('preprocessing_level', 'auto')

        if preprocessing_level == 'auto':
            if dataset_info and dataset_info.confidence > 0.8:
                # 对于已知的预处理数据集，使用最小预处理
                return 'minimal'
            else:
                # 对于未知数据集，使用标准预处理
                return 'standard'

        return preprocessing_level
