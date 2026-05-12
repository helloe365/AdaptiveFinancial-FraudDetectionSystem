"""
数据验证工具函数
提供统一的数据验证接口
"""

import pandas as pd
from typing import List, Dict, Any
from .exceptions import DataValidationError


def validate_dataframe(df: pd.DataFrame, required_columns: List[str] = None, 
                      min_rows: int = 1) -> None:
    """验证DataFrame基本要求"""
    if df is None or df.empty:
        raise DataValidationError("DataFrame为空或None")
    
    if len(df) < min_rows:
        raise DataValidationError(f"数据行数({len(df)})少于最小要求({min_rows})")
    
    if required_columns:
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise DataValidationError(f"缺少必需的列: {missing_columns}")


def validate_column_exists(df: pd.DataFrame, column: str) -> None:
    """验证列是否存在"""
    if column not in df.columns:
        raise DataValidationError(f"列 '{column}' 不存在于数据中")


def validate_numeric_column(df: pd.DataFrame, column: str) -> None:
    """验证数值列"""
    validate_column_exists(df, column)
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise DataValidationError(f"列 '{column}' 必须是数值类型")


def validate_categorical_column(df: pd.DataFrame, column: str, 
                               valid_values: List[Any] = None) -> None:
    """验证分类列"""
    validate_column_exists(df, column)
    
    if valid_values:
        invalid_values = set(df[column].unique()) - set(valid_values)
        if invalid_values:
            raise DataValidationError(f"列 '{column}' 包含无效值: {invalid_values}")


def validate_target_column(df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
    """验证目标列并返回统计信息"""
    validate_column_exists(df, target_column)
    
    unique_values = df[target_column].unique()
    value_counts = df[target_column].value_counts()
    
    # 检查是否为二分类
    is_binary = len(unique_values) == 2
    
    # 计算类别不平衡比例
    if is_binary:
        minority_count = value_counts.min()
        majority_count = value_counts.max()
        imbalance_ratio = minority_count / majority_count
        minority_ratio = minority_count / len(df)
    else:
        imbalance_ratio = None
        minority_ratio = None
    
    return {
        'unique_values': unique_values.tolist(),
        'value_counts': value_counts.to_dict(),
        'is_binary': is_binary,
        'imbalance_ratio': imbalance_ratio,
        'minority_ratio': minority_ratio,
        'total_samples': len(df)
    }


def validate_file_path(file_path: str) -> None:
    """验证文件路径"""
    import os
    if not os.path.exists(file_path):
        raise DataValidationError(f"文件不存在: {file_path}")
    
    if not os.path.isfile(file_path):
        raise DataValidationError(f"路径不是文件: {file_path}")


def validate_config_section(config: Dict, section_name: str, 
                           required_keys: List[str] = None) -> None:
    """验证配置节"""
    if section_name not in config:
        raise DataValidationError(f"配置中缺少节: {section_name}")
    
    section = config[section_name]
    if not isinstance(section, dict):
        raise DataValidationError(f"配置节 '{section_name}' 必须是字典类型")
    
    if required_keys:
        missing_keys = [key for key in required_keys if key not in section]
        if missing_keys:
            raise DataValidationError(f"配置节 '{section_name}' 缺少必需的键: {missing_keys}")
