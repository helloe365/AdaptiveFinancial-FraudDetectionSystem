"""
通用数据输入模块
支持多种数据格式，自动检测编码，实现schema推断和验证，支持批量和流式处理
"""

import os
import json
import pandas as pd
import numpy as np
import chardet
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Iterator
from dataclasses import dataclass

from .utils import BaseManager, BaseReport, validate_dataframe, validate_file_path
from .utils import handle_exceptions, log_performance

@dataclass
class DataSchema:
    """数据schema定义"""
    columns: List[str]
    dtypes: Dict[str, str]
    nullable_columns: List[str]
    target_column: Optional[str] = None
    feature_columns: Optional[List[str]] = None

@dataclass
class DataInfo(BaseReport):
    """数据信息"""
    file_path: str = ""
    file_format: str = ""
    encoding: str = ""
    file_size: int = 0
    row_count: int = 0
    column_count: int = 0
    schema: Optional[DataSchema] = None
    has_header: bool = True

class DataFormatDetector:
    """数据格式检测器"""
    
    @staticmethod
    def detect_file_format(file_path: str) -> str:
        """检测文件格式"""
        suffix = Path(file_path).suffix.lower()
        format_mapping = {
            '.csv': 'csv',
            '.json': 'json',
            '.parquet': 'parquet',
            '.xlsx': 'excel',
            '.xls': 'excel'
        }
        return format_mapping.get(suffix, 'unknown')
    
    @staticmethod
    def detect_encoding(file_path: str, sample_size: int = 10000) -> str:
        """检测文件编码"""
        try:
            with open(file_path, 'rb') as f:
                raw_data = f.read(sample_size)
                result = chardet.detect(raw_data)
                return result['encoding'] or 'utf-8'
        except Exception:
            return 'utf-8'
    
    @staticmethod
    def detect_delimiter(file_path: str, encoding: str = 'utf-8') -> str:
        """检测CSV分隔符"""
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                sample = f.read(1024)
                
            # 常见分隔符
            delimiters = [',', ';', '\t', '|']
            delimiter_counts = {}
            
            for delimiter in delimiters:
                delimiter_counts[delimiter] = sample.count(delimiter)
            
            # 返回出现次数最多的分隔符
            return max(delimiter_counts, key=delimiter_counts.get)
        except Exception:
            return ','

class SchemaInferrer:
    """Schema推断器"""
    
    @staticmethod
    def infer_schema(df: pd.DataFrame, target_column: str = None) -> DataSchema:
        """推断数据schema"""
        columns = df.columns.tolist()
        dtypes = {}
        nullable_columns = []
        
        for col in columns:
            # 检查是否有缺失值
            if df[col].isnull().any():
                nullable_columns.append(col)
            
            # 推断数据类型
            if pd.api.types.is_numeric_dtype(df[col]):
                if pd.api.types.is_integer_dtype(df[col]):
                    dtypes[col] = 'integer'
                else:
                    dtypes[col] = 'float'
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                dtypes[col] = 'datetime'
            elif pd.api.types.is_bool_dtype(df[col]):
                dtypes[col] = 'boolean'
            else:
                dtypes[col] = 'string'
        
        # 确定特征列
        feature_columns = [col for col in columns if col != target_column]
        
        return DataSchema(
            columns=columns,
            dtypes=dtypes,
            nullable_columns=nullable_columns,
            target_column=target_column,
            feature_columns=feature_columns
        )

class UniversalDataLoader(BaseManager):
    """通用数据加载器"""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.format_detector = DataFormatDetector()
        self.schema_inferrer = SchemaInferrer()
    
    @handle_exceptions("文件加载")
    @log_performance("文件加载")
    def load_single_file(self, file_path: str, target_column: str = None) -> Tuple[pd.DataFrame, DataInfo]:
        """加载单个文件"""
        validate_file_path(file_path)

        # 检测文件格式和编码
        file_format = self.format_detector.detect_file_format(file_path)
        encoding = self.format_detector.detect_encoding(file_path)
        file_size = os.path.getsize(file_path)

        self.logger.info(f"检测到文件格式: {file_format}, 编码: {encoding}")

        # 根据格式加载数据
        df = self._load_data_by_format(file_path, file_format, encoding)

        # 验证加载的数据
        validate_dataframe(df, min_rows=1)

        # 推断schema
        schema = self.schema_inferrer.infer_schema(df, target_column)

        # 创建数据信息
        data_info = DataInfo(
            timestamp="",  # 将由BaseReport自动设置
            processing_time=0.0,  # 将由装饰器设置
            success=True,
            file_path=file_path,
            file_format=file_format,
            encoding=encoding,
            file_size=file_size,
            row_count=len(df),
            column_count=len(df.columns),
            schema=schema
        )

        return df, data_info

    def _load_data_by_format(self, file_path: str, file_format: str, encoding: str) -> pd.DataFrame:
        """根据格式加载数据"""
        format_loaders = {
            'csv': lambda: self._load_csv(file_path, encoding),
            'json': lambda: self._load_json(file_path, encoding),
            'parquet': lambda: self._load_parquet(file_path),
            'excel': lambda: self._load_excel(file_path)
        }

        if file_format not in format_loaders:
            raise ValueError(f"不支持的文件格式: {file_format}")

        return format_loaders[file_format]()

    def _load_csv(self, file_path: str, encoding: str) -> pd.DataFrame:
        """加载CSV文件"""
        delimiter = self.format_detector.detect_delimiter(file_path, encoding)
        
        try:
            df = pd.read_csv(file_path, encoding=encoding, delimiter=delimiter)
        except UnicodeDecodeError:
            # 如果编码检测失败，尝试其他编码
            for fallback_encoding in ['utf-8', 'gbk', 'latin-1']:
                try:
                    df = pd.read_csv(file_path, encoding=fallback_encoding, delimiter=delimiter)
                    self.logger.warning(f"使用备用编码 {fallback_encoding} 加载文件")
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("无法确定文件编码")
        
        return df
    
    def _load_json(self, file_path: str, encoding: str) -> pd.DataFrame:
        """加载JSON文件"""
        with open(file_path, 'r', encoding=encoding) as f:
            data = json.load(f)
        
        if isinstance(data, list):
            df = pd.DataFrame(data)
        elif isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            raise ValueError("不支持的JSON格式")
        
        return df
    
    def _load_parquet(self, file_path: str) -> pd.DataFrame:
        """加载Parquet文件"""
        return pd.read_parquet(file_path)
    
    def _load_excel(self, file_path: str) -> pd.DataFrame:
        """加载Excel文件"""
        return pd.read_excel(file_path)
    
    def load_batch_files(self, file_paths: List[str], target_column: str = None) -> List[Tuple[pd.DataFrame, DataInfo]]:
        """批量加载文件"""
        results = []
        for file_path in file_paths:
            try:
                df, data_info = self.load_single_file(file_path, target_column)
                results.append((df, data_info))
            except Exception as e:
                self.logger.error(f"加载文件失败 {file_path}: {str(e)}")
                continue
        
        return results
    
    def load_stream(self, file_path: str, chunk_size: int = None, target_column: str = None) -> Iterator[Tuple[pd.DataFrame, DataInfo]]:
        """流式加载大文件"""
        if chunk_size is None:
            chunk_size = self.config.get('data_input', {}).get('stream_chunk_size', 10000)
        
        file_format = self.format_detector.detect_file_format(file_path)
        
        if file_format == 'csv':
            encoding = self.format_detector.detect_encoding(file_path)
            delimiter = self.format_detector.detect_delimiter(file_path, encoding)
            
            for chunk_df in pd.read_csv(file_path, encoding=encoding, delimiter=delimiter, chunksize=chunk_size):
                schema = self.schema_inferrer.infer_schema(chunk_df, target_column)
                data_info = DataInfo(
                    file_path=file_path,
                    file_format=file_format,
                    encoding=encoding,
                    file_size=os.path.getsize(file_path),
                    row_count=len(chunk_df),
                    column_count=len(chunk_df.columns),
                    schema=schema
                )
                yield chunk_df, data_info
        else:
            raise ValueError(f"流式加载不支持格式: {file_format}")

class DataValidator:
    """数据验证器"""
    
    @staticmethod
    def validate_schema(df: pd.DataFrame, expected_schema: DataSchema) -> Dict[str, List[str]]:
        """验证数据schema"""
        issues = {
            'missing_columns': [],
            'extra_columns': [],
            'type_mismatches': [],
            'null_violations': []
        }
        
        # 检查缺失列
        expected_columns = set(expected_schema.columns)
        actual_columns = set(df.columns)
        
        issues['missing_columns'] = list(expected_columns - actual_columns)
        issues['extra_columns'] = list(actual_columns - expected_columns)
        
        # 检查数据类型
        for col in expected_columns & actual_columns:
            expected_type = expected_schema.dtypes.get(col)
            actual_type = str(df[col].dtype)
            
            if not DataValidator._types_compatible(expected_type, actual_type):
                issues['type_mismatches'].append(f"{col}: expected {expected_type}, got {actual_type}")
        
        # 检查空值约束
        for col in expected_columns & actual_columns:
            if col not in expected_schema.nullable_columns and df[col].isnull().any():
                issues['null_violations'].append(col)
        
        return issues
    
    @staticmethod
    def _types_compatible(expected: str, actual: str) -> bool:
        """检查数据类型兼容性"""
        type_mappings = {
            'integer': ['int64', 'int32', 'int16', 'int8'],
            'float': ['float64', 'float32', 'int64', 'int32'],
            'string': ['object', 'string'],
            'boolean': ['bool'],
            'datetime': ['datetime64[ns]']
        }
        
        compatible_types = type_mappings.get(expected, [])
        return any(actual.startswith(t) for t in compatible_types)
