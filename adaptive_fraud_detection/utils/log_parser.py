"""
训练日志解析器
从训练日志文件中提取性能指标并结构化存储
"""

import re
import os
import json
import logging
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class PerformanceMetrics:
    """性能指标数据类"""
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    f1_score: Optional[float] = None
    auc_roc: Optional[float] = None
    auc_pr: Optional[float] = None
    sample_count: Optional[int] = None


@dataclass
class ModelMetrics:
    """单个模型指标"""
    model_id: int
    auc_roc: float
    auc_pr: float


@dataclass
class FinalResults:
    """最终结果"""
    mean_auc_roc: Optional[float] = None
    mean_auc_pr: Optional[float] = None
    accuracy_percent: Optional[float] = None
    precision_percent: Optional[float] = None
    f1_score_percent: Optional[float] = None
    ensemble_auc_roc: Optional[float] = None
    ensemble_auc_pr: Optional[float] = None
    training_time: Optional[float] = None


@dataclass
class ParsedPerformanceMetrics:
    """解析后的完整性能指标"""
    model_type: str  # "single_model" or "ensemble_model"
    overall_test_metrics: PerformanceMetrics
    normal_data_metrics: PerformanceMetrics
    anomaly_data_metrics: PerformanceMetrics
    individual_models: Optional[List[ModelMetrics]] = None
    final_results: Optional[FinalResults] = None


class TrainingLogParser:
    """训练日志解析器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # 正则表达式模式
        self.patterns = {
            # 单模型模式
            'single_overall_accuracy': r'=== 整个测试集指标 ===.*?准确率: ([\d.]+)',
            'single_overall_precision': r'=== 整个测试集指标 ===.*?精度: ([\d.]+)',
            'single_overall_f1': r'=== 整个测试集指标 ===.*?F1分数: ([\d.]+)',
            
            'single_normal_sample_count': r'=== 正常数据指标 ===.*?样本数: (\d+)',
            'single_normal_accuracy': r'=== 正常数据指标 ===.*?准确率: ([\d.]+)',
            'single_normal_precision': r'=== 正常数据指标 ===.*?精度: ([\d.]+)',
            'single_normal_f1': r'=== 正常数据指标 ===.*?F1分数: ([\d.]+)',
            
            'single_anomaly_sample_count': r'=== 异常数据指标 ===.*?样本数: (\d+)',
            'single_anomaly_accuracy': r'=== 异常数据指标 ===.*?准确率: ([\d.]+)',
            'single_anomaly_precision': r'=== 异常数据指标 ===.*?精度: ([\d.]+)',
            'single_anomaly_f1': r'=== 异常数据指标 ===.*?F1分数: ([\d.]+)',
            
            'single_final_auc_roc': r'平均 AUC-ROC: ([\d.]+) ± ([\d.]+)',
            'single_final_auc_pr': r'平均 AUC-PR: ([\d.]+) ± ([\d.]+)',
            'single_final_accuracy_percent': r'Accuracy\(%\): ([\d.]+)',
            'single_final_precision_percent': r'Precision\(%\): ([\d.]+)',
            'single_final_f1_percent': r'F1 score\(%\): ([\d.]+)',
            'single_training_time': r'平均运行时间: ([\d.]+) 秒',
            
            # 集成模型模式
            'ensemble_overall_auc_roc': r'=== 集成模型 - 整个测试集指标 ===.*?AUC-ROC: ([\d.]+)',
            'ensemble_overall_auc_pr': r'=== 集成模型 - 整个测试集指标 ===.*?AUC-PR: ([\d.]+)',
            'ensemble_overall_accuracy': r'=== 集成模型 - 整个测试集指标 ===.*?准确率: ([\d.]+)',
            'ensemble_overall_precision': r'=== 集成模型 - 整个测试集指标 ===.*?精度: ([\d.]+)',
            'ensemble_overall_f1': r'=== 集成模型 - 整个测试集指标 ===.*?F1分数: ([\d.]+)',
            
            'ensemble_normal_sample_count': r'=== 集成模型 - 正常数据指标 ===.*?样本数: (\d+)',
            'ensemble_normal_accuracy': r'=== 集成模型 - 正常数据指标 ===.*?准确率: ([\d.]+)',
            'ensemble_normal_precision': r'=== 集成模型 - 正常数据指标 ===.*?精度: ([\d.]+)',
            'ensemble_normal_f1': r'=== 集成模型 - 正常数据指标 ===.*?F1分数: ([\d.]+)',
            
            'ensemble_anomaly_sample_count': r'=== 集成模型 - 异常数据指标 ===.*?样本数: (\d+)',
            'ensemble_anomaly_accuracy': r'=== 集成模型 - 异常数据指标 ===.*?准确率: ([\d.]+)',
            'ensemble_anomaly_precision': r'=== 集成模型 - 异常数据指标 ===.*?精度: ([\d.]+)',
            'ensemble_anomaly_f1': r'=== 集成模型 - 异常数据指标 ===.*?F1分数: ([\d.]+)',
            
            'individual_model_auc': r'模型 (\d+): AUC-ROC=([\d.]+), AUC-PR=([\d.]+)',
            'ensemble_final_auc_roc': r'集成 AUC-ROC: ([\d.]+)',
            'ensemble_final_auc_pr': r'集成 AUC-PR: ([\d.]+)',
            'ensemble_final_accuracy_percent': r'Accuracy\(%\): ([\d.]+)',
            'ensemble_final_precision_percent': r'Precision\(%\): ([\d.]+)',
            'ensemble_final_f1_percent': r'F1 score\(%\): ([\d.]+)',
            'ensemble_training_time': r'总训练时间: ([\d.]+) 秒',
        }
    
    def parse_log_file(self, log_file_path: str) -> Optional[ParsedPerformanceMetrics]:
        """
        解析训练日志文件
        
        参数:
        log_file_path: 日志文件路径
        
        返回:
        解析后的性能指标，如果解析失败返回None
        """
        try:
            if not os.path.exists(log_file_path):
                self.logger.error(f"日志文件不存在: {log_file_path}")
                return None
            
            with open(log_file_path, 'r', encoding='utf-8') as f:
                log_content = f.read()
            
            # 判断是单模型还是集成模型
            if '=== 集成模型 - 整个测试集指标 ===' in log_content:
                return self._parse_ensemble_log(log_content)
            elif '=== 整个测试集指标 ===' in log_content:
                return self._parse_single_model_log(log_content)
            else:
                self.logger.warning(f"无法识别日志文件类型: {log_file_path}")
                return None
                
        except Exception as e:
            self.logger.error(f"解析日志文件失败: {log_file_path}, 错误: {str(e)}")
            return None
    
    def _parse_single_model_log(self, log_content: str) -> ParsedPerformanceMetrics:
        """解析单模型训练日志"""
        # 整个测试集指标
        overall_metrics = PerformanceMetrics(
            accuracy=self._extract_float(log_content, self.patterns['single_overall_accuracy']),
            precision=self._extract_float(log_content, self.patterns['single_overall_precision']),
            f1_score=self._extract_float(log_content, self.patterns['single_overall_f1'])
        )
        
        # 正常数据指标
        normal_metrics = PerformanceMetrics(
            sample_count=self._extract_int(log_content, self.patterns['single_normal_sample_count']),
            accuracy=self._extract_float(log_content, self.patterns['single_normal_accuracy']),
            precision=self._extract_float(log_content, self.patterns['single_normal_precision']),
            f1_score=self._extract_float(log_content, self.patterns['single_normal_f1'])
        )
        
        # 异常数据指标
        anomaly_metrics = PerformanceMetrics(
            sample_count=self._extract_int(log_content, self.patterns['single_anomaly_sample_count']),
            accuracy=self._extract_float(log_content, self.patterns['single_anomaly_accuracy']),
            precision=self._extract_float(log_content, self.patterns['single_anomaly_precision']),
            f1_score=self._extract_float(log_content, self.patterns['single_anomaly_f1'])
        )
        
        # 最终结果
        auc_roc_match = re.search(self.patterns['single_final_auc_roc'], log_content, re.DOTALL)
        auc_pr_match = re.search(self.patterns['single_final_auc_pr'], log_content, re.DOTALL)
        training_time = self._extract_float(log_content, self.patterns['single_training_time'])

        # 提取百分比指标
        accuracy_percent = self._extract_float(log_content, self.patterns['single_final_accuracy_percent'])
        precision_percent = self._extract_float(log_content, self.patterns['single_final_precision_percent'])
        f1_percent = self._extract_float(log_content, self.patterns['single_final_f1_percent'])

        final_results = FinalResults(
            mean_auc_roc=float(auc_roc_match.group(1)) if auc_roc_match else None,
            mean_auc_pr=float(auc_pr_match.group(1)) if auc_pr_match else None,
            accuracy_percent=accuracy_percent,
            precision_percent=precision_percent,
            f1_score_percent=f1_percent,
            training_time=training_time
        )
        
        return ParsedPerformanceMetrics(
            model_type="single_model",
            overall_test_metrics=overall_metrics,
            normal_data_metrics=normal_metrics,
            anomaly_data_metrics=anomaly_metrics,
            final_results=final_results
        )
    
    def _parse_ensemble_log(self, log_content: str) -> ParsedPerformanceMetrics:
        """解析集成模型训练日志"""
        # 整个测试集指标
        overall_metrics = PerformanceMetrics(
            auc_roc=self._extract_float(log_content, self.patterns['ensemble_overall_auc_roc']),
            auc_pr=self._extract_float(log_content, self.patterns['ensemble_overall_auc_pr']),
            accuracy=self._extract_float(log_content, self.patterns['ensemble_overall_accuracy']),
            precision=self._extract_float(log_content, self.patterns['ensemble_overall_precision']),
            f1_score=self._extract_float(log_content, self.patterns['ensemble_overall_f1'])
        )
        
        # 正常数据指标
        normal_metrics = PerformanceMetrics(
            sample_count=self._extract_int(log_content, self.patterns['ensemble_normal_sample_count']),
            accuracy=self._extract_float(log_content, self.patterns['ensemble_normal_accuracy']),
            precision=self._extract_float(log_content, self.patterns['ensemble_normal_precision']),
            f1_score=self._extract_float(log_content, self.patterns['ensemble_normal_f1'])
        )
        
        # 异常数据指标
        anomaly_metrics = PerformanceMetrics(
            sample_count=self._extract_int(log_content, self.patterns['ensemble_anomaly_sample_count']),
            accuracy=self._extract_float(log_content, self.patterns['ensemble_anomaly_accuracy']),
            precision=self._extract_float(log_content, self.patterns['ensemble_anomaly_precision']),
            f1_score=self._extract_float(log_content, self.patterns['ensemble_anomaly_f1'])
        )
        
        # 各个模型AUC结果
        individual_models = []
        model_matches = re.findall(self.patterns['individual_model_auc'], log_content)
        for match in model_matches:
            model_id, auc_roc, auc_pr = match
            individual_models.append(ModelMetrics(
                model_id=int(model_id),
                auc_roc=float(auc_roc),
                auc_pr=float(auc_pr)
            ))
        
        # 最终集成结果
        # 提取百分比指标
        accuracy_percent = self._extract_float(log_content, self.patterns['ensemble_final_accuracy_percent'])
        precision_percent = self._extract_float(log_content, self.patterns['ensemble_final_precision_percent'])
        f1_percent = self._extract_float(log_content, self.patterns['ensemble_final_f1_percent'])

        final_results = FinalResults(
            ensemble_auc_roc=self._extract_float(log_content, self.patterns['ensemble_final_auc_roc']),
            ensemble_auc_pr=self._extract_float(log_content, self.patterns['ensemble_final_auc_pr']),
            accuracy_percent=accuracy_percent,
            precision_percent=precision_percent,
            f1_score_percent=f1_percent,
            training_time=self._extract_float(log_content, self.patterns['ensemble_training_time'])
        )
        
        return ParsedPerformanceMetrics(
            model_type="ensemble_model",
            overall_test_metrics=overall_metrics,
            normal_data_metrics=normal_metrics,
            anomaly_data_metrics=anomaly_metrics,
            individual_models=individual_models,
            final_results=final_results
        )
    
    def _extract_float(self, text: str, pattern: str) -> Optional[float]:
        """从文本中提取浮点数"""
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return round(float(match.group(1)), 4)
            except (ValueError, IndexError):
                return None
        return None
    
    def _extract_int(self, text: str, pattern: str) -> Optional[int]:
        """从文本中提取整数"""
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return int(match.group(1))
            except (ValueError, IndexError):
                return None
        return None
    
    def update_json_report(self, json_file_path: str, performance_metrics: ParsedPerformanceMetrics) -> bool:
        """
        更新JSON报告文件，添加性能指标
        
        参数:
        json_file_path: JSON报告文件路径
        performance_metrics: 解析后的性能指标
        
        返回:
        更新是否成功
        """
        try:
            # 读取现有JSON报告
            if os.path.exists(json_file_path):
                with open(json_file_path, 'r', encoding='utf-8') as f:
                    report_data = json.load(f)
            else:
                report_data = {}
            
            # 转换为字典格式
            performance_dict = self._convert_to_dict(performance_metrics)
            
            # 添加性能指标到报告
            report_data['performance_metrics'] = performance_dict
            
            # 保存更新后的报告
            with open(json_file_path, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"性能指标已添加到JSON报告: {json_file_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"更新JSON报告失败: {json_file_path}, 错误: {str(e)}")
            return False
    
    def _convert_to_dict(self, metrics: ParsedPerformanceMetrics) -> Dict[str, Any]:
        """将性能指标转换为字典格式"""
        result = {
            "model_type": metrics.model_type,
            "overall_test_metrics": self._metrics_to_dict(metrics.overall_test_metrics),
            "normal_data_metrics": self._metrics_to_dict(metrics.normal_data_metrics),
            "anomaly_data_metrics": self._metrics_to_dict(metrics.anomaly_data_metrics),
            "final_results": asdict(metrics.final_results) if metrics.final_results else None
        }
        
        if metrics.individual_models:
            result["individual_models"] = [asdict(model) for model in metrics.individual_models]
        
        return result
    
    def _metrics_to_dict(self, metrics: PerformanceMetrics) -> Dict[str, Any]:
        """将PerformanceMetrics转换为字典"""
        return {k: v for k, v in asdict(metrics).items() if v is not None}
