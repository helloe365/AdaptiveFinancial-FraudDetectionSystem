import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import os
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, f1_score
from sklearn.model_selection import train_test_split
import logging
from datetime import datetime
import json

# 处理相对导入问题
try:
    from .model import create_network, DeviationLoss, get_device, get_device_info
    from .utils import aucPerformance, writeResults, DevNetDataset
except ImportError:
    # 当作为主模块运行时，使用绝对导入
    from model import create_network, DeviationLoss, get_device, get_device_info
    from utils import aucPerformance, writeResults, DevNetDataset

# 设置随机种子
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

def setup_logger(result_dir, filename):
    """设置日志记录器"""
    log_file = os.path.join(result_dir, f'{filename}_training_log.txt')
    
    # 创建日志记录器
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # 创建文件处理器
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 创建格式化器
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 添加处理器到日志记录器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def ensemble_train_5models(args):
    names = args.data_set.split(',')
    network_depth = int(args.network_depth)
    device, device_info = get_device_info()

    # 输出设备信息
    print(f"\n{device_info['device_str']}")
    if device_info['type'] == 'GPU':
        print(f"[DEVICE] GPU详细信息: 已分配显存 {device_info['allocated_memory']}, 缓存显存 {device_info['cached_memory']}")
    else:
        print(f"[DEVICE] CPU详细信息: {device_info['cores']}核心/{device_info['threads']}线程")
    print()

    for nm in names:
        filename = nm.strip()

        # 创建模型保存目录 - 按照要求的路径格式
        model_dir = os.path.join('./model', f'{filename}/ensemble_train_5models')
        os.makedirs(model_dir, exist_ok=True)

        # 创建结果保存目录 - 按照要求的路径格式
        result_dir = os.path.join('./results', f'{filename}/ensemble_train_5models')
        os.makedirs(result_dir, exist_ok=True)

        # 设置日志记录器
        logger = setup_logger(result_dir, filename)

        print("="*60)
        print("[TRAINING] 集成模型训练开始")
        print("="*60)
        print(f"[DATASET] 数据集: {filename}")
        print(f"[NETWORK] 网络深度: {network_depth}")
        print(f"[BATCH] 批次大小: {args.batch_size}")
        print(f"[EPOCHS] 训练轮数: {args.epochs}")
        print(f"[MODELS] 模型数量: 5个集成模型")
        print("="*60)

        logger.info(f"开始集成训练: {filename}")
        logger.info(f"网络深度: {network_depth}")
        logger.info(f"批次大小: {args.batch_size}")
        logger.info(f"训练轮数: {args.epochs}")

        # 数据目录
        train_data_dir = os.path.join('./dataset', filename, 'train')
        test_data_dir = os.path.join('./dataset', filename, 'test')

        print("\n[LOADING] 正在加载训练数据...")
        # 加载训练数据
        train_filename = f"train_data_run1.npz"
        train_path = os.path.join(train_data_dir, train_filename)

        if not os.path.exists(train_path):
            logger.error(f"训练数据文件不存在: {train_path}")
            logger.error("请先运行 generate_data.py 生成训练数据")
            continue

        train_data = np.load(train_path)
        x_train_full = train_data['x_train']
        y_train_full = train_data['y_train']
        fraud_indices_full = train_data['fraud_indices']
        normal_indices_full = train_data['normal_indices']

        print(f"[SUCCESS] 训练数据加载完成: {len(x_train_full)} 样本")
        print(f"   [FRAUD] 诈骗样本: {len(fraud_indices_full)}")
        print(f"   [NORMAL] 正常样本: {len(normal_indices_full)}")

        logger.info(f"加载完整训练数据: {len(x_train_full)} 样本")
        logger.info(f"诈骗样本: {len(fraud_indices_full)}, 正常样本: {len(normal_indices_full)}")

        # 加载测试数据
        test_filename = f"test_data_run1.npz"
        test_path = os.path.join(test_data_dir, test_filename)

        if not os.path.exists(test_path):
            logger.error(f"测试数据文件不存在: {test_path}")
            continue

        test_data = np.load(test_path)
        x_test = test_data['x_test']
        y_test = test_data['y_test']

        print(f"[SUCCESS] 测试数据加载完成: {len(x_test)} 样本")

        logger.info(f"加载测试数据: {len(x_test)} 样本")
        logger.info(f"测试集诈骗样本: {np.sum(y_test)}, 正常样本: {len(y_test) - np.sum(y_test)}")

        input_dim = x_train_full.shape[1]

        # 将训练数据分成5份
        logger.info("\n将训练数据分成5份...")

        # 分别对诈骗样本和正常样本进行分割
        fraud_data = x_train_full[fraud_indices_full]
        normal_data = x_train_full[normal_indices_full]

        # 将诈骗样本分成5份
        fraud_splits = np.array_split(fraud_data, 5)
        fraud_idx_splits = np.array_split(fraud_indices_full, 5)

        # 将正常样本分成5份
        normal_splits = np.array_split(normal_data, 5)
        normal_idx_splits = np.array_split(normal_indices_full, 5)

        # 存储5个模型和每个模型的预测结果
        models = []
        model_paths = []
        individual_scores = []
        individual_predictions = []
        individual_aucs = []

        total_train_time = 0
        total_test_time = 0

        print("\n[TRAINING] 开始训练集成模型...")
        print("="*60)

        # 训练5个模型
        for model_idx in range(5):
            print(f"\n[MODEL] 正在训练模型 {model_idx + 1}/5")
            print("-" * 40)
            logger.info(f"\n=== 训练模型 {model_idx + 1}/5 ===")

            # 组合当前模型的训练数据
            current_fraud_data = fraud_splits[model_idx]
            current_normal_data = normal_splits[model_idx]
            current_fraud_indices = fraud_idx_splits[model_idx]
            current_normal_indices = normal_idx_splits[model_idx]

            print(f"[DATA] 模型 {model_idx + 1} 训练数据: 诈骗样本 {len(current_fraud_data)}, 正常样本 {len(current_normal_data)}")

            # 重新构建训练数据
            x_train_current = np.vstack([current_fraud_data, current_normal_data])

            # 重新构建索引（相对于当前训练集）
            fraud_indices_current = np.arange(len(current_fraud_data))
            normal_indices_current = np.arange(len(current_fraud_data), len(x_train_current))

            logger.info(f"模型 {model_idx + 1} 训练数据: {len(x_train_current)} 样本")
            logger.info(f"诈骗样本: {len(fraud_indices_current)}, 正常样本: {len(normal_indices_current)}")

            # 创建数据集和数据加载器
            train_dataset = DevNetDataset(x_train_current, fraud_indices_current, normal_indices_current)
            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

            # 创建模型
            model = create_network(input_dim, network_depth).to(device)
            criterion = DeviationLoss().to(device)
            optimizer = optim.RMSprop(model.parameters(), lr=0.001,
                                    weight_decay=model.weight_decay if hasattr(model, 'weight_decay') else 0)

            # 训练模型
            start_time = time.time()
            model.train()

            for epoch in range(args.epochs):
                running_loss = 0.0
                batch_count = 0

                for batch_idx, (data, target) in enumerate(train_loader):
                    if batch_idx >= args.nb_batch:
                        break

                    data, target = data.to(device), target.to(device)

                    optimizer.zero_grad()
                    outputs = model(data)
                    target = target.squeeze()
                    loss = criterion(outputs.squeeze(), target)
                    loss.backward()
                    optimizer.step()

                    running_loss += loss.item()
                    batch_count += 1

                # 实时显示训练进度
                if batch_count > 0:
                    avg_loss = running_loss / batch_count
                    progress = (epoch + 1) / args.epochs * 100

                    if epoch % 5 == 0 or epoch == args.epochs - 1:
                        print(f'\r模型 {model_idx + 1}/5 | Epoch {epoch + 1}/{args.epochs} ({progress:.1f}%) | Loss: {avg_loss:.4f}', end='', flush=True)
                        logger.info(f'模型 {model_idx + 1}, Epoch {epoch + 1}/{args.epochs}, Loss: {avg_loss:.4f}')
                    else:
                        print(f'\r模型 {model_idx + 1}/5 | Epoch {epoch + 1}/{args.epochs} ({progress:.1f}%) | Loss: {avg_loss:.4f}', end='', flush=True)

            train_time = time.time() - start_time
            total_train_time += train_time

            print(f"\n[SUCCESS] 模型 {model_idx + 1} 训练完成! 耗时: {train_time:.2f}秒")

            # 保存模型 - 按照要求的命名格式
            model_filename = f"ensemble_model_{model_idx + 1}.pt"
            model_path = os.path.join(model_dir, model_filename)
            torch.save(model.state_dict(), model_path)
            model_paths.append(model_path)
            print(f"[SAVED] 模型已保存: {model_filename}")
            logger.info(f"模型 {model_idx + 1} 已保存到: {model_path}")

            # 立即测试当前模型
            print(f"[TESTING] 正在测试模型 {model_idx + 1}...")
            logger.info(f"\n=== 测试模型 {model_idx + 1} ===")
            start_test_time = time.time()
            model.eval()

            with torch.no_grad():
                x_test_tensor = torch.FloatTensor(x_test).to(device)
                scores = model(x_test_tensor).squeeze().cpu().numpy()

            test_time = time.time() - start_test_time
            total_test_time += test_time

            # 计算AUC指标
            auc_roc, auc_pr = aucPerformance(scores, y_test)
            individual_aucs.append((auc_roc, auc_pr))

            # 使用中位数作为阈值进行二分类
            threshold = np.median(scores)
            predictions = (scores > threshold).astype(int)

            # 计算分类指标
            overall_accuracy = accuracy_score(y_test, predictions)
            overall_precision = precision_score(y_test, predictions, zero_division=0)
            overall_f1 = f1_score(y_test, predictions, zero_division=0)

            logger.info(f"AUC-ROC: {auc_roc:.4f}, AUC-PR: {auc_pr:.4f}")
            logger.info(f"阈值: {threshold:.4f}")
            logger.info(f"整个测试集 - 准确率: {overall_accuracy:.4f}, 精度: {overall_precision:.4f}, F1: {overall_f1:.4f}")

            # 正常数据指标
            normal_test_indices = np.where(y_test == 0)[0]
            if len(normal_test_indices) > 0:
                normal_pred = predictions[normal_test_indices]
                normal_true = y_test[normal_test_indices]

                normal_accuracy = accuracy_score(normal_true, normal_pred)
                normal_precision = precision_score(1-normal_true, 1-normal_pred, zero_division=0)
                normal_f1 = f1_score(1-normal_true, 1-normal_pred, zero_division=0)

                logger.info(f"\n=== 正常数据指标 ===")
                logger.info(f"样本数: {len(normal_test_indices)}")
                logger.info(f"准确率: {normal_accuracy:.4f}")
                logger.info(f"精度: {normal_precision:.4f}")
                logger.info(f"F1分数: {normal_f1:.4f}")

            # 异常数据指标
            fraud_test_indices = np.where(y_test == 1)[0]
            if len(fraud_test_indices) > 0:
                fraud_pred = predictions[fraud_test_indices]
                fraud_true = y_test[fraud_test_indices]

                fraud_accuracy = accuracy_score(fraud_true, fraud_pred)
                fraud_precision = precision_score(fraud_true, fraud_pred, zero_division=0)
                fraud_f1 = f1_score(fraud_true, fraud_pred, zero_division=0)

                logger.info(f"\n=== 异常数据指标 ===")
                logger.info(f"样本数: {len(fraud_test_indices)}")
                logger.info(f"准确率: {fraud_accuracy:.4f}")
                logger.info(f"精度: {fraud_precision:.4f}")
                logger.info(f"F1分数: {fraud_f1:.4f}")

            # 存储结果
            models.append(model)
            individual_scores.append(scores)
            individual_predictions.append(predictions)

        print(f"\n[COMPLETE] 所有模型训练完成!")
        print("="*60)
        print(f"[TIME] 总训练时间: {total_train_time:.2f} 秒")
        print(f"[TIME] 总测试时间: {total_test_time:.2f} 秒")

        logger.info(f"\n=== 5个模型训练完成 ===")
        logger.info(f"总训练时间: {total_train_time:.2f} 秒")
        logger.info(f"总测试时间: {total_test_time:.2f} 秒")

        # 集成预测
        print(f"\n[ENSEMBLE] 正在进行集成预测...")
        logger.info("\n=== 集成预测结果 ===")

        # 转换为numpy数组
        all_scores = np.array(individual_scores)  # shape: (5, num_samples)
        all_predictions = np.array(individual_predictions)  # shape: (5, num_samples)

        # 计算平均分数（用于AUC计算）
        avg_scores = np.mean(all_scores, axis=0)

        # 集成预测：如果有5个以上模型预测为诈骗（1），则预测为诈骗（1）
        # 否则预测为正常（0）
        vote_counts_for_fraud = np.sum(all_predictions == 1, axis=0)  # 预测为诈骗的模型数量
        ensemble_predictions = (vote_counts_for_fraud >= 5).astype(int)  # 5个以上预测为诈骗则为诈骗（1）

        print(f"[VOTING] 投票规则: 5个模型一致预测为诈骗才判定为诈骗")
        print(f"[RESULT] 预测结果: 诈骗 {np.sum(ensemble_predictions)}, 正常 {np.sum(1 - ensemble_predictions)}")

        logger.info(f"使用投票规则: 5个以上模型预测为诈骗则为诈骗")
        logger.info(f"预测为诈骗的数量: {np.sum(ensemble_predictions)}")
        logger.info(f"预测为正常的数量: {np.sum(1 - ensemble_predictions)}")

        # 计算集成AUC指标（使用平均分数）
        ensemble_auc_roc, ensemble_auc_pr = aucPerformance(avg_scores, y_test)

        # 计算集成分类指标
        # 1. 整个测试集的指标
        overall_accuracy = accuracy_score(y_test, ensemble_predictions)
        overall_precision = precision_score(y_test, ensemble_predictions, zero_division=0)
        overall_f1 = f1_score(y_test, ensemble_predictions, zero_division=0)

        logger.info(f"\n=== 集成模型 - 整个测试集指标 ===")
        logger.info(f"AUC-ROC: {ensemble_auc_roc:.4f}")
        logger.info(f"AUC-PR: {ensemble_auc_pr:.4f}")
        logger.info(f"准确率: {overall_accuracy:.4f}")
        logger.info(f"精度: {overall_precision:.4f}")
        logger.info(f"F1分数: {overall_f1:.4f}")

        # 2. 只有正常数据的指标
        normal_test_indices = np.where(y_test == 0)[0]
        if len(normal_test_indices) > 0:
            normal_pred = ensemble_predictions[normal_test_indices]
            normal_true = y_test[normal_test_indices]

            normal_accuracy = accuracy_score(normal_true, normal_pred)
            normal_precision = precision_score(1-normal_true, 1-normal_pred, zero_division=0)
            normal_f1 = f1_score(1-normal_true, 1-normal_pred, zero_division=0)

            logger.info(f"\n=== 集成模型 - 正常数据指标 ===")
            logger.info(f"样本数: {len(normal_test_indices)}")
            logger.info(f"准确率: {normal_accuracy:.4f}")
            logger.info(f"精度: {normal_precision:.4f}")
            logger.info(f"F1分数: {normal_f1:.4f}")

        # 3. 只有异常数据的指标
        fraud_test_indices = np.where(y_test == 1)[0]
        if len(fraud_test_indices) > 0:
            fraud_pred = ensemble_predictions[fraud_test_indices]
            fraud_true = y_test[fraud_test_indices]

            fraud_accuracy = accuracy_score(fraud_true, fraud_pred)
            fraud_precision = precision_score(fraud_true, fraud_pred, zero_division=0)
            fraud_f1 = f1_score(fraud_true, fraud_pred, zero_division=0)

            logger.info(f"\n=== 集成模型 - 异常数据指标 ===")
            logger.info(f"样本数: {len(fraud_test_indices)}")
            logger.info(f"准确率: {fraud_accuracy:.4f}")
            logger.info(f"精度: {fraud_precision:.4f}")
            logger.info(f"F1分数: {fraud_f1:.4f}")

        logger.info("=" * 50)

        # 显示每个模型的AUC结果
        logger.info(f"\n=== 各个模型AUC结果 ===")
        for i, (auc_roc, auc_pr) in enumerate(individual_aucs):
            logger.info(f"模型 {i+1}: AUC-ROC={auc_roc:.4f}, AUC-PR={auc_pr:.4f}")

        print("\n[FINAL] 最终集成结果")
        print("="*60)
        print(f"[AUC-ROC] 集成 AUC-ROC: {ensemble_auc_roc:.4f}")
        print(f"[AUC-PR] 集成 AUC-PR: {ensemble_auc_pr:.4f}")
        print(f"[ACCURACY] 整体准确率: {overall_accuracy:.4f}")
        print(f"[PRECISION] 整体精度: {overall_precision:.4f}")
        print(f"[F1] 整体F1分数: {overall_f1:.4f}")
        print("="*60)

        logger.info(f"\n=== 最终集成结果 ===")
        logger.info(f"集成 AUC-ROC: {ensemble_auc_roc:.4f}")
        logger.info(f"集成 AUC-PR: {ensemble_auc_pr:.4f}")
        logger.info(f"Accuracy(%): {overall_accuracy * 100:.2f}")
        logger.info(f"Precision(%): {overall_precision * 100:.2f}")
        logger.info(f"F1 score(%): {overall_f1 * 100:.2f}")
        logger.info(f"总训练时间: {total_train_time:.2f} 秒")
        logger.info(f"总测试时间: {total_test_time:.2f} 秒")

        # 保存集成预测结果 - 按照要求的命名格式
        results_filename = f"{filename}_vote4.npz"
        results_path = os.path.join(result_dir, results_filename)

        np.savez(results_path,
                ensemble_predictions=ensemble_predictions,
                avg_scores=avg_scores,
                y_test=y_test,
                all_predictions=all_predictions,
                all_scores=all_scores,
                individual_aucs=individual_aucs,
                ensemble_auc_roc=ensemble_auc_roc,
                ensemble_auc_pr=ensemble_auc_pr,
                overall_accuracy=overall_accuracy,
                overall_precision=overall_precision,
                overall_f1=overall_f1,
                model_paths=model_paths)

        logger.info(f"\n集成预测结果已保存到: {results_path}")

        # 显示投票统计
        logger.info(f"\n=== 投票统计 ===")
        vote_counts_fraud = np.sum(all_predictions == 1, axis=0)  # 预测为诈骗的模型数量
        for i in range(6):  # 0到5票
            count = np.sum(vote_counts_fraud == i)
            logger.info(f"预测为诈骗的模型数 = {i}: {count} 样本")

        # 保存结果到CSV - 按照要求的命名格式
        result_path = os.path.join(result_dir, 'devnet_auc_performance_4depth_ensemble.csv')
        writeResults(filename+'_ensemble_5models_'+str(network_depth),
                    0, x_train_full.shape[1], len(x_train_full), 0, len(fraud_test_indices),
                    network_depth, ensemble_auc_roc, ensemble_auc_pr, 0, 0,
                    total_train_time, total_test_time, path=result_path)

        # 保存训练日志 - 按照要求的命名格式
        log_filename = f'{filename}_training_log.txt'
        # 日志已经通过logger自动保存到指定位置
        
        # 生成HTML报告 - 按照要求的命名格式
        html_report_path = os.path.join(result_dir, 'report.html')
        generate_html_report(filename, ensemble_auc_roc, ensemble_auc_pr,
                           overall_accuracy, overall_precision, overall_f1,
                           total_train_time, total_test_time, model_paths,
                           html_report_path)

        logger.info(f"HTML报告已保存到: {html_report_path}")

        # 移除所有处理器，避免重复记录
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)

def load_performance_metrics_from_json(json_path):
    """从JSON文件中加载性能指标"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        final_results = data.get('performance_metrics', {}).get('final_results', {})

        # 提取性能指标，提供默认值
        metrics = {
            'auc_roc': final_results.get('ensemble_auc_roc', 0.0),
            'auc_pr': final_results.get('ensemble_auc_pr', 0.0),
            'accuracy_percent': final_results.get('accuracy_percent', 0.0),
            'precision_percent': final_results.get('precision_percent', 0.0),
            'f1_score_percent': final_results.get('f1_score_percent', 0.0),
            'training_time': final_results.get('training_time', 0.0)
        }

        return metrics
    except Exception as e:
        print(f"警告: 无法从JSON文件加载性能指标: {e}")
        # 返回默认值
        return {
            'auc_roc': 0.0,
            'auc_pr': 0.0,
            'accuracy_percent': 0.0,
            'precision_percent': 0.0,
            'f1_score_percent': 0.0,
            'training_time': 0.0
        }

def generate_html_report(dataset_name, auc_roc, auc_pr, accuracy, precision, f1,
                        train_time, test_time, model_paths, output_path):
    """生成HTML格式的训练报告"""

    # 尝试从JSON文件中加载性能指标
    json_path = os.path.join(os.path.dirname(output_path), 'comprehensive_report.json')
    if os.path.exists(json_path):
        metrics = load_performance_metrics_from_json(json_path)
        # 使用JSON中的数据覆盖传入的参数
        auc_roc = metrics['auc_roc'] if metrics['auc_roc'] is not None else auc_roc
        auc_pr = metrics['auc_pr'] if metrics['auc_pr'] is not None else auc_pr
        # JSON中存储的是百分比数值，需要转换为小数形式以匹配原有的显示逻辑
        accuracy = metrics['accuracy_percent'] / 100.0 if metrics['accuracy_percent'] is not None else accuracy
        precision = metrics['precision_percent'] / 100.0 if metrics['precision_percent'] is not None else precision
        f1 = metrics['f1_score_percent'] / 100.0 if metrics['f1_score_percent'] is not None else f1
        # 训练时间使用传入的参数，因为JSON中可能不包含测试时间

    html_content = f"""
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>集成模型训练报告 - {dataset_name}</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
            .container {{ max-width: 800px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
            h1 {{ color: #333; text-align: center; }}
            h2 {{ color: #666; border-bottom: 2px solid #eee; padding-bottom: 10px; }}
            .metric {{ display: flex; justify-content: space-between; margin: 10px 0; padding: 10px; background-color: #f9f9f9; border-radius: 4px; }}
            .metric-name {{ font-weight: bold; }}
            .metric-value {{ color: #007bff; }}
            .model-list {{ list-style-type: none; padding: 0; }}
            .model-list li {{ background-color: #e9ecef; margin: 5px 0; padding: 10px; border-radius: 4px; }}
            .timestamp {{ text-align: center; color: #888; margin-top: 20px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>集成模型训练报告</h1>
            <h2>数据集信息</h2>
            <div class="metric">
                <span class="metric-name">数据集名称:</span>
                <span class="metric-value">{dataset_name}</span>
            </div>

            <h2>性能指标</h2>
            <div class="metric">
                <span class="metric-name">AUC-ROC:</span>
                <span class="metric-value">{auc_roc:.4f}</span>
            </div>
            <div class="metric">
                <span class="metric-name">AUC-PR:</span>
                <span class="metric-value">{auc_pr:.4f}</span>
            </div>
            <div class="metric">
                <span class="metric-name">Accuracy(%):</span>
                <span class="metric-value">{accuracy * 100:.2f}</span>
            </div>
            <div class="metric">
                <span class="metric-name">Precision(%):</span>
                <span class="metric-value">{precision * 100:.2f}</span>
            </div>
            <div class="metric">
                <span class="metric-name">F1 Score(%):</span>
                <span class="metric-value">{f1 * 100:.2f}</span>
            </div>

            <h2>训练信息</h2>
            <div class="metric">
                <span class="metric-name">训练时间:</span>
                <span class="metric-value">{train_time:.2f} 秒</span>
            </div>
            <div class="metric">
                <span class="metric-name">测试时间:</span>
                <span class="metric-value">{test_time:.2f} 秒</span>
            </div>
            <div class="metric">
                <span class="metric-name">总时间:</span>
                <span class="metric-value">{train_time + test_time:.2f} 秒</span>
            </div>

            <h2>模型文件</h2>
            <ul class="model-list">
    """

    for i, model_path in enumerate(model_paths, 1):
        html_content += f"                <li>模型 {i}: {model_path}</li>\n"

    html_content += f"""
            </ul>

            <div class="timestamp">
                报告生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}
            </div>
        </div>
    </body>
    </html>
    """

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--network_depth", choices=['1','2', '4'], default='4', help="网络深度")
    parser.add_argument("--batch_size", type=int, default=512, help="批次大小")
    parser.add_argument("--nb_batch", type=int, default=20, help="每个epoch的批次数")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    parser.add_argument("--data_set", type=str, default='creditcard_normalize', help="数据集名称")
    parser.add_argument("--output", type=str, default='./results/ensemble_5models_results.csv', help="输出文件路径")
    args = parser.parse_args()
    ensemble_train_5models(args)