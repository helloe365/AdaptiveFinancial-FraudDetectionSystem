import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import sys
import os
import time
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, f1_score
import logging
from datetime import datetime
import json

import sys
import os
try:
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from improved_loss import *
except ImportError:
    pass  # improved_loss是可选的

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

def run_devnet(args):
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
        runs = args.runs
        rauc = np.zeros(runs)
        ap = np.zeros(runs)
        accuracies = np.zeros(runs)
        precisions = np.zeros(runs)
        f1_scores = np.zeros(runs)
        filename = nm.strip()

        # 创建模型保存目录 - 按照要求的路径格式
        model_dir = os.path.join('./model', f'{filename}/single_model')
        os.makedirs(model_dir, exist_ok=True)

        # 创建结果保存目录 - 按照要求的路径格式
        result_dir = os.path.join('./results', f'{filename}/single_model')
        os.makedirs(result_dir, exist_ok=True)

        # 设置日志记录器
        logger = setup_logger(result_dir, filename)

        print("="*60)
        print("[TRAINING] 单模型训练开始")
        print("="*60)
        print(f"[DATASET] 数据集: {filename}")
        print(f"[NETWORK] 网络深度: {network_depth}")
        print(f"[BATCH] 批次大小: {args.batch_size}")
        print(f"[EPOCHS] 训练轮数: {args.epochs}")
        print(f"[RUNS] 运行次数: {args.runs}")
        print("="*60)

        logger.info(f"开始训练数据集: {filename}")
        logger.info(f"网络深度: {network_depth}")
        logger.info(f"批次大小: {args.batch_size}")
        logger.info(f"训练轮数: {args.epochs}")
        logger.info(f"运行次数: {args.runs}")

        print("\n[LOADING] 正在加载训练数据...")
        # 数据目录
        train_data_dir = os.path.join('./dataset', filename, 'train')
        test_data_dir = os.path.join('./dataset', filename, 'test')

        train_time = 0
        test_time = 0

        print("\n[TRAINING] 开始模型训练...")
        print("="*60)

        for i in range(runs):
            print(f"\n[RUN] 正在进行第 {i+1}/{runs} 轮训练")
            print("-" * 40)
            logger.info(f'{filename}: 第 {i+1} 轮训练')

            # 加载训练数据
            train_filename = f"train_data_run{i+1}.npz"
            train_path = os.path.join(train_data_dir, train_filename)

            if not os.path.exists(train_path):
                logger.error(f"训练数据文件不存在: {train_path}")
                logger.error("请先运行 generate_data.py 生成训练数据")
                continue

            train_data = np.load(train_path)
            x_train = train_data['x_train']
            y_train = train_data['y_train']
            fraud_indices = train_data['fraud_indices']
            normal_indices = train_data['normal_indices']

            print(f"[SUCCESS] 训练数据加载完成: {len(x_train)} 样本")
            print(f"   [FRAUD] 诈骗样本: {len(fraud_indices)}")
            print(f"   [NORMAL] 正常样本: {len(normal_indices)}")
            logger.info(f"加载训练数据: {len(x_train)} 样本")

            # 加载测试数据
            test_filename = f"test_data_run{i+1}.npz"
            test_path = os.path.join(test_data_dir, test_filename)

            if not os.path.exists(test_path):
                logger.error(f"测试数据文件不存在: {test_path}")
                continue

            test_data = np.load(test_path)
            x_test = test_data['x_test']
            y_test = test_data['y_test']

            logger.info(f"加载测试数据: {len(x_test)} 样本")

            input_dim = x_train.shape[1]

            # 创建数据集和数据加载器
            train_dataset = DevNetDataset(x_train, fraud_indices, normal_indices)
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
                        print(f'\r运行 {i+1}/{args.runs} | Epoch {epoch + 1}/{args.epochs} ({progress:.1f}%) | Loss: {avg_loss:.4f}', end='', flush=True)
                        logger.info(f'运行 {i+1}, Epoch {epoch + 1}/{args.epochs}, Loss: {avg_loss:.4f}')
                    else:
                        print(f'\r运行 {i+1}/{args.runs} | Epoch {epoch + 1}/{args.epochs} ({progress:.1f}%) | Loss: {avg_loss:.4f}', end='', flush=True)

            current_train_time = time.time() - start_time
            train_time += current_train_time

            print(f"\n[SUCCESS] 第 {i+1} 轮训练完成! 耗时: {current_train_time:.2f}秒")

            # 保存模型 - 按照要求的命名格式
            model_filename = f"devnet_model_run{i+1}.pt"
            model_path = os.path.join(model_dir, model_filename)
            torch.save(model.state_dict(), model_path)
            print(f"[SAVED] 模型已保存: {model_filename}")
            logger.info(f"模型已保存到: {model_path}")

            # 测试模型
            print(f"[TESTING] 正在测试模型...")
            start_time = time.time()
            model.eval()

            with torch.no_grad():
                x_test_tensor = torch.FloatTensor(x_test).to(device)
                scores = model(x_test_tensor).squeeze().cpu().numpy()

            current_test_time = time.time() - start_time
            test_time += current_test_time
            rauc[i], ap[i] = aucPerformance(scores, y_test)

            print(f"[SUCCESS] 第 {i+1} 轮测试完成! 耗时: {current_test_time:.2f}秒")
            print(f"[METRICS] AUC-ROC: {rauc[i]:.4f}, AUC-PR: {ap[i]:.4f}")

            # 计算分类指标
            threshold = np.median(scores)
            y_pred = (scores > threshold).astype(int)

            # 1. 整个测试集的指标
            overall_accuracy = accuracy_score(y_test, y_pred)
            overall_precision = precision_score(y_test, y_pred, zero_division=0)
            overall_f1 = f1_score(y_test, y_pred, zero_division=0)

            # 保存当前运行的指标
            accuracies[i] = overall_accuracy
            precisions[i] = overall_precision
            f1_scores[i] = overall_f1

            logger.info(f"\n=== 整个测试集指标 ===")
            logger.info(f"准确率: {overall_accuracy:.4f}")
            logger.info(f"精度: {overall_precision:.4f}")
            logger.info(f"F1分数: {overall_f1:.4f}")

            # 2. 只有正常数据的指标
            normal_test_indices = np.where(y_test == 0)[0]
            if len(normal_test_indices) > 0:
                normal_pred = y_pred[normal_test_indices]
                normal_true = y_test[normal_test_indices]

                normal_accuracy = accuracy_score(normal_true, normal_pred)
                normal_precision = precision_score(1-normal_true, 1-normal_pred, zero_division=0)
                normal_f1 = f1_score(1-normal_true, 1-normal_pred, zero_division=0)

                logger.info(f"\n=== 正常数据指标 ===")
                logger.info(f"样本数: {len(normal_test_indices)}")
                logger.info(f"准确率: {normal_accuracy:.4f}")
                logger.info(f"精度: {normal_precision:.4f}")
                logger.info(f"F1分数: {normal_f1:.4f}")

            # 3. 只有异常数据的指标
            fraud_test_indices = np.where(y_test == 1)[0]
            if len(fraud_test_indices) > 0:
                fraud_pred = y_pred[fraud_test_indices]
                fraud_true = y_test[fraud_test_indices]

                fraud_accuracy = accuracy_score(fraud_true, fraud_pred)
                fraud_precision = precision_score(fraud_true, fraud_pred, zero_division=0)
                fraud_f1 = f1_score(fraud_true, fraud_pred, zero_division=0)

                logger.info(f"\n=== 异常数据指标 ===")
                logger.info(f"样本数: {len(fraud_test_indices)}")
                logger.info(f"准确率: {fraud_accuracy:.4f}")
                logger.info(f"精度: {fraud_precision:.4f}")
                logger.info(f"F1分数: {fraud_f1:.4f}")

            logger.info("=" * 50)

        mean_auc = np.mean(rauc)
        std_auc = np.std(rauc)
        mean_aucpr = np.mean(ap)
        std_aucpr = np.std(ap)
        mean_accuracy = np.mean(accuracies)
        std_accuracy = np.std(accuracies)
        mean_precision = np.mean(precisions)
        std_precision = np.std(precisions)
        mean_f1 = np.mean(f1_scores)
        std_f1 = np.std(f1_scores)
        train_time = train_time/runs
        test_time = test_time/runs

        print(f"\n[COMPLETE] 所有训练完成!")
        print("="*60)
        print("[FINAL] 最终结果")
        print("="*60)
        print(f"[AUC-ROC] 平均 AUC-ROC: {mean_auc:.4f} ± {std_auc:.4f}")
        print(f"[AUC-PR] 平均 AUC-PR: {mean_aucpr:.4f} ± {std_aucpr:.4f}")
        print(f"[TIME] 平均训练时间: {train_time:.2f} 秒")
        print(f"[TIME] 平均测试时间: {test_time:.2f} 秒")
        print("="*60)

        logger.info(f"\n=== 最终结果 ===")
        logger.info(f"平均 AUC-ROC: {mean_auc:.4f} ± {std_auc:.4f}")
        logger.info(f"平均 AUC-PR: {mean_aucpr:.4f} ± {std_aucpr:.4f}")
        logger.info(f"Accuracy(%): {mean_accuracy * 100:.2f}")
        logger.info(f"Precision(%): {mean_precision * 100:.2f}")
        logger.info(f"F1 score(%): {mean_f1 * 100:.2f}")
        logger.info(f"平均运行时间: {train_time + test_time:.4f} 秒")

        # 保存结果 - 按照要求的命名格式
        result_path = os.path.join(result_dir, 'devnet_auc_performance_4depth_ensemble.csv')
        writeResults(filename+'_'+str(network_depth),
                    0, x_train.shape[1], len(x_train), 0, len(fraud_test_indices),
                    network_depth, mean_auc, mean_aucpr, std_auc, std_aucpr,
                    train_time, test_time, path=result_path)

        # 生成HTML报告 - 按照要求的命名格式
        html_report_path = os.path.join(result_dir, 'report.html')
        generate_html_report(filename, mean_auc, mean_aucpr,
                           mean_accuracy, mean_precision, mean_f1,
                           train_time, test_time, [model_path],
                           html_report_path)

        logger.info(f"HTML报告已保存到: {html_report_path}")

        # 保存训练日志 - 按照要求的命名格式
        log_filename = f'{filename}_training_log.txt'
        # 日志已经通过logger自动保存到指定位置
        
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
            'auc_roc': final_results.get('mean_auc_roc', 0.0),
            'auc_pr': final_results.get('mean_auc_pr', 0.0),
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
        <title>单模型训练报告 - {dataset_name}</title>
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
            <h1>单模型训练报告</h1>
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
    parser.add_argument("--runs", type=int, default=1, help="实验重复次数")
    # parser.add_argument("--data_set", type=str, default='creditcard_normalize', help="数据集名称")
    parser.add_argument("--data_set", type=str, default='creditcard_2023_normalize', help="数据集名称")
    parser.add_argument("--data_format", choices=['0','1'], default='0', help="数据格式 (兼容性参数)")
    parser.add_argument("--output", type=str, default='./results/devnet_auc_performance_30outliers_0.02contrate_2depth_10runs.csv', help="输出文件路径")
    args = parser.parse_args()
    run_devnet(args)