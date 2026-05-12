#!/usr/bin/env python3
"""
性能监控脚本
监控Web应用的性能指标和系统资源使用情况
"""

import psutil
import time
import os
import sys
import json
from datetime import datetime
from pathlib import Path

class PerformanceMonitor:
    """性能监控器"""
    
    def __init__(self):
        self.start_time = time.time()
        self.log_file = 'logs/performance.log'
        self.ensure_log_dir()
    
    def ensure_log_dir(self):
        """确保日志目录存在"""
        os.makedirs('logs', exist_ok=True)
    
    def get_system_info(self):
        """获取系统信息"""
        return {
            'cpu_count': psutil.cpu_count(),
            'cpu_count_logical': psutil.cpu_count(logical=True),
            'memory_total': psutil.virtual_memory().total,
            'disk_total': psutil.disk_usage('.').total,
            'platform': sys.platform,
            'python_version': sys.version
        }
    
    def get_current_metrics(self):
        """获取当前性能指标"""
        # CPU使用率
        cpu_percent = psutil.cpu_percent(interval=1)
        cpu_per_core = psutil.cpu_percent(interval=1, percpu=True)
        
        # 内存使用情况
        memory = psutil.virtual_memory()
        
        # 磁盘使用情况
        disk = psutil.disk_usage('.')
        
        # 网络IO
        net_io = psutil.net_io_counters()
        
        # 磁盘IO
        disk_io = psutil.disk_io_counters()
        
        # 进程信息
        process_count = len(psutil.pids())
        
        return {
            'timestamp': datetime.now().isoformat(),
            'uptime': time.time() - self.start_time,
            'cpu': {
                'percent': cpu_percent,
                'per_core': cpu_per_core,
                'load_avg': os.getloadavg() if hasattr(os, 'getloadavg') else None
            },
            'memory': {
                'total': memory.total,
                'available': memory.available,
                'percent': memory.percent,
                'used': memory.used,
                'free': memory.free
            },
            'disk': {
                'total': disk.total,
                'used': disk.used,
                'free': disk.free,
                'percent': (disk.used / disk.total) * 100
            },
            'network': {
                'bytes_sent': net_io.bytes_sent,
                'bytes_recv': net_io.bytes_recv,
                'packets_sent': net_io.packets_sent,
                'packets_recv': net_io.packets_recv
            },
            'disk_io': {
                'read_bytes': disk_io.read_bytes if disk_io else 0,
                'write_bytes': disk_io.write_bytes if disk_io else 0,
                'read_count': disk_io.read_count if disk_io else 0,
                'write_count': disk_io.write_count if disk_io else 0
            },
            'processes': process_count
        }
    
    def get_app_specific_metrics(self):
        """获取应用特定的指标"""
        metrics = {}
        
        # 检查目录大小
        directories = ['uploads', 'temp', 'results', 'logs']
        for directory in directories:
            if os.path.exists(directory):
                size = self.get_directory_size(directory)
                file_count = self.get_file_count(directory)
                metrics[f'{directory}_size'] = size
                metrics[f'{directory}_files'] = file_count
        
        # 检查任务文件
        task_dir = 'temp/tasks'
        if os.path.exists(task_dir):
            task_files = list(Path(task_dir).glob('task_*.json'))
            progress_files = list(Path(task_dir).glob('progress_*.json'))
            metrics['active_tasks'] = len(task_files)
            metrics['progress_files'] = len(progress_files)
        
        # 检查日志文件
        log_dir = 'logs'
        if os.path.exists(log_dir):
            log_files = list(Path(log_dir).glob('*.log'))
            metrics['log_files'] = len(log_files)
            
            # 最新日志文件大小
            if log_files:
                latest_log = max(log_files, key=os.path.getctime)
                metrics['latest_log_size'] = os.path.getsize(latest_log)
        
        return metrics
    
    def get_directory_size(self, directory):
        """获取目录大小（字节）"""
        total_size = 0
        try:
            for dirpath, dirnames, filenames in os.walk(directory):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    if os.path.exists(filepath):
                        total_size += os.path.getsize(filepath)
        except Exception:
            pass
        return total_size
    
    def get_file_count(self, directory):
        """获取目录中的文件数量"""
        count = 0
        try:
            for dirpath, dirnames, filenames in os.walk(directory):
                count += len(filenames)
        except Exception:
            pass
        return count
    
    def format_bytes(self, bytes_value):
        """格式化字节数"""
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if bytes_value < 1024.0:
                return f"{bytes_value:.2f} {unit}"
            bytes_value /= 1024.0
        return f"{bytes_value:.2f} PB"
    
    def log_metrics(self, metrics):
        """记录指标到日志文件"""
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(metrics) + '\n')
        except Exception as e:
            print(f"记录日志失败: {e}")
    
    def print_metrics(self, metrics):
        """打印指标到控制台"""
        print(f"\n📊 性能监控 - {metrics['timestamp']}")
        print("=" * 60)
        
        # CPU
        print(f"🖥️  CPU使用率: {metrics['cpu']['percent']:.1f}%")
        if metrics['cpu']['load_avg']:
            print(f"   负载平均值: {metrics['cpu']['load_avg']}")
        
        # 内存
        memory = metrics['memory']
        print(f"💾 内存使用: {memory['percent']:.1f}% ({self.format_bytes(memory['used'])}/{self.format_bytes(memory['total'])})")
        print(f"   可用内存: {self.format_bytes(memory['available'])}")
        
        # 磁盘
        disk = metrics['disk']
        print(f"💿 磁盘使用: {disk['percent']:.1f}% ({self.format_bytes(disk['used'])}/{self.format_bytes(disk['total'])})")
        
        # 网络
        network = metrics['network']
        print(f"🌐 网络IO: 发送 {self.format_bytes(network['bytes_sent'])}, 接收 {self.format_bytes(network['bytes_recv'])}")
        
        # 进程
        print(f"⚙️  进程数量: {metrics['processes']}")
        
        # 应用指标
        app_metrics = metrics.get('app_metrics', {})
        if app_metrics:
            print(f"\n📁 应用目录:")
            for key, value in app_metrics.items():
                if key.endswith('_size'):
                    dir_name = key.replace('_size', '')
                    print(f"   {dir_name}: {self.format_bytes(value)}")
                elif key.endswith('_files'):
                    dir_name = key.replace('_files', '')
                    print(f"   {dir_name} 文件数: {value}")
            
            if 'active_tasks' in app_metrics:
                print(f"   活跃任务: {app_metrics['active_tasks']}")
    
    def check_performance_issues(self, metrics):
        """检查性能问题"""
        issues = []
        
        # CPU使用率过高
        if metrics['cpu']['percent'] > 80:
            issues.append(f"[WARNING] CPU使用率过高: {metrics['cpu']['percent']:.1f}%")

        # 内存使用率过高
        if metrics['memory']['percent'] > 85:
            issues.append(f"[WARNING] 内存使用率过高: {metrics['memory']['percent']:.1f}%")

        # 磁盘使用率过高
        if metrics['disk']['percent'] > 90:
            issues.append(f"[WARNING] 磁盘使用率过高: {metrics['disk']['percent']:.1f}%")

        # 可用内存过低
        if metrics['memory']['available'] < 1024 * 1024 * 1024:  # 1GB
            issues.append(f"[WARNING] 可用内存过低: {self.format_bytes(metrics['memory']['available'])}")
        
        # 应用特定检查
        app_metrics = metrics.get('app_metrics', {})
        
        # 临时文件过多
        if app_metrics.get('temp_files', 0) > 100:
            issues.append(f"[WARNING] 临时文件过多: {app_metrics['temp_files']}")
        
        # 日志文件过大
        if app_metrics.get('latest_log_size', 0) > 100 * 1024 * 1024:  # 100MB
            issues.append(f"[WARNING] 日志文件过大: {self.format_bytes(app_metrics['latest_log_size'])}")
        
        return issues
    
    def monitor_once(self):
        """执行一次监控"""
        # 获取系统指标
        metrics = self.get_current_metrics()
        
        # 获取应用指标
        app_metrics = self.get_app_specific_metrics()
        metrics['app_metrics'] = app_metrics
        
        # 检查性能问题
        issues = self.check_performance_issues(metrics)
        metrics['issues'] = issues
        
        # 记录日志
        self.log_metrics(metrics)
        
        # 打印到控制台
        self.print_metrics(metrics)
        
        # 显示问题
        if issues:
            print(f"\n[ALERT] 发现 {len(issues)} 个性能问题:")
            for issue in issues:
                print(f"   {issue}")
        else:
            print(f"\n[OK] 系统性能正常")
        
        return metrics
    
    def monitor_continuous(self, interval=60):
        """连续监控"""
        print(f"🔄 开始连续性能监控 (间隔: {interval}秒)")
        print("按 Ctrl+C 停止监控")
        
        try:
            while True:
                self.monitor_once()
                time.sleep(interval)
        except KeyboardInterrupt:
            print(f"\n⏹️  监控已停止")

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='性能监控工具')
    parser.add_argument('--continuous', '-c', action='store_true', help='连续监控模式')
    parser.add_argument('--interval', '-i', type=int, default=60, help='监控间隔（秒）')
    parser.add_argument('--system-info', '-s', action='store_true', help='显示系统信息')
    
    args = parser.parse_args()
    
    monitor = PerformanceMonitor()
    
    if args.system_info:
        print("💻 系统信息:")
        print("=" * 40)
        system_info = monitor.get_system_info()
        for key, value in system_info.items():
            if key == 'memory_total':
                print(f"{key}: {monitor.format_bytes(value)}")
            elif key == 'disk_total':
                print(f"{key}: {monitor.format_bytes(value)}")
            else:
                print(f"{key}: {value}")
        print()
    
    if args.continuous:
        monitor.monitor_continuous(args.interval)
    else:
        monitor.monitor_once()

if __name__ == "__main__":
    main()
