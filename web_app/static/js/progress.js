/**
 * 进度显示相关JavaScript功能
 */

// 进度监控类
class ProgressMonitor {
    constructor(taskId, options = {}) {
        this.taskId = taskId;
        this.options = {
            updateInterval: options.updateInterval || 2000,
            maxRetries: options.maxRetries || 3,
            retryDelay: options.retryDelay || 5000,
            ...options
        };
        
        this.timer = null;
        this.retryCount = 0;
        this.isCompleted = false;
        this.lastUpdateTime = Date.now();
        
        this.initializeElements();
    }
    
    initializeElements() {
        this.elements = {
            statusBadge: $('#task-status'),
            currentStep: $('#current-step'),
            progressBar: $('#progress-bar'),
            stepIndicator: $('#step-indicator'),
            messageText: $('#message-text'),
            currentMessage: $('#current-message'),
            logContainer: $('#log-container'),
            cancelBtn: $('#cancel-btn'),
            refreshBtn: $('#refresh-btn')
        };
    }
    
    start() {
        console.log(`开始监控任务进度: ${this.taskId}`);
        this.updateProgress();
        this.timer = setInterval(() => this.updateProgress(), this.options.updateInterval);
    }
    
    stop() {
        if (this.timer) {
            clearInterval(this.timer);
            this.timer = null;
            console.log('进度监控已停止');
        }
    }
    
    async updateProgress() {
        try {
            const response = await fetch(`/detection/api/progress/${this.taskId}`);
            
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}: ${response.statusText}`);
            }
            
            const data = await response.json();
            this.handleProgressUpdate(data);
            this.retryCount = 0; // 重置重试计数
            this.lastUpdateTime = Date.now();
            
        } catch (error) {
            console.error('获取进度失败:', error);
            this.handleError(error);
        }
    }
    
    handleProgressUpdate(data) {
        // 更新状态徽章
        this.updateStatusBadge(data.status);
        
        // 更新当前步骤
        this.elements.currentStep.text(data.current_step || '未知');
        
        // 更新进度条
        this.updateProgressBar(data.progress_percent || 0);
        
        // 更新步骤指示器
        this.updateStepIndicator(data.step_index || 0);
        
        // 更新消息
        this.updateMessage(data.message || '处理中...');
        
        // 更新日志
        if (data.logs && data.logs.length > 0) {
            this.updateLogs(data.logs);
        }
        
        // 检查任务状态
        this.checkTaskCompletion(data);
    }
    
    updateStatusBadge(status) {
        const statusMap = {
            'pending': { text: '等待中', class: 'status-pending' },
            'running': { text: '运行中', class: 'status-running' },
            'completed': { text: '已完成', class: 'status-completed' },
            'failed': { text: '失败', class: 'status-failed' },
            'cancelled': { text: '已取消', class: 'status-cancelled' }
        };
        
        const statusInfo = statusMap[status] || { text: status, class: 'status-unknown' };
        
        this.elements.statusBadge
            .removeClass('status-pending status-running status-completed status-failed status-cancelled status-unknown')
            .addClass(statusInfo.class)
            .text(statusInfo.text);
    }
    
    updateProgressBar(percent) {
        const roundedPercent = Math.round(percent);
        this.elements.progressBar
            .css('width', `${percent}%`)
            .attr('aria-valuenow', percent)
            .text(`${roundedPercent}%`);
        
        // 添加动画效果
        if (percent > 0 && percent < 100) {
            this.elements.progressBar.addClass('progress-bar-animated');
        } else {
            this.elements.progressBar.removeClass('progress-bar-animated');
        }
    }
    
    updateStepIndicator(currentStep) {
        this.elements.stepIndicator.find('.step').each((index, element) => {
            const $step = $(element);
            $step.removeClass('active completed');
            
            if (index < currentStep) {
                $step.addClass('completed');
            } else if (index === currentStep) {
                $step.addClass('active');
            }
        });
    }
    
    updateMessage(message) {
        this.elements.messageText.text(message);
        
        // 添加淡入效果
        this.elements.messageText.fadeOut(100).fadeIn(300);
    }
    
    updateLogs(logs) {
        const container = this.elements.logContainer;
        container.empty();
        
        logs.forEach(log => {
            const logLine = $('<div class="log-line"></div>');
            
            // 根据日志内容添加样式
            if (log.includes('ERROR') || log.includes('失败')) {
                logLine.addClass('log-error');
            } else if (log.includes('WARNING') || log.includes('警告')) {
                logLine.addClass('log-warning');
            } else if (log.includes('SUCCESS') || log.includes('成功') || log.includes('完成')) {
                logLine.addClass('log-success');
            } else {
                logLine.addClass('log-info');
            }
            
            logLine.text(log);
            container.append(logLine);
        });
        
        // 滚动到底部
        container.scrollTop(container[0].scrollHeight);
    }
    
    checkTaskCompletion(data) {
        if (this.isCompleted) return;
        
        switch (data.status) {
            case 'completed':
                this.onTaskCompleted(data);
                break;
            case 'failed':
                this.onTaskFailed(data);
                break;
            case 'cancelled':
                this.onTaskCancelled(data);
                break;
        }
    }
    
    onTaskCompleted(data) {
        this.isCompleted = true;
        this.stop();
        
        // 更新消息样式
        this.elements.currentMessage
            .removeClass('alert-info alert-warning alert-danger')
            .addClass('alert-success');
        
        this.elements.messageText.html(
            '<i class="fas fa-check-circle me-2"></i>检测任务已完成！'
        );
        
        // 更新按钮
        this.elements.cancelBtn.hide();
        this.elements.refreshBtn
            .removeClass('btn-outline-secondary')
            .addClass('btn-success')
            .html('<i class="fas fa-chart-line me-2"></i>查看结果')
            .off('click')
            .on('click', () => {
                window.location.href = `/results/${this.taskId}`;
            });
        
        // 显示成功通知
        this.showNotification('检测任务已完成！点击"查看结果"按钮查看详细结果。', 'success');
        
        // 播放完成音效（如果支持）
        this.playNotificationSound();
    }
    
    onTaskFailed(data) {
        this.isCompleted = true;
        this.stop();
        
        // 更新消息样式
        this.elements.currentMessage
            .removeClass('alert-info alert-warning')
            .addClass('alert-danger');
        
        const errorMsg = data.error_message || '未知错误';
        this.elements.messageText.html(
            `<i class="fas fa-times-circle me-2"></i>任务执行失败: ${errorMsg}`
        );
        
        // 更新按钮
        this.elements.cancelBtn.hide();
        this.elements.refreshBtn
            .removeClass('btn-outline-secondary')
            .addClass('btn-outline-danger')
            .html('<i class="fas fa-redo me-2"></i>重新开始')
            .off('click')
            .on('click', () => {
                window.location.href = '/upload/';
            });
        
        // 显示错误通知
        this.showNotification(`任务执行失败: ${errorMsg}`, 'error');
    }
    
    onTaskCancelled(data) {
        this.isCompleted = true;
        this.stop();
        
        // 更新消息样式
        this.elements.currentMessage
            .removeClass('alert-info alert-danger')
            .addClass('alert-warning');
        
        this.elements.messageText.html(
            '<i class="fas fa-ban me-2"></i>任务已被取消'
        );
        
        // 更新按钮
        this.elements.cancelBtn.hide();
        this.elements.refreshBtn
            .removeClass('btn-outline-secondary')
            .addClass('btn-outline-primary')
            .html('<i class="fas fa-plus me-2"></i>新建任务')
            .off('click')
            .on('click', () => {
                window.location.href = '/upload/';
            });
        
        // 显示取消通知
        this.showNotification('任务已取消', 'info');
    }
    
    handleError(error) {
        this.retryCount++;
        
        if (this.retryCount <= this.options.maxRetries) {
            console.log(`重试获取进度 (${this.retryCount}/${this.options.maxRetries})`);
            setTimeout(() => this.updateProgress(), this.options.retryDelay);
        } else {
            console.error('达到最大重试次数，停止监控');
            this.stop();
            
            this.elements.currentMessage
                .removeClass('alert-info')
                .addClass('alert-warning');
            
            this.elements.messageText.html(
                '<i class="fas fa-exclamation-triangle me-2"></i>无法获取任务进度，请手动刷新页面'
            );
            
            this.showNotification('连接失败，请检查网络连接', 'warning');
        }
    }
    
    showNotification(message, type = 'info') {
        // 使用全局通知函数
        if (window.FraudDetectionApp && window.FraudDetectionApp.utils) {
            window.FraudDetectionApp.utils.showAlert(message, type);
        } else {
            // 备用通知方式
            alert(message);
        }
    }
    
    playNotificationSound() {
        // 尝试播放通知音效
        try {
            const audio = new Audio('data:audio/wav;base64,UklGRnoGAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQoGAACBhYqFbF1fdJivrJBhNjVgodDbq2EcBj+a2/LDciUFLIHO8tiJNwgZaLvt559NEAxQp+PwtmMcBjiR1/LMeSwFJHfH8N2QQAoUXrTp66hVFApGn+DyvmwhBSuBzvLZiTYIG2m98OScTgwOUarm7blmGgU7k9n1unEiBC13yO/eizEIHWq+8+OWT');
            audio.play().catch(() => {
                // 忽略音频播放错误
            });
        } catch (e) {
            // 忽略音频相关错误
        }
    }
    
    // 手动刷新进度
    refresh() {
        this.retryCount = 0;
        this.updateProgress();
    }
    
    // 取消任务
    async cancel() {
        if (!confirm('确定要取消当前任务吗？')) {
            return;
        }
        
        try {
            const response = await fetch(`/detection/cancel/${this.taskId}`, {
                method: 'POST'
            });
            
            const data = await response.json();
            
            if (data.success) {
                this.showNotification('任务已取消', 'info');
                this.onTaskCancelled(data);
            } else {
                this.showNotification(data.message || '取消任务失败', 'error');
            }
        } catch (error) {
            console.error('取消任务失败:', error);
            this.showNotification('取消任务失败', 'error');
        }
    }
}

// 全局进度监控实例
window.ProgressMonitor = ProgressMonitor;
