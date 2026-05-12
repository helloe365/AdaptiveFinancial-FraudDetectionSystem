/**
 * 自适应金融诈骗检测系统 - 主要JavaScript功能
 */

// 全局变量
window.FraudDetectionApp = {
    // 配置
    config: {
        progressUpdateInterval: 2000, // 进度更新间隔(毫秒)
        maxFileSize: 100 * 1024 * 1024, // 文件大小警告阈值(100MB)
        allowedExtensions: ['.csv', '.json', '.parquet', '.xlsx', '.xls']
    },
    
    // 当前任务ID
    currentTaskId: null,
    
    // 进度更新定时器
    progressTimer: null
};

/**
 * 页面加载完成后初始化
 */
$(document).ready(function() {
    initializeApp();
});

/**
 * 初始化应用
 */
function initializeApp() {
    // 初始化文件上传
    initFileUpload();
    
    // 初始化工具提示
    initTooltips();
    
    // 初始化其他组件
    initComponents();
    
    console.log('自适应金融诈骗检测系统Web界面已初始化');
}

/**
 * 初始化文件上传功能（仅用于非上传页面）
 */
function initFileUpload() {
    // 检查是否在上传页面，如果是则跳过初始化
    if (window.location.pathname.includes('/upload')) {
        console.log('在上传页面，跳过main.js的文件上传初始化');
        return;
    }

    const uploadArea = $('.upload-area');
    const fileInput = $('#file-input');

    if (uploadArea.length === 0) return;

    // 点击上传区域触发文件选择
    uploadArea.on('click', function() {
        fileInput.click();
    });

    // 文件选择变化
    fileInput.on('change', function() {
        const files = this.files;
        if (files.length > 0) {
            handleFileSelection(files[0]);
        }
    });

    // 拖拽上传
    uploadArea.on('dragover', function(e) {
        e.preventDefault();
        $(this).addClass('dragover');
    });

    uploadArea.on('dragleave', function(e) {
        e.preventDefault();
        $(this).removeClass('dragover');
    });

    uploadArea.on('drop', function(e) {
        e.preventDefault();
        $(this).removeClass('dragover');

        const files = e.originalEvent.dataTransfer.files;
        if (files.length > 0) {
            handleFileSelection(files[0]);
        }
    });
}

/**
 * 处理文件选择
 */
function handleFileSelection(file) {
    const config = window.FraudDetectionApp.config;
    
    // 检查文件扩展名
    const fileName = file.name.toLowerCase();
    const fileExt = '.' + fileName.split('.').pop();
    
    if (!config.allowedExtensions.includes(fileExt)) {
        showAlert('不支持的文件格式。请上传 CSV、JSON、Parquet 或 Excel 文件。', 'error');
        return;
    }
    
    // 检查文件大小
    if (file.size > config.maxFileSize) {
        showAlert(`文件大小为 ${formatFileSize(file.size)}，较大的文件可能会影响处理效率。`, 'warning');
    }
    
    // 更新界面显示
    updateFileInfo(file);
    
    console.log('文件选择:', file.name, formatFileSize(file.size));
}

/**
 * 更新文件信息显示
 */
function updateFileInfo(file) {
    const fileInfo = $('.file-info');
    if (fileInfo.length === 0) return;
    
    const html = `
        <div class="alert alert-info">
            <h6><i class="fas fa-file me-2"></i>已选择文件</h6>
            <p class="mb-1"><strong>文件名:</strong> ${file.name}</p>
            <p class="mb-1"><strong>大小:</strong> ${formatFileSize(file.size)}</p>
            <p class="mb-0"><strong>类型:</strong> ${file.type || '未知'}</p>
        </div>
    `;
    
    fileInfo.html(html);
}

/**
 * 格式化文件大小
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

/**
 * 显示警告信息
 */
function showAlert(message, type = 'info') {
    const alertClass = type === 'error' ? 'danger' : type;
    const iconClass = {
        'info': 'fa-info-circle',
        'success': 'fa-check-circle',
        'warning': 'fa-exclamation-triangle',
        'danger': 'fa-times-circle'
    }[alertClass] || 'fa-info-circle';
    
    const alertHtml = `
        <div class="alert alert-${alertClass} alert-dismissible fade show" role="alert">
            <i class="fas ${iconClass} me-2"></i>${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        </div>
    `;
    
    // 添加到页面顶部
    const container = $('.container-fluid').first();
    container.prepend(alertHtml);
    
    // 自动消失
    setTimeout(() => {
        $('.alert').first().alert('close');
    }, 5000);
}

/**
 * 初始化工具提示
 */
function initTooltips() {
    // 初始化Bootstrap工具提示
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
}

/**
 * 初始化其他组件
 */
function initComponents() {
    // 平滑滚动
    $('a[href^="#"]').on('click', function(e) {
        e.preventDefault();
        const target = $(this.getAttribute('href'));
        if (target.length) {
            $('html, body').animate({
                scrollTop: target.offset().top - 100
            }, 500);
        }
    });
    
    // 卡片悬停效果
    $('.card').hover(
        function() {
            $(this).addClass('shadow-lg');
        },
        function() {
            $(this).removeClass('shadow-lg');
        }
    );
}

/**
 * 工具函数
 */
window.FraudDetectionApp.utils = {
    formatFileSize: formatFileSize,
    showAlert: showAlert,
    
    /**
     * 格式化时间
     */
    formatTime: function(timestamp) {
        return new Date(timestamp).toLocaleString('zh-CN');
    },
    
    /**
     * 格式化百分比
     */
    formatPercent: function(value, decimals = 2) {
        return (value * 100).toFixed(decimals) + '%';
    }
};
