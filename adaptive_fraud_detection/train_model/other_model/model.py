import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DevNetD(nn.Module):
    '''
    深层网络架构，有三个隐藏层
    '''
    def __init__(self, input_dim):
        super(DevNetD, self).__init__()
        self.layer1 = nn.Linear(input_dim, 1000)
        self.layer2 = nn.Linear(1000, 250)
        self.layer3 = nn.Linear(250, 20)
        self.layer4 = nn.Linear(20, 1)
        
        self.weight_decay = 0.01
        
    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = F.relu(self.layer3(x))
        return self.layer4(x)

class DevNetS(nn.Module):
    '''
    单隐藏层网络架构
    '''
    def __init__(self, input_dim):
        super(DevNetS, self).__init__()
        self.layer1 = nn.Linear(input_dim, 20)
        self.layer2 = nn.Linear(20, 1)
        
        self.weight_decay = 0.01
        
    def forward(self, x):
        x = F.relu(self.layer1(x))
        return self.layer2(x)

class DevNetLinear(nn.Module):
    '''
    无隐藏层的网络架构，相当于从原始输入到异常分数的线性映射
    '''
    def __init__(self, input_dim):
        super(DevNetLinear, self).__init__()
        self.layer = nn.Linear(input_dim, 1)
        
    def forward(self, x):
        return self.layer(x)

class DevNetDeep(nn.Module):
    '''
    更深层的网络架构，6个隐藏层，提高检测准确率
    '''
    def __init__(self, input_dim):
        super(DevNetDeep, self).__init__()
        self.layer1 = nn.Linear(input_dim, 1024)
        self.layer2 = nn.Linear(1024, 512)
        self.layer3 = nn.Linear(512, 256)
        self.layer4 = nn.Linear(256, 128)
        self.layer5 = nn.Linear(128, 64)
        self.layer6 = nn.Linear(64, 32)
        self.layer7 = nn.Linear(32, 1)
        
        self.weight_decay = 0.005  # 降低权重衰减
        
        # 初始化权重
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
    def forward(self, x):
        x = F.leaky_relu(self.layer1(x), 0.1)
        x = F.leaky_relu(self.layer2(x), 0.1)
        x = F.leaky_relu(self.layer3(x), 0.1)
        x = F.leaky_relu(self.layer4(x), 0.1)
        x = F.leaky_relu(self.layer5(x), 0.1)
        x = F.leaky_relu(self.layer6(x), 0.1)
        return self.layer7(x)

class DevNetUltraDeep(nn.Module):
    '''
    超深层网络架构，8个隐藏层，带Dropout正则化
    '''
    def __init__(self, input_dim):
        super(DevNetUltraDeep, self).__init__()
        self.layer1 = nn.Linear(input_dim, 1024)
        self.dropout1 = nn.Dropout(0.2)
        
        self.layer2 = nn.Linear(1024, 768)
        self.dropout2 = nn.Dropout(0.2)
        
        self.layer3 = nn.Linear(768, 512)
        self.dropout3 = nn.Dropout(0.2)
        
        self.layer4 = nn.Linear(512, 384)
        self.dropout4 = nn.Dropout(0.2)
        
        self.layer5 = nn.Linear(384, 256)
        self.dropout5 = nn.Dropout(0.1)
        
        self.layer6 = nn.Linear(256, 128)
        self.dropout6 = nn.Dropout(0.1)
        
        self.layer7 = nn.Linear(128, 64)
        self.dropout7 = nn.Dropout(0.1)
        
        self.layer8 = nn.Linear(64, 32)
        self.layer9 = nn.Linear(32, 1)
        
        self.weight_decay = 0.001
        
        # 初始化权重
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
    def forward(self, x):
        x = F.leaky_relu(self.layer1(x), 0.1)
        x = self.dropout1(x)
        
        x = F.leaky_relu(self.layer2(x), 0.1)
        x = self.dropout2(x)
        
        x = F.leaky_relu(self.layer3(x), 0.1)
        x = self.dropout3(x)
        
        x = F.leaky_relu(self.layer4(x), 0.1)
        x = self.dropout4(x)
        
        x = F.leaky_relu(self.layer5(x), 0.1)
        x = self.dropout5(x)
        
        x = F.leaky_relu(self.layer6(x), 0.1)
        x = self.dropout6(x)
        
        x = F.leaky_relu(self.layer7(x), 0.1)
        x = self.dropout7(x)
        
        x = F.leaky_relu(self.layer8(x), 0.1)
        return self.layer9(x)

class DeviationLoss(nn.Module):
    '''
    基于z分数的偏差损失
    '''
    def __init__(self, ref_size=5000):
        super(DeviationLoss, self).__init__()
        self.confidence_margin = 5.0
        # 创建参考分布
        self.register_buffer('ref_dist', torch.FloatTensor(np.random.normal(loc=0., scale=1.0, size=ref_size)))

        
    def forward(self, y_pred, y_true):
        # 计算z分数偏差
        dev = (y_pred - torch.mean(self.ref_dist)) / torch.std(self.ref_dist)
        
        # 内部样本损失和异常样本损失
        inlier_loss = torch.abs(dev)
        outlier_loss = torch.abs(torch.clamp(self.confidence_margin - dev, min=0.))
        
        # 总损失
        loss = torch.mean((1 - y_true) * inlier_loss + y_true * outlier_loss)
        return loss

def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def create_network(input_dim, network_depth):
    if network_depth == '4':
        model = DevNetD(input_dim)
    elif network_depth == '2':
        model = DevNetS(input_dim)
    elif network_depth == '1':
        model = DevNetLinear(input_dim)
    elif network_depth == '6':  # 新增深层模型
        model = DevNetDeep(input_dim)
    elif network_depth == '8':  # 新增超深层模型
        model = DevNetUltraDeep(input_dim)
    else:
        raise ValueError("网络深度设置不正确")
    
    return model