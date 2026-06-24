import torch.nn as nn
import torch.utils.model_zoo as model_zoo
import torch
import logging
import math
import torchvision
from collections import OrderedDict
from copy import deepcopy
from typing import Optional
from torch import Tensor

__all__ = ['ResNet', 'resnet18', 'resnet34', 'resnet50', 'resnet101',
           'resnet152']


model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}


def conv3x3(in_planes, out_planes, stride=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, dilation=1):
        super(Bottleneck, self).__init__()
        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes, stride, dilation=dilation)   # origin:没有dilation
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)

        # self.ca = ChannelAttention(planes * 4)
        # self.sa = SpatialAttention()

        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        # out = self.ca(out) * out
        # out = self.sa(out) * out

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

class ResNet(nn.Module):
    # resnet101: [3, 4, 23, 3]
    def __init__(self, block, layers, num_classes=1000, modality='dual'):
        """
        modality: 'single' 只跑一个 3‑通道流，
                  'dual'   拆 6‑通道成两条 3‑通道流（RGBD/RGBFlow）
        """
        super(ResNet, self).__init__()
        self.modality = modality
        self.inplanes = 64

        # --- 公共部分 ---
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1   = nn.BatchNorm2d(64)
        self.relu  = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 各层
        self.layer1 = self._make_layer(block, 64,  layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # 只在 dual 模式下才需要第二路
        if self.modality == 'dual':
            self.inplanes = 64
            self.conv2 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn2   = nn.BatchNorm2d(64)
            self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            self.layer5 = self._make_layer(block, 64,  layers[0])
            self.layer6 = self._make_layer(block, 128, layers[1], stride=2)
            self.layer7 = self._make_layer(block, 256, layers[2], stride=2)
            self.layer8 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 权重初始化略…
    def _make_layer(self, block, planes, blocks, stride=1, dilation=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, dilation))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, dilation=dilation))
        return nn.Sequential(*layers)

    def forward(self, x):
        if self.modality == 'single':
            return self._forward_single(x)
        else:
            return self._forward_dual(x)

    def _forward_single(self, x):
        """单流：处理 (N,3,H,W)，返回 (N,feat_dim)"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x  # (N, feat_dim)

    def _forward_dual(self, x):
        """
        双流：处理 (N,6,H,W)，先拆两路，再各自走一遍，然后返回两个特征张量列表
        输出 [feat1, feat2]，每个 (N, feat_dim)
        """
        # 拆成两条 3‑通道
        x1, x2 = x.split(3, dim=1)

        # 第一条流
        y1 = self.conv1(x1); y1 = self.bn1(y1); y1 = self.relu(y1); y1 = self.maxpool(y1)
        y1 = self.layer1(y1); y1 = self.layer2(y1); y1 = self.layer3(y1); y1 = self.layer4(y1)
        y1 = self.avgpool(y1); y1 = torch.flatten(y1, 1)

        # 第二条流
        y2 = self.conv2(x2); y2 = self.bn2(y2); y2 = self.relu(y2); y2 = self.maxpool2(y2)
        y2 = self.layer5(y2); y2 = self.layer6(y2); y2 = self.layer7(y2); y2 = self.layer8(y2)
        y2 = self.avgpool(y2); y2 = torch.flatten(y2, 1)

        return [y1, y2]

def xavier(model):
    def weights_init(m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1 and hasattr(m, 'weight'):
            torch.nn.init.xavier_uniform(m.weight.data, gain=1.)
            if m.bias is not None:
                m.bias.data.zero_()
        elif classname.find('BatchNorm') != -1:
            m.weight.data.fill_(1.0)
            if m.bias is not None:
                m.bias.data.zero_()
        elif classname.find('Linear') != -1:
            torch.nn.init.xavier_uniform(m.weight.data, gain=1.)
            if m.bias is not None:
                m.bias.data.zero_()
        elif classname in ['Sequential', 'AvgPool', 'MaxPool', \
                           'Dropout', 'ReLU', 'Softmax', 'BnActConv'] \
             or 'Block' in classname:
            pass
        else:
            if classname != classname.upper():
                logging.warning("Initializer:: '{}' is uninitialized.".format(classname))

    model.apply(weights_init)


def init_from_pretrain(model, pretrain, strict=False):
    pretrain_rgb = pretrain.copy()
    pretrain_dep = pretrain_rgb.copy()
    for k, v in list(pretrain_dep.items()):
        if 'conv1.weight' == k:
            pretrain_dep.update({k.replace('conv1.weight','conv02.weight'):pretrain_dep.pop(k)})
        elif 'bn1.running_mean' == k:
            pretrain_dep.update({k.replace('bn1.running_mean','bn02.running_mean'):pretrain_dep.pop(k)})
        elif 'bn1.running_var' == k:
            pretrain_dep.update({k.replace('bn1.running_var','bn02.running_var'):pretrain_dep.pop(k)})
        elif 'bn1.weight' == k:
            pretrain_dep.update({k.replace('bn1.','bn02.'):pretrain_dep.pop(k)})
        elif 'bn1.bias' == k:
            pretrain_dep.update({k.replace('bn1.bias','bn02.bias'):pretrain_dep.pop(k)})
        elif 'layer1' in k:
            pretrain_dep.update({k.replace('layer1.','layer05.'):pretrain_dep.pop(k)})
        elif 'layer2' in k:
            pretrain_dep.update({k.replace('layer2.','layer06.'):pretrain_dep.pop(k)})            
        elif 'layer3' in k:
            pretrain_dep.update({k.replace('layer3.','layer07.'):pretrain_dep.pop(k)})
        elif 'layer4' in k:
            pretrain_dep.update({k.replace('layer4.','layer08.'):pretrain_dep.pop(k)}) 
        elif 'fc' in k:
            pretrain_dep.update({k.replace('fc.','fc.'):pretrain_dep.pop(k)})

    pretrain_new = pretrain_rgb.copy()
    del pretrain_new['fc.weight']
    del pretrain_new['fc.bias']
    pretrain_new.update(pretrain_dep)
    
    model.load_state_dict({k:v for k,v in pretrain_new.items()}, strict=strict)

    
def resnet18(pretrained=False, **kwargs):
    """Constructs a ResNet-18 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(BasicBlock, [2, 2, 2, 2], **kwargs)
    if pretrained:
        print("resnet_18 RGB-D model parameters loading from pretrain...")
        pretrain = model_zoo.load_url(model_urls['resnet18'])
        init_from_pretrain(model=model, pretrain=pretrain, strict=False)
    else:
        xavier(model)
    return model


def resnet34(pretrained=False, **kwargs):
    """Constructs a ResNet-34 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(BasicBlock, [3, 4, 6, 3], **kwargs)
    if pretrained:
        print("resnet_34 RGB-D model parameters loading from pretrain...")
        pretrain = model_zoo.load_url(model_urls['resnet34'])
        init_from_pretrain(model = model, pretrain = pretrain, strict = False)
    else:
        xavier(model)
    return model


def resnet50(pretrained=False, **kwargs):
    """Constructs a ResNet-50 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(Bottleneck, [3, 4, 6, 3], **kwargs)
    if pretrained:
        print("resnet_50 RGB-D model parameters loading from pretrain...")
        pretrain = model_zoo.load_url(model_urls['resnet50'])
        # pretrain = torch.load('/home/liulb/liuz/dscmt/models/resnet50-19c8e357.pth', map_location='cpu')
        init_from_pretrain(model=model, pretrain=pretrain, strict=False)
    else:
        xavier(model)
    return model


def resnet101(pretrained=False, **kwargs):
    """Constructs a ResNet-101 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(Bottleneck, [3, 4, 23, 3], **kwargs)
    if pretrained:
        print("resnet_101 RGB-D model parameters loading from pretrain...")
        # pretrain = model_zoo.load_url(model_urls['resnet101'])
        pretrain = torch.load('./models/resnet101-5d3b4d8f.pth', map_location='cpu')
        init_from_pretrain(model=model, pretrain=pretrain, strict=False)
    else:
        xavier(model)
    return model

    
def resnet152(pretrained=False, **kwargs):
    """Constructs a ResNet-152 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = ResNet(Bottleneck, [3, 8, 36, 3], **kwargs)
    if pretrained:
        print("resnet_152 RGB-D model parameters loading from pretrain...")
        pretrain = model_zoo.load_url(model_urls['resnet52'])
        init_from_pretrain(model = model, pretrain=pretrain, strict = False)
    else:
        xavier(model)
    return model
