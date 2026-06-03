"""
Hybrid V1+V2 Version: config.py
- 完全保留 V1 的生态参数
"""

import re
import torch
from torch.utils.data import DataLoader

from geoseg.models.Pim import PhysVMambaSeg
from geoseg.datasets.acdc_dataset import ACDCDataset
from geoseg.losses.acdc_pimloss import HybridDecouplingJointLoss

# =========================================================
# 🌟 ABLATION STUDY FLAGS
# =========================================================
ABLATION_CONFIG = {
    'USE_PHYSICS': True,
    'PRIOR_TYPE': 'both',
    'FUSION_MODE': 'pga',
    'USE_DEHAZE': True, # 激活 V1 的去雾辅助分支
}

# =========================================================
# 🌟 DISTILLATION STRATEGY
# =========================================================
USE_CONSISTENCY_LOSS = True
CONSISTENCY_WEIGHT = 0.15
DEHAZE_WEIGHT = 0.1
CONSISTENCY_WARMUP_EPOCHS = 10
CONSISTENCY_RAMPUP_EPOCHS = 15

# =========================================================
# 基础训练参数
# =========================================================
CLASSES = (
    'road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
    'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider', 'car',
    'truck', 'bus', 'train', 'motorcycle', 'bicycle'
)
classes = CLASSES
num_classes = len(CLASSES)

max_epoch = 150
ignore_index = 255
train_batch_size = 2
val_batch_size = 2

lr = 6e-4
weight_decay = 0.01
backbone_lr = 6e-5
backbone_weight_decay = 0.01
gpus = 1

data_root = '/root/lanyun-tmp/data/ACDC'
backbone_model_pretrain_path = 'pretrain_weights/vssm_tiny_0230_ckpt_epoch_262.pth'
log_name = "ACDC_Hybrid_V1Model_V2Strategy"
weights_path = f"model_weights/{log_name}"
monitor = 'val_mIoU'
monitor_mode = 'max'
save_top_k = 3
save_last = True
check_val_every_n_epoch = 1

resume_ckpt_path = None
pretrained_ckpt_path = None

# =========================================================
# 🛠️ 核心组件实例化
# =========================================================
net = PhysVMambaSeg(num_classes=num_classes, ablation_cfg=ABLATION_CONFIG)
if backbone_model_pretrain_path:
    net.load_pretrained(backbone_model_pretrain_path)

loss = HybridDecouplingJointLoss(
    ce_weight=1.0,
    dice_weight=1.0,
    cons_weight=CONSISTENCY_WEIGHT,
    aux_weight=DEHAZE_WEIGHT,
    ignore_index=ignore_index
)

train_dataset = ACDCDataset(data_root=data_root, mode='train')
val_dataset = ACDCDataset(data_root=data_root, mode='val')

train_loader = DataLoader(train_dataset, batch_size=train_batch_size, num_workers=4, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=val_batch_size, num_workers=4, shuffle=False)

def manual_process_model_params(model, layerwise_params):
    params = []
    memo = set()
    for pattern, options in layerwise_params.items():
        group = {'params': [], **options}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if re.search(pattern, name) and id(param) not in memo:
                group['params'].append(param)
                memo.add(id(param))
        if group['params']:
            params.append(group)

    default_group = {'params': []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) not in memo:
            default_group['params'].append(param)
            memo.add(id(param))
    if default_group['params']:
        params.append(default_group)
    return params

layerwise_params = {r".*stages.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}









# """
#
# Date: 2026-3-26(Modified)
# - 物理定律嵌入的动态状态空间分割网络
#
# ACDC config for PhysVMambaSeg.
#
# This config assumes the dataset has already been flattened into:
#
# data/acdc/
#   train/images
#   train/images_ref
#   train/masks
#   val/images
#   val/images_ref
#   val/masks
# """
#
# import re
# import torch
# from torch.utils.data import DataLoader
# from geoseg.losses.acdc_pimloss import *
# from geoseg.datasets.acdc_dataset import *
# from geoseg.models.Pim import PhysVMambaSeg   # 模型路径
#
# # ==============================================================================
# # ABLATION STUDY FLAGS (保持你的方案C)
# # ==============================================================================
# ABLATION_CONFIG = {
#     'USE_PHYSICS': True,
#     'PRIOR_TYPE': 'both',
#     'FUSION_MODE': 'pga',
#     'USE_DEHAZE': True,
# }
#
# USE_CONSISTENCY_LOSS = True
# USE_DEHAZE = ABLATION_CONFIG['USE_DEHAZE']
# CONSISTENCY_WEIGHT = 0.15
# DEHAZE_WEIGHT = 0.1
#
# # ==============================================================================
# # training hparam (针对 ACDC 调整)
# # ==============================================================================
# max_epoch = 100
# ignore_index = 255   # Cityscapes/ACDC 标准
# num_classes = 19     # <--- 关键修改
#
# # ACDC 图像较大 (~1920x1080)，降低 batch_size 防止 OOM
# train_batch_size = 2   # 或 4（视显存，RTX 3080 建议 2）
# val_batch_size = 2
#
# lr = 6e-4
# weight_decay = 0.01
# backbone_lr = 6e-5
# backbone_weight_decay = 0.01
# accumulate_n = 1
#
# classes = CLASSES   # 从 dataset 导入，或在此定义 19 类
#
# test_time_aug = 'd4'
#
# # 动态实验命名
# exp_name = f"ACDC_PlanC_UseP{ABLATION_CONFIG['USE_PHYSICS']}_Mode{ABLATION_CONFIG['FUSION_MODE']}_Consist{USE_CONSISTENCY_LOSS}_Dehaze{USE_DEHAZE}_Prior{ABLATION_CONFIG['PRIOR_TYPE']}"
# weights_name = f"VMambaSeg_{exp_name}"
# weights_path = "model_weights/acdc/{}".format(weights_name)
# log_name = 'acdc/{}'.format(weights_name)
#
# monitor = 'val_mIoU'
# monitor_mode = 'max'
# save_top_k = 3
# save_last = True
# check_val_every_n_epoch = 1
# gpus = 1
# strategy = None
#
# pretrained_ckpt_path = None
# resume_ckpt_path = None
# backbone_model_pretrain_path = 'pretrain_weights/vssm_tiny_0230_ckpt_epoch_262.pth' # 保持
#
# # 1. 定义网络
# net = PhysVMambaSeg(num_classes=num_classes, ablation_cfg=ABLATION_CONFIG)
# if backbone_model_pretrain_path is not None:
#     net.load_pretrained(backbone_model_pretrain_path)
#
# # 2. Loss（你的 DecouplingJointLoss 已兼容 19 类）
# loss = ACDCPairedJointLoss(ce_weight=1.0, dice_weight=1.0, cons_weight=CONSISTENCY_WEIGHT,
#                           aux_weight=DEHAZE_WEIGHT, ignore_index=ignore_index)
#
# # 3. DataLoader
# data_root = '/root/lanyun-tmp/data/ACDC'
#
# # 使用 fog 子集（推荐起步）
# train_dataset = ACDCDataset(data_root=data_root, mode='train')
# val_dataset = ACDCDataset(data_root=data_root, mode='val')
#
# num_workers = 2
# train_loader = DataLoader(dataset=train_dataset, batch_size=train_batch_size, num_workers=num_workers,
#                           pin_memory=True, shuffle=True, drop_last=True, persistent_workers=True if num_workers > 0 else False)
# val_loader = DataLoader(dataset=val_dataset, batch_size=val_batch_size, num_workers=num_workers,
#                         shuffle=False, pin_memory=True, drop_last=False, persistent_workers=True if num_workers > 0 else False)
#
# # ==============================================================================
# # Optimizer 参数分组函数（必须添加！解决 AttributeError）
# # ==============================================================================
# def manual_process_model_params(model, layerwise_params):
#     """
#     手动实现参数分组，替代 catalyst.utils.process_model_params
#     layerwise_params 格式如: {"backbone.*": dict(lr=0.01, weight_decay=0.001)}
#     """
#     params = []
#     # 记录已经分配过组的参数ID，防止重复分配
#     memo = set()
#
#     # 首先处理有特殊要求的参数组
#     for pattern, options in layerwise_params.items():
#         group = {'params': [], **options}
#         for name, param in model.named_parameters():
#             if not param.requires_grad:
#                 continue
#             if re.match(pattern, name) and id(param) not in memo:
#                 group['params'].append(param)
#                 memo.add(id(param))
#         if group['params']:
#             params.append(group)
#
#     # 最后处理剩下的默认参数（如 head 部分）
#     default_group = {'params': []}
#     for name, param in model.named_parameters():
#         if not param.requires_grad:
#             continue
#         if id(param) not in memo:
#             default_group['params'].append(param)
#             memo.add(id(param))
#
#     if default_group['params']:
#         params.append(default_group)
#
#     return params
#
#
#
# # 4. Optimizer params（保持你的 manual_process_model_params）
# layerwise_params = {"stages.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}
#
