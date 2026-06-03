"""
Date: 2026-3-17(Modified)
- 物理定律嵌入的动态状态空间分割网络
"""
import re
import torch
from torch.utils.data import DataLoader
from geoseg.losses.potsdam_loss import *
from geoseg.datasets.potsdam_dataset import *
from geoseg.models.Pim import PhysVMambaSeg
from pytorch_lightning.callbacks import ModelCheckpoint


# ==============================================================================
# 🌟 ABLATION STUDY FLAGS (消融实验控制面板 — 方案C) 🌟
# ==============================================================================
# Exp 1 (Baseline)   : USE_PHYSICS=False, USE_CONSISTENCY_LOSS=False, USE_DEHAZE=False
# Exp 2 (Concat)     : USE_PHYSICS=True, FUSION_MODE='concat', USE_CONSISTENCY_LOSS=False
# Exp 3 (GatedPGA)   : USE_PHYSICS=True, FUSION_MODE='pga', USE_CONSISTENCY_LOSS=False
# Exp 4 (+Consist)   : USE_PHYSICS=True, FUSION_MODE='pga', USE_CONSISTENCY_LOSS=True
# Exp 5 (+Dehaze)    : USE_PHYSICS=True, FUSION_MODE='pga', USE_CONSISTENCY_LOSS=True, USE_DEHAZE=True
# Exp 6 (Prior Abl)  : 改变 PRIOR_TYPE 为 'ep_only' 或 'fp_only'
# Exp 7 (Full PlanC) : 所有开关打开 (当前配置)

ABLATION_CONFIG = {
    'USE_PHYSICS': True,            # 是否启用物理先验提取
    'PRIOR_TYPE': 'both',           # 'both', 'ep_only', 'fp_only'
    'FUSION_MODE': 'pga',           # 'pga' (门控动态调制) 或 'concat' (通道拼接)
    'USE_DEHAZE': True,             # 【方案C Opt-7】是否启用去雾辅助分支
}
USE_CONSISTENCY_LOSS = True         # 是否开启物理一致性损失(KL散度)
USE_DEHAZE = ABLATION_CONFIG['USE_DEHAZE']  # 暴露给 train_pim.py
CONSISTENCY_WEIGHT = 0.1            # 物理一致性损失的权重
DEHAZE_WEIGHT = 0.1                 # 去雾辅助损失的权重
# ==============================================================================



# training hparam
max_epoch = 40  # Round 5: 全新 LR 调度，40 epoch 足够微调 （50）
ignore_index = len(CLASSES)
# RTX 3080 20GB 显存实测 (CUDA selective_scan):
#   batch=4: 7.2 GB,  batch=8: 14.4 GB
train_batch_size = 4
val_batch_size = 4

# Round 5: 降低峰值 LR（已训练好的模型微调，避免破坏已学特征）
lr = 1e-4
weight_decay = 0.01
backbone_lr = 1e-5
backbone_weight_decay = 0.01
accumulate_n = 1
num_classes = len(CLASSES)
classes = CLASSES

test_time_aug = 'd4'
output_mask_dir, output_mask_rgb_dir = None, None
# weights_name = "PhysVMamba-potsdam-00"
# 根据消融配置动态命名日志文件夹，防止实验结果覆盖
exp_name = f"PlanC_UseP{ABLATION_CONFIG['USE_PHYSICS']}_Mode{ABLATION_CONFIG['FUSION_MODE']}_Consist{USE_CONSISTENCY_LOSS}_Dehaze{USE_DEHAZE}_Prior{ABLATION_CONFIG['PRIOR_TYPE']}"
weights_name = f"VMambaSeg_{exp_name}"
weights_path = "model_weights/potsdam/{}".format(weights_name)
# test_weights_name = "PhysVMamba-potsdam-00"
test_weights_name = None
log_name = 'potsdam/{}'.format(weights_name)
monitor = 'val_mIoU'
monitor_mode = 'max'
save_top_k = 3
save_last = True
check_val_every_n_epoch = 1
gpus = 1

strategy = None
# Round 5: 用 pretrained 加载权重（新建 optimizer/scheduler），不用 resume（会恢复旧 scheduler 状态）
pretrained_ckpt_path = None
resume_ckpt_path = None
# VMamba ImageNet-1K 预训练 backbone 路径
# 可选值:
#   - 'vmamba_tiny_v0'    : 自动下载 VMamba-Tiny v0 (ImageNet-1K, 224x224)
#   - 'vmamba_tiny_v2'    : 自动下载 VMamba-Tiny v2 s2l5
#   - 'vmamba_tiny_v2_s1l8': 自动下载 VMamba-Tiny v2 s1l8 (82.6% Top-1)
#   - 本地路径如 'pretrained/vssmtiny_dp01_ckpt_epoch_292.pth'
#   - None : 不加载预训练，从零开始训练
backbone_model_pretrain_path = 'pretrain_weights/vssm_tiny_0230_ckpt_epoch_262.pth'

# 1. 定义网络
net = PhysVMambaSeg(num_classes=num_classes, ablation_cfg=ABLATION_CONFIG)

# 加载 VMamba ImageNet 预训练权重 (仅加载形状匹配的参数)
if backbone_model_pretrain_path is not None:
    net.load_pretrained(backbone_model_pretrain_path)

# 2. 定义包含物理监督的 Loss
# base_seg_loss = JointLoss(SoftCrossEntropyLoss(smooth_factor=0.05, ignore_index=ignore_index),
#                           DiceLoss(smooth=0.05, ignore_index=ignore_index), 1.0, 1.0)
# # PhysJointLoss 负责拆解多输出并与物理监督整合
# loss = PhysJointLoss(seg_loss=base_seg_loss, phys_weight=0.1)
# 类别权重：温和加权（Round 3 实验证明 3.0 过激进，拖累其他类别）
# ImSurf, Building, LowVeg, Tree, Car, Clutter
class_weights = torch.tensor([1.0, 1.0, 1.2, 1.2, 1.5, 2.0])
loss = DecouplingJointLoss(ce_weight=1.0, dice_weight=1.0, cons_weight=CONSISTENCY_WEIGHT,
                          dehaze_weight=DEHAZE_WEIGHT, ignore_index=ignore_index,
                          class_weights=class_weights)
use_aux_loss = False

# 3. 定义 dataloader
# 本机数据路径 (项目内 data/potsdam/  train:8349张  test:504张)
data_root = '/root/lanyun-tmp/data/Potsdam'
train_dataset = PotsdamDataset(data_root=f'{data_root}/train', mode='train', transform=train_aug)
val_dataset = PotsdamDataset(data_root=f'{data_root}/test', mode='val', transform=val_aug)
val_clear_dataset = PotsdamDataset(data_root=f'{data_root}/test', mode='val', transform=val_aug_clear)
test_dataset = PotsdamDataset(data_root=f'{data_root}/test', mode='test', transform=val_aug)

# Windows DataLoader 注意:
#   - num_workers>0 使用 spawn，首批加载极慢 (实测 nw=4 需 22s vs nw=0 仅 1s)
#   - CUDA selective_scan 已安装，GPU 不再是瓶颈，可尝试 nw=2~4 提升数据吞吐
num_workers = 2

train_loader = DataLoader(dataset=train_dataset,
                          batch_size=train_batch_size,
                          num_workers=num_workers,
                          pin_memory=True,
                          shuffle=True,
                          drop_last=True,
                          persistent_workers=True if num_workers > 0 else False)

val_loader = DataLoader(dataset=val_dataset,
                        batch_size=val_batch_size,
                        num_workers=num_workers,
                        shuffle=False,
                        pin_memory=True,
                        drop_last=False,
                        persistent_workers=True if num_workers > 0 else False)

val_clear_loader = DataLoader(dataset=val_clear_dataset,
                              batch_size=val_batch_size,
                              num_workers=num_workers,
                              shuffle=False,
                              pin_memory=True,
                              drop_last=False,
                              persistent_workers=True if num_workers > 0 else False)


def manual_process_model_params(model, layerwise_params):
    """
    手动实现参数分组，替代 catalyst.utils.process_model_params
    layerwise_params 格式如: {"backbone.*": dict(lr=0.01, weight_decay=0.001)}
    """
    params = []
    # 记录已经分配过组的参数ID，防止重复分配
    memo = set()

    # 首先处理有特殊要求的参数组
    for pattern, options in layerwise_params.items():
        group = {'params': [], **options}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if re.match(pattern, name) and id(param) not in memo:
                group['params'].append(param)
                memo.add(id(param))
        if group['params']:
            params.append(group)

    # 最后处理剩下的默认参数（如 head 部分）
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

# 4. 定义 optimizer (保持与您原有相同的超参架构)
layerwise_params = {"stages.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}




