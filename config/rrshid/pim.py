import os
from torch.utils.data import DataLoader
from geoseg.datasets.rrsh_dataset import RemoteSensingDehazeDataset

# ====================== Ablation 配置 ======================
ABLATION_CONFIG = {
    'USE_PHYSICS': True,      # 是否启用物理先验（核心创新）
    'PRIOR_TYPE': 'both',     # 'both' / 'ep_only' / 'fp_only'
    'FUSION_MODE': 'pga',     # 'pga' / 'none'
}

# ====================== 训练超参数 ======================
max_epoch = 100
lr = 1e-4
weight_decay = 5e-4
train_batch_size = 8
val_batch_size = 4
crop_size = 256  #512         # RRSHID 图像多为 256x256 或 512x512，可根据显存调整
accumulate_n = 2
gpus = 1

# ====================== 数据集配置 ======================
data_root = '/root/autodl-tmp/data/RRSHID'          # ← 请修改为实际解压路径
dataset_name = 'RRSHID'                  # 'RRSHID' 或 'SATEHAZE1K'

# 根据 RRSHID 真实结构自动适配（Restored / Ground-truth）
train_dataset = RemoteSensingDehazeDataset(
    data_root=data_root,
    mode='train',
    crop_size=crop_size,
    dataset_name=dataset_name
)

val_dataset = RemoteSensingDehazeDataset(
    data_root=data_root,
    mode='val',          # 如果没有单独 val，可用 test 或手动拆分
    crop_size=crop_size,
    dataset_name=dataset_name
)

train_loader = DataLoader(
    train_dataset,
    batch_size=train_batch_size,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    drop_last=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=val_batch_size,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

# ====================== 日志与实验名称 ======================
exp_name = f"Dehaze_Phys_UseP{ABLATION_CONFIG['USE_PHYSICS']}_Mode{ABLATION_CONFIG['FUSION_MODE']}_Prior{ABLATION_CONFIG['PRIOR_TYPE']}"
weights_name = f"PhysDehaze_{exp_name}"
weights_path = f"checkpoints/dehaze/{weights_name}"
log_name = f"dehaze/{weights_name}"

monitor = 'val_psnr'
monitor_mode = 'max'
save_top_k = 3
save_last = True
check_val_every_n_epoch = 1

# ====================== 其他 ======================
# backbone_model_pretrain_path = 'vmamba_tiny_v2'
# pretrained_ckpt_path = 'vmamba_tiny_v2'
pretrained_ckpt_path = 'pretrain_weights/vssm_tiny_0230_ckpt_epoch_262.pth'
# pretrained_ckpt_path = None   # 如需从分割预训练加载 backbone，可在这里指定
resume_ckpt_path = None