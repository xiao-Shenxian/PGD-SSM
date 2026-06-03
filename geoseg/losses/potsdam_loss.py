"""
Date: 2026-3-19(Modified)
- 物理定律嵌入的动态状态空间分割网络
"""

# 消融版本
import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftCrossEntropyLoss(nn.Module):
    def __init__(self, smooth_factor=0.05, ignore_index=255, class_weights=None):
        super().__init__()
        self.smooth_factor = smooth_factor
        self.ignore_index = ignore_index
        # class_weights: [num_classes] 张量，为薄弱类别提供更高权重
        self.class_weights = class_weights

    def forward(self, pred, target):
        log_prob = F.log_softmax(pred, dim=1)
        valid_mask = (target != self.ignore_index).unsqueeze(1).float()
        target_clamped = target.clone()
        target_clamped[target == self.ignore_index] = 0

        n_classes = pred.shape[1]
        target_one_hot = torch.zeros_like(pred).scatter_(1, target_clamped.unsqueeze(1), 1)
        target_one_hot = target_one_hot * (1 - self.smooth_factor) + (1.0 - target_one_hot) * self.smooth_factor / (n_classes - 1)

        loss = -(target_one_hot * log_prob * valid_mask)  # [B, C, H, W]

        # 应用类别权重
        if self.class_weights is not None:
            w = self.class_weights.to(pred.device).view(1, -1, 1, 1)
            loss = loss * w

        loss = loss.sum(dim=1)
        return loss.sum() / (valid_mask.sum() + 1e-6)


class DiceLoss(nn.Module):
    def __init__(self, smooth=0.05, ignore_index=255):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)
        valid_mask = (target != self.ignore_index).unsqueeze(1).float()
        target_clamped = target.clone()
        target_clamped[target == self.ignore_index] = 0
        target_one_hot = torch.zeros_like(pred).scatter_(1, target_clamped.unsqueeze(1), 1)

        pred = pred * valid_mask
        target_one_hot = target_one_hot * valid_mask

        intersection = (pred * target_one_hot).sum(dim=(2, 3))  # [B, num_classes]
        cardinality = (pred + target_one_hot).sum(dim=(2, 3))    # [B, num_classes]

        dice_per_class = (2. * intersection + self.smooth) / (cardinality + self.smooth)  # [B, num_classes]
        # 排除 cardinality 为零的类（该 batch 中不存在的类或 ignore 类），只对有效类取平均
        valid_classes = (cardinality > self.smooth).float()
        dice_sum = (dice_per_class * valid_classes).sum()
        dice_count = valid_classes.sum().clamp(min=1.0)
        return 1.0 - dice_sum / dice_count


class FeatureConsistencyLoss(nn.Module):
    """
    基于解耦的特征一致性损失：
    约束退化特征与清晰特征在特征空间(Latent Space)的高度对齐
    独立封装，保证物理约束逻辑的扩展性
    """
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, feats_hazy, feats_clear):
        loss_cons = 0.0
        # 对深层特征（抗噪能力弱的特征）进行一致性约束
        for fh, fc in zip(feats_hazy[-2:], feats_clear[-2:]):
            # 梯度截断，以 clear 作为 Teacher 指导 hazy 特征的生成
            loss_cons += self.mse(fh, fc.detach())
        return loss_cons

# 3.19 15epoch之后震荡，修改
class SemanticConsistencyLoss(nn.Module):
    """
    基于对数概率的语义一致性损失 (KL Divergence)：
    约束退化图像的预测分布与清晰图像的预测分布高度对齐。
    由于是对经过 Softmax 归一化后的概率空间进行约束，彻底杜绝了 SSM 隐藏状态的指数级数值爆炸。
    """

    def __init__(self, temperature=2.0):
        super().__init__()
        self.temperature = temperature
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

    def forward(self, pred_hazy, pred_clear, target=None, ignore_index=255):
        # pred_hazy & pred_clear: [B, num_classes, H, W]
        B, C, H, W = pred_hazy.shape

        # 将张量拉平为 [N, C] 的分布形式并加入温度系数软化分布
        ph = pred_hazy.permute(0, 2, 3, 1).reshape(-1, C) / self.temperature
        pc = pred_clear.detach().permute(0, 2, 3, 1).reshape(-1, C) / self.temperature

        # KL( P_clear || P_hazy ) : 让 Hazy 的输出分布拟合 Clear 的目标分布
        log_prob_hazy = F.log_softmax(ph, dim=1)
        prob_clear = F.softmax(pc, dim=1)

        # 逐像素 KL 散度
        kl_per_pixel = F.kl_div(log_prob_hazy, prob_clear, reduction='none').sum(dim=1)  # [N]

        # 屏蔽 ignore 区域
        if target is not None:
            valid_mask = (target.reshape(-1) != ignore_index).float()  # [N]
            loss_cons = (kl_per_pixel * valid_mask).sum() / (valid_mask.sum() + 1e-6)
        else:
            loss_cons = kl_per_pixel.mean()

        # 乘以温度的平方是 Knowledge Distillation 的标准做法，保证梯度尺度一致
        loss_cons = loss_cons * (self.temperature ** 2)
        return loss_cons


class DehazeLoss(nn.Module):
    """
    【方案C Opt-7】去雾辅助损失：L1 重建损失
    约束 encoder 学习大气散射的逆过程
    """
    def __init__(self):
        super().__init__()

    def forward(self, dehaze_pred, img_clear):
        # dehaze_pred: [B, 3, H, W] 去雾分支输出
        # img_clear:   [B, 3, H, W] 归一化后的清晰图像
        return F.l1_loss(dehaze_pred, img_clear)


class DecouplingJointLoss(nn.Module):
    def __init__(self, ce_weight=1.0, dice_weight=1.0, cons_weight=0.1,
                 dehaze_weight=0.1, ignore_index=255, class_weights=None):
        super().__init__()
        self.ce_loss = SoftCrossEntropyLoss(ignore_index=ignore_index, class_weights=class_weights)
        self.dice_loss = DiceLoss(ignore_index=ignore_index)
        self.ignore_index = ignore_index

        self.cons_loss = SemanticConsistencyLoss(temperature=2.0)
        self.dehaze_loss = DehazeLoss()
        self.w = [ce_weight, dice_weight, cons_weight, dehaze_weight]

    def forward(self, pred_hazy, target, pred_clear=None, use_cons_loss=False,
                dehaze_pred=None, img_clear=None):
        # 1. 基础分割损失
        l_ce = self.ce_loss(pred_hazy, target)
        l_dice = self.dice_loss(pred_hazy, target)
        l_seg = self.w[0] * l_ce + self.w[1] * l_dice

        total = l_seg
        l_cons = torch.tensor(0.0, device=pred_hazy.device)
        l_dehaze = torch.tensor(0.0, device=pred_hazy.device)

        # 2. 语义一致性损失
        if use_cons_loss and pred_clear is not None:
            l_cons = self.cons_loss(pred_hazy, pred_clear, target, self.ignore_index)
            total = total + self.w[2] * l_cons

        # 3. 去雾辅助损失
        if dehaze_pred is not None and img_clear is not None:
            l_dehaze = self.dehaze_loss(dehaze_pred, img_clear)
            total = total + self.w[3] * l_dehaze

        return total, l_seg, l_cons, l_dehaze



#
# class DecouplingJointLoss(nn.Module):
#     """
#     分割与物理一致性联合损失
#     支持消融实验控制 (use_cons_loss 动态开关)
#     """
#     def __init__(self, ce_weight=1.0, dice_weight=1.0, cons_weight=0.1, ignore_index=255):
#         super().__init__()
#         self.ce_loss = SoftCrossEntropyLoss(ignore_index=ignore_index)
#         self.dice_loss = DiceLoss(ignore_index=ignore_index)
#         # 恢复作为独立子模块注册
#         self.cons_loss = FeatureConsistencyLoss()
#
#         self.w = [ce_weight, dice_weight, cons_weight]
#
#     def forward(self, pred_hazy, target, feats_hazy=None, feats_clear=None, use_cons_loss=False):
#         # 1. 基础语义分割损失计算
#         l_ce = self.ce_loss(pred_hazy, target)
#         l_dice = self.dice_loss(pred_hazy, target)
#         l_seg = self.w[0] * l_ce + self.w[1] * l_dice
#
#         # 2. 物理一致性损失分支 (通过 use_cons_loss 路由)
#         if use_cons_loss and feats_hazy is not None and feats_clear is not None:
#             # 显式调用 FeatureConsistencyLoss 模块
#             l_cons = self.cons_loss(feats_hazy, feats_clear)
#             return l_seg + self.w[2] * l_cons, l_seg, l_cons
#
#         # 如果属于 Baseline 消融实验组，则关闭物理一致性损失
#         return l_seg, l_seg, torch.tensor(0.0, device=pred_hazy.device)








#
#最开始版本
#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
# class SoftCrossEntropyLoss(nn.Module):
#     def __init__(self, smooth_factor=0.05, ignore_index=255):
#         super(SoftCrossEntropyLoss, self).__init__()
#         self.smooth_factor = smooth_factor
#         self.ignore_index = ignore_index
#
#     def forward(self, pred, target):
#         log_prob = F.log_softmax(pred, dim=1)
#         valid_mask = (target != self.ignore_index).unsqueeze(1).float()
#
#         # 将忽略的索引临时置 0 以免 gather 越界
#         target_clamped = target.clone()
#         target_clamped[target == self.ignore_index] = 0
#
#         # One-hot target
#         n_classes = pred.shape[1]
#         target_one_hot = torch.zeros_like(pred).scatter_(1, target_clamped.unsqueeze(1), 1)
#
#         # Label smoothing
#         target_one_hot = target_one_hot * (1 - self.smooth_factor) + (1.0 - target_one_hot) * self.smooth_factor / \
#                     (n_classes - 1)
#         target_one_hot = target_one_hot * valid_mask
#
#         loss = -(target_one_hot * log_prob).sum(dim=1)
#         valid_pixels = valid_mask.sum()
#         if valid_pixels > 0:
#             return loss.sum() / valid_pixels
#         return loss.sum()
#
#
# class DiceLoss(nn.Module):
#     def __init__(self, smooth=0.05, ignore_index=255):
#         super(DiceLoss, self).__init__()
#         self.smooth = smooth
#         self.ignore_index = ignore_index
#
#     def forward(self, pred, target):
#         pred = torch.softmax(pred, dim=1)
#         valid_mask = (target != self.ignore_index).unsqueeze(1).float()
#
#         target_clamped = target.clone()
#         target_clamped[target == self.ignore_index] = 0
#         target_one_hot = torch.zeros_like(pred).scatter_(1, target_clamped.unsqueeze(1), 1)
#
#         pred = pred * valid_mask
#         target_one_hot = target_one_hot * valid_mask
#
#         intersection = (pred * target_one_hot).sum(dim=(2, 3))
#         cardinality = (pred + target_one_hot).sum(dim=(2, 3))
#
#         dice = (2. * intersection + self.smooth) / (cardinality + self.smooth)
#         return 1.0 - dice.mean()
#
#
# class JointLoss(nn.Module):
#     """标准的 GeoSeg 联合损失函数"""
#
#     def __init__(self, ce_loss, dice_loss, ce_weight=1.0, dice_weight=1.0):
#         super(JointLoss, self).__init__()
#         self.ce_loss = ce_loss
#         self.dice_loss = dice_loss
#         self.ce_weight = ce_weight
#         self.dice_weight = dice_weight
#
#     def forward(self, pred, target):
#         loss_ce = self.ce_loss(pred, target)
#         loss_dice = self.dice_loss(pred, target)
#         return self.ce_weight * loss_ce + self.dice_weight * loss_dice
#
#
# class PhysJointLoss(nn.Module):
#     """
#     专门适配 PhysVMambaSeg 的物理联合损失函数
#     包含：语义分割损失(CE+Dice) + 物理先验约束损失(MSE)
#     """
#
#     def __init__(self, seg_loss, phys_weight=0.1):
#         super(PhysJointLoss, self).__init__()
#         self.seg_loss = seg_loss
#         self.phys_weight = phys_weight
#         self.mse_loss = nn.MSELoss()
#
#     def forward(self, pred, mask, t_map, raw_img):
#         # 1. 计算分割特征损失
#         l_seg = self.seg_loss(pred, mask)
#
#         # 2. 计算物理暗通道先验 (Dark Channel Prior)
#         # 物理学原理：清晰图像在局部小区域内至少有一个颜色通道的亮度很低(趋近0)
#         # 因此，原图的局部最小值可以直接作为透射率 t(x) 的监督目标
#         # padding 确保尺度不变
#         pad_img = F.pad(raw_img, (1, 1, 1, 1), mode='replicate')
#         dark_channel = -F.max_pool2d(-pad_img, kernel_size=3, stride=1)
#         dcp_target = torch.min(dark_channel, dim=1, keepdim=True)[0]
#
#         # 对预测出的 t_map 和 dcp_target 施加约束
#         l_phys = self.mse_loss(t_map, dcp_target)
#
#         # 3. 联合损失
#         total_loss = l_seg + self.phys_weight * l_phys
#
#         return total_loss, l_seg, l_phys