import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
from math import exp


# ====================== Multi-Scale SSIM ======================
class MSSSIMLoss(nn.Module):
    """Multi-Scale SSIM Loss（修复边界 Zero-Padding 引起的结构崩塌）"""

    def __init__(self, window_size=11, size_average=True, weights=None):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average

        # 5个尺度权重（常用设置）
        if weights is None:
            self.weights = torch.tensor([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
        else:
            self.weights = torch.tensor(weights)

        self.register_buffer('window', None)
        self.channel = 0

    def _create_window(self, window_size, channel):
        """创建高斯窗口"""
        _1D_window = self._gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    def _gaussian(self, window_size, sigma):
        gauss = torch.Tensor([
            exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
            for x in range(window_size)
        ])
        return gauss / gauss.sum()

    def _ssim(self, img1, img2, window):
        """单尺度 SSIM 计算 (带镜像填充修复)"""
        (_, channel, _, _) = img1.shape
        pad = self.window_size // 2

        # 🔴 核心修复：使用镜像填充 (Reflect Padding) 替代默认的补零 (Zero Padding)
        # 这防止了下采样到极小分辨率时，黑边效应向内污染导致的结构性假性崩塌
        img1_pad = F.pad(img1, (pad, pad, pad, pad), mode='reflect')
        img2_pad = F.pad(img2, (pad, pad, pad, pad), mode='reflect')

        # 卷积时 padding=0，因为前面已经手动 pad 过了
        mu1 = F.conv2d(img1_pad, window, padding=0, groups=channel)
        mu2 = F.conv2d(img2_pad, window, padding=0, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(img1_pad * img1_pad, window, padding=0, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2_pad * img2_pad, window, padding=0, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1_pad * img2_pad, window, padding=0, groups=channel) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
        return ssim_map.mean() if self.size_average else ssim_map.mean([1, 2, 3])

    def forward(self, img1, img2):
        (_, channel, height, width) = img1.shape

        # 动态创建窗口
        if self.window is None or self.channel != channel:
            self.window = self._create_window(self.window_size, channel).to(img1.device).type_as(img1)
            self.channel = channel

        # Multi-Scale 计算
        msssim = 0.0
        weight_sum = 0.0
        current_img1 = img1
        current_img2 = img2

        for i, w in enumerate(self.weights):
            if i > 0:  # 下采样
                current_img1 = F.avg_pool2d(current_img1, kernel_size=2, stride=2)
                current_img2 = F.avg_pool2d(current_img2, kernel_size=2, stride=2)

            ssim_val = self._ssim(current_img1, current_img2, self.window)
            msssim += w * ssim_val
            weight_sum += w

            # 防止尺度过小
            if min(current_img1.shape[2], current_img1.shape[3]) <= self.window_size:
                break

        msssim = msssim / weight_sum
        return 1.0 - msssim   # 返回 loss 形式


# ====================== Perceptual ======================
class VGGPerceptualLoss(nn.Module):
    """VGG-based Perceptual Loss"""

    def __init__(self, device, layers=[2, 7, 16]):
        super().__init__()
        self.device = device
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()

        for param in vgg.parameters():
            param.requires_grad = False

        self.blocks = nn.ModuleList()
        prev_idx = 0
        for idx in sorted(layers):
            self.blocks.append(vgg[prev_idx:idx + 1])
            prev_idx = idx + 1

        self.transform = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def forward(self, pred, target):
        # ✅ 直接 Normalize
        pred = self.transform(pred)
        target = self.transform(target)

        loss = 0.0
        x = pred
        y = target
        for block in self.blocks:
            x = block(x)
            y = block(y)
            loss += F.l1_loss(x, y)
        return loss


# ====================== Edge Loss (Sobel) ======================
class EdgeLoss(nn.Module):
    """基于 Sobel 的边缘损失"""

    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[1, 0, -1],
                                [2, 0, -2],
                                [1, 0, -1]], dtype=torch.float32)

        sobel_y = torch.tensor([[1, 2, 1],
                                [0, 0, 0],
                                [-1, -2, -1]], dtype=torch.float32)

        self.register_buffer('weight_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('weight_y', sobel_y.view(1, 1, 3, 3))

    def forward(self, pred, target):
        B, C, H, W = pred.shape

        weight_x = self.weight_x.repeat(C, 1, 1, 1)
        weight_y = self.weight_y.repeat(C, 1, 1, 1)

        pred_dx = F.conv2d(pred, weight_x, padding=1, groups=C)
        pred_dy = F.conv2d(pred, weight_y, padding=1, groups=C)

        target_dx = F.conv2d(target, weight_x, padding=1, groups=C)
        target_dy = F.conv2d(target, weight_y, padding=1, groups=C)

        pred_edge = torch.sqrt(pred_dx ** 2 + pred_dy ** 2 + 1e-6)
        target_edge = torch.sqrt(target_dx ** 2 + target_dy ** 2 + 1e-6)

        return F.l1_loss(pred_edge, target_edge)


# ====================== Total Loss ======================
class DehazeLoss(nn.Module):
    """去雾总损失：L1 + Multi-Scale SSIM + Perceptual + Edge"""

    def __init__(self,
                 device,
                 l1_weight=1.2,
                 msssim_weight=0.7,
                 perc_weight=0.02,
                 edge_weight=0.15):
        super().__init__()

        self.l1_weight = l1_weight
        self.msssim_weight = msssim_weight
        self.perc_weight = perc_weight
        self.edge_weight = edge_weight

        self.l1_loss = nn.L1Loss()
        self.msssim_loss = MSSSIMLoss()
        self.perc_loss = VGGPerceptualLoss(device)
        self.edge_loss = EdgeLoss()

    def forward(self, pred, target):
        # 1. L1, Perceptual, Edge 必须接收原汁原味、带梯度的 pred
        l1 = self.l1_loss(pred, target)
        perc = self.perc_loss(pred, target)
        edge = self.edge_loss(pred, target)

        # 2. 仅仅保护对数值敏感的 MSSSIM 并在合法值域内做结构比对
        pred_clamped = torch.clamp(pred, 0.0, 1.0)
        msssim = self.msssim_loss(pred_clamped, target)

        total_loss = (self.l1_weight * l1 + self.msssim_weight * msssim +
                      self.perc_weight * perc + self.edge_weight * edge)
        return total_loss, {'l1': l1, 'msssim': msssim, 'perc': perc, 'edge': edge}
