"""
Date: 2026-3-17(Modified)
- 物理定律嵌入的动态状态空间分割网络
"""


# 消融实验版本
import os
import os.path as osp
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as albu
from .transform import *
from PIL import Image
import random
from albumentations.pytorch import ToTensorV2

CLASSES = ('ImSurf', 'Building', 'LowVeg', 'Tree', 'Car', 'Clutter')


def cutmix_batch(img, mask, img_clear, alpha=1.0):
    """
    Batch-level CutMix: 随机裁剪一个矩形区域，用 batch 内其他样本填充。
    img, img_clear: [B, 3, H, W]  mask: [B, H, W]
    """
    B, _, H, W = img.shape
    if B < 2:
        return img, mask, img_clear

    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(B, device=img.device)

    # 生成裁剪区域
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(H * cut_ratio)
    cut_w = int(W * cut_ratio)
    cy = np.random.randint(H)
    cx = np.random.randint(W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)

    img[:, :, y1:y2, x1:x2] = img[rand_index, :, y1:y2, x1:x2]
    mask[:, y1:y2, x1:x2] = mask[rand_index, y1:y2, x1:x2]
    img_clear[:, :, y1:y2, x1:x2] = img_clear[rand_index, :, y1:y2, x1:x2]

    return img, mask, img_clear


import numpy as np
import cv2  # albumentations 已依赖 cv2，这里直接使用


class AtmosphericDegradation:

    @staticmethod
    def generate_fractal_noise_np(width, height, local_rng, base_res=8, octaves=4):
        """
        基于多尺度插值快速生成分形噪声（近似 Perlin Noise），用于模拟云雾的团块分布。

        参数:
            width, height: 目标图像宽高
            local_rng: numpy 的局部随机生成器 (保证多进程下的随机数隔离)
            base_res: 基础网格分辨率 (越小，生成的云雾团块越大)
            octaves: 叠加的频层数 (越大，云雾边缘的细节纹理越丰富)
        """
        noise = np.zeros((height, width), dtype=np.float32)
        amplitude = 1.0
        total_amplitude = 0.0

        for i in range(octaves):
            # 计算当前频层的分辨率
            res_w = base_res * (2 ** i)
            res_h = base_res * (2 ** i)

            # 1. 在低分辨率下生成均匀随机噪声 [0, 1]
            low_res_noise = local_rng.uniform(0, 1, (res_h, res_w)).astype(np.float32)

            # 2. 使用双三次插值 (Bicubic) 平滑放大到原图尺寸
            # 双三次插值能产生类似 Perlin 噪声的平滑过度效果
            high_res_noise = cv2.resize(low_res_noise, (width, height), interpolation=cv2.INTER_CUBIC)

            # 3. 按权重叠加
            noise += high_res_noise * amplitude
            total_amplitude += amplitude
            amplitude *= 0.5  # 高频细节的权重递减

        # 归一化到 [0, 1] 区间
        return noise / total_amplitude

    @staticmethod
    def add_haze(img, seed=None, return_tmap=False):
        """
        添加基于分形噪声的非均匀合成雾霾。
        """
        # 1. 实例化局部的随机生成器 (严格隔离)
        if seed is not None:
            local_np_rng = np.random.default_rng(seed)
        else:
            local_np_rng = np.random.default_rng()

        img_float = img.astype(np.float32) / 255.0
        h, w = img_float.shape[:2]

        # 2. 全局大气光 A (Atmospheric Light) [0.7, 1.0]
        A = local_np_rng.uniform(0.7, 1.0)

        # 散射系数 beta (控制整体雾的浓淡)
        beta = local_np_rng.uniform(0.8, 2.0)

        # 3. 生成非均匀的“厚度”先验 d(x, y)
        # 基础分辨率设为 8，可以生成面积适中的云团；叠加 4 层增加细节
        d_noise = AtmosphericDegradation.generate_fractal_noise_np(w, h, local_np_rng, base_res=8, octaves=4)

        # 将噪声 [0, 1] 映射到合理的物理深度范围，例如 [0.2, 1.5]
        # 0.2 表示薄雾区，1.5 表示浓雾区
        d_map = 0.2 + 1.3 * d_noise

        # 4. 计算非均匀透射率 t(x, y) = exp(-beta * d(x, y))
        t_map = np.exp(-beta * d_map)
        t_map_rgb = np.tile(t_map[:, :, np.newaxis], (1, 1, 3))

        # 5. 物理大气散射模型求解：I(x) = J(x)t(x) + A(1 - t(x))
        hazy_img = img_float * t_map_rgb + A * (1 - t_map_rgb)

        # 转换为 uint8
        hazy_img = np.clip(hazy_img * 255, 0, 255).astype(np.uint8)

        if return_tmap:
            return hazy_img, t_map.astype(np.float32)
        return hazy_img

# class AtmosphericDegradation:
#     @staticmethod
#     def add_haze(img, seed=None):
#         """
#         添加合成雾霾。
#         使用局部随机生成器避免污染 DataLoader 的全局多进程随机状态。
#         """
#         # 1. 实例化局部的随机生成器
#         if seed is not None:
#             # 验证集：固定的 seed 保证每次对同一张图加雾效果绝对一致
#             local_random = random.Random(seed)
#             # 现代 Numpy 最佳实践：创建独立的 Generator 对象
#             local_np_rng = np.random.default_rng(seed)
#         else:
#             # 训练集：独立生成器，不传 seed
#             local_random = random.Random()
#             local_np_rng = np.random.default_rng()
#
#         img_float = img.astype(np.float32) / 255.0
#
#         # 2. 使用局部生成器进行采样
#         A = local_random.uniform(0.7, 1.0)
#         beta = local_random.uniform(0.8, 2.0)
#
#         row, col = img_float.shape[:2]
#         center_x, center_y = col // 2, row // 2
#         y, x = np.ogrid[:row, :col]
#
#         # 假设越靠近边缘深度 d 越大
#         d = 0.5 + 0.5 * (np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2) / np.sqrt(center_x ** 2 + center_y ** 2))
#
#         # 透射率 t
#         t = np.tile(np.exp(-beta * d)[:, :, np.newaxis], (1, 1, 3))
#
#         # 物理大气散射模型求解
#         hazy_img = img_float * t + A * (1 - t)
#
#         # [可选扩展]: 如果未来想加一点相机传感器噪声，可以安全地使用 local_np_rng
#         # noise = local_np_rng.normal(loc=0, scale=0.01, size=hazy_img.shape)
#         # hazy_img = hazy_img + noise
#
#         hazy_img = np.clip(hazy_img * 255, 0, 255).astype(np.uint8)
#
#         return hazy_img


# def get_training_transform():
#     return albu.Compose([albu.Normalize()])
def get_training_transform():
    # 移除 albu.Normalize()，因为模型内部已经包含了 mean 和 std 的标准化
    return albu.Compose([
        ToTensorV2() # 仅将 HWC 的 numpy 数组转为 CHW 的 tensor，如果是 uint8 会保持原样
    ])


def train_aug(img, mask):
    crop_aug = Compose([RandomScale(scale_list=[0.75, 1.0, 1.25, 1.5], mode='value'),
                        SmartCropV1(crop_size=512, max_ratio=0.75, ignore_index=len(CLASSES), nopad=False)])
    img, mask = crop_aug(img, mask)
    img_clear = np.array(img).copy()
    mask = np.array(mask)

    is_hazy = random.random() > 0.5
    img_hazy = AtmosphericDegradation.add_haze(img_clear) if is_hazy else img_clear.copy()

    aug_clear = get_training_transform()(image=img_clear, mask=mask)
    aug_hazy = get_training_transform()(image=img_hazy, mask=mask)

    return aug_hazy['image'], aug_clear['image'], aug_clear['mask'], is_hazy


def val_aug(img, mask, idx):
    img_clear = np.array(img)
    mask = np.array(mask)

    # === 消融逻辑：传入索引作为种子，保证每次测试该图时雾霾完全一致 ===
    img_hazy = AtmosphericDegradation.add_haze(img_clear, seed=idx)

    aug_hazy = get_training_transform()(image=img_hazy, mask=mask)
    aug_clear = get_training_transform()(image=img_clear, mask=mask)
    return aug_hazy['image'], aug_clear['image'], aug_clear['mask'], True


def val_aug_clear(img, mask, idx):
    """【方案C】无雾验证：评估清晰条件下的基线分割性能"""
    img_clear = np.array(img)
    mask = np.array(mask)
    aug = get_training_transform()(image=img_clear, mask=mask)
    return aug['image'], aug['image'], aug['mask'], False


class PotsdamDataset(Dataset):
    def __init__(self, data_root='data/potsdam/test', mode='val', transform=val_aug):
        self.data_root = data_root
        self.mode = mode
        self.transform = transform
        self.img_dir = 'images_1024'
        self.mask_dir = 'masks_1024'

        mask_filename_list = os.listdir(osp.join(data_root, self.mask_dir))
        self.img_ids = sorted([str(id.split('.')[0]) for id in mask_filename_list])

    def __getitem__(self, index):
        img_id = self.img_ids[index]
        img = Image.open(osp.join(self.data_root, self.img_dir, img_id + '.tif')).convert('RGB')
        mask = Image.open(osp.join(self.data_root, self.mask_dir, img_id + '.png')).convert('L')

        # if self.mode == 'train':
        #     img_hazy, img_clear, mask, is_hazy = self.transform(img, mask)
        # else:
        #     img_hazy, img_clear, mask, is_hazy = self.transform(img, mask, index)
        #
        # return dict(
        #     img_id=img_id,
        #     img=torch.from_numpy(img_hazy).permute(2, 0, 1).float(),
        #     img_clear=torch.from_numpy(img_clear).permute(2, 0, 1).float(),
        #     gt_semantic_seg=torch.from_numpy(mask).long(),
        #     is_hazy=torch.tensor(is_hazy, dtype=torch.bool)
        # )
        if self.mode == 'train':
            img_hazy, img_clear, mask, is_hazy = self.transform(img, mask)
        else:
            img_hazy, img_clear, mask, is_hazy = self.transform(img, mask, index)

            # 关键修改：由于移除了 Normalize，这里需要手动归一化到 [0, 1]
            # 注意：如果 ToTensorV2 接收的是 uint8，它不会自动除以 255，所以要手动除
        return dict(
            img_id=img_id,
            img=(img_hazy.clone().detach() / 255.0).float() if isinstance(img_hazy, torch.Tensor) else torch.from_numpy(
                img_hazy).permute(2, 0, 1).float() / 255.0,
            img_clear=(img_clear.clone().detach() / 255.0).float() if isinstance(img_clear,
                                                                                 torch.Tensor) else torch.from_numpy(
                img_clear).permute(2, 0, 1).float() / 255.0,
            gt_semantic_seg=torch.from_numpy(mask).long() if not isinstance(mask,
                                                                            torch.Tensor) else mask.clone().detach().long(),
            is_hazy=torch.tensor(is_hazy, dtype=torch.bool)
        )

    def __len__(self):
        return len(self.img_ids)









# 最开始版本
# import os
# import os.path as osp
# import numpy as np
# import torch
# from torch.utils.data import Dataset
# import albumentations as albu
# from .transform import *
# from PIL import Image
# import random
# import cv2
# import matplotlib.pyplot as plt
# import matplotlib.patches as mpatches
#
#
# CLASSES = ('ImSurf', 'Building', 'LowVeg', 'Tree', 'Car', 'Clutter')
# PALETTE = [[255, 255, 255], [0, 0, 255], [0, 255, 255], [0, 255, 0], [255, 204, 0], [255, 0, 0]]
#
# ORIGIN_IMG_SIZE = (1024, 1024)
# INPUT_IMG_SIZE = (512, 512)
# TEST_IMG_SIZE = (512, 512)
#
# # --- 新增：复杂大气环境模拟类 ---
# class AtmosphericDegradation:
#     """模拟复杂大气条件（雾霾、低能见度）"""
#
#     @staticmethod
#     def add_haze(img):
#         """
#         基于物理模型生成随机雾霾
#         img: np.array (H, W, 3), range [0, 255]
#         """
#         img = img.astype(np.float32) / 255.0
#         # 随机大气光 A (0.7 ~ 1.0)
#         A = random.uniform(0.7, 1.0)
#         # 随机散射系数 beta (0.6 ~ 1.8)，模拟不同能见度
#         beta = random.uniform(0.6, 1.8)
#
#         # 模拟随机深度分布（简化为中心扩散或线性分布，增强复杂性）
#         row, col = img.shape[:2]
#         d = np.ones((row, col))
#         # 这里模拟一个随机的透射率场，使雾霾分布不均匀
#         t = np.exp(-beta * d)
#         t = np.tile(t[:, :, np.newaxis], (1, 1, 3))
#
#         # 物理公式: I = J*t + A*(1-t)
#         hazy_img = img * t + A * (1 - t)
#         hazy_img = np.clip(hazy_img * 255, 0, 255).astype(np.uint8)
#         return hazy_img
#
#
# def get_training_transform():
#     return albu.Compose([albu.Normalize()])
#
#
# def train_aug(img, mask):
#     # 1. 基础裁剪和缩放
#     crop_aug = Compose([RandomScale(scale_list=[0.75, 1.0, 1.25, 1.5], mode='value'),
#                         SmartCropV1(crop_size=512, max_ratio=0.75, ignore_index=len(CLASSES), nopad=False)])
#     img, mask = crop_aug(img, mask)
#     img, mask = np.array(img), np.array(mask)
#
#     # 2. 【核心】论证复杂大气环境：50% 概率将清晰图变为退化图
#     if random.random() > 0.5:
#         img = AtmosphericDegradation.add_haze(img)
#
#     raw_img = img.copy()  # 物理监督需要用到退化后的原图
#
#     # 3. 归一化
#     aug = get_training_transform()(image=img.copy(), mask=mask.copy())
#     img, mask = aug['image'], aug['mask']
#     return img, mask, raw_img
#
#
# def val_aug(img, mask):
#     img, mask = np.array(img), np.array(mask)
#     # 验证集可以选择 100% 雾霾化，专门测试鲁棒性
#     img_hazy = AtmosphericDegradation.add_haze(img)
#     raw_img = img_hazy.copy()
#     # # 原始图像
#     # raw_img = img.copy()
#
#
#
#     # aug = get_training_transform()(image=img_hazy.copy(), mask=mask.copy())
#     aug = get_training_transform()(image=img.copy(), mask=mask.copy())
#     img, mask = aug['image'], aug['mask']
#     return img, mask, raw_img
#
#
# class PotsdamDataset(Dataset):
#     def __init__(self, data_root, mode='train', transform=train_aug, mosaic_ratio=0.0):
#         self.data_root = data_root
#         self.img_dir = 'images_1024'
#         self.mask_dir = 'masks_1024'
#         self.transform = transform
#         self.mode = mode
#         self.mosaic_ratio = mosaic_ratio
#
#         self.img_ids = [f.split('.')[0] for f in os.listdir(osp.join(data_root, self.img_dir)) if f.endswith('.tif')]
#
#     def __getitem__(self, index):
#         img_id = self.img_ids[index]
#         img = Image.open(osp.join(self.data_root, self.img_dir, img_id + '.tif')).convert('RGB')
#         mask = Image.open(osp.join(self.data_root, self.mask_dir, img_id + '.png')).convert('L')
#
#         # 统一输出 img(归一化后的Tensor), mask(语义标签), raw_img(未归一化的物理图输入)
#         img_tensor, mask_tensor, raw_img = self.transform(img, mask)
#
#         img_tensor = torch.from_numpy(img_tensor).permute(2, 0, 1).float()
#         mask_tensor = torch.from_numpy(mask_tensor).long()
#         raw_img_tensor = torch.from_numpy(raw_img).permute(2, 0, 1).float() / 255.0
#
#         return dict(img_id=img_id, img=img_tensor, gt_semantic_seg=mask_tensor, raw_img=raw_img_tensor)
#
#     def __len__(self):
#         return len(self.img_ids)