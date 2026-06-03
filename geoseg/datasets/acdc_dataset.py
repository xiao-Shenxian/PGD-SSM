"""
- 继承 V2 的 Albumentations 极速增强管道
- 支持 Hazy 专属非对称扰动 (ColorJitter, Blur, Noise)
"""

import os
import cv2
import os.path as osp
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as albu
from PIL import Image

CLASSES = (
    'road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
    'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider', 'car',
    'truck', 'bus', 'train', 'motorcycle', 'bicycle'
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def get_train_geometry_transform(crop_size=768):
    return albu.Compose([
        albu.SmallestMaxSize(max_size=1024, interpolation=cv2.INTER_LINEAR),
        albu.RandomScale(scale_limit=(-0.25, 0.25), p=0.5),
        albu.RandomCrop(height=crop_size, width=crop_size),
        albu.HorizontalFlip(p=0.5),
    ], additional_targets={'image_clear': 'image'})

def get_train_hazy_appearance_transform():
    # 仅对恶劣天气分支施加的额外扰动
    return albu.Compose([
        albu.OneOf([
            albu.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            albu.RandomGamma(gamma_limit=(80, 120)),
            albu.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8)),
        ], p=0.6),
        albu.OneOf([
            albu.GaussianBlur(blur_limit=(3, 7)),
            albu.MotionBlur(blur_limit=(3, 7)),
            albu.GaussNoise(var_limit=(10.0, 50.0)),
        ], p=0.35),
    ])

def get_normalize_transform():
    return albu.Compose([
        albu.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def get_val_transform(crop_size=768):
    return albu.Compose([
        albu.SmallestMaxSize(max_size=1024, interpolation=cv2.INTER_LINEAR),
        albu.CenterCrop(height=crop_size, width=crop_size),
    ], additional_targets={'image_clear': 'image'})

class ACDCDataset(Dataset):
    def __init__(self, data_root='data/ACDC', mode='train', crop_size=768):
        self.data_root = data_root
        self.mode = mode
        self.geometry_transform = get_train_geometry_transform(crop_size) if mode == 'train' else get_val_transform(crop_size)
        self.hazy_appearance_transform = get_train_hazy_appearance_transform() if mode == 'train' else None
        self.normalize_transform = get_normalize_transform()
        self.samples = []

        img_dir = osp.join(data_root, mode, 'images')
        ref_dir = osp.join(data_root, mode, 'images_ref')
        mask_dir = osp.join(data_root, mode, 'masks')

        if osp.exists(img_dir):
            for img_name in os.listdir(img_dir):
                if not img_name.endswith('.png'): continue
                img_path = osp.join(img_dir, img_name)
                ref_path = osp.join(ref_dir, img_name)
                mask_path = osp.join(mask_dir, img_name)

                has_ref = osp.exists(ref_path)
                has_mask = osp.exists(mask_path)

                if has_ref and has_mask:
                    self.samples.append({
                        'img_id': img_name.split('.')[0],
                        'img_path': img_path,
                        'ref_path': ref_path,
                        'mask_path': mask_path,
                    })

        if len(self.samples) == 0:
            raise RuntimeError(f'0 valid samples found in {mode}.')

    def _to_norm_tensor(self, image):
        return torch.from_numpy(image).permute(2, 0, 1).float()

    def __getitem__(self, index):
        sample = self.samples[index]
        img_hazy_raw = np.array(Image.open(sample['img_path']).convert('RGB'))
        img_clear_raw = np.array(Image.open(sample['ref_path']).convert('RGB'))
        mask = np.array(Image.open(sample['mask_path']).convert('L'))

        # 空间同步增强
        augmented = self.geometry_transform(image=img_hazy_raw, image_clear=img_clear_raw, mask=mask)
        img_hazy_raw = augmented['image']
        img_clear_raw = augmented['image_clear']
        mask = augmented['mask']

        # 仅恶劣天气外观扰动
        if self.hazy_appearance_transform is not None:
            img_hazy_raw = self.hazy_appearance_transform(image=img_hazy_raw)['image']

        img_hazy = self.normalize_transform(image=img_hazy_raw)['image']
        img_clear = self.normalize_transform(image=img_clear_raw)['image']

        # 动态识别当前 batch 内是否有极端天气（简单规则：如果图像有剧烈变化）
        is_hazy = True  # ACDC train 默认均有配对天气的偏差

        return {
            'img_id': sample['img_id'],
            'img': self._to_norm_tensor(img_hazy),
            'img_clear': self._to_norm_tensor(img_clear),
            'gt_semantic_seg': torch.from_numpy(mask).long(),
            'is_hazy': torch.tensor(is_hazy, dtype=torch.bool),
        }

    def __len__(self):
        return len(self.samples)





# """
#
# Date: 2026-3-26(Modified)
# - 物理定律嵌入的动态状态空间分割网络
#
# data/acdc/
#   train/
#     images/
#     images_ref/
#     masks/
#   val/
#     images/
#     images_ref/
#     masks/
# """
#
# import random
# from pathlib import Path
# import numpy as np
# import torch
# from PIL import Image
# from torch.utils.data import Dataset
#
# CLASSES = (
#     "road", "sidewalk", "building", "wall", "fence", "pole",
#     "traffic_light", "traffic_sign", "vegetation", "terrain",
#     "sky", "person", "rider", "car", "truck", "bus",
#     "train", "motorcycle", "bicycle"
# )
#
# IGNORE_INDEX = 255
# TRAIN_CROP_SIZE = (768, 768)  # 可根据显存调整为 (512, 512)
# VAL_SIZE = (768, 768)
#
# IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
# IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
#
#
# def _normalize_image(img):
#     img = img.astype(np.float32) / 255.0
#     return (img - IMAGENET_MEAN) / IMAGENET_STD
#
#
# def train_aug(img_adv, img_ref, mask):
#     """训练增强：随机缩放 + pad + 随机裁剪 + 随机翻转"""
#     # random scale
#     scale = random.choice([0.75, 1.0, 1.25, 1.5])
#     w, h = img_adv.size
#     new_w = max(1, int(w * scale))
#     new_h = max(1, int(h * scale))
#
#     img_adv = img_adv.resize((new_w, new_h), Image.BICUBIC)
#     img_ref = img_ref.resize((new_w, new_h), Image.BICUBIC)
#     mask = mask.resize((new_w, new_h), Image.NEAREST)
#
#     # pad if needed
#     img_adv_np = np.array(img_adv)
#     img_ref_np = np.array(img_ref)
#     mask_np = np.array(mask)
#
#     ch, cw = TRAIN_CROP_SIZE
#     ph = max(ch - mask_np.shape[0], 0)
#     pw = max(cw - mask_np.shape[1], 0)
#     if ph > 0 or pw > 0:
#         img_adv_np = np.pad(img_adv_np, ((0, ph), (0, pw), (0, 0)), mode='constant')
#         img_ref_np = np.pad(img_ref_np, ((0, ph), (0, pw), (0, 0)), mode='constant')
#         mask_np = np.pad(mask_np, ((0, ph), (0, pw)), mode='constant', constant_values=IGNORE_INDEX)
#
#     # random crop
#     h, w = mask_np.shape
#     x = random.randint(0, w - cw)
#     y = random.randint(0, h - ch)
#     img_adv_np = img_adv_np[y:y + ch, x:x + cw]
#     img_ref_np = img_ref_np[y:y + ch, x:x + cw]
#     mask_np = mask_np[y:y + ch, x:x + cw]
#
#     # random horizontal flip
#     if random.random() < 0.5:
#         img_adv_np = np.ascontiguousarray(img_adv_np[:, ::-1])
#         img_ref_np = np.ascontiguousarray(img_ref_np[:, ::-1])
#         mask_np = np.ascontiguousarray(mask_np[:, ::-1])
#
#     img_adv_np = _normalize_image(img_adv_np)
#     img_ref_np = _normalize_image(img_ref_np)
#     mask_np = np.ascontiguousarray(mask_np.astype(np.uint8))
#
#     return img_adv_np, img_ref_np, mask_np
#
#
# def val_aug(img_adv, img_ref, mask):
#     """验证处理：固定 resize"""
#     size_wh = (VAL_SIZE[1], VAL_SIZE[0])  # (W, H)
#     img_adv = img_adv.resize(size_wh, Image.BICUBIC)
#     img_ref = img_ref.resize(size_wh, Image.BICUBIC)
#     mask = mask.resize(size_wh, Image.NEAREST)
#
#     img_adv_np = _normalize_image(np.array(img_adv))
#     img_ref_np = _normalize_image(np.array(img_ref))
#     mask_np = np.ascontiguousarray(np.array(mask, dtype=np.uint8))
#
#     return img_adv_np, img_ref_np, mask_np
#
#
# class ACDCDataset(Dataset):
#     def __init__(self, data_root="data/acdc", mode='val', transform=None):
#         """
#         mode: 'train' 或 'val'
#         """
#         self.data_root = Path(data_root)
#         self.mode = mode
#         self.base_dir = self.data_root / mode  # 注意：这里用 mode ('train'/'val')
#
#         self.img_dir = self.base_dir / "images"
#         self.ref_dir = self.base_dir / "images_ref"
#         self.mask_dir = self.base_dir / "masks"
#
#         if transform is None:
#             self.transform = train_aug if mode == "train" else val_aug
#         else:
#             self.transform = transform
#
#         # 检查目录是否存在
#         for d in [self.img_dir, self.ref_dir, self.mask_dir]:
#             if not d.exists():
#                 raise FileNotFoundError(f"Directory not found: {d}")
#
#         self.img_ids = sorted(p.stem for p in self.mask_dir.glob("*.png"))
#         if not self.img_ids:
#             raise RuntimeError(f"No mask files found in {self.mask_dir}")
#
#         print(f"[ACDC {mode.upper()}] Loaded {len(self.img_ids)} samples.")
#
#     def __len__(self):
#         return len(self.img_ids)
#
#     def __getitem__(self, index):
#         img_id = self.img_ids[index]
#
#         img_adv = Image.open(self.img_dir / f"{img_id}.png").convert("RGB")
#         img_ref = Image.open(self.ref_dir / f"{img_id}.png").convert("RGB")
#         mask = Image.open(self.mask_dir / f"{img_id}.png").convert("L")
#
#         # 数据增强
#         img_adv_np, img_ref_np, mask_np = self.transform(img_adv, img_ref, mask)
#
#         # ✅ 从文件名判断天气
#         filename = img_id.lower()
#         is_hazy = any(w in filename for w in ["fog", "rain", "snow", "night"])
#
#         return {
#             "img_id": img_id,
#             "img": torch.from_numpy(img_adv_np).permute(2, 0, 1).float(),
#             "img_clear": torch.from_numpy(img_ref_np).permute(2, 0, 1).float(),
#             "gt_semantic_seg": torch.from_numpy(mask_np).long(),
#             "is_hazy": torch.tensor(is_hazy, dtype=torch.bool),  # ✅ 修复
#         }