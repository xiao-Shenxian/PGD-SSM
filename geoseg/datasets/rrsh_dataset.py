import cv2
import os
import os.path as osp
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import albumentations as albu

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RemoteSensingDehazeDataset(Dataset):
    def __init__(self, data_root, mode='train', crop_size=512, dataset_name='RRSHID', target_fog='all'):
        self.data_root = data_root
        self.mode = mode
        self.crop_size = crop_size
        self.dataset_name = dataset_name.upper()
        self.target_fog = target_fog  # 'all', 'thin_fog', 'moderate_fog', 'thick_fog'

        self.transform = self._get_transforms()
        self.samples = []

        if self.dataset_name == 'RRSHID':
            self._load_rrshid()
        elif self.dataset_name == 'SATEHAZE1K':
            self._load_satehaze1k()
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")

    def _load_rrshid(self):
        """支持单独加载薄雾、中雾、浓雾，或混合加载"""
        # 🌟 根据参数选择加载的类别
        if self.target_fog == 'all':
            fog_types = ['thin_fog', 'moderate_fog', 'thick_fog']
        else:
            fog_types = [self.target_fog]

        total_samples = 0
        print(f"[Dataset] 正在加载 RRSHID {self.mode} 数据（模式: {self.target_fog}）...")

        for fog in fog_types:
            base_dir = osp.join(self.data_root, fog, self.mode)
            hazy_dir = osp.join(base_dir, 'hazy')
            clear_dir = osp.join(base_dir, 'clear')

            if not osp.exists(hazy_dir) or not osp.exists(clear_dir):
                continue

            sample_count = 0
            for fname in os.listdir(hazy_dir):
                if not fname.lower().endswith(('.png', '.jpg', '.jpeg', '.tif')):
                    continue
                hazy_path = osp.join(hazy_dir, fname)
                clear_path = osp.join(clear_dir, fname)
                if osp.exists(clear_path):
                    self.samples.append({
                        'hazy': hazy_path,
                        'clear': clear_path,
                        'fog_type': fog  # 可选：记录雾浓度，便于后续分析
                    })
                    sample_count += 1

            print(f"[Dataset] {fog}/{self.mode} 加载了 {sample_count} 对样本")
            total_samples += sample_count

        print(f"[Dataset] RRSHID {self.mode} 总共加载 {total_samples} 对样本（来自三个 fog 子集）")

        if total_samples == 0:
            raise ValueError(f"没有找到任何样本！请检查 data_root 是否正确: {self.data_root}")

    def _load_satehaze1k(self):
        subsets = ['thin', 'moderate', 'thick']
        for sub in subsets:
            hazy_dir = osp.join(self.data_root, f'SH-{sub[:2].upper()}', 'hazy')
            clear_dir = osp.join(self.data_root, f'SH-{sub[:2].upper()}', 'clear')
            if osp.exists(hazy_dir):
                for fname in os.listdir(hazy_dir):
                    if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                        hazy_path = osp.join(hazy_dir, fname)
                        clear_path = osp.join(clear_dir, fname)
                        if osp.exists(clear_path):
                            self.samples.append({
                                'hazy': hazy_path,
                                'clear': clear_path
                            })

    def _get_transforms(self):
        if self.mode == 'train':
            return albu.Compose([
                albu.RandomCrop(height=self.crop_size, width=self.crop_size),
                albu.HorizontalFlip(p=0.5),
                albu.VerticalFlip(p=0.5),
                albu.RandomRotate90(p=0.5),
            ], additional_targets={'image2': 'image'})
        else:
            return albu.Compose([
            ], additional_targets={'image2': 'image'})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        hazy = np.array(Image.open(sample['hazy']).convert('RGB'))
        clear = np.array(Image.open(sample['clear']).convert('RGB'))

        augmented = self.transform(image=hazy, image2=clear)

        hazy = augmented['image']
        clear = augmented['image2']

        # ---------------- 关键修改部分 ----------------
        # 1. 必须先转为 Tensor
        # 2. 必须 permute(2,0,1) 把通道放到最前面，适配 PyTorch 的 (C, H, W)
        # 3. 必须除以 255.0 归一化到 [0, 1] 范围
        hazy = torch.from_numpy(hazy).permute(2, 0, 1).float() / 255.0
        clear = torch.from_numpy(clear).permute(2, 0, 1).float() / 255.0

        return {
            'hazy': hazy,
            'clear': clear,
            'img_id': osp.basename(sample['hazy']).split('.')[0]
        }