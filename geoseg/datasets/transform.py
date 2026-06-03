"""
GeoSeg 数据增强工具 (从 WangLibo1995/GeoSeg 项目移植)
"""
import numpy as np
import random
from PIL import Image


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, mask):
        assert img.size == mask.size
        for t in self.transforms:
            img, mask = t(img, mask)
        return img, mask


class RandomScale(object):
    def __init__(self, scale_list=[0.75, 1.0, 1.25], mode='value'):
        self.scale_list = scale_list
        self.mode = mode

    def __call__(self, img, mask):
        # oh, ow = img.size
        ow, oh = img.size
        if self.mode == 'value':
            scale_amt = np.random.choice(self.scale_list)
        elif self.mode == 'range':
            scale_amt = random.uniform(self.scale_list[0], self.scale_list[-1])
        else:
            scale_amt = 1.0
        h = int(scale_amt * oh)
        w = int(scale_amt * ow)
        return img.resize((h, w), Image.BICUBIC), mask.resize((h, w), Image.NEAREST)


class RandomCrop(object):
    def __init__(self, crop_size=512, ignore_index=255, nopad=False):
        self.crop_size = crop_size
        self.ignore_index = ignore_index
        self.nopad = nopad

    def __call__(self, img, mask):
        w, h = img.size
        pad_h = max(self.crop_size - h, 0)
        pad_w = max(self.crop_size - w, 0)

        if not self.nopad and (pad_h > 0 or pad_w > 0):
            img = np.array(img)
            mask = np.array(mask)
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')
            mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='constant',
                          constant_values=self.ignore_index)
            img = Image.fromarray(img)
            mask = Image.fromarray(mask)

        w, h = img.size
        x = random.randint(0, w - self.crop_size)
        y = random.randint(0, h - self.crop_size)
        img = img.crop((x, y, x + self.crop_size, y + self.crop_size))
        mask = mask.crop((x, y, x + self.crop_size, y + self.crop_size))
        return img, mask


class SmartCropV1(object):
    def __init__(self, crop_size=512, max_ratio=0.75, ignore_index=12, nopad=False):
        self.crop_size = crop_size
        self.max_ratio = max_ratio
        self.ignore_index = ignore_index
        self.crop = RandomCrop(crop_size, ignore_index=ignore_index, nopad=nopad)

    def __call__(self, img, mask):
        assert img.size == mask.size
        count = 0
        while True:
            img_crop, mask_crop = self.crop(img.copy(), mask.copy())
            count += 1
            labels, cnt = np.unique(np.array(mask_crop), return_counts=True)
            cnt = cnt[labels != self.ignore_index]
            if len(cnt) > 1 and np.max(cnt) / np.sum(cnt) < self.max_ratio:
                break
            if count > 10:
                break
        return img_crop, mask_crop
