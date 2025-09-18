import os
import torch
from torch.utils.data import Dataset, Subset
from PIL import Image


class SubsetWithTransform(Subset):
    def __init__(self, dataset, indices, transform=None):
        super().__init__(dataset, indices)
        self.transform = transform

    def __getitem__(self, idx):
        img, label = super().__getitem__(idx)  # 拿到原始数据
        if self.transform is not None:
            img = self.transform(img)  # 应用子集专属 transform
        return img, label


class FoodDataset(Dataset):
    # def __init__(self, path, tfm=test_tfm, files=None):
    def __init__(self, path, tfm=None, tta_tfm=None, files=None, tta_n=None):
        super(FoodDataset).__init__()
        self.path = path
        if path:
            self.files = sorted([os.path.join(path, x) for x in os.listdir(path) if x.endswith(".jpg")])
        if files != None:
            self.files = files
        print(f"One {path} sample", self.files[0])
        self.transform = tfm
        self.tta_tfm = tta_tfm  # TTA transform
        self.tta_n = tta_n

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        im = Image.open(fname)

        if self.tta_tfm is not None:
            # 1) 原图
            img_base = self.transform(im)  # (C,H,W) 已 Normalize
            # 2) TTA：额外做 5 次随机增强
            tta_list = []
            for _ in range(self.tta_n):
                tta_list.append(self.tta_tfm(im))  # (C,H,W)
            # 3) 拼成 (6,C,H,W) 并一起返回
            imgs = torch.stack([img_base] + tta_list, dim=0)  # (6,C,H,W)
            label = -1
            return imgs, label

        if self.transform is not None:
            im = self.transform(im)
        # im = self.data[idx]
        try:
            label = int(fname.split("\\")[-1].split("_")[0])
        except:
            label = -1  # test has no label
        return im, label
