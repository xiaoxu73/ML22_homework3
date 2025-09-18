# Import necessary packages.
import numpy as np
import pandas as pd
import torch
import os
import torch.nn as nn
import torchvision.transforms as transforms
# "ConcatDataset" and "Subset" are possibly useful when doing semi-supervised learning.
from torch.utils.data import ConcatDataset, DataLoader, Subset, Dataset
from torchvision.datasets import DatasetFolder, VisionDataset
from sklearn.model_selection import KFold
from scipy.stats import mode      # 用于众数投票

from food11 import FoodDataset, SubsetWithTransform
from network import Classifier, CrossEntropyLabelSmooth, Residual_Block

# This is for the progress bar.
from tqdm.auto import tqdm
import random

_exp_name = "sample"
myseed = 6666  # set a random seed for reproducibility
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(myseed)
torch.manual_seed(myseed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(myseed)

# "cuda" only when GPUs are available.
if torch.cuda.is_available():
    device = "cuda"
    print("is using cuda.")
else:
    device = "cpu"
    print("is using cpu.")

batch_size = 64
_dataset_dir = "./food11"
k_fold = 5
num_layers = [2, 2, 2, 2]  # residual number layers

mean = [0.5563, 0.4517, 0.3448]
std = [0.2245, 0.2348, 0.2336]

test_tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean,
                         std=std),
])

models = []
for fold in range(k_fold):
    model_best = Classifier(Residual_Block, num_layers).to(device)
    model_best.load_state_dict(torch.load(f"{_exp_name}_Fold_{fold+1}_best.ckpt"))
    model_best.eval()
    models.append(model_best)

tta_tfm = transforms.Compose([
    # Resize the image into a fixed shape (height = width = 224)
    transforms.RandomResizedCrop((224, 224), scale=(0.7, 1.0)),
    transforms.RandomRotation(180),  # 增加随机旋转
    transforms.RandomHorizontalFlip(0.5),  # 增加水平翻转
    transforms.RandomVerticalFlip(0.5),  # 增加垂直翻转
    transforms.RandomAffine(30),
    transforms.RandomGrayscale(p=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean,
                         std=std),
])

preds = []   # 最后 shape = (N_samples, n_classes)

# do not use Test Time Augmentation
# test_set = FoodDataset(os.path.join(_dataset_dir, "test"), tfm=test_tfm)
# test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
#
# with torch.no_grad():
#     for imgs, _ in tqdm(test_loader):
#         imgs = imgs.to(device)
#
#         logits = 0.
#         for model in models:
#             logits += model(imgs).cpu()
#         logits /= len(models)
#         preds.append(np.argmax(logits, axis=1))
#
# prediction = np.concatenate(preds, axis=0)

# Test Time Augmentation
tta_n = 5
test_set = FoodDataset(os.path.join(_dataset_dir, "test"), tfm=test_tfm, tta_tfm=tta_tfm, tta_n=tta_n)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

with torch.no_grad():
    for imgs, _ in tqdm(test_loader):      # tta_imgs: (B,6,C,H,W)
        B, N = imgs.shape[:2]              # N = 6
        imgs = imgs.view(B*N, *imgs.shape[2:]).to(device)

        logits = 0.
        for model in models:
            logits += model(imgs).cpu()
        logits /= len(models)              # (B*N, n_classes)

        logits = logits.view(B, N, -1)     # (B,6,n_classes)
#         # 投票
#         preds_cls = logits.argmax(-1)      # (B,6)
#         voted, _ = mode(preds_cls.numpy(), axis=1, keepdims=False)
#         preds.extend(voted.astype(np.int64))
#
# prediction = np.array(preds)

        # 权重平均
        pred_ori = logits[:, 0]  # 原图
        pred_aug = logits[:, 1:].mean(dim=1)  # TTA 平均
        preds_batch = 0.6 * pred_ori + 0.4 * pred_aug
        preds.append(preds_batch.numpy())

preds = np.concatenate(preds, axis=0)  # (N_samples, n_classes)
prediction = np.argmax(preds, axis=1)

# create test csv
def pad4(i):
    return "0" * (4 - len(str(i))) + str(i)


df = pd.DataFrame()
df["Id"] = [pad4(i) for i in range(1, len(test_set) + 1)]
df["Category"] = prediction
df.to_csv("submission.csv", index=False)
