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

from food11 import FoodDataset, SubsetWithTransform
from network import Classifier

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

batch_size = 64
learn_rate = 1e-4
_dataset_dir = "./food11"

# "cuda" only when GPUs are available.
if torch.cuda.is_available():
    device = "cuda"
    print("is using cuda.")
else:
    device = "cpu"
    print("is using cpu.")

# 用临时 transform 计算均值/方差
temp_tfm = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# Construct datasets.
temp_dataset = ConcatDataset([
    FoodDataset(os.path.join(_dataset_dir, "training"), tfm=temp_tfm),
    FoodDataset(os.path.join(_dataset_dir, "validation"), tfm=temp_tfm)
])

temp_loader = DataLoader(temp_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

mean = torch.zeros(3)
std = torch.zeros(3)
total_samples = 0
for images, _ in temp_loader:
    batch_samples = images.size(0)
    images = images.view(batch_samples, 3, -1)
    mean += images.mean(2).sum(0)
    std += images.std(2).sum(0)
    total_samples += batch_samples

mean /= total_samples
std /= total_samples
print(f"Calculated Mean: {mean}")
print(f"Calculated Std:  {std}")

# Normally, We don't need augmentations in testing and validation.
# All we need here is to resize the PIL image and transform it into Tensor.
test_tfm = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean,
                         std=std),
])

# However, it is also possible to use augmentation in the testing phase.
# You may use train_tfm to produce a variety of images and then test using ensemble methods
train_tfm = transforms.Compose([
    # You may add some transforms here.
    # ToTensor() should be the last one of the transforms.
    transforms.RandomResizedCrop((128, 128), scale=(0.7, 1.0)),
    transforms.RandomRotation(180),  # 增加随机旋转
    transforms.RandomHorizontalFlip(0.5),  # 增加水平翻转
    transforms.RandomVerticalFlip(0.5),  # 增加垂直翻转
    transforms.RandomAffine(30),
    transforms.RandomGrayscale(p=0.2),
    # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),  # 颜色抖动
    transforms.ToTensor(),
    transforms.Normalize(mean=mean,
                         std=std),
    # transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),  # 加入随机擦除
])

train_set = FoodDataset(os.path.join(_dataset_dir, "training"), tfm=train_tfm)
train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
valid_set = FoodDataset(os.path.join(_dataset_dir, "validation"), tfm=test_tfm)
valid_loader = DataLoader(valid_set, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)

# "cuda" only when GPUs are available.
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)

# The number of training epochs and patience.
n_epochs = 100
patience = 10  # If no improvement in 'patience' epochs, early stop

# Initialize a model, and put it on the device specified.
model = Classifier().to(device)

# For the classification task, we use cross-entropy as the measurement of performance.
criterion = nn.CrossEntropyLoss()

# Initialize optimizer, you may fine-tune some hyperparameters such as learning rate on your own.
optimizer = torch.optim.Adam(model.parameters(), lr=0.0003, weight_decay=1e-5)

# Initialize trackers, these are not parameters and should not be changed
stale = 0
best_acc = 0

for epoch in range(n_epochs):

    # ---------- Training ----------
    # Make sure the model is in train mode before training.
    model.train()

    # These are used to record information in training.
    train_loss = []
    train_accs = []

    for batch in tqdm(train_loader):
        # A batch consists of image data and corresponding labels.
        imgs, labels = batch
        # imgs = imgs.half()
        # print(imgs.shape,labels.shape)

        # Forward the data. (Make sure data and model are on the same device.)
        logits = model(imgs.to(device))

        # Calculate the cross-entropy loss.
        # We don't need to apply softmax before computing cross-entropy as it is done automatically.
        loss = criterion(logits, labels.to(device))

        # Gradients stored in the parameters in the previous step should be cleared out first.
        optimizer.zero_grad()

        # Compute the gradients for parameters.
        loss.backward()

        # Clip the gradient norms for stable training.
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)

        # Update the parameters with computed gradients.
        optimizer.step()

        # Compute the accuracy for current batch.
        acc = (logits.argmax(dim=-1) == labels.to(device)).float().mean()

        # Record the loss and accuracy.
        train_loss.append(loss.item())
        train_accs.append(acc)

    train_loss = sum(train_loss) / len(train_loss)
    train_acc = sum(train_accs) / len(train_accs)

    # Print the information.
    print(f"[ Train | {epoch + 1:03d}/{n_epochs:03d} ] loss = {train_loss:.5f}, acc = {train_acc:.5f}")

    # ---------- Validation ----------
    # Make sure the model is in eval mode so that some modules like dropout are disabled and work normally.
    model.eval()

    # These are used to record information in validation.
    valid_loss = []
    valid_accs = []

    # Iterate the validation set by batches.
    for batch in tqdm(valid_loader):
        # A batch consists of image data and corresponding labels.
        imgs, labels = batch
        # imgs = imgs.half()

        # We don't need gradient in validation.
        # Using torch.no_grad() accelerates the forward process.
        with torch.no_grad():
            logits = model(imgs.to(device))

        # We can still compute the loss (but not the gradient).
        loss = criterion(logits, labels.to(device))

        # Compute the accuracy for current batch.
        acc = (logits.argmax(dim=-1) == labels.to(device)).float().mean()

        # Record the loss and accuracy.
        valid_loss.append(loss.item())
        valid_accs.append(acc)
        # break

    # The average loss and accuracy for entire validation set is the average of the recorded values.
    valid_loss = sum(valid_loss) / len(valid_loss)
    valid_acc = sum(valid_accs) / len(valid_accs)

    # Print the information.
    print(f"[ Valid | {epoch + 1:03d}/{n_epochs:03d} ] loss = {valid_loss:.5f}, acc = {valid_acc:.5f}")

    # update logs
    if valid_acc > best_acc:
        with open(f"./{_exp_name}_log.txt", "a"):
            print(
                f"[ Valid | {epoch + 1:03d}/{n_epochs:03d} ] loss = {valid_loss:.5f}, acc = {valid_acc:.5f} -> best")
    else:
        with open(f"./{_exp_name}_log.txt", "a"):
            print(f"[ Valid | {epoch + 1:03d}/{n_epochs:03d} ] loss = {valid_loss:.5f}, acc = {valid_acc:.5f}")

    # save models
    if valid_acc > best_acc:
        print(f"Best model found at epoch {epoch}, saving model")
        torch.save(model.state_dict(), f"{_exp_name}_best.ckpt")
        # only save best to prevent output memory exceed error
        best_acc = valid_acc
        stale = 0
    else:
        stale += 1
        if stale > patience:
            print(f"No improvment {patience} consecutive epochs, early stopping")
            break

test_set = FoodDataset(os.path.join(_dataset_dir, "test"), tfm=test_tfm)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

model_best = Classifier().to(device)
# model_best.load_state_dict(torch.load(f"{_exp_name}_fold{best_fold}_best.ckpt"))
model_best.load_state_dict(torch.load(f"{_exp_name}_best.ckpt"))
model_best.eval()

prediction = []
with torch.no_grad():
    for data, _ in test_loader:
        test_pred = model_best(data.to(device))
        test_label = np.argmax(test_pred.cpu().data.numpy(), axis=1)
        prediction += test_label.squeeze().tolist()


# tta_tfm = transforms.Compose([
#     transforms.ToPILImage(),
#     transforms.Resize((144, 144)),
#     transforms.RandomCrop(128, 128),
#     transforms.RandomRotation(15),
#     transforms.RandomHorizontalFlip(),
#     transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
#     # ❌ 去掉 RandomErasing（遮挡不利于TTA）
#     transforms.ToTensor(),
#     transforms.Normalize(mean=mean, std=std),
# ])

# Test Time Augmentation
# prediction = []
# tta_n = 5                                   # 每张图做 5 次增强
#
# with torch.no_grad():
#     for images, _ in tqdm(test_loader):
#         # images: (B, C, H, W)
#         logits_all = torch.zeros(images.size(0), 11, device=device)  # 11 类
#
#         # (1) 原图预测
#         logits_all += model_best(images.to(device))
#
#         # (2) TTA
#         for _ in range(tta_n):
#             aug = torch.stack([tta_tfm(img) for img in images])  # 逐张增强
#             logits_all += model_best(aug.to(device))
#
#         logits_all /= (tta_n + 1)            # 平均
#         preds = logits_all.argmax(1).cpu().numpy().tolist()
#         prediction.extend(preds)


# create test csv
def pad4(i):
    return "0" * (4 - len(str(i))) + str(i)


df = pd.DataFrame()
df["Id"] = [pad4(i) for i in range(1, len(test_set) + 1)]
df["Category"] = prediction
df.to_csv("submission.csv", index=False)
