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

batch_size = 64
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
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean,
                         std=std),
])

# However, it is also possible to use augmentation in the testing phase.
# You may use train_tfm to produce a variety of images and then test using ensemble methods
train_tfm = transforms.Compose([
    # Resize the image into a fixed shape (height = width = 224)
    transforms.RandomResizedCrop((224, 224), scale=(0.7, 1.0)),
    transforms.RandomRotation(180),  # 增加随机旋转
    transforms.RandomHorizontalFlip(0.5),  # 增加水平翻转
    transforms.RandomVerticalFlip(0.5),  # 增加垂直翻转
    transforms.RandomAffine(30),
    transforms.RandomGrayscale(p=0.2),
    # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),  # 颜色抖动
    transforms.ToTensor(),
    transforms.Normalize(mean=mean,
                         std=std),
    # transforms.RandomErasing(p=0.25, scale=(0.02,0.15)),  # 加入随机擦除
])

# The number of training epochs and patience.
n_epochs = 300
patience = 20  # If no improvement in 'patience' epochs, early stop
num_layers = [2, 2, 2, 2]  # residual number layers
learn_rate = 1e-4
smooth = 0.1
k_fold = 5

# Construct datasets.
combined_dataset = ConcatDataset([
    FoodDataset(os.path.join(_dataset_dir, "training"), tfm=None),
    FoodDataset(os.path.join(_dataset_dir, "validation"), tfm=None)
])
indices = np.arange(len(combined_dataset))
best_acc = 0

# K 折交叉验证
kf = KFold(n_splits=5, shuffle=True, random_state=myseed)
for fold, (train_idx, valid_idx) in enumerate(kf.split(indices)):
    train_sub = SubsetWithTransform(combined_dataset, train_idx, train_tfm)
    valid_sub = SubsetWithTransform(combined_dataset, valid_idx, test_tfm)

    train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    valid_loader = DataLoader(valid_sub, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # Initialize a model, and put it on the device specified.
    model = Classifier(Residual_Block, num_layers).to(device)

    # For the classification task, we use cross-entropy as the measurement of performance.
    # criterion = nn.CrossEntropyLoss()
    criterion = CrossEntropyLabelSmooth(num_classes=11, epsilon=smooth)

    # Initialize optimizer, you may fine-tune some hyperparameters such as learning rate on your own.
    optimizer = torch.optim.Adam(model.parameters(), lr=learn_rate, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=16, T_mult=1,
                                                                    eta_min=learn_rate / 100)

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
        lr = optimizer.param_groups[0]["lr"]

        pbar = tqdm(train_loader)
        pbar.set_description(f'T : Fold {fold + 1:03d} | {epoch + 1:03d}/{n_epochs:03d}')
        for batch in pbar:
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
            pbar.update()
            pbar.set_postfix({'lr': lr, 'batch_loss': loss.item(), 'batch_acc': acc.item(),
                              'loss': sum(train_loss) / len(train_loss),
                              'acc': sum(train_accs).item() / len(train_accs)})

        schedule.step()

        train_loss = sum(train_loss) / len(train_loss)
        train_acc = sum(train_accs) / len(train_accs)
        pbar.close()

        # ---------- Validation ----------
        # Make sure the model is in eval mode so that some modules like dropout are disabled and work normally.
        model.eval()

        # These are used to record information in validation.
        valid_loss = []
        valid_accs = []

        # Iterate the validation set by batches.
        pbar = tqdm(valid_loader)
        pbar.set_description(f'V: Fold {fold + 1:03d} | {epoch + 1:03d}/{n_epochs:03d}')
        for batch in pbar:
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
            pbar.update()
            pbar.set_postfix({'valid_loss': sum(valid_loss) / len(valid_loss),
                              'valid_acc': sum(valid_accs).item() / len(valid_accs)})
            # break

        # The average loss and accuracy for entire validation set is the average of the recorded values.
        valid_loss = sum(valid_loss) / len(valid_loss)
        valid_acc = sum(valid_accs) / len(valid_accs)
        pbar.close()

        # update logs
        if valid_acc > best_acc:
            with open(f"./{_exp_name}_log.txt", "a"):
                print(
                    f"[ Fold {fold + 1:03d} | Valid | {epoch + 1:03d}/{n_epochs:03d} ] loss = {valid_loss:.5f}, acc = {valid_acc:.5f} -> best")
        else:
            with open(f"./{_exp_name}_log.txt", "a"):
                print(
                    f"[ Fold {fold + 1:03d} | Valid | {epoch + 1:03d}/{n_epochs:03d} ] loss = {valid_loss:.5f}, acc = {valid_acc:.5f}")

        # save models
        if valid_acc > best_acc:
            print(f"Best model found at fold {fold + 1} epoch {epoch + 1}, acc={valid_acc:.5f}, saving model")
            torch.save(model.state_dict(), f"{_exp_name}_Fold_{fold + 1}_best.ckpt")
            # only save best to prevent output memory exceed error
            best_acc = valid_acc
            stale = 0
        else:
            stale += 1
            if stale > patience:
                print(f"No improvment {patience} consecutive epochs, early stopping")
                break

# test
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

test_set = FoodDataset(os.path.join(_dataset_dir, "test"), tfm=test_tfm, tta_tfm=tta_tfm)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

# Test Time Augmentation
preds = []   # 最后 shape = (N_samples, n_classes)
tta_n = 5

with torch.no_grad():
    for imgs, _ in tqdm(test_loader):      # imgs: (B,6,C,H,W)
        B, N = imgs.shape[:2]              # N = 6
        imgs = imgs.view(B*N, *imgs.shape[2:]).to(device)

        logits = 0.
        for model in models:
            logits += model(imgs).cpu()
        logits /= len(models)              # (B*N, n_classes)

        logits = logits.view(B, N, -1)     # (B,6,n_classes)
        # 投票
        preds_cls = logits.argmax(-1)      # (B,6)
        voted, _ = mode(preds_cls.numpy(), axis=1)
        preds.extend(voted.astype(np.int64))

prediction = np.array(preds)

        # 权重平均
        # pred_ori = logits[:, 0]  # 原图
        # pred_aug = logits[:, 1:].mean(dim=1)  # TTA 平均
        # preds_batch = 1.0 * pred_ori + 0.0 * pred_aug
        # preds.append(preds_batch.numpy())

# preds = np.concatenate(preds, axis=0)  # (N_samples, n_classes)
# prediction = np.argmax(preds, axis=1)


# create test csv
def pad4(i):
    return "0" * (4 - len(str(i))) + str(i)


df = pd.DataFrame()
df["Id"] = [pad4(i) for i in range(1, len(test_set) + 1)]
df["Category"] = prediction
df.to_csv("submission.csv", index=False)
