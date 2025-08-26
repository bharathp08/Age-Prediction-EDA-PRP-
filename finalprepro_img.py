# import os
# import torch
# import numpy as np
# import matplotlib.pyplot as plt
# from torchvision import transforms
# from torchvision.datasets import ImageFolder
# from torch.utils.data import DataLoader, random_split
# from tqdm import tqdm
# import json

# # ==========================
# # CONFIG
# # ==========================
# DATASET_ROOT = r"D:\Age Prediction\Dataset\20-50\20-50"
# OUTPUT_DIR = r"D:\Age Prediction\processed_image_pt"
# BATCH_SIZE = 64
# VAL_SPLIT = 0.1  # 10% validation
# SEED = 42

# # From EDA (RGB normalization)
# MEAN_RGB = [0.4506, 0.3788, 0.3383]
# STD_RGB  = [0.2892, 0.2660, 0.2630]

# # ==========================
# # TRANSFORMS
# # ==========================
# train_transform = transforms.Compose([
#     transforms.Resize((128, 128)),
#     transforms.RandomHorizontalFlip(p=0.5),
#     transforms.RandomRotation(10),
#     transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
#     transforms.ToTensor(),
#     transforms.Normalize(MEAN_RGB, STD_RGB)
# ])

# test_transform = transforms.Compose([
#     transforms.Resize((128, 128)),
#     transforms.ToTensor(),
#     transforms.Normalize(MEAN_RGB, STD_RGB)
# ])

# # ==========================
# # LOAD DATA
# # ==========================
# print("📂 Loading dataset...")
# train_dir = os.path.join(DATASET_ROOT, "train")
# test_dir = os.path.join(DATASET_ROOT, "test")

# train_dataset_full = ImageFolder(train_dir, transform=train_transform)
# test_dataset = ImageFolder(test_dir, transform=test_transform)

# # Map folder names (class labels) to numeric ages
# class_to_age = {cls: int(cls) for cls in train_dataset_full.classes}
# print(f"✅ Mapped classes to ages: {class_to_age}")

# # ==========================
# # SPLIT TRAIN -> TRAIN+VAL
# # ==========================
# val_size = int(len(train_dataset_full) * VAL_SPLIT)
# train_size = len(train_dataset_full) - val_size
# train_dataset, val_dataset = random_split(
#     train_dataset_full,
#     [train_size, val_size],
#     generator=torch.Generator().manual_seed(SEED)
# )

# # ==========================
# # CONVERT TO TENSORS
# # ==========================
# def dataset_to_tensor(dataset, name):
#     loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
#     all_images, all_labels = [], []
    
#     for imgs, labels in tqdm(loader, desc=f"Processing {name}"):
#         ages = torch.tensor([class_to_age[dataset.dataset.classes[l]] for l in labels], dtype=torch.float32)
#         all_images.append(imgs)
#         all_labels.append(ages)
    
#     X = torch.cat(all_images, dim=0)
#     y = torch.cat(all_labels, dim=0)
#     print(f"✅ {name} | X: {X.shape}, y: {y.shape}")
#     return {"X": X, "y": y}

# print("⚙️ Converting datasets to tensors...")
# train_data = dataset_to_tensor(train_dataset, "Train")
# val_data = dataset_to_tensor(val_dataset, "Val")
# test_data = dataset_to_tensor(test_dataset, "Test")

# # ==========================
# # SAVE .PT FILES
# # ==========================
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# torch.save(train_data, os.path.join(OUTPUT_DIR, "train.pt"))
# torch.save(val_data, os.path.join(OUTPUT_DIR, "val.pt"))
# torch.save(test_data, os.path.join(OUTPUT_DIR, "test.pt"))

# print(f"📂 Saved processed datasets in {OUTPUT_DIR}")

# # ==========================
# # SUMMARY REPORT
# # ==========================
# summary = {
#     "total_train": len(train_dataset),
#     "total_val": len(val_dataset),
#     "total_test": len(test_dataset),
#     "train_shape": [*train_data["X"].shape],
#     "val_shape": [*val_data["X"].shape],
#     "test_shape": [*test_data["X"].shape],
#     "mean_rgb": MEAN_RGB,
#     "std_rgb": STD_RGB,
#     "class_to_age": class_to_age
# }

# with open(os.path.join(OUTPUT_DIR, "preprocessing_summary.json"), "w") as f:
#     json.dump(summary, f, indent=4)

# print("📝 Preprocessing summary saved!")

# # ==========================
# # VISUALIZATION CHECK
# # ==========================
# def denormalize(img_tensor):
#     """Undo normalization for visualization"""
#     img = img_tensor.clone()
#     for c in range(3):
#         img[c] = img[c] * STD_RGB[c] + MEAN_RGB[c]
#     return img.clamp(0, 1)

# def save_sample_grid(dataset, save_path, n=16):
#     loader = DataLoader(dataset, batch_size=n, shuffle=True)
#     imgs, labels = next(iter(loader))
#     ages = [class_to_age[dataset.dataset.classes[l]] for l in labels]

#     fig, axes = plt.subplots(4, 4, figsize=(10, 10))
#     for i, ax in enumerate(axes.flatten()):
#         img = denormalize(imgs[i]).permute(1, 2, 0).numpy()
#         ax.imshow(img)
#         ax.set_title(f"Age: {ages[i]}", fontsize=8)
#         ax.axis("off")
#     plt.tight_layout()
#     plt.savefig(save_path)
#     plt.close()
#     print(f"🖼️ Sample grid saved at {save_path}")

# save_sample_grid(train_dataset, os.path.join(OUTPUT_DIR, "train_samples.png"))
# save_sample_grid(val_dataset, os.path.join(OUTPUT_DIR, "val_samples.png"))
# save_sample_grid(test_dataset, os.path.join(OUTPUT_DIR, "test_samples.png"))



import os
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from tqdm import tqdm
from collections import Counter

# ===================== CONFIG =====================
DATASET_DIR = r"D:\Age Prediction\Dataset\20-50\20-50"
OUTPUT_DIR = "processed_image_regression"
IMG_SIZE = 128
BATCH_SIZE = 64
VAL_SPLIT = 0.1
SEED = 42

torch.manual_seed(SEED)

# ===================== TRANSFORMS =====================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# ===================== LOAD DATA =====================
print("📂 Loading dataset...")

train_dir = os.path.join(DATASET_DIR, "train")
test_dir = os.path.join(DATASET_DIR, "test")

train_dataset_full = datasets.ImageFolder(root=train_dir, transform=transform)
test_dataset = datasets.ImageFolder(root=test_dir, transform=transform)

# map class folder (string) → age (int)
class_to_age = {cls: int(cls) for cls in train_dataset_full.classes}
print(f"✅ Mapped classes to ages: {class_to_age}")

# ===================== SPLIT TRAIN/VAL =====================
val_size = int(len(train_dataset_full) * VAL_SPLIT)
train_size = len(train_dataset_full) - val_size
train_dataset, val_dataset = random_split(train_dataset_full, [train_size, val_size])

print(f"📊 Dataset sizes → Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

# ===================== HELPER FUNCTION =====================
def dataset_to_tensor(dataset, name):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    all_images, all_labels = [], []

    # handle both Subset and ImageFolder
    if hasattr(dataset, "dataset"):  
        classes = dataset.dataset.classes
    else:
        classes = dataset.classes

    # collect per-age counts
    label_list = []

    for imgs, labels in tqdm(loader, desc=f"Processing {name}"):
        ages = torch.tensor([class_to_age[classes[l]] for l in labels], dtype=torch.float32)
        all_images.append(imgs)
        all_labels.append(ages)
        label_list.extend(ages.tolist())

    # concatenate all
    X = torch.cat(all_images, dim=0)
    y = torch.cat(all_labels, dim=0)
    print(f"✅ {name} | X: {X.shape}, y: {y.shape}")

    # 🔥 Show imbalance info
    counts = Counter(label_list)
    print(f"📊 {name} Age Distribution:")
    for age in sorted(counts.keys()):
        print(f"   Age {age}: {counts[age]} samples")

    return {"X": X, "y": y}

# ===================== CONVERT TO TENSORS =====================
print("⚙️ Converting datasets to tensors...")

train_data = dataset_to_tensor(train_dataset, "Train")
val_data = dataset_to_tensor(val_dataset, "Val")
test_data = dataset_to_tensor(test_dataset, "Test")

# ===================== SAVE =====================
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.save(train_data, os.path.join(OUTPUT_DIR, "train.pt"))
torch.save(val_data, os.path.join(OUTPUT_DIR, "val.pt"))
torch.save(test_data, os.path.join(OUTPUT_DIR, "test.pt"))

print(f"\n📂 Saved preprocessed datasets in '{OUTPUT_DIR}'")
