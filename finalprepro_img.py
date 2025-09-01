
import os
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from tqdm import tqdm
from collections import Counter

# ===================== CONFIG =====================
DATASET_DIR = r"D:\Age Prediction\Dataset\20-50\20-50"
OUTPUT_DIR = "processed_image_regression_224" 
IMG_SIZE = 224
BATCH_SIZE = 32  # smaller batch to reduce memory spikes
VAL_SPLIT = 0.1
SEED = 42

torch.manual_seed(SEED)

# ===================== TRANSFORMS =====================
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),  # upscale to 224x224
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
def dataset_to_batches(dataset, name):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    label_list = []

    if hasattr(dataset, "dataset"):
        classes = dataset.dataset.classes
    else:
        classes = dataset.classes

    out_dir = os.path.join(OUTPUT_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    for i, (imgs, labels) in enumerate(tqdm(loader, desc=f"Processing {name}")):
        ages = torch.tensor([class_to_age[classes[l]] for l in labels], dtype=torch.float32)

        # Save each batch individually
        batch_file = os.path.join(out_dir, f"{name}_batch_{i:05d}.pt")
        torch.save({"X": imgs, "y": ages}, batch_file)

        label_list.extend(ages.tolist())

    print(f"✅ {name} saved → {i+1} batch files in '{out_dir}'")

    # Show age distribution
    counts = Counter(label_list)
    print(f"📊 {name} Age Distribution:")
    for age in sorted(counts.keys()):
        print(f"   Age {age}: {counts[age]} samples")

# ===================== PROCESS =====================
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("⚙️ Converting datasets to batches and saving...")
dataset_to_batches(train_dataset, "Train")
dataset_to_batches(val_dataset, "Val")
dataset_to_batches(test_dataset, "Test")

print(f"\n📂 Finished preprocessing → All batches saved inside '{OUTPUT_DIR}'")
