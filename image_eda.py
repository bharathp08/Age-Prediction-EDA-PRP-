# image_eda.py — Top 1% quality EDA for regression (ages as folder names)
import os
import cv2
import math
import json
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_context("talk")

# ==============================
# CONFIG
# ==============================
DATA_DIR = r"D:\Age Prediction\Dataset\20-50\20-50"   # contains train/ and test/
OUTPUT_DIR = "eda_outputs_images_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)

# How many images to sample for per-channel histograms (to keep it fast)
HIST_SAMPLE_MAX = 2000

# Age “buckets” to show montage grids (you can edit)
MONTAGE_AGES = [20, 25, 30, 35, 40, 45, 50]
MONTAGE_ROWS, MONTAGE_COLS = 4, 4  # 16 images per grid


# ==============================
# Helpers
# ==============================
def save_plot(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(fig)

def safe_imread_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR or None
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def image_colorfulness(img_rgb):
    # Hasler–Süsstrunk colorfulness metric
    # Split channels
    (R, G, B) = cv2.split(img_rgb.astype(np.float32))
    rg = np.abs(R - G)
    yb = np.abs(0.5 * (R + G) - B)
    std_rg, mean_rg = np.std(rg), np.mean(rg)
    std_yb, mean_yb = np.std(yb), np.mean(yb)
    return np.sqrt(std_rg**2 + std_yb**2) + (0.3 * np.sqrt(mean_rg**2 + mean_yb**2))

def image_brightness(img_rgb):
    # Perceived brightness from Y in YUV
    yuv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YUV)
    return float(np.mean(yuv[..., 0]))

def laplacian_variance(img_rgb):
    # Focus/blur measure (higher = sharper)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def is_grayscale(img_rgb, tol=1e-6):
    # True if channels are (near) equal
    r, g, b = img_rgb[...,0], img_rgb[...,1], img_rgb[...,2]
    return bool(np.allclose(r, g, atol=tol) and np.allclose(r, b, atol=tol))

def montage_grid(image_paths, grid_rows=MONTAGE_ROWS, grid_cols=MONTAGE_COLS, size=(128, 128)):
    cells = []
    for p in image_paths[: grid_rows * grid_cols]:
        img = safe_imread_rgb(p)
        if img is None:
            continue
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        cells.append(img)
    if not cells:
        return None
    # pad if not enough images
    while len(cells) < grid_rows * grid_cols:
        cells.append(np.zeros_like(cells[0]))
    rows = []
    for r in range(grid_rows):
        row = np.hstack(cells[r * grid_cols:(r + 1) * grid_cols])
        rows.append(row)
    grid = np.vstack(rows)
    return grid

def save_montage(grid, name):
    if grid is None:
        return
    path = os.path.join(OUTPUT_DIR, name)
    cv2.imwrite(path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


# ==============================
# 1) Scan dataset → metadata
# ==============================
def scan_dataset(root_dir):
    records = []
    for split in ["train", "test"]:
        split_dir = os.path.join(root_dir, split)
        if not os.path.isdir(split_dir):
            continue
        for age_folder in os.listdir(split_dir):
            folder_path = os.path.join(split_dir, age_folder)
            if not os.path.isdir(folder_path):
                continue
            try:
                age = int(age_folder)
            except:
                # Skip non-numeric folders
                continue
            for ext in ("*.jpg","*.jpeg","*.png","*.bmp","*.webp"):
                for img_path in glob.glob(os.path.join(folder_path, ext)):
                    records.append({"split": split, "age": age, "filepath": img_path})
    return pd.DataFrame(records)

print("📂 Scanning dataset...")
df = scan_dataset(DATA_DIR)
print(f"✅ Found {len(df)} images")
if df.empty:
    raise SystemExit("No images found. Check DATA_DIR structure.")

# Basic file stats
def quick_file_stats(path):
    try:
        size_kb = os.path.getsize(path) / 1024
        return size_kb
    except:
        return np.nan

df["file_size_kb"] = df["filepath"].apply(quick_file_stats)

# Extract image-level stats (width/height, aspect, valid, is_gray, blur, colorfulness, brightness)
widths, heights, aspects, valids = [], [], [], []
is_gray_list, blur_scores, colorfulness_list, brightness_list = [], [], [], []

print("🔎 Reading images to compute stats (streaming)...")
for fp in tqdm(df["filepath"].tolist(), total=len(df)):
    img = safe_imread_rgb(fp)
    if img is None:
        widths.append(np.nan); heights.append(np.nan); aspects.append(np.nan); valids.append(False)
        is_gray_list.append(np.nan); blur_scores.append(np.nan); colorfulness_list.append(np.nan); brightness_list.append(np.nan)
        continue
    h, w = img.shape[:2]
    widths.append(w); heights.append(h); aspects.append(w / h if h != 0 else np.nan); valids.append(True)
    is_gray_list.append(is_grayscale(img))
    blur_scores.append(laplacian_variance(img))
    colorfulness_list.append(image_colorfulness(img))
    brightness_list.append(image_brightness(img))

df["width"] = widths
df["height"] = heights
df["aspect_ratio"] = aspects
df["valid"] = valids
df["is_gray"] = is_gray_list
df["blur_var"] = blur_scores
df["colorfulness"] = colorfulness_list
df["brightness"] = brightness_list

# Save metadata CSV early
meta_csv = os.path.join(OUTPUT_DIR, "image_metadata.csv")
df.to_csv(meta_csv, index=False)

# ==============================
# 2) Global RGB mean/std (streaming)
# ==============================
print("🧮 Computing global RGB mean/std (streaming)...")
sum_c = np.zeros(3, dtype=np.float64)
sum_sq_c = np.zeros(3, dtype=np.float64)
num_pixels = 0

for fp, v in tqdm(zip(df["filepath"], df["valid"]), total=len(df)):
    if not v:
        continue
    img = safe_imread_rgb(fp)
    if img is None:
        continue
    # use uint8 → float32
    x = img.astype(np.float32) / 255.0
    h, w, _ = x.shape
    n = h * w
    num_pixels += n
    sum_c += x.reshape(-1, 3).sum(axis=0)
    sum_sq_c += (x.reshape(-1, 3) ** 2).sum(axis=0)

rgb_mean = (sum_c / num_pixels).tolist() if num_pixels > 0 else [np.nan]*3
rgb_var = (sum_sq_c / num_pixels) - (sum_c / num_pixels) ** 2 if num_pixels > 0 else np.array([np.nan]*3)
rgb_std = np.sqrt(np.clip(rgb_var, 0, None)).tolist()

with open(os.path.join(OUTPUT_DIR, "global_rgb_stats.json"), "w") as f:
    json.dump({"mean_rgb": rgb_mean, "std_rgb": rgb_std, "num_pixels": int(num_pixels)}, f, indent=2)

# ==============================
# 3) Plots
# ==============================
# Age distribution (train vs test)
fig, ax = plt.subplots(figsize=(11,6))
bins = range(int(df["age"].min()), int(df["age"].max())+2)
sns.histplot(data=df, x="age", hue="split", multiple="dodge", shrink=0.8, bins=bins, ax=ax)
ax.set_title("Age Distribution (Train vs Test)")
ax.set_xlabel("Age"); ax.set_ylabel("Count")
save_plot(fig, "age_distribution.png")

# Resolution scatter
fig, ax = plt.subplots(figsize=(8,6))
sns.scatterplot(data=df[df["valid"]], x="width", y="height", hue="split", s=20, alpha=0.5, ax=ax)
ax.set_title("Image Resolution Distribution"); ax.set_xlabel("Width"); ax.set_ylabel("Height")
save_plot(fig, "resolution_distribution.png")

# Aspect ratio histogram
fig, ax = plt.subplots(figsize=(8,6))
sns.histplot(df.loc[df["valid"], "aspect_ratio"], bins=30, ax=ax)
ax.set_title("Aspect Ratio Distribution")
save_plot(fig, "aspect_ratio_distribution.png")

# File size distribution
fig, ax = plt.subplots(figsize=(8,6))
sns.histplot(df["file_size_kb"].dropna(), bins=40, ax=ax)
ax.set_title("File Size Distribution (KB)")
save_plot(fig, "file_size_distribution.png")

# Blur distribution
fig, ax = plt.subplots(figsize=(8,6))
sns.kdeplot(df.loc[df["valid"], "blur_var"].dropna(), ax=ax)
ax.set_title("Focus/Blur (Laplacian variance) Distribution")
save_plot(fig, "blur_variance_distribution.png")

# Colorfulness distribution
fig, ax = plt.subplots(figsize=(8,6))
sns.kdeplot(df.loc[df["valid"], "colorfulness"].dropna(), ax=ax)
ax.set_title("Colorfulness Distribution")
save_plot(fig, "colorfulness_distribution.png")

# Brightness distribution
fig, ax = plt.subplots(figsize=(8,6))
sns.kdeplot(df.loc[df["valid"], "brightness"].dropna(), ax=ax)
ax.set_title("Brightness (Y channel) Distribution")
save_plot(fig, "brightness_distribution.png")

# Per-channel histograms (sampled)
valid_paths = df.loc[df["valid"], "filepath"].tolist()
if len(valid_paths) > HIST_SAMPLE_MAX:
    valid_paths = list(np.random.choice(valid_paths, size=HIST_SAMPLE_MAX, replace=False))

r_vals, g_vals, b_vals = [], [], []
for fp in tqdm(valid_paths, desc="Sampling for channel histograms"):
    img = safe_imread_rgb(fp)
    if img is None: 
        continue
    r, g, b = img[...,0], img[...,1], img[...,2]
    r_vals.append(r.reshape(-1)); g_vals.append(g.reshape(-1)); b_vals.append(b.reshape(-1))

if r_vals:
    r_all = np.concatenate(r_vals).astype(np.float32) / 255.0
    g_all = np.concatenate(g_vals).astype(np.float32) / 255.0
    b_all = np.concatenate(b_vals).astype(np.float32) / 255.0

    fig, ax = plt.subplots(figsize=(9,6))
    sns.kdeplot(r_all, ax=ax, label="R")
    sns.kdeplot(g_all, ax=ax, label="G")
    sns.kdeplot(b_all, ax=ax, label="B")
    ax.legend(); ax.set_title("Channel Intensity Distributions (Sampled, normalized)")
    ax.set_xlabel("Normalized intensity"); ax.set_ylabel("Density")
    save_plot(fig, "channel_intensity_kde.png")

# ==============================
# 4) Montages
# ==============================
# Random sample montage for each split
for split in ["train", "test"]:
    paths = df[(df["split"]==split) & (df["valid"])]["filepath"].tolist()
    paths = list(np.random.choice(paths, size=min(len(paths), MONTAGE_ROWS*MONTAGE_COLS), replace=False)) if paths else []
    grid = montage_grid(paths)
    save_montage(grid, f"montage_random_{split}.jpg")

# Age bucket montages (train only)
for age in MONTAGE_AGES:
    paths = df[(df["split"]=="train") & (df["age"]==age) & (df["valid"])]["filepath"].tolist()
    if not paths:
        continue
    grid = montage_grid(paths)
    save_montage(grid, f"montage_age_{age}_train.jpg")

# ==============================
# 5) Summary report
# ==============================
summary_lines = []
summary_lines.append("IMAGE DATASET EDA SUMMARY (v2)")
summary_lines.append("="*50)
summary_lines.append(f"Root: {DATA_DIR}")
summary_lines.append(f"Total images: {len(df)}")
summary_lines.append(f"Valid images: {df['valid'].sum()}  |  Invalid images: {(~df['valid']).sum()}")
summary_lines.append(f"Train: {len(df[df['split']=='train'])} | Test: {len(df[df['split']=='test'])}")
summary_lines.append("")
summary_lines.append(f"Resolution (W,H): "
                     f"min=({int(df['width'].min())}, {int(df['height'].min())}), "
                     f"max=({int(df['width'].max())}, {int(df['height'].max())}), "
                     f"mean=({df['width'].mean():.1f}, {df['height'].mean():.1f})")
summary_lines.append(f"Aspect ratio mean: {df['aspect_ratio'].mean():.3f} (std {df['aspect_ratio'].std():.3f})")
summary_lines.append(f"File size KB: min={df['file_size_kb'].min():.1f}, "
                     f"max={df['file_size_kb'].max():.1f}, "
                     f"mean={df['file_size_kb'].mean():.1f}")
summary_lines.append("")
summary_lines.append(f"Global RGB mean (0..1): {np.round(rgb_mean, 4).tolist()}")
summary_lines.append(f"Global RGB std  (0..1): {np.round(rgb_std, 4).tolist()}")
summary_lines.append("")
summary_lines.append(f"Brightness (Y) mean: {df['brightness'].mean():.2f}  |  std: {df['brightness'].std():.2f}")
summary_lines.append(f"Blur variance mean: {df['blur_var'].mean():.2f}  |  std: {df['blur_var'].std():.2f}")
summary_lines.append(f"Colorfulness mean: {df['colorfulness'].mean():.2f}  |  std: {df['colorfulness'].std():.2f}")
summary_lines.append("")
summary_lines.append("Age counts (train):")
summary_lines.append(df[df["split"]=="train"]["age"].value_counts().sort_index().to_string())
summary_lines.append("")
summary_lines.append("Age counts (test):")
summary_lines.append(df[df["split"]=="test"]["age"].value_counts().sort_index().to_string())

with open(os.path.join(OUTPUT_DIR, "eda_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines))

# Also dump a compact JSON with key stats
key_stats = {
    "total_images": int(len(df)),
    "valid_images": int(df["valid"].sum()),
    "train_images": int((df["split"]=="train").sum()),
    "test_images": int((df["split"]=="test").sum()),
    "width_min": int(np.nanmin(df["width"])),
    "width_max": int(np.nanmax(df["width"])),
    "height_min": int(np.nanmin(df["height"])),
    "height_max": int(np.nanmax(df["height"])),
    "width_mean": float(np.nanmean(df["width"])),
    "height_mean": float(np.nanmean(df["height"])),
    "aspect_ratio_mean": float(np.nanmean(df["aspect_ratio"])),
    "file_size_kb_mean": float(np.nanmean(df["file_size_kb"])),
    "global_rgb_mean": rgb_mean,
    "global_rgb_std": rgb_std,
}
with open(os.path.join(OUTPUT_DIR, "eda_key_stats.json"), "w") as f:
    json.dump(key_stats, f, indent=2)

print("\n✅ EDA complete.")
print(f"🗂  Metadata CSV: {meta_csv}")
print(f"📊 Plots, montages, reports saved in: {OUTPUT_DIR}")
