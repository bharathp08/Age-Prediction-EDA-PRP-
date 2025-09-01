
import os
import pandas as pd
import librosa
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ================================
# Config
# ================================
CSV_PATH = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev.csv"
AUDIO_DIR = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev"
OUTPUT_DIR = "eda_outputs_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================================
# Load CSV
# ================================
df = pd.read_csv(CSV_PATH)
print("✅ CSV Loaded:")
print(df.head(), "\n")
print("Info:")
print(df.info())

# ================================
# Normalize filenames
# ================================
# strip prefix `cv-other-dev/` if present
df["filename"] = df["filename"].apply(lambda x: os.path.basename(x))

# Build full paths by searching recursively
file_map = {}
for root, _, files in os.walk(AUDIO_DIR):
    for f in files:
        file_map[f] = os.path.join(root, f)

df["filepath"] = df["filename"].map(file_map)
df["exists"] = df["filepath"].notnull()

missing_count = df["exists"].value_counts().get(False, 0)
print(f"\n⚠️ Missing files after recursive search: {missing_count}\n")

# ================================
# Compute durations
# ================================
durations = []
print("⏳ Computing durations for audio files...")
for fp in tqdm(df["filepath"].dropna(), total=len(df)):
    try:
        y, sr = librosa.load(fp, sr=None)
        durations.append(len(y) / sr)
    except Exception:
        durations.append(None)

df["duration"] = durations
print("\n✅ Duration calculation complete!")
print(df[["filename", "duration"]].head())

# ================================
# Save cleaned CSV
# ================================
cleaned_csv = os.path.join(OUTPUT_DIR, "voice_cleaned.csv")
df.to_csv(cleaned_csv, index=False)
print(f"📂 Cleaned CSV saved at: {cleaned_csv}")

# ================================
# Plots
# ================================
sns.set(style="whitegrid")

# Duration histogram
plt.figure(figsize=(8, 5))
sns.histplot(df["duration"].dropna(), bins=30, kde=True)
plt.title("Distribution of Audio Durations")
plt.xlabel("Duration (seconds)")
plt.ylabel("Count")
plt.savefig(os.path.join(OUTPUT_DIR, "duration_histogram.png"))
plt.close()

# Age distribution
plt.figure(figsize=(8, 5))
df["age"].value_counts().plot(kind="bar")
plt.title("Age Distribution")
plt.ylabel("Count")
plt.savefig(os.path.join(OUTPUT_DIR, "age_distribution.png"))
plt.close()

# Gender distribution
plt.figure(figsize=(8, 5))
df["gender"].value_counts().plot(kind="bar")
plt.title("Gender Distribution")
plt.ylabel("Count")
plt.savefig(os.path.join(OUTPUT_DIR, "gender_distribution.png"))
plt.close()

# Accent distribution
plt.figure(figsize=(10, 5))
df["accent"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Accent Distribution")
plt.ylabel("Count")
plt.savefig(os.path.join(OUTPUT_DIR, "accent_distribution.png"))
plt.close()

print("📊 All plots saved in:", OUTPUT_DIR)

# ================================
# Summary Report
# ================================
summary = []
summary.append("VOICE DATASET EDA SUMMARY\n" + "="*40 + "\n")
summary.append(f"Total samples: {len(df)}\n")
summary.append(f"Missing files: {missing_count}\n")
summary.append(f"Avg duration: {df['duration'].mean():.2f} sec\n")
summary.append(f"Min duration: {df['duration'].min():.2f} sec\n")
summary.append(f"Max duration: {df['duration'].max():.2f} sec\n\n")
summary.append("Age distribution:\n")
summary.append(str(df["age"].value_counts()) + "\n\n")
summary.append("Gender distribution:\n")
summary.append(str(df["gender"].value_counts()) + "\n\n")
summary.append("Accent distribution (top 10):\n")
summary.append(str(df["accent"].value_counts().head(10)) + "\n")

summary_path = os.path.join(OUTPUT_DIR, "eda_summary.txt")
with open(summary_path, "w") as f:
    f.write("\n".join(summary))

print(f"📝 Summary report saved as {summary_path}")
