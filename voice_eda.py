# import os
# import random
# import pandas as pd
# import numpy as np
# import librosa
# import librosa.display
# import matplotlib.pyplot as plt

# # ==========================
# # Paths (update if needed)
# # ==========================
# csv_path = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev.csv"
# audio_dir = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev\cv-other-dev"

# # ==========================
# # Load Metadata
# # ==========================
# df = pd.read_csv(csv_path)
# print("✅ CSV Loaded:")
# print(df.head())
# print("\nInfo:")
# print(df.info())

# # Check for filename column
# if "filename" not in df.columns:
#     # Try to infer filename column
#     possible_cols = [c for c in df.columns if "file" in c.lower() or "path" in c.lower()]
#     if possible_cols:
#         df.rename(columns={possible_cols[0]: "filename"}, inplace=True)
#     else:
#         raise KeyError("❌ Could not find filename column in CSV")

# # ==========================
# # Validate Files
# # ==========================
# df["file_path"] = df["filename"].apply(lambda x: os.path.join(audio_dir, str(x)))
# df["exists"] = df["file_path"].apply(os.path.exists)
# missing = df[~df["exists"]]
# print(f"\n⚠️ Missing files: {len(missing)}")
# if not missing.empty:
#     print(missing.head())
# df = df[df["exists"]]

# # ==========================
# # Age Distribution
# # ==========================
# if "age" in df.columns:
#     plt.figure(figsize=(6,4))
#     df["age"].hist(bins=20, color="skyblue", edgecolor="black")
#     plt.xlabel("Age")
#     plt.ylabel("Count")
#     plt.title("Age Distribution of Speakers")
#     plt.show()
# else:
#     print("⚠️ No 'age' column found in CSV")

# # ==========================
# # Duration Analysis
# # ==========================
# durations = []
# for f in df["file_path"].sample(min(200, len(df))):  # sample subset to save time
#     try:
#         y, sr = librosa.load(f, sr=None)
#         durations.append(len(y) / sr)
#     except Exception as e:
#         print(f"Error loading {f}: {e}")

# df["duration"] = np.nan
# df.loc[df["file_path"].isin(df["file_path"].sample(min(200, len(df)))), "duration"] = durations

# plt.figure(figsize=(6,4))
# pd.Series(durations).hist(bins=20, color="salmon", edgecolor="black")
# plt.xlabel("Duration (seconds)")
# plt.ylabel("Count")
# plt.title("Distribution of Audio Durations")
# plt.show()

# print(f"📊 Avg Duration: {np.mean(durations):.2f}s | Min: {np.min(durations):.2f}s | Max: {np.max(durations):.2f}s")

# # ==========================
# # Waveform + Spectrogram (Random Sample)
# # ==========================
# sample_file = random.choice(df["file_path"].tolist())
# print(f"\n🔊 Sample file: {sample_file}")

# y, sr = librosa.load(sample_file, sr=None)

# plt.figure(figsize=(10, 3))
# librosa.display.waveshow(y, sr=sr)
# plt.title("Waveform")
# plt.show()

# spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, fmax=8000)
# spec_db = librosa.power_to_db(spec, ref=np.max)

# plt.figure(figsize=(10, 4))
# librosa.display.specshow(spec_db, sr=sr, x_axis="time", y_axis="mel", fmax=8000, cmap="magma")
# plt.colorbar(format="%+2.0f dB")
# plt.title("Mel-Spectrogram")
# plt.show()

# print("✅ EDA Completed!")



# import os
# import pandas as pd
# import matplotlib.pyplot as plt
# import librosa
# import librosa.display
# import seaborn as sns
# import numpy as np
# from tqdm import tqdm

# # ==========================
# # Paths
# # ==========================
# csv_path = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev.csv"
# audio_dir = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev\cv-other-dev"

# # ==========================
# # Load CSV
# # ==========================
# df = pd.read_csv(csv_path)
# print("✅ CSV Loaded:")
# print(df.head())
# print("\nInfo:")
# print(df.info())

# # ==========================
# # Fix filename paths
# # ==========================
# df["filename"] = df["filename"].apply(lambda x: os.path.basename(str(x)))
# df["file_path"] = df["filename"].apply(lambda x: os.path.join(audio_dir, x))
# df["exists"] = df["file_path"].apply(os.path.exists)

# missing = df[~df["exists"]]
# print(f"\n⚠️ Missing files after fix: {len(missing)}")
# if not missing.empty:
#     print(missing.head())

# # Keep only existing files
# df = df[df["exists"]].reset_index(drop=True)

# # ==========================
# # Compute Durations
# # ==========================
# durations = []
# print("\n⏳ Computing durations for audio files...")
# for path in tqdm(df["file_path"], total=len(df)):
#     try:
#         y, sr = librosa.load(path, sr=16000)
#         durations.append(librosa.get_duration(y=y, sr=sr))
#     except Exception as e:
#         durations.append(np.nan)
#         print(f"⚠️ Error reading {path}: {e}")

# df["duration"] = durations

# print("\n✅ Duration calculation complete!")
# print(df[["filename", "duration"]].head())

# # ==========================
# # Duration Distribution
# # ==========================
# plt.figure(figsize=(8, 5))
# sns.histplot(df["duration"].dropna(), bins=30, kde=True)
# plt.title("Distribution of Audio Durations")
# plt.xlabel("Duration (seconds)")
# plt.ylabel("Count")
# plt.tight_layout()
# plt.show()

# # ==========================
# # Age Distribution
# # ==========================
# plt.figure(figsize=(8, 5))
# sns.countplot(data=df, x="age", order=df["age"].value_counts().index)
# plt.title("Age Distribution")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# # ==========================
# # Gender Distribution
# # ==========================
# plt.figure(figsize=(6, 4))
# sns.countplot(data=df, x="gender")
# plt.title("Gender Distribution")
# plt.tight_layout()
# plt.show()

# # ==========================
# # Accent Distribution (Top 10)
# # ==========================
# plt.figure(figsize=(10, 5))
# sns.countplot(data=df, y="accent", order=df["accent"].value_counts().index[:10])
# plt.title("Top 10 Accents")
# plt.tight_layout()
# plt.show()

# # ==========================
# # Example Audio Analysis
# # ==========================
# sample_path = df.iloc[0]["file_path"]
# print(f"\n🔊 Example file: {sample_path}")

# y, sr = librosa.load(sample_path, sr=16000)
# duration = librosa.get_duration(y=y, sr=sr)
# print(f"Duration: {duration:.2f} seconds | Sample rate: {sr}")

# # Waveform
# plt.figure(figsize=(12, 4))
# librosa.display.waveshow(y, sr=sr)
# plt.title("Waveform Example")
# plt.tight_layout()
# plt.show()

# # Spectrogram
# plt.figure(figsize=(12, 4))
# spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, fmax=8000)
# librosa.display.specshow(librosa.power_to_db(spec, ref=np.max), sr=sr, x_axis="time", y_axis="mel", fmax=8000)
# plt.colorbar(format="%+2.0f dB")
# plt.title("Mel-Spectrogram Example")
# plt.tight_layout()
# plt.show()


# import os
# import glob
# import pandas as pd
# import librosa
# import librosa.display
# import matplotlib.pyplot as plt
# import seaborn as sns
# import numpy as np
# from tqdm import tqdm
# import random

# # ================================
# # CONFIG
# # ================================
# CSV_PATH = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev.csv"
# AUDIO_DIR = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev"
# OUTPUT_DIR = "eda_outputs"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # ================================
# # LOAD CSV
# # ================================
# df = pd.read_csv(CSV_PATH)
# print("✅ CSV Loaded:")
# print(df.head(), "\n")
# print("Info:")
# print(df.info(), "\n")

# # ================================
# # FIX PATHS
# # ================================
# df["filename"] = df["filename"].apply(lambda x: os.path.basename(x))
# df["filepath"] = df["filename"].apply(lambda x: os.path.join(AUDIO_DIR, x))
# df["exists"] = df["filepath"].apply(os.path.exists)

# missing = df[~df["exists"]]
# print(f"⚠️ Missing files after fix: {len(missing)}")

# # ================================
# # COMPUTE DURATIONS
# # ================================
# if "duration" not in df.columns or df["duration"].isnull().all():
#     print("\n⏳ Computing durations for audio files...")
#     durations = []
#     for fp in tqdm(df["filepath"], total=len(df)):
#         try:
#             y, sr = librosa.load(fp, sr=None)
#             durations.append(len(y) / sr)
#         except Exception as e:
#             durations.append(np.nan)
#     df["duration"] = durations

# print("\n✅ Duration calculation complete!")
# print(df[["filename", "duration"]].head())

# # ================================
# # SAVE CLEANED CSV
# # ================================
# clean_csv_path = os.path.join(OUTPUT_DIR, "voice_cleaned.csv")
# df.to_csv(clean_csv_path, index=False)
# print(f"📂 Cleaned CSV saved at: {clean_csv_path}")

# # ================================
# # PLOTS
# # ================================

# # Histogram of durations
# plt.figure(figsize=(8,5))
# sns.histplot(df["duration"].dropna(), bins=30, kde=True)
# plt.title("Audio Duration Distribution")
# plt.xlabel("Duration (seconds)")
# plt.ylabel("Count")
# plt.savefig(os.path.join(OUTPUT_DIR, "duration_distribution.png"))
# plt.close()

# # Age distribution
# plt.figure(figsize=(8,5))
# sns.countplot(y="age", data=df, order=df["age"].value_counts().index)
# plt.title("Age Distribution")
# plt.savefig(os.path.join(OUTPUT_DIR, "age_distribution.png"))
# plt.close()

# # Gender distribution
# plt.figure(figsize=(6,4))
# sns.countplot(x="gender", data=df)
# plt.title("Gender Distribution")
# plt.savefig(os.path.join(OUTPUT_DIR, "gender_distribution.png"))
# plt.close()

# # Accent distribution (top 15)
# plt.figure(figsize=(10,5))
# sns.countplot(y="accent", data=df, order=df["accent"].value_counts().head(15).index)
# plt.title("Accent Distribution (Top 15)")
# plt.savefig(os.path.join(OUTPUT_DIR, "accent_distribution.png"))
# plt.close()

# # Example waveform + spectrogram
# sample_row = df.sample(1).iloc[0]
# y, sr = librosa.load(sample_row["filepath"], sr=None)

# plt.figure(figsize=(10,4))
# librosa.display.waveshow(y, sr=sr)
# plt.title(f"Waveform: {sample_row['filename']}")
# plt.savefig(os.path.join(OUTPUT_DIR, "example_waveform.png"))
# plt.close()

# plt.figure(figsize=(10,4))
# D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
# librosa.display.specshow(D, sr=sr, x_axis="time", y_axis="log")
# plt.colorbar(format="%+2.0f dB")
# plt.title(f"Spectrogram: {sample_row['filename']}")
# plt.savefig(os.path.join(OUTPUT_DIR, "example_spectrogram.png"))
# plt.close()

# print("📊 All plots saved in:", OUTPUT_DIR)

# # ================================
# # SUMMARY REPORT
# # ================================
# with open(os.path.join(OUTPUT_DIR, "eda_summary.txt"), "w") as f:
#     f.write("VOICE DATASET EDA SUMMARY\n")
#     f.write("="*40 + "\n\n")
#     f.write(f"Total samples: {len(df)}\n")
#     f.write(f"Missing files: {len(missing)}\n")
#     f.write(f"Avg duration: {df['duration'].mean():.2f} sec\n")
#     f.write(f"Min duration: {df['duration'].min():.2f} sec\n")
#     f.write(f"Max duration: {df['duration'].max():.2f} sec\n\n")
#     f.write("Age distribution:\n")
#     f.write(str(df["age"].value_counts()) + "\n\n")
#     f.write("Gender distribution:\n")
#     f.write(str(df["gender"].value_counts()) + "\n\n")
#     f.write("Accent distribution (top 10):\n")
#     f.write(str(df["accent"].value_counts().head(10)) + "\n")

# print("📝 Summary report saved as eda_summary.txt")


# import os
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# import numpy as np
# from tqdm import tqdm
# from pydub import AudioSegment
# import random

# # ================================
# # CONFIG
# # ================================
# CSV_PATH = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev.csv"
# AUDIO_DIR = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev"
# OUTPUT_DIR = "eda_outputs"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# # ================================
# # LOAD CSV
# # ================================
# df = pd.read_csv(CSV_PATH)
# print("✅ CSV Loaded:")
# print(df.head(), "\n")
# print("Info:")
# print(df.info(), "\n")

# # ================================
# # FIX PATHS
# # ================================
# df["filename"] = df["filename"].apply(lambda x: os.path.basename(x))
# df["filepath"] = df["filename"].apply(lambda x: os.path.join(AUDIO_DIR, x))
# df["exists"] = df["filepath"].apply(os.path.exists)

# missing = df[~df["exists"]]
# print(f"⚠️ Missing files after fix: {len(missing)}")

# # ================================
# # COMPUTE DURATIONS (pydub + ffmpeg)
# # ================================
# if "duration" not in df.columns or df["duration"].isnull().all():
#     print("\n⏳ Computing durations for audio files...")
#     durations = []
#     for fp in tqdm(df["filepath"], total=len(df)):
#         if not os.path.exists(fp):
#             durations.append(np.nan)
#             continue
#         try:
#             audio = AudioSegment.from_file(fp)  # works for MP3
#             durations.append(len(audio) / 1000.0)  # ms → sec
#         except Exception as e:
#             durations.append(np.nan)
#     df["duration"] = durations

# print("\n✅ Duration calculation complete!")
# print(df[["filename", "duration"]].head())

# # ================================
# # SAVE CLEANED CSV
# # ================================
# clean_csv_path = os.path.join(OUTPUT_DIR, "voice_cleaned.csv")
# df.to_csv(clean_csv_path, index=False)
# print(f"📂 Cleaned CSV saved at: {clean_csv_path}")

# # ================================
# # PLOTS
# # ================================

# # Histogram of durations
# plt.figure(figsize=(8,5))
# sns.histplot(df["duration"].dropna(), bins=30, kde=True)
# plt.title("Audio Duration Distribution")
# plt.xlabel("Duration (seconds)")
# plt.ylabel("Count")
# plt.savefig(os.path.join(OUTPUT_DIR, "duration_distribution.png"))
# plt.close()

# # Age distribution
# plt.figure(figsize=(8,5))
# sns.countplot(y="age", data=df, order=df["age"].value_counts().index)
# plt.title("Age Distribution")
# plt.savefig(os.path.join(OUTPUT_DIR, "age_distribution.png"))
# plt.close()

# # Gender distribution
# plt.figure(figsize=(6,4))
# sns.countplot(x="gender", data=df)
# plt.title("Gender Distribution")
# plt.savefig(os.path.join(OUTPUT_DIR, "gender_distribution.png"))
# plt.close()

# # Accent distribution (top 15)
# plt.figure(figsize=(10,5))
# sns.countplot(y="accent", data=df, order=df["accent"].value_counts().head(15).index)
# plt.title("Accent Distribution (Top 15)")
# plt.savefig(os.path.join(OUTPUT_DIR, "accent_distribution.png"))
# plt.close()

# # ================================
# # SUMMARY REPORT
# # ================================
# with open(os.path.join(OUTPUT_DIR, "eda_summary.txt"), "w") as f:
#     f.write("VOICE DATASET EDA SUMMARY\n")
#     f.write("="*40 + "\n\n")
#     f.write(f"Total samples: {len(df)}\n")
#     f.write(f"Missing files: {len(missing)}\n")
#     f.write(f"Avg duration: {df['duration'].mean():.2f} sec\n")
#     f.write(f"Min duration: {df['duration'].min():.2f} sec\n")
#     f.write(f"Max duration: {df['duration'].max():.2f} sec\n\n")
#     f.write("Age distribution:\n")
#     f.write(str(df["age"].value_counts()) + "\n\n")
#     f.write("Gender distribution:\n")
#     f.write(str(df["gender"].value_counts()) + "\n\n")
#     f.write("Accent distribution (top 10):\n")
#     f.write(str(df["accent"].value_counts().head(10)) + "\n")

# print("📝 Summary report saved as eda_summary.txt")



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
