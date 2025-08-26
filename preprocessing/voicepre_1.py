import os
import numpy as np
import pandas as pd
import torchaudio
import torch
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ==========================
# Config
# ==========================
CSV_PATH = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev.csv"
AUDIO_DIR = r"C:\Users\Bharth\Downloads\Preprocess\Preprocess\cv-other-dev\cv-other-dev"
OUTPUT_DIR = "processed_voice_regression_v2"
SAMPLE_RATE = 16000
DURATION = 4.0  # seconds
N_MFCC = 40
N_MELS = 64

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================
# Age group → numeric mapping (regression target)
# ==========================
AGE_MAP_REG = {
    "teens": 15,
    "twenties": 25,
    "thirties": 35,
    "fourties": 45,
    "fifties": 55,
    "sixties": 65,
    "seventies": 75,
    "eighties": 85
}

# ==========================
# Audio Preprocessing
# ==========================
def load_and_fix_audio(file_path, sr=SAMPLE_RATE, duration=DURATION):
    try:
        wav, file_sr = torchaudio.load(file_path)
        wav = wav.mean(dim=0, keepdim=True)  # mono

        # Resample if needed
        if file_sr != sr:
            wav = torchaudio.transforms.Resample(orig_freq=file_sr, new_freq=sr)(wav)

        # Pad or trim to fixed length
        target_len = int(sr * duration)
        if wav.shape[1] < target_len:
            wav = torch.nn.functional.pad(wav, (0, target_len - wav.shape[1]))
        else:
            wav = wav[:, :target_len]

        return wav

    except Exception as e:
        print(f"❌ Error loading {file_path}: {e}")
        return None

def extract_features(wav, sr=SAMPLE_RATE):
    # MFCC
    mfcc = torchaudio.transforms.MFCC(sample_rate=sr, n_mfcc=N_MFCC)(wav)
    mfcc = mfcc.mean(dim=2).squeeze().numpy()  # (N_MFCC,)

    # Mel-Spectrogram (log scale)
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=sr, n_mels=N_MELS)(wav)
    mel_db = torchaudio.transforms.AmplitudeToDB()(mel)
    mel_db = mel_db.mean(dim=2).squeeze().numpy()  # (N_MELS,)

    # Combine
    features = np.concatenate([mfcc, mel_db])  # (N_MFCC + N_MELS,)
    return features

# ==========================
# Main Preprocessing
# ==========================
def preprocess():
    df = pd.read_csv(CSV_PATH)
    print(f"✅ Loaded CSV with {len(df)} samples")

    X, y, skipped = [], [], 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing audio"):
        fname = os.path.basename(row["filename"])
        path = os.path.join(AUDIO_DIR, fname)

        if not os.path.exists(path):
            skipped += 1
            continue

        wav = load_and_fix_audio(path)
        if wav is None:
            skipped += 1
            continue

        features = extract_features(wav)
        age_val = AGE_MAP_REG.get(row["age"], None)
        if age_val is None:
            skipped += 1
            continue

        X.append(features)
        y.append(age_val)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    print(f"✅ Feature matrix shape: {X.shape}")
    print(f"✅ Labels shape: {y.shape}")
    print(f"⚠️ Skipped samples: {skipped}")

    # Normalize features
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-6
    X = (X - mean) / std

    # Train/Val/Test split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    np.savez(os.path.join(OUTPUT_DIR, "train.npz"), X=X_train, y=y_train)
    np.savez(os.path.join(OUTPUT_DIR, "val.npz"), X=X_val, y=y_val)
    np.savez(os.path.join(OUTPUT_DIR, "test.npz"), X=X_test, y=y_test)

    # Save preprocessing summary
    with open(os.path.join(OUTPUT_DIR, "preprocess_summary123.txt"), "w") as f:
        f.write("VOICE DATASET PREPROCESSING SUMMARY\n")
        f.write("="*40 + "\n")
        f.write(f"Total samples (after clean): {len(y)}\n")
        f.write(f"Feature dim: {X.shape[1]}\n")
        f.write(f"Train size: {len(y_train)} | Val size: {len(y_val)} | Test size: {len(y_test)}\n")
        f.write(f"Skipped samples: {skipped}\n")

    # Save one example plot
    plt.figure(figsize=(8, 4))
    plt.hist(y, bins=10, edgecolor="black")
    plt.title("Age Distribution After Preprocessing")
    plt.xlabel("Age")
    plt.ylabel("Count")
    plt.savefig(os.path.join(OUTPUT_DIR, "age_distribution.png"))
    plt.close()

    print(f"📂 Saved datasets + summary in {OUTPUT_DIR}")

# ==========================
# Run
# ==========================
if __name__ == "__main__":
    preprocess()
