"""
test_model.py
-------------
Tests the trained audio_cnn.pt on COMPLETELY UNSEEN data from a separate
dataset (data/test_data/) that was never part of training or validation.

This is the honest overfitting check:
  - If accuracy stays high  → model genuinely learned, not memorised
  - If accuracy drops a lot → model overfit to training data

RUN:
  python test_model.py
"""

import os
import glob
import numpy as np
import torch
import torch.nn as nn
import librosa
import scipy.signal as ss
from sklearn.metrics import classification_report, confusion_matrix

# ── model ────────────────────────────────────────────────────────────────────
class DroneAudioCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.features(x))

# Labels come from filename prefix (DRONE_001.wav → drone)

SR         = 22050
TARGET_LEN = SR * 3   # 3 seconds — same as training

def audio_to_melspec(audio):
    """Convert a numpy audio array to mel-spectrogram."""
    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        audio = audio[:TARGET_LEN]
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))
    mel    = librosa.feature.melspectrogram(y=audio, sr=SR, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.min()) / (np.ptp(mel_db) + 1e-8)
    return mel_db.astype(np.float32)

def predict_file(model, classes, path):
    """
    For long files (>3s): split into 3s windows, predict each, majority vote.
    This handles 10s test clips properly instead of just taking the first 3s.
    """
    audio, _ = librosa.load(path, sr=SR, mono=True)
    step   = TARGET_LEN          # non-overlapping 3s windows
    windows = []
    for start in range(0, max(len(audio), TARGET_LEN), step):
        chunk = audio[start:start + TARGET_LEN]
        if len(chunk) < TARGET_LEN // 2:   # skip tiny tail
            break
        windows.append(chunk)

    votes = []
    for chunk in windows:
        mel = audio_to_melspec(chunk)
        x   = torch.tensor(mel[None, None], dtype=torch.float32)
        with torch.no_grad():
            pred = model(x).argmax(1).item()
        votes.append(classes[pred])

    # majority vote across all windows
    from collections import Counter
    return Counter(votes).most_common(1)[0][0]

def load_model(path="models/audio_cnn.pt"):
    d      = torch.load(path, map_location="cpu", weights_only=False)
    classes = [str(c) for c in d["classes"]]
    model  = DroneAudioCNN(num_classes=len(classes))
    model.load_state_dict(d["state_dict"])
    model.eval()
    return model, classes

def find_test_files(test_dir="data/test_data"):
    """
    Labels come from the filename prefix (e.g. DRONE_001.wav → drone)
    since this dataset doesn't use subfolders for classes.
    """
    # filename prefix → our label
    NAME_TO_LABEL = {
        "drone":      "drone",
        "background": "ambient",
        "helicopter": "ambient",   # flying but not a drone
        "aeroplane":  "ambient",
        "bird":       "ambient",
    }
    files, labels = [], []
    exts = ("*.wav", "*.mp3", "*.ogg", "*.flac")
    for ext in exts:
        for path in glob.glob(os.path.join(test_dir, "**", ext), recursive=True):
            prefix = os.path.basename(path).split("_")[0].lower()
            label  = NAME_TO_LABEL.get(prefix)
            if label:
                files.append(path)
                labels.append(label)
    return files, labels

def main():
    print("=" * 60)
    print("  DroneEcho — Unseen Data Overfitting Test")
    print("=" * 60)

    model, classes = load_model()
    print(f"\nModel classes : {classes}")

    files, true_labels = find_test_files()
    if not files:
        print("No test files found in data/test_data/")
        return

    from collections import Counter
    label_counts = Counter(true_labels)
    print(f"Test files    : {len(files)} total")
    print(f"Label counts  : {dict(label_counts)}\n")

    # run inference
    preds, trues = [], []
    skipped = 0
    for i, (path, true_label) in enumerate(zip(files, true_labels)):
        try:
            pred = predict_file(model, classes, path)
            preds.append(pred)
            trues.append(true_label)
        except Exception as e:
            skipped += 1
        if (i + 1) % 20 == 0:
            print(f"  processed {i+1}/{len(files)}...")

    print(f"\nProcessed: {len(preds)} files  |  Skipped: {skipped}")
    print("\n── Classification Report (UNSEEN DATA) ──────────────────")
    print(classification_report(trues, preds, zero_division=0))
    print("── Confusion Matrix ──────────────────────────────────────")
    print("  (rows = true label, cols = predicted label)")
    labels_order = sorted(set(trues))
    print(f"  Labels: {labels_order}")
    print(confusion_matrix(trues, preds, labels=labels_order))

    # simple verdict
    from sklearn.metrics import f1_score
    f1 = f1_score(trues, preds, pos_label="drone", average="binary")
    print(f"\n── Verdict ───────────────────────────────────────────────")
    print(f"  Drone F1 on unseen data: {f1:.3f}")
    if f1 >= 0.90:
        print("  ✅ GOOD — model generalises well, no serious overfitting")
    elif f1 >= 0.75:
        print("  ⚠️  MODERATE — some drop vs training, acceptable")
    else:
        print("  ❌ POOR — significant drop, model likely overfit")
    print("=" * 60)

if __name__ == "__main__":
    main()
