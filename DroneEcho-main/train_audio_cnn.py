"""
train_audio_cnn.py
------------------
Trains the drone-vs-ambient audio CNN on data/processed/dataset.npz.

Handles the class imbalance (drone is the rare class) with weighted loss and
a stratified train/val split, and reports drone-class precision/recall — not
just accuracy — so a lazy "everything is ambient" model can't fool us.

Runs the SAME on your laptop (RTX 3050) and on Kaggle/Colab. It auto-detects
the GPU and finds dataset.npz in the local folder or the Kaggle input mount.

RUN (laptop):
  pip install torch scikit-learn
  python train_audio_cnn.py                 # full run
  python train_audio_cnn.py --epochs 2      # quick smoke test first!

RUN (Kaggle): upload this repo or paste into a notebook, then just run it.
"""

import argparse
import os
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


# ----------------------------------------------------------------------
# Model: the DroneAudioCNN (mel-spectrogram -> class)
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# Data loading (works locally and on Kaggle)
# ----------------------------------------------------------------------
def find_dataset():
    candidates = [
        "data/processed/dataset.npz",                       # local
        "/kaggle/working/dataset.npz",                      # kaggle working
        "/kaggle/input/processed/dataset.npz",             # kaggle dataset
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(
        "dataset.npz not found. Run data/preprocess.py first, or upload it.")


def load_data(path, batch_size, seed=42):
    d = np.load(path, allow_pickle=True)
    X, y, classes = d["X"], d["y"], list(d["classes"])
    print(f"Loaded {X.shape[0]} samples, classes={classes}")

    # stratified split keeps the same drone:ambient ratio in train and val
    Xtr, Xva, ytr, yva = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)

    Xtr = torch.tensor(Xtr, dtype=torch.float32)
    Xva = torch.tensor(Xva, dtype=torch.float32)
    ytr = torch.tensor(ytr, dtype=torch.long)
    yva = torch.tensor(yva, dtype=torch.long)

    # oversample the rare class during training via a weighted sampler
    class_counts = np.bincount(ytr.numpy())
    weights = 1.0 / class_counts
    sample_weights = weights[ytr.numpy()]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights),
                                    replacement=True)

    train_dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size,
                          sampler=sampler)
    val_dl = DataLoader(TensorDataset(Xva, yva), batch_size=batch_size)

    # class weights for the loss (extra penalty for missing the rare class)
    cls_w = torch.tensor(weights / weights.sum() * len(class_counts),
                         dtype=torch.float32)
    return train_dl, val_dl, classes, cls_w


# ----------------------------------------------------------------------
# Train / evaluate
# ----------------------------------------------------------------------
def evaluate(model, val_dl, device, classes):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in val_dl:
            out = model(xb.to(device))
            preds += out.argmax(1).cpu().tolist()
            trues += yb.tolist()
    print("\n" + classification_report(trues, preds, target_names=classes,
                                       zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(trues, preds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="models/audio_cnn.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    train_dl, val_dl, classes, cls_w = load_data(
        find_dataset(), args.batch_size)

    model = DroneAudioCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=cls_w.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    for epoch in range(args.epochs):
        model.train()
        total, correct, running = 0, 0, 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            total += xb.size(0)
        scheduler.step()
        print(f"Epoch {epoch+1:2d}/{args.epochs}  "
              f"loss={running/total:.4f}  train_acc={correct/total:.3f}")

    evaluate(model, val_dl, device, classes)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": classes}, args.out)
    print(f"\nSaved model -> {args.out}")


if __name__ == "__main__":
    main()
