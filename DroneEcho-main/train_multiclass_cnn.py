"""
train_multiclass_cnn.py
-----------------------
Trains the 5-class audio classifier:
  ambient / animal / drone / person / vehicle

Same CNN architecture as before — just 5 output classes instead of 2.

RUN (laptop smoke test):
  python train_multiclass_cnn.py --epochs 2

RUN (Kaggle — full):
  python train_multiclass_cnn.py --epochs 50
"""

import argparse, os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix


class MultiClassAudioCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def find_dataset(explicit=None):
    candidates = [
        explicit,
        "data/processed/dataset_multiclass.npz",
        "/kaggle/input/drone-echo-multiclass/dataset_multiclass.npz",
        "/kaggle/working/dataset_multiclass.npz",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError(
        "dataset_multiclass.npz not found. "
        "Run data/build_multiclass.py first.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs",     type=int,   default=50)
    ap.add_argument("--batch_size", type=int,   default=64)
    ap.add_argument("--lr",         type=float, default=1e-3)
    ap.add_argument("--out",        default="models/multiclass_cnn.pt")
    ap.add_argument("--data",       default=None,
                    help="Path to dataset .npz (auto-detected if omitted)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device : {device}"
          + (f" ({torch.cuda.get_device_name(0)})"
             if device == "cuda" else ""))

    d = np.load(find_dataset(args.data), allow_pickle=True)
    X, y, classes = d["X"], d["y"], list(d["classes"])
    print(f"Samples: {X.shape[0]}  |  Classes: {classes}")

    Xtr, Xva, ytr, yva = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    Xtr = torch.tensor(Xtr, dtype=torch.float32)
    Xva = torch.tensor(Xva, dtype=torch.float32)
    ytr = torch.tensor(ytr, dtype=torch.long)
    yva = torch.tensor(yva, dtype=torch.long)

    # handle class imbalance
    counts  = np.bincount(ytr.numpy())
    weights = 1.0 / counts
    sampler = WeightedRandomSampler(
        weights[ytr.numpy()], len(ytr), replacement=True)
    cls_w   = torch.tensor(
        weights / weights.sum() * len(classes), dtype=torch.float32)

    train_dl = DataLoader(TensorDataset(Xtr, ytr),
                          batch_size=args.batch_size, sampler=sampler)
    val_dl   = DataLoader(TensorDataset(Xva, yva),
                          batch_size=args.batch_size)

    model     = MultiClassAudioCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=cls_w.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs)

    for epoch in range(args.epochs):
        model.train()
        total, correct, running = 0, 0, 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out  = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            total   += xb.size(0)
        scheduler.step()
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{args.epochs}  "
                  f"loss={running/total:.4f}  "
                  f"acc={correct/total:.3f}")

    # evaluate
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in val_dl:
            out   = model(xb.to(device))
            preds += out.argmax(1).cpu().tolist()
            trues += yb.tolist()

    print("\n── Classification Report ─────────────────────────────")
    print(classification_report(trues, preds,
                                 target_names=classes, zero_division=0))
    print("── Confusion Matrix ──────────────────────────────────")
    print(confusion_matrix(trues, preds))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "classes":    classes}, args.out)
    print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    main()
