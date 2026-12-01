"""
train_lane_lstm.py
------------------
Trains the LSTM lane predictor on synthetic flight trajectories.

Since we don't have labeled real-world drone path data, we generate realistic
synthetic trajectories covering all 8 flight directions + curved paths + noise.
This is standard practice for trajectory prediction systems.

Each synthetic trajectory:
  - Object moves in a consistent direction (with realistic angular drift)
  - Speed varies slightly (simulates acceleration/deceleration)
  - Noise added to simulate sensor imprecision
  - 8 base directions × multiple variations = diverse training set

RUN:
  python train_lane_lstm.py
  python train_lane_lstm.py --epochs 100 --samples 50000
"""

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from sim.lane import LaneLSTM, SEQ_LEN, N_SECTORS, bearing_to_sector

# ── Trajectory generators ─────────────────────────────────────────────────────
# Each generator returns (bearings, elevations, true_sector) for one trajectory.
# All take n_steps = SEQ_LEN + 1 so there is always a label step at the end.

def _straight(start, true_dir, n_steps, noise_std, drift_std, elev_mean):
    """Original straight-line path with drift and sensor noise."""
    bearings, elevations = [], []
    current = start
    elev    = elev_mean + np.random.randn() * 5.0
    drift   = 0.0
    for _ in range(n_steps):
        drift  += np.random.randn() * drift_std
        drift   = np.clip(drift, -10, 10)
        step    = (true_dir + drift + np.random.randn() * noise_std) % 360
        current = (current + (step - current) * 0.3) % 360
        elev   += np.random.randn() * 1.0
        elev    = float(np.clip(elev, -60, 60))
        bearings.append(current)
        elevations.append(elev)
    return bearings, elevations, bearing_to_sector(true_dir)


def _curved(start, true_dir, n_steps, noise_std):
    """Gradual curve — object changes bearing at constant angular rate."""
    curve_rate = np.random.uniform(-3.0, 3.0)   # deg/step angular accel
    bearings, elevations = [], []
    current = start
    elev    = np.random.uniform(-20, 20)
    vel     = 0.0
    for _ in range(n_steps):
        vel    += curve_rate * 0.1
        vel     = float(np.clip(vel, -5, 5))
        current = (current + vel + np.random.randn() * noise_std) % 360
        elev   += np.random.randn() * 0.5
        elev    = float(np.clip(elev, -60, 60))
        bearings.append(current)
        elevations.append(elev)
    # true sector is where the object ended up heading at the last step
    final_sector = bearing_to_sector(bearings[-1])
    return bearings, elevations, final_sector


def _hovering(start, n_steps, noise_std):
    """Object barely moves — tests that predictor stays on current sector."""
    bearings, elevations = [], []
    current = start
    elev    = np.random.uniform(-10, 10)
    for _ in range(n_steps):
        current = (current + np.random.randn() * noise_std * 0.3) % 360
        elev   += np.random.randn() * 0.2
        elev    = float(np.clip(elev, -60, 60))
        bearings.append(current)
        elevations.append(elev)
    return bearings, elevations, bearing_to_sector(current)


def _u_turn(start, approach_dir, n_steps, noise_std):
    """Object approaches then reverses — tests lane-reversal detection."""
    reversal = n_steps // 2
    reverse_dir = (approach_dir + 180) % 360
    bearings, elevations = [], []
    current = start
    elev    = np.random.uniform(-15, 15)
    for i in range(n_steps):
        if i < reversal:
            target = approach_dir
        else:
            target = reverse_dir
        current = (current + ((target - current + 180) % 360 - 180) * 0.4
                   + np.random.randn() * noise_std) % 360
        elev   += np.random.randn() * 0.8
        elev    = float(np.clip(elev, -60, 60))
        bearings.append(current)
        elevations.append(elev)
    return bearings, elevations, bearing_to_sector(reverse_dir)


def _spiral(start, n_steps, noise_std):
    """Ascending/descending spiral — bearing rotates while elevation changes."""
    rotation = np.random.choice([-2.5, 2.5])  # CW or CCW
    elev     = np.random.uniform(-30, 0)
    elev_rate = abs(rotation) * 0.8            # gain altitude while circling
    bearings, elevations = [], []
    current = start
    for _ in range(n_steps):
        current = (current + rotation + np.random.randn() * noise_std) % 360
        elev   += elev_rate + np.random.randn() * 0.5
        elev    = float(np.clip(elev, -60, 60))
        bearings.append(current)
        elevations.append(elev)
    return bearings, elevations, bearing_to_sector(bearings[-1])


def _approach_retreat(start, approach_dir, n_steps, noise_std):
    """Object flies toward drone, passes close, then retreats away."""
    half = n_steps // 2
    bearings, elevations = [], []
    current = start
    elev    = np.random.uniform(-5, 20)
    for i in range(n_steps):
        if i < half:
            # approaching: elevation rises (overhead)
            target = approach_dir
            elev  += np.random.uniform(0.5, 2.0)
        else:
            # retreating: elevation falls
            target = (approach_dir + 180) % 360
            elev  -= np.random.uniform(0.5, 2.0)
        current = (current + ((target - current + 180) % 360 - 180) * 0.35
                   + np.random.randn() * noise_std) % 360
        elev    = float(np.clip(elev, -60, 60))
        bearings.append(current)
        elevations.append(elev)
    return bearings, elevations, bearing_to_sector((approach_dir + 180) % 360)


# Relative mix of trajectory types in the training set
_TRAJ_WEIGHTS = {
    "straight":       0.40,   # original — keep majority for baseline
    "curved":         0.20,
    "hovering":       0.10,
    "u_turn":         0.10,
    "spiral":         0.10,
    "approach_retreat": 0.10,
}


def _sample_traj_type(rng):
    types = list(_TRAJ_WEIGHTS)
    probs = np.array([_TRAJ_WEIGHTS[t] for t in types])
    return rng.choice(types, p=probs / probs.sum())


def make_dataset(n_samples=30000, seed=42):
    """
    Generate n_samples trajectory sequences with labels.
    Mix of 6 trajectory types (see weights above).
    """
    rng = np.random.default_rng(seed)
    X, y_sector, y_bearing = [], [], []

    for _ in range(n_samples):
        ttype        = _sample_traj_type(rng)
        start        = float(rng.uniform(0, 360))
        true_dir     = float(rng.uniform(0, 360))
        heading      = float(rng.uniform(0, 360))
        elev_mean    = float(rng.uniform(-30, 30))
        noise_std    = float(rng.uniform(1, 8))
        drift_std    = float(rng.uniform(0.5, 3))
        n_steps      = SEQ_LEN + 1

        if ttype == "straight":
            bearings, elevations, sector = _straight(
                start, true_dir, n_steps, noise_std, drift_std, elev_mean)
        elif ttype == "curved":
            bearings, elevations, sector = _curved(
                start, true_dir, n_steps, noise_std)
        elif ttype == "hovering":
            bearings, elevations, sector = _hovering(
                start, n_steps, noise_std)
        elif ttype == "u_turn":
            bearings, elevations, sector = _u_turn(
                start, true_dir, n_steps, noise_std)
        elif ttype == "spiral":
            bearings, elevations, sector = _spiral(
                start, n_steps, noise_std)
        else:  # approach_retreat
            bearings, elevations, sector = _approach_retreat(
                start, true_dir, n_steps, noise_std)

        seq = [
            [bearings[i] / 360.0, elevations[i] / 90.0, heading / 360.0]
            for i in range(SEQ_LEN)
        ]
        X.append(seq)
        y_sector.append(sector)
        y_bearing.append(bearings[SEQ_LEN] / 360.0)

    return (np.array(X, dtype=np.float32),
            np.array(y_sector, dtype=np.int64),
            np.array(y_bearing, dtype=np.float32))


# ── Training ──────────────────────────────────────────────────────────────────

def train(args):
    print("Generating synthetic trajectories...")
    print(f"  Mix: {', '.join(f'{k} {int(v*100)}%' for k,v in _TRAJ_WEIGHTS.items())}")
    X, y_sec, y_bear = make_dataset(n_samples=args.samples)
    print(f"  {len(X)} sequences, shape {X.shape}")

    Xtr,Xva, ys_tr,ys_va, yb_tr,yb_va = train_test_split(
        X, y_sec, y_bear, test_size=0.2, random_state=42, stratify=y_sec)

    Xtr   = torch.tensor(Xtr)
    Xva   = torch.tensor(Xva)
    ys_tr = torch.tensor(ys_tr)
    ys_va = torch.tensor(ys_va)
    yb_tr = torch.tensor(yb_tr).unsqueeze(1)
    yb_va = torch.tensor(yb_va).unsqueeze(1)

    train_dl = DataLoader(TensorDataset(Xtr, ys_tr, yb_tr),
                          batch_size=args.batch_size, shuffle=True)
    val_dl   = DataLoader(TensorDataset(Xva, ys_va, yb_va),
                          batch_size=args.batch_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on: {device}\n")

    model     = LaneLSTM().to(device)
    cls_loss  = nn.CrossEntropyLoss()
    reg_loss  = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    for epoch in range(args.epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for xb, ys, yb in train_dl:
            xb, ys, yb = xb.to(device), ys.to(device), yb.to(device)
            optimizer.zero_grad()
            sec_out, bear_out = model(xb)
            loss = cls_loss(sec_out, ys) + 0.3 * reg_loss(bear_out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct    += (sec_out.argmax(1) == ys).sum().item()
            total      += xb.size(0)
        scheduler.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{args.epochs}  "
                  f"loss={total_loss/total:.4f}  "
                  f"sector_acc={correct/total:.3f}")

    # ── Evaluation ────────────────────────────────────────────────────────────
    model.eval()
    preds, trues = [], []
    bear_errors  = []
    with torch.no_grad():
        for xb, ys, yb in val_dl:
            sec_out, bear_out = model(xb.to(device))
            preds  += sec_out.argmax(1).cpu().tolist()
            trues  += ys.tolist()
            errors  = torch.abs(bear_out.cpu() - yb) * 360.0
            bear_errors += errors.squeeze().tolist()

    sector_names = ['N','NE','E','SE','S','SW','W','NW']
    print("\n── Sector Classification Report ─────────────────────────")
    print(classification_report(trues, preds, target_names=sector_names,
                                 zero_division=0))
    print(f"── Bearing Prediction Error ─────────────────────────────")
    print(f"  Mean absolute error: {np.mean(bear_errors):.1f}°")
    print(f"  Median error       : {np.median(bear_errors):.1f}°")

    # ── Save ──────────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"state_dict": model.state_dict()}, args.out)
    print(f"\nModel saved → {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs",     type=int,   default=60)
    ap.add_argument("--samples",    type=int,   default=30000)
    ap.add_argument("--batch_size", type=int,   default=256)
    ap.add_argument("--lr",         type=float, default=1e-3)
    ap.add_argument("--out",        default="models/lane_lstm.pt")
    args = ap.parse_args()
    train(args)
