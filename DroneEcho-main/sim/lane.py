"""
lane.py
-------
LSTM-based flight lane / path predictor.

Takes a sequence of absolute bearing readings over time and predicts:
  1. The next bearing (regression)
  2. Which of 8 compass sectors the object is heading into (classification)
     N / NE / E / SE / S / SW / W / NW

The 8 sectors are:
  0=N   1=NE   2=E   3=SE   4=S   5=SW   6=W   7=NW

Model input  : sequence of shape (SEQ_LEN, 3)
               [azimuth_deg/360, elevation_deg/90, compass_bearing/360]
Model output : sector index (0-7) + next bearing (degrees)

Usage:
  predictor = LanePredictor()
  predictor.load('models/lane_lstm.pt')      # after training
  sector, bearing = predictor.predict(history)
"""

import numpy as np
import torch
import torch.nn as nn

SEQ_LEN    = 10     # how many past readings to use
N_SECTORS  = 8     # N/NE/E/SE/S/SW/W/NW

SECTOR_NAMES = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']

def bearing_to_sector(bearing_deg):
    """Convert a 0-360 bearing to one of 8 sector indices."""
    return int(((bearing_deg + 22.5) % 360) / 45)

def sector_to_name(idx):
    return SECTOR_NAMES[idx % N_SECTORS]


class LaneLSTM(nn.Module):
    """
    Input  : (batch, SEQ_LEN, 3)  — normalised [azimuth, elevation, heading]
    Output : sector logits (batch, 8)  +  next bearing (batch, 1)
    """
    def __init__(self, input_size=3, hidden_size=128, num_layers=2,
                 dropout=0.3, n_sectors=N_SECTORS):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.sector_head  = nn.Linear(hidden_size, n_sectors)
        self.bearing_head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last    = out[:, -1, :]                   # take last timestep
        sectors = self.sector_head(last)           # (batch, 8)
        bearing = self.bearing_head(last)          # (batch, 1)
        return sectors, bearing


class LanePredictor:
    """High-level wrapper — load, predict, interpret."""
    def __init__(self, model_path=None):
        self.model   = LaneLSTM()
        self.device  = "cuda" if torch.cuda.is_available() else "cpu"
        self.history = []    # rolling buffer of (azimuth, elevation, heading)
        self._loaded = False

        if model_path:
            self.load(model_path)

    def load(self, path):
        import os
        if not os.path.exists(path):
            print(f"  [LanePredictor] model not found at {path} — using untrained model")
            return
        d = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(d["state_dict"])
        self.model.to(self.device).eval()
        self._loaded = True
        print(f"  [LanePredictor] loaded from {path}")

    def update(self, azimuth, elevation, heading):
        """Add a new observation to the rolling history buffer."""
        self.history.append([azimuth / 360.0,
                             elevation / 90.0,
                             heading / 360.0])
        if len(self.history) > SEQ_LEN:
            self.history.pop(0)

    def predict(self):
        """
        Returns (sector_name, predicted_bearing_deg) or None if not enough history.
        """
        if len(self.history) < SEQ_LEN:
            return None, None

        seq = torch.tensor([self.history], dtype=torch.float32).to(self.device)
        with torch.no_grad():
            sector_logits, bearing_out = self.model(seq)

        sector_idx  = sector_logits.argmax(1).item()
        pred_bearing = float(bearing_out[0, 0]) * 360.0 % 360

        return sector_to_name(sector_idx), round(pred_bearing, 1)

    def reset(self):
        self.history = []
