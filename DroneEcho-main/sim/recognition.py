"""
recognition.py
--------------
5-class audio classifier + audio-visual fusion logic.

AudioClassifier     — loads models/multiclass_cnn.pt
                      Classes: ambient / animal / drone / person / vehicle
                      ambient = ignore (our own noise, background)
                      all others = wake up, find direction, pan camera

AudioClassifierStub — returns true_label directly (fast simulation mode)
fuse()              — confirms detection by matching audio class to visual object
"""

import numpy as np

# ambient = ignore, everything else = react
IGNORE_CLASSES = {"ambient"}

# Which visual object labels are compatible with each audio class.
# A confirmed detection requires BOTH audio and visual to agree.
# Covers COCO class names (real YOLO) + stub label names (simulation).
AUDIO_VISUAL_COMPAT = {
    "drone":   {"drone", "airplane", "helicopter", "bird", "kite"},
    "vehicle": {"vehicle", "car", "truck", "bus", "motorcycle", "bicycle",
                "train", "boat", "chainsaw"},
    "person":  {"person"},
    "animal":  {"animal", "dog", "cat", "bird", "horse", "sheep", "cow",
                "elephant", "bear", "zebra", "giraffe", "frog", "insect"},
}


class AudioClassifier:
    """
    5-class MultiClassAudioCNN.
    Returns 'ambient' to ignore, or 'drone'/'vehicle'/'person'/'animal' to act.
    """
    def __init__(self, model_path="models/multiclass_cnn.pt"):
        import torch
        import torch.nn as nn
        import os

        self.device  = "cuda" if torch.cuda.is_available() else "cpu"
        self.classes = ["ambient", "animal", "drone", "person", "vehicle"]
        self._torch  = torch
        self.model   = None

        if not os.path.exists(model_path):
            print(f"  [AudioClassifier] model not found at {model_path} — using stub.")
            return

        class MultiClassAudioCNN(nn.Module):
            def __init__(self, num_classes=5):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),  nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                    nn.AdaptiveAvgPool2d((4, 4)),
                )
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(256 * 4 * 4, 512), nn.ReLU(), nn.Dropout(0.4),
                    nn.Linear(512, 128),          nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(128, num_classes),
                )
            def forward(self, x):
                return self.classifier(self.features(x))

        d = torch.load(model_path, map_location=self.device, weights_only=False)
        self.classes = [str(c) for c in d["classes"]]
        self.model   = MultiClassAudioCNN(num_classes=len(self.classes)).to(self.device)
        self.model.load_state_dict(d["state_dict"])
        self.model.eval()
        print(f"  [AudioClassifier] loaded | classes: {self.classes}")

    def predict(self, signals, true_label=None):
        """
        signals  : dict {mic_id: np.array} from FakeMicArray.record()
        Returns  : class label string
                   'ambient'          → ignore, keep listening
                   'drone'/'vehicle'/'person'/'animal' → act
        Falls back to true_label if model not loaded (simulation/stub mode).
        """
        if self.model is None:
            return true_label or "drone"

        import librosa, scipy.signal as ss

        audio      = signals[0].astype(np.float32)
        sr         = 22050
        target_len = sr * 3
        if len(audio) != target_len:
            audio = ss.resample(audio, target_len)
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))

        mel    = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = (mel_db - mel_db.min()) / (np.ptp(mel_db) + 1e-8)

        x = self._torch.tensor(
            mel_db[None, None], dtype=self._torch.float32).to(self.device)
        with self._torch.no_grad():
            pred = self.model(x).argmax(1).item()
        return self.classes[pred]

    def should_ignore(self, label):
        return label in IGNORE_CLASSES


class AudioClassifierStub:
    """Stub — returns true_label for fast simulation runs."""
    def predict(self, signals, true_label=None):
        return true_label or "drone"

    def should_ignore(self, label):
        return label in IGNORE_CLASSES


class VisualDetectorStub:
    """Simulation stub — wraps FakeCamera output."""
    def detect(self, camera_objects):
        return camera_objects


def fuse(audio_class, visual_objects):
    """
    Confirm the detection by requiring audio and visual classes to agree.

    Steps:
      1. Rank visible objects by (confidence × centrality).
      2. Find the highest-ranked object whose label is compatible with
         the audio class.  Only that counts as a true confirmation.
      3. If nothing compatible is visible → unconfirmed (even if objects
         are in frame — a mismatched visual does not confirm audio).

    Returns a dict with:
      confirmed   : bool  — True only when audio+visual classes agree
      class_match : bool  — same as confirmed (convenience flag for UI)
      source      : str   — matched visual object label (or None)
      confidence  : float — visual confidence of the matched object
      mismatch    : str   — if objects visible but none match audio class,
                            the label of the best visible object
      all_objects : list  — remaining ranked objects after primary
    """
    if not visual_objects:
        return {
            "confirmed": False, "class_match": False,
            "source": None, "confidence": 0.0,
            "mismatch": None, "all_objects": [],
        }

    def score(obj):
        centrality = 1.0 / (1.0 + obj.get("offset_deg", 0) / 10.0)
        return obj["confidence"] * centrality

    ranked  = sorted(visual_objects, key=score, reverse=True)
    allowed = AUDIO_VISUAL_COMPAT.get(audio_class, set())

    # look for the best compatible object
    primary = None
    others  = []
    for obj in ranked:
        if primary is None and obj["class"] in allowed:
            primary = obj
        else:
            others.append(obj)

    if primary is not None:
        return {
            "confirmed":   True,
            "class_match": True,
            "source":      primary["class"],
            "confidence":  primary["confidence"],
            "offset_deg":  primary.get("offset_deg", 0),
            "mismatch":    None,
            "all_objects": others,
        }

    # objects visible but none match audio class → flag the mismatch
    best = ranked[0]
    return {
        "confirmed":   False,
        "class_match": False,
        "source":      None,
        "confidence":  0.0,
        "mismatch":    best["class"],
        "all_objects": ranked,
    }
