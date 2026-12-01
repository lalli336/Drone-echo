"""
preprocess.py
-------------
Turns raw audio files (data/raw/) into training-ready arrays (data/processed/).

For each .wav/.mp3 it produces a fixed-size mel-spectrogram (the CNN input)
and records its class label, then saves everything as compressed .npz plus a
manifest.csv you can inspect.

RUN:
  python data/preprocess.py
  python data/preprocess.py --raw data/raw --out data/processed --seconds 3

Class label is inferred from the immediate parent folder name, e.g.
  data/raw/drone/clip01.wav     -> label "drone"
  data/raw/urbansound8k/.../x.wav (no clear class) -> label = folder name
You can edit LABEL_MAP below to normalise messy folder names.
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

try:
    import librosa
except ImportError:
    print("ERROR: librosa not installed.  ->  pip install librosa soundfile")
    sys.exit(1)

# Normalise raw folder names -> clean class labels used by the model.
LABEL_MAP = {
    # drone positives
    "yes_drone":         "drone",
    "drone":             "drone",
    "drones":            "drone",
    "drone+noise":       "drone",      # drone WITH background noise
    "malicious uav":     "drone",      # malicious UAV = drone
    # "drone_augmented": "drone",      # DISABLED — too many clips, hurts generalisation
    "drone_audio_detection": "drone",

    # not-drone negatives — hard negatives added after overfitting test
    "unknown":                  "ambient",
    "noise":                    "ambient",
    "no_drone":                 "ambient",
    "helicopter_hard_negative": "ambient",  # helicopter (sounds like drone — hard case)
    "background_hard_negative": "ambient",  # background from test set
    "aeroplane":                "ambient",
    "bird":                     "ambient",
    "helicopter":               "ambient",

    # UrbanSound8K folders (fold1..fold10)
    "fold1": "ambient", "fold2": "ambient", "fold3": "ambient",
    "fold4": "ambient", "fold5": "ambient", "fold6": "ambient",
    "fold7": "ambient", "fold8": "ambient", "fold9": "ambient",
    "fold10": "ambient",

    # ESC-50 — use only the 44100Hz version (better quality)
    # "audio":  "ambient",   # too generic folder name, skip
    "16000":  "ambient",
    "44100":  "ambient",
}

SR          = 22050     # resample everything to this
N_MELS      = 128       # mel bands (spectrogram height)
DEFAULT_SEC = 3.0       # clip/pad every file to this length


def find_audio(raw_dir):
    exts = ("*.wav", "*.mp3", "*.ogg", "*.flac")
    files = []
    for ext in exts:
        files += glob.glob(os.path.join(raw_dir, "**", ext), recursive=True)
    return files


def label_for(path):
    parent = os.path.basename(os.path.dirname(path)).lower()
    return LABEL_MAP.get(parent, parent)


def to_melspec(path, seconds):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    target = int(SR * seconds)
    if len(audio) < target:                      # pad short clips
        audio = np.pad(audio, (0, target - len(audio)))
    else:                                         # crop long clips
        audio = audio[:target]
    if np.max(np.abs(audio)) > 0:                 # normalise amplitude
        audio = audio / np.max(np.abs(audio))

    mel = librosa.feature.melspectrogram(y=audio, sr=SR, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # scale to [0,1] for the CNN
    mel_db = (mel_db - mel_db.min()) / (np.ptp(mel_db) + 1e-8)
    return mel_db.astype(np.float32)


def main(raw_dir, out_dir, seconds):
    files = find_audio(raw_dir)
    if not files:
        print(f"No audio found under {raw_dir}. Run download_kaggle.py first.")
        return
    os.makedirs(out_dir, exist_ok=True)

    specs, labels, rows = [], [], []
    print(f"Processing {len(files)} files...")
    for i, f in enumerate(files):
        try:
            spec = to_melspec(f, seconds)
        except Exception as e:
            print(f"  skip {f}: {e}")
            continue
        lbl = label_for(f)
        specs.append(spec)
        labels.append(lbl)
        rows.append({"index": len(specs) - 1, "label": lbl, "path": f})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(files)}")

    if not specs:
        print("Nothing processed.")
        return

    X = np.stack(specs)[:, None, :, :]   # shape (N, 1, n_mels, time) for CNN
    classes = sorted(set(labels))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_to_idx[l] for l in labels], dtype=np.int64)

    np.savez_compressed(os.path.join(out_dir, "dataset.npz"),
                        X=X, y=y, classes=np.array(classes))
    with open(os.path.join(out_dir, "manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["index", "label", "path"])
        w.writeheader()
        w.writerows(rows)

    print(f"\nSaved {X.shape[0]} samples, input shape {X.shape[1:]}")
    print(f"Classes: {dict((c, int((y == i).sum())) for i, c in enumerate(classes))}")
    print(f"-> {out_dir}/dataset.npz  +  manifest.csv")


if __name__ == "__main__":
    base = os.path.dirname(__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(base, "raw"))
    ap.add_argument("--out", default=os.path.join(base, "processed"))
    ap.add_argument("--seconds", type=float, default=DEFAULT_SEC)
    args = ap.parse_args()
    main(args.raw, args.out, args.seconds)
