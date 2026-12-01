"""
build_dataset.py
----------------
Builds a clean, balanced dataset by explicitly specifying which folders
to use for each class. No LABEL_MAP guessing — direct and transparent.

Balances drone vs ambient by capping ambient to match drone count.
Prioritises the hardest ambient examples (helicopter first).

RUN:
  python data/build_dataset.py
"""

import glob, os, random, numpy as np, librosa
from sklearn.model_selection import train_test_split

SR         = 22050
TARGET_LEN = SR * 3
N_MELS     = 128
OUT_PATH   = "data/processed/dataset.npz"
SEED       = 42
random.seed(SEED)

# ── Explicitly define which folders = drone and which = ambient ────────────
DRONE_DIRS = [
    "data/raw/audio/Binary_Drone_Audio/yes_drone",
    "data/raw/audio/dataset/drone",
    "data/raw/audio/dronenoise/drone+noise",
]

# Order matters — hardest negatives FIRST so they don't get dropped if capping
AMBIENT_DIRS = [
    ("data/raw/audio/helicopter_hard_negative", 9999),  # all 60 — must include
    ("data/raw/audio/background_hard_negative", 9999),  # all 60 — must include
    ("data/raw/audio/esc50/audio/audio/44100",  2000),  # cap at 2000
    ("data/raw/audio/esc50/audio/audio/16000",  2000),  # cap at 2000
    ("data/raw/audio/Binary_Drone_Audio/unknown", 9999), # remaining slots
    ("data/raw/audio/dataset/noise",             9999),
    ("data/raw/audio/noise/noise",               9999),
]

def get_files(dirs):
    files = []
    for d in dirs:
        for ext in ("*.wav","*.mp3","*.ogg","*.flac"):
            files += glob.glob(os.path.join(d,"**",ext), recursive=True)
            files += glob.glob(os.path.join(d, ext))
    return list(set(files))

def get_ambient_files(dir_caps):
    files = []
    for d, cap in dir_caps:
        found = []
        for ext in ("*.wav","*.mp3","*.ogg","*.flac"):
            found += glob.glob(os.path.join(d,"**",ext), recursive=True)
            found += glob.glob(os.path.join(d, ext))
        found = list(set(found))
        random.shuffle(found)
        files += found[:cap]
    return files

def to_melspec(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        audio = audio[:TARGET_LEN]
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))
    mel    = librosa.feature.melspectrogram(y=audio, sr=SR, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.min()) / (np.ptp(mel_db) + 1e-8)
    return mel_db.astype(np.float32)

def main():
    # collect files
    drone_files   = get_files(DRONE_DIRS)
    ambient_files = get_ambient_files(AMBIENT_DIRS)

    print(f"Drone files found  : {len(drone_files)}")
    print(f"Ambient files found: {len(ambient_files)}")

    # balance — cap ambient to drone count
    random.shuffle(ambient_files)
    ambient_files = ambient_files[:len(drone_files)]
    print(f"Ambient after cap  : {len(ambient_files)}")
    print(f"Total to process   : {len(drone_files) + len(ambient_files)}\n")

    all_files  = [(f, "drone") for f in drone_files] + \
                 [(f, "ambient") for f in ambient_files]
    random.shuffle(all_files)

    classes    = ["ambient", "drone"]
    cls_to_idx = {c: i for i, c in enumerate(classes)}

    specs, labels = [], []
    skipped = 0
    for i, (path, label) in enumerate(all_files):
        try:
            spec = to_melspec(path)
            specs.append(spec)
            labels.append(cls_to_idx[label])
        except Exception as e:
            skipped += 1
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(all_files)} processed...")

    X = np.stack(specs)[:, None, :, :]
    y = np.array(labels, dtype=np.int64)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    np.savez_compressed(OUT_PATH, X=X, y=y, classes=np.array(classes))

    counts = {c: int((y == i).sum()) for i, c in enumerate(classes)}
    print(f"\nSaved {X.shape[0]} samples, shape {X.shape[1:]}")
    print(f"Classes: {counts}")
    print(f"Skipped: {skipped}")
    print(f"-> {OUT_PATH}")

if __name__ == "__main__":
    main()
