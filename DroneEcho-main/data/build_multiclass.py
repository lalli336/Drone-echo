"""
build_multiclass.py
-------------------
Builds a balanced 5-class dataset for the multi-object audio classifier.

Classes:
  drone   — another drone/helicopter/airplane nearby
  vehicle — car, truck, engine, siren, chainsaw, train
  person  — voice, footsteps, cough, laugh, baby
  animal  — dog, cat, bird, frog, cow, etc.
  ambient — background/ignore (our own propellers, wind, silence, rain)

Sources:
  ESC-50         : covers all 5 classes via filename prefix mapping
  existing drone : Binary_Drone_Audio, dronenoise, thesis_drone
  existing ambient: noise/

RUN:
  python data/build_multiclass.py
"""

import os, glob, random, numpy as np, librosa
from collections import defaultdict

SR         = 22050
TARGET_LEN = SR * 3
N_MELS     = 128
OUT_PATH   = "data/processed/dataset_multiclass.npz"
SEED       = 42
random.seed(SEED)
np.random.seed(SEED)

CLASSES = ["ambient", "animal", "drone", "person", "vehicle"]

# ── ESC-50 filename prefix → our class ────────────────────────────────────────
# ESC-50 files are named: {fold}-{clip_id}-{take}-{target}.wav
# The last part (target) is a number 0-49. We map by the metadata CSV.
# Simpler: map by the parent folder name after unzip.
ESC50_FOLDER_MAP = {
    # Animals
    "dog": "animal", "rooster": "animal", "pig": "animal",
    "cow": "animal", "frog": "animal", "cat": "animal",
    "hen": "animal", "insects": "animal", "sheep": "animal",
    "crow": "animal", "chirping_birds": "animal",
    # Natural (ambient)
    "rain": "ambient", "sea_waves": "ambient", "crackling_fire": "ambient",
    "crickets": "ambient", "water_drops": "ambient", "wind": "ambient",
    "pouring_water": "ambient", "toilet_flush": "ambient",
    "thunderstorm": "ambient",
    # Human non-speech (person)
    "crying_baby": "person", "sneezing": "person", "clapping": "person",
    "breathing": "person", "coughing": "person", "footsteps": "person",
    "laughing": "person", "snoring": "person",
    # Domestic (ambient)
    "brushing_teeth": "ambient", "drinking_sipping": "ambient",
    "door_wood_knock": "ambient", "mouse_click": "ambient",
    "keyboard_typing": "ambient", "door_wood_creaks": "ambient",
    "can_opening": "ambient", "clock_alarm": "ambient",
    "clock_tick": "ambient", "glass_breaking": "ambient",
    # Urban/exterior
    "helicopter": "drone", "airplane": "drone",
    "chainsaw": "vehicle", "siren": "vehicle",
    "car_horn": "vehicle", "engine": "vehicle", "train": "vehicle",
    "washing_machine": "vehicle", "vacuum_cleaner": "vehicle",
    # Remaining ambient
    "church_bells": "ambient", "fireworks": "ambient",
    "hand_saw": "ambient",
}

# ── animal folder names from dedicated animal datasets ─────────────────────────
ANIMAL_FOLDERS = {
    # animals dataset 1 (Animal-Soundprepros subfolders)
    "aslan":    "animal",   # lion in Turkish
    "bear":     "animal",
    "cat":      "animal",
    "chicken":  "animal",
    "cow":      "animal",
    "dog":      "animal",
    "dolphin":  "animal",
    "donkey":   "animal",
    "elephant": "animal",
    "frog":     "animal",
    "horse":    "animal",
    "monkey":   "animal",
    "sheep":    "animal",
    # animals dataset 2 (new/ subfolders)
    "new":      None,       # skip the parent folder itself
    # generic
    "bird":     "animal",
    "hen":      "animal",
    "rooster":  "animal",
    "crow":     "animal",
    "insects":  "animal",
    "pig":      "animal",
    "animals":  "animal",
    "animal":   "animal",
}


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


def collect_files():
    """Collect (path, label) for all available audio."""
    files = defaultdict(list)

    # ── DRONE ────────────────────────────────────────────────────────────────
    for d in ["data/raw/audio/Binary_Drone_Audio/yes_drone",
              "data/raw/audio/dataset/drone",
              "data/raw/audio/dronenoise/drone+noise",
              "data/raw/audio/thesis_drone"]:
        for ext in ("*.wav","*.mp3","*.ogg","*.flac"):
            for f in glob.glob(os.path.join(d, "**", ext), recursive=True):
                files["drone"].append(f)
            for f in glob.glob(os.path.join(d, ext)):
                files["drone"].append(f)

    # ── AMBIENT ──────────────────────────────────────────────────────────────
    for d in ["data/raw/audio/Binary_Drone_Audio/unknown",
              "data/raw/audio/noise/noise",
              "data/raw/audio/dataset/noise"]:
        for ext in ("*.wav","*.mp3","*.ogg","*.flac"):
            for f in glob.glob(os.path.join(d, "**", ext), recursive=True):
                files["ambient"].append(f)

    # ── ESC-50 (covers all 5 classes via metadata CSV) ───────────────────────
    esc_base = "data/raw/multi/esc50"
    esc_meta = os.path.join(esc_base, "esc50.csv")
    if os.path.exists(esc_meta):
        import csv
        with open(esc_meta) as fh:
            for row in csv.DictReader(fh):
                category = row.get("category","").lower().replace(" ","_")
                label    = ESC50_FOLDER_MAP.get(category)
                # find the actual wav file
                found = glob.glob(
                    os.path.join(esc_base, "**", row["filename"]),
                    recursive=True)
                if label and found:
                    files[label].append(found[0])
        print(f"  ESC-50 loaded via CSV")

    # ── ANIMAL datasets ───────────────────────────────────────────────────────
    for base in ["data/raw/multi/animals", "data/raw/multi/animals2"]:
        if os.path.exists(base):
            for root, dirs, fnames in os.walk(base):
                folder = os.path.basename(root).lower()
                label  = ANIMAL_FOLDERS.get(folder, "animal"
                          if folder not in ["", base.split("/")[-1]] else None)
                if label:
                    for f in fnames:
                        if f.endswith((".wav",".mp3",".ogg",".flac")):
                            files[label].append(os.path.join(root, f))

    # ── PERSON datasets ───────────────────────────────────────────────────────
    for person_base in ["data/raw/multi/person", "data/raw/multi/person2"]:
        if os.path.exists(person_base):
            for ext in ("*.wav","*.mp3","*.ogg","*.flac"):
                for f in glob.glob(os.path.join(person_base,"**",ext),
                                   recursive=True):
                    files["person"].append(f)

    # ── VEHICLE dataset (car diagnostics — real engine/brake sounds) ──────────
    vehicle_base = "data/raw/multi/vehicle"
    if os.path.exists(vehicle_base):
        for f in glob.glob(os.path.join(vehicle_base, "**", "*.wav"),
                           recursive=True):
            files["vehicle"].append(f)

    # deduplicate
    for cls in files:
        files[cls] = list(set(files[cls]))

    return files


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=None,
                    help="Max samples per class. Default: use all available "
                         "(balanced to smallest class). Use --cap 1400 to "
                         "reproduce the original 7k dataset.")
    ap.add_argument("--out", default=OUT_PATH,
                    help=f"Output path (default: {OUT_PATH})")
    args = ap.parse_args()

    print("Collecting files...")
    files = collect_files()

    print("\nFiles per class (before balancing):")
    for cls in CLASSES:
        print(f"  {cls:10s}: {len(files[cls])}")

    min_count = min(len(v) for v in files.values() if v)
    if args.cap is not None:
        cap = min(args.cap, min_count)
    else:
        cap = min_count   # use everything, balanced to smallest class
    print(f"\nBalancing to {cap} per class  "
          f"({cap * len(CLASSES):,} total)...")

    all_files, all_labels = [], []
    for cls in CLASSES:
        chosen = random.sample(files[cls], min(cap, len(files[cls])))
        all_files  += chosen
        all_labels += [cls] * len(chosen)
        print(f"  {cls:10s}: {len(chosen)} samples")

    combined = list(zip(all_files, all_labels))
    random.shuffle(combined)

    print(f"\nProcessing {len(combined):,} total files...")
    cls_to_idx = {c: i for i, c in enumerate(CLASSES)}
    specs, labels = [], []
    skipped = 0

    for i, (path, label) in enumerate(combined):
        try:
            spec = to_melspec(path)
            specs.append(spec)
            labels.append(cls_to_idx[label])
        except Exception:
            skipped += 1
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(combined)}...")

    X = np.stack(specs)[:, None, :, :]
    y = np.array(labels, dtype=np.int64)

    out = args.out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez_compressed(out, X=X, y=y, classes=np.array(CLASSES))

    counts = {c: int((y==i).sum()) for i, c in enumerate(CLASSES)}
    print(f"\nSaved {X.shape[0]:,} samples, shape {X.shape[1:]}")
    print(f"Classes: {counts}")
    print(f"Skipped: {skipped}")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
