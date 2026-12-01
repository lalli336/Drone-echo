"""
augment.py
----------
Augments drone audio clips to make the model more robust.
Creates variations of each drone clip by:
  1. Adding random background noise at different SNR levels
  2. Pitch shifting (±2 semitones) — drone at different RPM
  3. Time stretching (±10%) — drone moving toward/away
  4. Volume variation

Saves augmented clips back into data/raw/audio/drone_augmented/
so preprocess.py picks them up automatically.

RUN:
  python data/augment.py
"""

import os
import glob
import numpy as np
import soundfile as sf
import librosa

SR         = 22050
TARGET_LEN = SR * 3   # 3 seconds

RAW_DRONE_DIRS = [
    "data/raw/audio/Binary_Drone_Audio/yes_drone",
    "data/raw/audio/dataset/drone",
    "data/raw/audio/dronenoise/drone+noise",
]
OUT_DIR = "data/raw/audio/drone_augmented"

def load_clip(path):
    audio, _ = librosa.load(path, sr=SR, mono=True)
    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        audio = audio[:TARGET_LEN]
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))
    return audio

def add_noise(audio, snr_db):
    """Add white noise at a given SNR level."""
    signal_power = np.mean(audio ** 2)
    noise_power  = signal_power / (10 ** (snr_db / 10))
    noise        = np.random.randn(len(audio)) * np.sqrt(noise_power)
    return np.clip(audio + noise, -1, 1)

def augment_clip(audio, aug_id):
    """Apply one of several augmentations based on aug_id."""
    if aug_id == 0:
        # add light noise (SNR 20dB — barely audible)
        return add_noise(audio, snr_db=20)
    elif aug_id == 1:
        # add moderate noise (SNR 10dB — noisy environment)
        return add_noise(audio, snr_db=10)
    elif aug_id == 2:
        # pitch shift up +2 semitones (drone at higher RPM)
        return librosa.effects.pitch_shift(audio, sr=SR, n_steps=2)
    elif aug_id == 3:
        # pitch shift down -2 semitones (drone at lower RPM)
        return librosa.effects.pitch_shift(audio, sr=SR, n_steps=-2)
    elif aug_id == 4:
        # time stretch — slightly faster (drone approaching)
        stretched = librosa.effects.time_stretch(audio, rate=1.1)
        return stretched[:TARGET_LEN] if len(stretched) >= TARGET_LEN \
               else np.pad(stretched, (0, TARGET_LEN - len(stretched)))
    elif aug_id == 5:
        # time stretch — slightly slower (drone receding)
        stretched = librosa.effects.time_stretch(audio, rate=0.9)
        return stretched[:TARGET_LEN] if len(stretched) >= TARGET_LEN \
               else np.pad(stretched, (0, TARGET_LEN - len(stretched)))
    elif aug_id == 6:
        # volume down (distant drone)
        return audio * 0.4
    elif aug_id == 7:
        # noise + pitch shift combined (hardest case)
        shifted = librosa.effects.pitch_shift(audio, sr=SR, n_steps=1)
        return add_noise(shifted, snr_db=15)

NUM_AUGS = 8   # number of augmentations per clip

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # collect all drone source files
    all_drone = []
    for d in RAW_DRONE_DIRS:
        for ext in ("*.wav", "*.mp3", "*.ogg", "*.flac"):
            all_drone += glob.glob(os.path.join(d, "**", ext), recursive=True)
            all_drone += glob.glob(os.path.join(d, ext))

    # only augment a subset — no need to augment 9000+ dronenoise files
    # focus on the smaller clean drone sets
    small_sets = [f for f in all_drone if "dronenoise" not in f]
    print(f"Source drone clips (small sets): {len(small_sets)}")
    print(f"Augmentations per clip        : {NUM_AUGS}")
    print(f"Expected new clips            : ~{len(small_sets) * NUM_AUGS}")
    print(f"Saving to                     : {OUT_DIR}\n")

    saved = 0
    for i, path in enumerate(small_sets):
        try:
            audio = load_clip(path)
            base  = os.path.splitext(os.path.basename(path))[0]
            for aug_id in range(NUM_AUGS):
                aug   = augment_clip(audio, aug_id)
                fname = f"{base}_aug{aug_id}.wav"
                sf.write(os.path.join(OUT_DIR, fname), aug, SR)
                saved += 1
        except Exception as e:
            print(f"  skip {path}: {e}")
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(small_sets)} clips processed ({saved} saved)...")

    print(f"\nDone — saved {saved} augmented drone clips to {OUT_DIR}")

if __name__ == "__main__":
    main()
