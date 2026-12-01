"""
gen_propeller_noise.py
----------------------
Generates synthetic drone propeller noise WAV files and mel spectrograms,
then augments the existing processed dataset with propeller samples so the
audio CNN learns to classify them as 'ambient' (ignore).

Physics model
-------------
Propeller noise = blade-passing harmonics + aerodynamic broadband noise.
  f0 = (RPM / 60) * n_blades            # blade passing frequency
  Harmonics: k * f0  for k = 1..7       # amplitude ∝ 1/k
  Broadband: bandpass noise around f0   # aerodynamic whoosh
  AM: slow modulation from blade flap   # 0.5-3 Hz

Typical drone parameters
  RPM: 2000-8000  |  blades: 2, 3, or 4
  f0 range: ~67 Hz (2000 RPM, 2 blades) to ~533 Hz (8000 RPM, 4 blades)

RUN:
  python data/gen_propeller_noise.py               # augment existing dataset
  python data/gen_propeller_noise.py --wav-only    # just save WAVs, no augment
  python data/gen_propeller_noise.py --n 500       # 500 samples (default 1050)
"""

import argparse
import os
import numpy as np
import scipy.io.wavfile as wavfile
from scipy.signal import butter, filtfilt

SR          = 22050
DURATION    = 3          # seconds — matches the CNN's expected input length
N_SAMPLES   = SR * DURATION
N_MELS      = 128
OUT_WAV_DIR = "data/raw/audio/synthetic_propeller"
OUT_DATASET = "data/processed/dataset_multiclass.npz"


# ── Signal synthesis ──────────────────────────────────────────────────────────

def _bandpass(signal, low_hz, high_hz, sr=SR, order=4):
    nyq = sr / 2
    low  = max(20, low_hz)  / nyq
    high = min(nyq - 1, high_hz) / nyq
    if low >= high:
        return signal
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal)


def gen_propeller_signal(rpm=4000, n_blades=4, snr_db=12.0, seed=None):
    """
    Return a (N_SAMPLES,) float32 array of synthetic propeller noise,
    normalised to [-1, 1].
    """
    rng = np.random.default_rng(seed)
    t   = np.linspace(0, DURATION, N_SAMPLES, endpoint=False)

    f0 = (rpm / 60.0) * n_blades

    # ── harmonic stack ────────────────────────────────────────────────────────
    harmonics = np.zeros(N_SAMPLES, dtype=np.float64)
    for k in range(1, 8):
        amplitude = 1.0 / k
        # slight frequency jitter per harmonic (motor imperfections ±1 %)
        jitter = f0 * k * rng.uniform(-0.01, 0.01)
        phase  = rng.uniform(0, 2 * np.pi)
        # slow FM: blade flex causes ±2 % frequency wobble at 1-5 Hz
        fm_depth = f0 * k * 0.02
        fm_rate  = rng.uniform(1.0, 5.0)
        inst_phase = (2 * np.pi * (f0 * k + jitter) * t
                      + fm_depth / (2 * np.pi * fm_rate)
                        * np.sin(2 * np.pi * fm_rate * t)
                      + phase)
        harmonics += amplitude * np.sin(inst_phase)

    peak = np.max(np.abs(harmonics))
    if peak > 0:
        harmonics /= peak

    # ── aerodynamic broadband noise ───────────────────────────────────────────
    broadband = rng.standard_normal(N_SAMPLES)
    broadband = _bandpass(broadband, f0 * 0.3, f0 * 10.0)
    bpeak = np.max(np.abs(broadband))
    if bpeak > 0:
        broadband /= bpeak

    noise_level = 10 ** (-snr_db / 20.0)
    mixed = harmonics + noise_level * broadband

    # ── amplitude modulation (blade flap, airframe resonance) ─────────────────
    am_freq  = rng.uniform(0.5, 3.0)
    am_depth = rng.uniform(0.05, 0.20)
    mixed   *= 1.0 + am_depth * np.sin(2 * np.pi * am_freq * t)

    # ── final normalise ────────────────────────────────────────────────────────
    peak = np.max(np.abs(mixed))
    if peak > 0:
        mixed /= peak

    return mixed.astype(np.float32)


# ── Mel spectrogram (same pipeline as build_multiclass.py) ───────────────────

def to_melspec(audio):
    """float32 audio → normalised mel-dB array (N_MELS, T)."""
    import librosa
    mel    = librosa.feature.melspectrogram(y=audio, sr=SR, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.min()) / (np.ptp(mel_db) + 1e-8)
    return mel_db.astype(np.float32)


# ── Batch generation ──────────────────────────────────────────────────────────

# grid of (rpm, n_blades) configs; varied SNR per sample
_CONFIGS = [
    (rpm, n_blades)
    for rpm       in range(2000, 9000, 1000)   # 2k-8k RPM  (7 values)
    for n_blades  in [2, 3, 4]                 # 3 blade counts
]  # 21 configs × 50 samples each = 1050 total


def generate_batch(n_per_config=50, seed_offset=0):
    """Yield (audio, mel_spec) tuples for all configs."""
    sid = seed_offset
    for rpm, n_blades in _CONFIGS:
        for _ in range(n_per_config):
            snr = float(np.random.default_rng(sid).uniform(5, 25))
            audio = gen_propeller_signal(
                rpm=rpm + int(np.random.default_rng(sid).integers(-300, 300)),
                n_blades=n_blades,
                snr_db=snr,
                seed=sid,
            )
            mel = to_melspec(audio)
            yield audio, mel
            sid += 1


# ── Main ──────────────────────────────────────────────────────────────────────

def save_wavs(n_per_config=50):
    os.makedirs(OUT_WAV_DIR, exist_ok=True)
    sid = 0
    count = 0
    for rpm, n_blades in _CONFIGS:
        for i in range(n_per_config):
            snr = float(np.random.default_rng(sid).uniform(5, 25))
            audio = gen_propeller_signal(
                rpm=rpm + int(np.random.default_rng(sid).integers(-300, 300)),
                n_blades=n_blades,
                snr_db=snr,
                seed=sid,
            )
            fname = f"prop_{rpm}rpm_{n_blades}b_{i:03d}.wav"
            wavfile.write(
                os.path.join(OUT_WAV_DIR, fname),
                SR,
                (audio * 32767).astype(np.int16),
            )
            sid += 1
            count += 1
    print(f"Saved {count} WAVs → {OUT_WAV_DIR}")
    return count


def augment_dataset(n_per_config=50):
    """
    Load existing dataset_multiclass.npz, append propeller mels to the
    'ambient' class, and save back.  Re-balances to the new min-class count.
    """
    if not os.path.exists(OUT_DATASET):
        print(f"ERROR: {OUT_DATASET} not found. Run data/build_multiclass.py first.")
        return

    d       = np.load(OUT_DATASET, allow_pickle=True)
    X_orig  = d["X"]                           # (N, 1, 128, T)
    y_orig  = d["y"]                           # (N,)
    classes = list(d["classes"])               # ["ambient","animal","drone",...]
    ambient_idx = classes.index("ambient")

    print(f"Existing dataset: {X_orig.shape[0]} samples | classes: {classes}")
    print(f"Generating propeller mel spectrograms...")

    mels = []
    total = len(_CONFIGS) * n_per_config
    for i, (_, mel) in enumerate(generate_batch(n_per_config=n_per_config)):
        mels.append(mel[None, :, :])           # (1, 128, T)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{total}...")

    # crop / pad to match existing time dimension
    T_target = X_orig.shape[-1]
    mels_arr = []
    for m in mels:
        T = m.shape[-1]
        if T >= T_target:
            mels_arr.append(m[..., :T_target])
        else:
            pad = np.zeros((*m.shape[:-1], T_target - T), dtype=np.float32)
            mels_arr.append(np.concatenate([m, pad], axis=-1))

    X_new = np.stack(mels_arr)                 # (N_new, 1, 128, T)
    y_new = np.full(len(mels_arr), ambient_idx, dtype=np.int64)

    X_aug = np.concatenate([X_orig, X_new], axis=0)
    y_aug = np.concatenate([y_orig, y_new], axis=0)

    # shuffle but do NOT rebalance — ambient gets more samples intentionally.
    # WeightedRandomSampler in train_multiclass_cnn.py handles the imbalance.
    counts = {c: int((y_aug == i).sum()) for i, c in enumerate(classes)}
    print(f"\nCounts after augment: {counts}")
    print(f"(No rebalancing — WeightedRandomSampler handles imbalance during training)")

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(y_aug))
    X_aug = X_aug[idx]
    y_aug = y_aug[idx]

    np.savez_compressed(OUT_DATASET, X=X_aug, y=y_aug,
                        classes=np.array(classes))
    print(f"\nAugmented dataset saved → {OUT_DATASET}")
    print(f"  Shape: {X_aug.shape}  |  {X_aug.shape[0]} total")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-only", action="store_true",
                    help="Only save WAV files, skip dataset augmentation")
    ap.add_argument("--n", type=int, default=50,
                    help="Samples per RPM/blade config (default 50 → 1050 total)")
    args = ap.parse_args()

    if args.wav_only:
        save_wavs(n_per_config=args.n)
    else:
        save_wavs(n_per_config=args.n)
        print()
        augment_dataset(n_per_config=args.n)
        print("\nNext step: python train_multiclass_cnn.py --epochs 50")
