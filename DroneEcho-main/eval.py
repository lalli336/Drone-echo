"""
eval.py
-------
Systematic evaluation of the full DroneEcho pipeline.

Tests every combination of:
  • Direction  : 8 compass headings (N, NE, E, SE, S, SW, W, NW)
  • SNR level  : 5, 10, 15, 20, 25 dB
  • Source class: drone, vehicle, person, animal
  • Drone heading: 0°, 90°, 180°, 270° (compass independence test)

Reports:
  • GCC-PHAT direction accuracy (mean/median/std error in degrees)
  • Per-direction breakdown
  • Per-SNR breakdown
  • Lane predictor sector accuracy (after ≥10 steps)
  • Audio-visual fusion confirmation rate

RUN:
  python eval.py                    # full eval (~few minutes)
  python eval.py --quick            # 8 directions × single SNR, fast
  python eval.py --out results.json # save raw results to JSON
"""

import argparse
import json
import time
from collections import defaultdict

import numpy as np

from sim.world       import SoundSource, FakeMicArray, FakeCamera
from sim.direction   import estimate_azimuth, DigitalCompass
from sim.recognition import AudioClassifierStub, fuse
from sim.visual      import VisualDetectorStub
from sim.lane        import LanePredictor

# -- Test grid -----------------------------------------------------------------

DIRECTIONS   = [0, 45, 90, 135, 180, 225, 270, 315]
DIR_NAMES    = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
SNR_LEVELS   = [5, 10, 15, 20, 25]         # dB
SOURCE_TYPES = ["drone", "vehicle", "person", "animal"]
HEADINGS     = [0, 90, 180, 270]           # drone headings to test
TRIALS       = 20                          # repetitions per cell (different seeds)

QUICK_SNR    = [20]
QUICK_TRIALS = 5


# -- Camera scene (objects at known bearings for fusion testing) ---------------

CAMERA_SCENE = [
    ("airplane", 45),
    ("car",      200),
    ("person",   130),
    ("bird",     300),
]

# -- Run a single trial --------------------------------------------------------

def run_trial(true_bearing, snr_db, label, drone_heading, seed):
    """Returns dict of metrics for one trial."""
    np.random.seed(seed)

    mics    = FakeMicArray()
    compass = DigitalCompass()
    vision  = VisualDetectorStub()
    audio   = AudioClassifierStub()
    camera  = FakeCamera(fov_deg=60)
    camera.set_scene(CAMERA_SCENE)

    compass.set_heading(drone_heading)
    src = SoundSource(label, azimuth_deg=true_bearing,
                      elevation_deg=10, freq=200)

    signals     = mics.record(src, drone_heading, snr_db=snr_db)
    sound_class = audio.predict(signals, true_label=label)

    rel_az  = estimate_azimuth(signals, mics.fs)
    heading = compass.get_bearing()
    abs_az  = compass.relative_to_absolute(rel_az, heading)

    # wrap-aware error
    error = abs((abs_az - true_bearing + 180) % 360 - 180)

    # fusion
    pan = (abs_az - heading) % 360
    if pan > 180:
        pan -= 360
    look_bearing = compass.relative_to_absolute(pan, heading)
    detected     = vision.detect(camera.capture(look_bearing))
    result       = fuse(sound_class, detected)

    return {
        "true_bearing": true_bearing,
        "est_bearing":  float(abs_az),
        "error":        float(error),
        "snr_db":       snr_db,
        "label":        label,
        "drone_heading": drone_heading,
        "confirmed":    result["confirmed"],
        "sound_class":  sound_class,
    }


# -- Lane predictor eval -------------------------------------------------------

def eval_lane(n_trials=200):
    """
    Evaluate LSTM lane predictor using the same trajectory generators
    used during training so the test distribution matches.
    """
    from sim.lane import SEQ_LEN
    from train_lane_lstm import make_dataset

    predictor = LanePredictor(model_path="models/lane_lstm.pt")
    correct   = 0
    total     = 0
    errors    = []

    # generate test sequences using the same pipeline as training
    X, y_sector, y_bearing = make_dataset(n_samples=n_trials, seed=9999)

    sector_names = ["N","NE","E","SE","S","SW","W","NW"]

    for i in range(len(X)):
        predictor.reset()
        # feed the SEQ_LEN steps into the predictor
        for step in X[i]:
            az   = float(step[0]) * 360.0
            elev = float(step[1]) * 90.0
            hdg  = float(step[2]) * 360.0
            predictor.update(az, elev, hdg)

        pred_sector, pred_bearing = predictor.predict()
        if pred_sector is None:
            continue

        true_sector_idx = int(y_sector[i])
        pred_idx        = sector_names.index(pred_sector)
        if pred_idx == true_sector_idx:
            correct += 1
        total += 1

        if pred_bearing is not None:
            true_bearing = float(y_bearing[i]) * 360.0
            err = abs((pred_bearing - true_bearing + 180) % 360 - 180)
            errors.append(err)

    acc = correct / total if total else 0
    return {
        "sector_accuracy": round(acc, 4),
        "mean_bearing_error": round(float(np.mean(errors)), 2) if errors else None,
        "median_bearing_error": round(float(np.median(errors)), 2) if errors else None,
        "n_evaluated": total,
    }


# -- Summary helpers -----------------------------------------------------------

def _stats(errors):
    if not errors:
        return {}
    e = np.array(errors)
    return {
        "mean":   round(float(e.mean()),   2),
        "median": round(float(np.median(e)), 2),
        "std":    round(float(e.std()),    2),
        "p90":    round(float(np.percentile(e, 90)), 2),
        "min":    round(float(e.min()),    2),
        "max":    round(float(e.max()),    2),
    }


def print_table(title, rows, col_headers, row_headers, fmt=".2f"):
    """Print a grid table to stdout."""
    print(f"\n-- {title} {'-'*(55-len(title))}")
    col_w = 8
    print(f"{'':12s}" + "".join(f"{h:>{col_w}s}" for h in col_headers))
    for rh, row in zip(row_headers, rows):
        vals = "".join(f"{v:>{col_w}{fmt}}" if v is not None else f"{'N/A':>{col_w}s}"
                       for v in row)
        print(f"  {rh:10s}{vals}")


# -- Main eval -----------------------------------------------------------------

def run_eval(quick=False, out_path=None):
    snr_levels = QUICK_SNR  if quick else SNR_LEVELS
    n_trials   = QUICK_TRIALS if quick else TRIALS
    headings   = [0] if quick else HEADINGS

    print("DroneEcho — Systematic Evaluation")
    print(f"Grid: {len(DIRECTIONS)} dirs × {len(snr_levels)} SNRs × "
          f"{len(SOURCE_TYPES)} classes × {len(headings)} headings × "
          f"{n_trials} trials")
    total_trials = (len(DIRECTIONS) * len(snr_levels) * len(SOURCE_TYPES)
                    * len(headings) * n_trials)
    print(f"Total trials: {total_trials:,}\n")

    results  = []
    seed     = 0
    t0       = time.time()

    for heading in headings:
        for snr in snr_levels:
            for label in SOURCE_TYPES:
                for bearing in DIRECTIONS:
                    for _ in range(n_trials):
                        r = run_trial(bearing, snr, label, heading, seed)
                        results.append(r)
                        seed += 1

    elapsed = time.time() - t0
    print(f"Ran {len(results):,} trials in {elapsed:.1f}s\n")

    # -- Overall stats ---------------------------------------------------------
    all_errors = [r["error"] for r in results]
    confirm    = [r["confirmed"] for r in results]
    stats      = _stats(all_errors)

    print("-- Overall Direction Accuracy --------------------------------")
    print(f"  Mean error   : {stats['mean']}°")
    print(f"  Median error : {stats['median']}°")
    print(f"  Std dev      : {stats['std']}°")
    print(f"  90th pct     : {stats['p90']}°")
    print(f"  Confirmation : {100*sum(confirm)/len(confirm):.1f}%")

    # -- Per-direction table ----------------------------------------------------
    dir_means = []
    for bearing, name in zip(DIRECTIONS, DIR_NAMES):
        errs = [r["error"] for r in results if r["true_bearing"] == bearing]
        dir_means.append(_stats(errs).get("mean"))

    print_table(
        "Mean Error by Direction (°)",
        [dir_means],
        DIR_NAMES,
        ["Mean err"],
    )

    # -- Per-SNR table ---------------------------------------------------------
    snr_rows = []
    for metric in ["mean", "median", "p90"]:
        row = []
        for snr in snr_levels:
            errs = [r["error"] for r in results if r["snr_db"] == snr]
            row.append(_stats(errs).get(metric))
        snr_rows.append(row)

    print_table(
        "Error by SNR Level (°)",
        snr_rows,
        [f"{s}dB" for s in snr_levels],
        ["mean", "median", "p90"],
    )

    # -- Per-class confirmation rate --------------------------------------------
    print("\n-- Confirmation Rate by Source Class -------------------------")
    for label in SOURCE_TYPES:
        sub = [r for r in results if r["label"] == label]
        rate = sum(r["confirmed"] for r in sub) / len(sub)
        bar  = "#" * int(rate * 20)
        print(f"  {label:8s}: {rate*100:5.1f}%  {bar}")

    # -- Heading independence ---------------------------------------------------
    if not quick:
        print("\n-- Mean Error by Drone Heading -------------------------------")
        for h in headings:
            errs = [r["error"] for r in results if r["drone_heading"] == h]
            print(f"  Heading {h:3d}°: {_stats(errs)['mean']:.2f}° mean error")

    # -- Lane predictor --------------------------------------------------------
    print("\n-- Lane Predictor Evaluation ---------------------------------")
    print("  Running 200 trajectory trials...")
    lane_stats = eval_lane(n_trials=200)
    print(f"  Sector accuracy    : {lane_stats['sector_accuracy']*100:.1f}%")
    print(f"  Mean bearing error : {lane_stats['mean_bearing_error']}°")
    print(f"  Median bearing error: {lane_stats['median_bearing_error']}°")

    # -- Save ------------------------------------------------------------------
    summary = {
        "overall":     stats,
        "confirmation_rate": round(sum(confirm)/len(confirm), 4),
        "per_direction": dict(zip(DIR_NAMES, dir_means)),
        "per_snr":     {str(s): _stats([r["error"] for r in results
                                        if r["snr_db"] == s])
                        for s in snr_levels},
        "per_class":   {lbl: round(sum(r["confirmed"] for r in results
                                       if r["label"] == lbl)
                                   / max(1, sum(1 for r in results
                                                if r["label"] == lbl)), 4)
                        for lbl in SOURCE_TYPES},
        "lane":        lane_stats,
        "n_trials":    len(results),
        "elapsed_s":   round(elapsed, 1),
    }

    if out_path:
        with open(out_path, "w") as fh:
            json.dump({"summary": summary, "trials": results}, fh, indent=2)
        print(f"\nResults saved → {out_path}")

    print("\n-- Done ------------------------------------------------------")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="Fast run: 8 dirs × 20dB SNR × 5 trials each")
    ap.add_argument("--out",   default=None,
                    help="Save raw results to this JSON file")
    args = ap.parse_args()
    run_eval(quick=args.quick, out_path=args.out)
