"""
run_sim.py
----------
End-to-end simulation of the full DroneEcho pipeline:

    sound source -> mic array -> GCC-PHAT azimuth -> compass (absolute bearing)
        -> pan camera -> object detection -> audio+visual fusion
        -> LSTM lane predictor -> report

Two modes:
  python run_sim.py            # simulation mode (fake camera, stub classifier)
  python run_sim.py --yolo     # real YOLOv8 on test images
"""

import argparse
import numpy as np

from sim.world       import SoundSource, FakeMicArray, FakeCamera
from sim.direction   import estimate_azimuth, DigitalCompass
from sim.visual      import VisualDetector, VisualDetectorStub, make_fake_frame
from sim.recognition import AudioClassifier, AudioClassifierStub, fuse
from sim.lane        import LanePredictor


class CameraController:
    """Turns an absolute bearing into a camera pan/tilt command."""
    def __init__(self):
        self.pan = self.tilt = 0.0

    def point_to(self, abs_azimuth, elevation, heading):
        pan = (abs_azimuth - heading) % 360
        if pan > 180:
            pan -= 360
        self.pan, self.tilt = pan, max(-90, min(90, elevation))
        return self.pan, self.tilt


def run_scenario(source, drone_heading, scene, snr_db=20.0, seed=0,
                 audio_clf=None, vision=None, fake_camera=None,
                 lane_predictor=None):
    np.random.seed(seed)

    mics    = FakeMicArray()
    compass = DigitalCompass()
    cam_ctl = CameraController()

    compass.set_heading(drone_heading)
    if fake_camera:
        fake_camera.set_scene(scene)

    # ── AUDIO STAGE ──────────────────────────────────────────────────────────
    signals     = mics.record(source, drone_heading, snr_db=snr_db)
    sound_class = audio_clf.predict(signals, true_label=source.label)

    if audio_clf.should_ignore(sound_class):
        print(f"\n=== {source.label} @ {source.azimuth}° "
              f"— classified AMBIENT, ignoring ===")
        return None

    rel_az    = estimate_azimuth(signals, mics.fs)
    heading   = compass.get_bearing()
    abs_az    = compass.relative_to_absolute(rel_az, heading)
    came_from = compass.angle_to_direction(abs_az)
    going_to  = compass.angle_to_direction((abs_az + 180) % 360)

    # ── VISUAL STAGE ─────────────────────────────────────────────────────────
    pan, tilt    = cam_ctl.point_to(abs_az, source.elevation, heading)
    look_bearing = compass.relative_to_absolute(pan, heading)

    if fake_camera:
        camera_output = fake_camera.capture(look_bearing)
        detected      = vision.detect(camera_output)
    else:
        frame    = make_fake_frame()
        detected = vision.detect(frame)

    result = fuse(sound_class, detected)

    # ── LANE PREDICTION STAGE ─────────────────────────────────────────────────
    lane_sector = None
    lane_bearing = None
    if lane_predictor:
        lane_predictor.update(abs_az, source.elevation, heading)
        lane_sector, lane_bearing = lane_predictor.predict()

    # ── REPORT ───────────────────────────────────────────────────────────────
    err = abs((abs_az - source.azimuth + 180) % 360 - 180)
    print(f"\n{'='*62}")
    print(f"  Source           : {source.label} at true bearing {source.azimuth}°")
    print(f"  Drone heading    : {drone_heading}°  |  SNR: {snr_db} dB")
    print(f"  Sound class      : {sound_class}")
    print(f"  Estimated bearing: {abs_az:6.1f}°  "
          f"(true {source.azimuth}°, error {err:.1f}°)")
    print(f"  Echo came FROM   : {came_from}   →  going TOWARD: {going_to}")
    print(f"  Camera pan/tilt  : {pan:.1f}° / {tilt:.1f}°")
    print(f"  Objects in view  : {detected if detected else 'none'}")
    if result['confirmed']:
        print(f"  ✅ CONFIRMED  : {result['source']} "
              f"(confidence {result['confidence']})")
        if result.get('all_objects'):
            others = ', '.join(f"{o['class']} ({o['confidence']})"
                               for o in result['all_objects'])
            print(f"  📷 Also in frame: {others}")
    else:
        print(f"  ❌ UNCONFIRMED: nothing visible in frame")

    if lane_sector:
        print(f"  🛤  Predicted lane: heading {lane_sector} "
              f"(~{lane_bearing}°)")
    else:
        print(f"  🛤  Lane prediction: need {10 - len(lane_predictor.history if lane_predictor else [])} more readings")

    print(f"{'='*62}")
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", action="store_true",
                    help="Use real YOLOv8 instead of fake camera stub")
    args = ap.parse_args()

    # ── choose audio classifier ────────────────────────────────────────────
    audio_clf = AudioClassifierStub()   # sim mode
    # audio_clf = AudioClassifier()     # live mode — uncomment for real mic

    # ── choose visual detector ─────────────────────────────────────────────
    if args.yolo:
        print("Loading real YOLOv8...")
        vision      = VisualDetector(model_size="yolov8n.pt")
        fake_camera = None
    else:
        vision      = VisualDetectorStub()
        fake_camera = FakeCamera(fov_deg=60)

    # ── lane predictor ─────────────────────────────────────────────────────
    lane = LanePredictor(model_path="models/lane_lstm.pt")

    # ── world scene — objects at various bearings ──────────────────────────
    # (label, absolute bearing) — what the fake camera sees
    scene = [
        ("airplane", 45),   # drone-type object NE
        ("car",      200),  # vehicle S
        ("bird",     300),  # animal NW
        ("person",   130),  # person SE
    ]

    # ── 4 scenarios — one per non-ambient class ────────────────────────────
    print("\n" + "="*62)
    print("  DroneEcho — Full Pipeline Simulation (5-class model)")
    print("="*62)

    scenarios = [
        ("drone",   45,  10, 0),
        ("vehicle", 200, -5, 0),
        ("animal",  300, 20, 0),
        ("person",  130,  5, 0),
    ]
    errors = []
    for i, (label, bearing, elev, heading) in enumerate(scenarios):
        src = SoundSource(label, azimuth_deg=bearing,
                          elevation_deg=elev, freq=180)
        err = run_scenario(
            src, drone_heading=heading, scene=scene,
            snr_db=20, seed=i,
            audio_clf=audio_clf, vision=vision,
            fake_camera=fake_camera, lane_predictor=lane
        )
        if err is not None:
            errors.append(err)

    if errors:
        print(f"\nMean azimuth error : {np.mean(errors):.1f}°")
        print(f"Lane model history : {len(lane.history)} readings buffered")


if __name__ == "__main__":
    main()
