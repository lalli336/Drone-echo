"""
download_kaggle.py
------------------
Downloads the datasets we need from Kaggle into data/raw/.

SETUP (one time):
  1. pip install kaggle
  2. kaggle.com -> Profile -> Settings -> API -> "Create New Token"
     -> downloads kaggle.json
  3. Put kaggle.json at:
        Windows:  C:\\Users\\<you>\\.kaggle\\kaggle.json
        Linux/Mac: ~/.kaggle/kaggle.json

RUN:
  python data/download_kaggle.py            # download the default set
  python data/download_kaggle.py --search   # just search, download nothing
"""

import argparse
import os
import subprocess
import sys

RAW_DIR = os.path.join(os.path.dirname(__file__), "raw")

# (kaggle-slug, what it's for). Slugs verified live on Kaggle 2026-06.
DATASETS = [
    # Drone acoustic detection — main AUDIO dataset (drone vs not-drone)
    ("amineipad/drone-sound-audio-detection", "DRONE audio (positives+neg)"),
    # Second acoustic drone set (smaller, more variety)
    ("gautamdhawan55/merged-drone", "acoustic drone detection"),
]

# VISUAL datasets — only needed if you TRAIN your own detector.
# We use pretrained YOLOv8 first, so these are optional. Uncomment to fetch.
VISUAL_DATASETS = [
    # YOLOv8-ready, small, top usability — best starter
    ("sshikamaru/drone-yolo-detection", "drone object detection (YOLO)"),
    # Multi-class YOLOv8-ready (bigger, 2.5GB)
    # ("troykueh/multi-class-drone-detection-dataset-yolov8-ready", "multi-class"),
]

VISUAL_HINTS = [
    "Bigger aerial set: banuprasadb/visdrone-dataset (2.2GB)",
    "Drone-vs-bird classification: muhammadsaoodsarwar/drone-vs-bird",
]

SEARCH_TERMS = [
    "drone sound detection",
    "drone audio classification",
    "acoustic direction of arrival",
    "UAV detection sound",
    "drone object detection",
]


def run(cmd):
    print("  $", " ".join(cmd))
    return subprocess.run(cmd).returncode


def check_kaggle():
    try:
        import kaggle  # noqa: F401
    except Exception:
        print("ERROR: kaggle not installed.  ->  pip install kaggle")
        sys.exit(1)
    home = os.path.expanduser("~")
    token = os.path.join(home, ".kaggle", "kaggle.json")
    if not os.path.exists(token):
        print(f"ERROR: kaggle.json not found at {token}")
        print("       Create an API token on kaggle.com and place it there.")
        sys.exit(1)


def search():
    print("== Searching Kaggle (no downloads) ==")
    for term in SEARCH_TERMS:
        print(f"\n--- '{term}' ---")
        # newer kaggle CLI uses `datasets list -s`, older used `datasets search -s`
        if run(["kaggle", "datasets", "list", "-s", term]) != 0:
            run(["kaggle", "datasets", "search", "-s", term])


def _grab(slug, dest, purpose):
    print(f"\n--- {slug}  ({purpose}) ---")
    os.makedirs(dest, exist_ok=True)
    code = run(["kaggle", "datasets", "download", "-d", slug,
                "-p", dest, "--unzip"])
    if code != 0:
        print("  ! failed (slug may have changed). Search Kaggle manually.")


def download(with_visual=False):
    audio_dir = os.path.join(RAW_DIR, "audio")
    print(f"== Downloading AUDIO into {audio_dir} ==")
    for slug, purpose in DATASETS:
        _grab(slug, audio_dir, purpose)

    if with_visual:
        visual_dir = os.path.join(RAW_DIR, "visual")
        print(f"\n== Downloading VISUAL into {visual_dir} ==")
        for slug, purpose in VISUAL_DATASETS:
            _grab(slug, visual_dir, purpose)
    else:
        print("\n(Skipping visual — pass --visual to also fetch image datasets)")

    print("\nOptional bigger sets (Kaggle web UI or add to script):")
    for hint in VISUAL_HINTS:
        print("   *", hint)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true",
                    help="search only, don't download")
    ap.add_argument("--visual", action="store_true",
                    help="also download the image/object-detection datasets")
    args = ap.parse_args()

    check_kaggle()
    if args.search:
        search()
    else:
        download(with_visual=args.visual)
