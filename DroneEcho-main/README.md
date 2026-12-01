
# DroneEcho — Acoustic Detection & Direction Finding

An AI-powered perception system that gives a drone **360° acoustic awareness**. The drone listens for sounds using a 4-microphone array, classifies the source (drone / vehicle / person / animal / ambient), finds its direction, pans the camera toward it, identifies the object visually, and predicts its movement lane — all in real time.

## Pipeline                     

```
Mic array (4 ch, 10 cm spacing)
    → Audio CNN  : is this worth reacting to? (ambient → ignore)
        → GCC-PHAT : estimate relative azimuth from time delays
            → Digital compass : convert to absolute bearing (N/NE/SW...)
                → Camera pans to that bearing
                    → YOLOv8 : identify the object visually
                        → Fusion : audio + visual must agree to confirm
                            → LSTM : predict movement lane (8 compass sectors)
                                → Dashboard : display everything live
```

---

## Current Performance

| Metric | Result | Notes |
|---|---|---|
| Audio CNN accuracy | **96%** | 5-class, propeller-noise-augmented |
| Audio CNN ambient recall | **97%** | False-alarm suppression |
| GCC-PHAT direction error | **0.4° mean** | Simulated mic array, 20 dB SNR |
| LSTM lane sector accuracy | **92%** | 8 compass sectors |
| LSTM bearing error | **4.66° median / 9.1° mean** | 200-trial test set |

> All numbers are from the simulation pipeline. Hardware validation is the next step — see [What's Next](#whats-next).

---

## Setup

**Requirements:** Python 3.10+ (tested on 3.10)

```bash
git clone <repo-url>
cd DroneEcho

pip install -r requirements.txt
```

> **GPU training (optional):** Install the CUDA-enabled PyTorch wheel *before* running `pip install -r requirements.txt`. See the comment at the top of `requirements.txt`.

---

## Running the Project

### 1. Quick simulation (terminal output)

Runs the full pipeline once for four source classes and prints results.

```bash
python run_sim.py
```

Uses the trained models (`models/multiclass_cnn.pt`, `models/lane_lstm.pt`) and a simulated camera stub — no real hardware needed.

```bash
python run_sim.py --yolo    # swap in real YOLOv8 on test images instead of stub
```

### 2. Matplotlib live dashboard

A real-time animated plot showing the bearing, lane prediction, and audio/visual state across 30+ steps.

```bash
python visualize.py                    # default: drone approaching from NE
python visualize.py --direction 270    # source coming from West
python visualize.py --speed 0.5        # slow-motion for demos
python visualize.py --scenario crossing          # two sources crossing
python visualize.py --scenario multi_class       # four simultaneous sources
python visualize.py --scenario approach_retreat  # U-turn test
python visualize.py --scenario dynamic_heading   # drone itself rotates
python visualize.py --scenario spiral_approach   # rising elevation
```

### 3. Live web dashboard (recommended for demos)

A browser-based dashboard with WebSocket streaming. Supports scenario switching and restart from the UI.

```bash
pip install fastapi uvicorn   # if not already installed
python server.py
```

Then open **http://localhost:8765** in a browser.

Options:
```bash
python server.py --scenario multi_class   # start in a specific scenario
python server.py --steps 60               # longer run
python server.py --host 0.0.0.0           # expose on LAN
```

### 4. Systematic evaluation

Runs the full test grid (8 directions × 5 SNR levels × 4 source classes × 4 drone headings × 20 trials = 12,800 trials) and prints a summary table.

```bash
python eval.py               # full eval (~5 min)
python eval.py --quick       # fast check: 8 dirs × 20dB × 5 trials
python eval.py --out results.json   # save raw trial data
```

---

## Project Structure

```
DroneEcho/
│
├── sim/                        # Core pipeline modules
│   ├── world.py                # FakeMicArray, FakeCamera, SoundSource
│   ├── direction.py            # GCC-PHAT + DigitalCompass (absolute bearing math)
│   ├── recognition.py          # AudioClassifier (5-class CNN) + fusion logic
│   ├── visual.py               # VisualDetector (YOLOv8) + VisualDetectorStub
│   ├── lane.py                 # LaneLSTM + LanePredictor (8-sector path prediction)
│   ├── scenarios.py            # 6 named multi-source test scenarios
│   └── mic_live.py             # LiveMicArray — real mic input, drop-in for FakeMicArray
│
├── data/
│   ├── download_kaggle.py      # Fetch ESC-50 + drone audio datasets from Kaggle
│   ├── preprocess.py           # Audio → mel-spectrograms (binary classifier dataset)
│   ├── build_dataset.py        # Balanced binary dataset builder
│   ├── build_multiclass.py     # Balanced 5-class dataset builder
│   ├── gen_propeller_noise.py  # Synthetic propeller noise augmentation
│   └── augment.py              # General audio augmentation helpers
│
├── models/
│   ├── audio_cnn.pt            # Binary drone/no-drone classifier (legacy)
│   ├── multiclass_cnn.pt       # 5-class audio classifier (active)
│   └── lane_lstm.pt            # LSTM lane predictor (active)
│
├── run_sim.py                  # Entry point: end-to-end terminal simulation
├── server.py                   # Entry point: FastAPI WebSocket server
├── visualize.py                # Entry point: matplotlib live dashboard
├── eval.py                     # Entry point: systematic evaluation
├── train_audio_cnn.py          # Training script: binary CNN (legacy)
├── train_multiclass_cnn.py     # Training script: 5-class CNN
├── train_lane_lstm.py          # Training script: LSTM lane predictor
├── test_model.py               # Overfitting / unseen-data sanity checks
├── requirements.txt            # All Python dependencies
└── DroneEcho_PRD.md            # Product requirements document
```

---

## Retraining Models

The trained weights are already in `models/` — you only need this section if you want to improve them.

### Step 1 — Download raw audio datasets

```bash
# Requires a Kaggle API token at ~/.kaggle/kaggle.json
python data/download_kaggle.py
```

Downloads ESC-50 + three drone audio datasets into `data/raw/`.

### Step 2 — Build the training dataset

```bash
python data/build_multiclass.py
# → writes data/processed/dataset_multiclass.npz
```

### Step 3 — Train the audio CNN

```bash
# CPU (smoke test — 2 epochs to verify the pipeline):
python train_multiclass_cnn.py --epochs 2

# GPU (Kaggle T4, full training):
python train_multiclass_cnn.py --epochs 50
# → overwrites models/multiclass_cnn.pt
```

### Step 4 — Train the LSTM

The LSTM uses **synthetic trajectories** (no dataset needed):

```bash
python train_lane_lstm.py                          # default: 50k samples, 30 epochs
python train_lane_lstm.py --epochs 100 --samples 100000   # longer run
# → overwrites models/lane_lstm.pt
```

---

## Hardware Integration

All simulation classes in `sim/` have real-hardware drop-ins that use the **exact same interface**, so the rest of the pipeline stays unchanged.

### Real microphone array → `sim/mic_live.py`

`LiveMicArray` records from any multi-channel USB or built-in mic array and returns signals in the same `{0: S, 1: N, 2: W, 3: E}` dict format as `FakeMicArray`.

```python
from sim.mic_live import LiveMicArray, list_mic_devices

list_mic_devices()     # find your device ID

mics = LiveMicArray(device=2, n_channels=4, fs=44100, duration=0.25)
mics.calibrate()       # point noise at each mic to verify channel mapping

# then run the pipeline exactly as before
signals = mics.record()
from sim.direction import estimate_azimuth
azimuth = estimate_azimuth(signals, mics.fs)
```

Quick live test from the terminal:
```bash
python -m sim.mic_live --list                   # list input devices
python -m sim.mic_live --device 2 --calibrate   # calibrate channel mapping
python -m sim.mic_live --device 2 --test        # stream live azimuth readings
```

In `run_sim.py`, swap the mic array like this:
```python
# was:
mics = FakeMicArray()

# hardware:
from sim.mic_live import LiveMicArray
mics = LiveMicArray(device=2, n_channels=4)
```

### Real camera → `sim/visual.py`

`VisualDetector` wraps YOLOv8 and accepts any `numpy (H, W, 3)` BGR frame:

```python
from sim.visual import VisualDetector
detector = VisualDetector(model_size="yolov8n.pt")
results  = detector.detect(frame)    # same return format as VisualDetectorStub
```

### Real compass sensor

`DigitalCompass` in `sim/direction.py` holds the heading in software. Replace the `set_heading()` call with readings from your physical compass (I2C/UART):

```python
compass.set_heading(your_sensor.read_bearing())
```

---

## What's Next

The simulation pipeline is complete and all models are trained. The remaining work is hardware validation and system integration.

| Task | Description |
|---|---|
| **Mic array hardware** | Source or build a 4-mic array with ~10 cm spacing. Wire into `LiveMicArray` and run `--calibrate` to verify channel mapping. |
| **Compass integration** | Connect an HMC5883L (or equivalent I2C compass) and feed readings into `DigitalCompass.set_heading()`. |
| **Gimbal integration** | Wire pan/tilt values from the pipeline into your gimbal controller (the values are already computed in `server.py` as `pan` and `tilt` per frame). |
| **Camera integration** | Replace `VisualDetectorStub` with `VisualDetector` and feed real camera frames. |
| **Onboard latency test** | Measure end-to-end pipeline latency on the target hardware (Raspberry Pi 4 / Jetson Nano). |
| **Real-world audio CNN** | Record a new training set with the actual mic array (propeller noise + real outdoor ambience) and fine-tune `multiclass_cnn.pt`. |
| **Multi-drone scenarios** | The `multi_class` scenario simulates simultaneous sources — test this with real hardware once single-source is working. |

---

## Tech Stack

| Component | Library |
|---|---|
| Signal processing | NumPy, SciPy — GCC-PHAT, mel-spectrograms |
| Audio feature extraction | librosa |
| Audio classification | PyTorch CNN (`train_multiclass_cnn.py`) |
| Object detection | YOLOv8 (Ultralytics) |
| Path prediction | PyTorch LSTM (`train_lane_lstm.py`) |
| Live dashboard server | FastAPI + uvicorn |
| Offline dashboard | Matplotlib |
| Microphone input | sounddevice |
