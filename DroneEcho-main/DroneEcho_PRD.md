# DroneEcho — Product Requirements Document

**Version:** 2.0
**Date:** June 2026
**Authors:** AI Interns
**Status:** Demo Ready

---

## 1. Overview

DroneEcho is an AI-powered perception system mounted **on a drone** that gives it the ability to detect and identify objects in its surroundings using sound. As the drone flies, it continuously listens for sounds using a microphone array. When it hears something, it automatically calculates the direction of the source, pans its camera toward it, identifies what the object is, and predicts where it is heading.

The system gives the drone **360° acoustic awareness** — it can detect and respond to objects it cannot yet see, in any direction, in real time.

---

## 2. Problem Statement

Drones today rely almost entirely on cameras and visual sensors to perceive their environment. This has a fundamental limitation: **the camera can only see what it is already pointing at.**

By the time an object appears in the camera frame, the drone may have already passed it. Sound, on the other hand, travels in all directions simultaneously and reaches the drone regardless of where the camera is pointing.

DroneEcho solves this by giving the drone an "ear" — it hears something first, finds where it is, looks at it, and identifies it. This allows the drone to proactively respond to its environment rather than reactively.

---

## 3. Use Case

A drone is flying autonomously on a mission (surveillance, inspection, search & rescue, or monitoring). As it flies:

- It hears a sound from any direction (another drone, a vehicle, a person, an animal)
- It locates the direction of that sound using its microphone array
- It rotates its camera to face the source
- It identifies what the object is using computer vision
- It predicts the object's flight path or movement direction
- It logs the detection with bearing, object type, and trajectory

The drone operator or the autonomous system can then decide what action to take based on the detection.

---

## 4. Goals

- Detect sound sources in the drone's surroundings in real time across 360°
- Determine the **direction the sound is coming from** and **heading toward** using a compass bearing (N, NE, SW, etc.)
- Automatically pan the drone's camera toward that direction
- Identify the object making the sound using AI image recognition
- Confirm the detection by cross-referencing what was heard with what was seen
- Predict the **flight path / movement lane** of the detected object over time

---

## 5. System Overview

The system works as a pipeline — each step feeds into the next:

```
Drone flying → Mic array hears sound
        ↓
Is it an object of interest?  →  No (background noise) → Keep listening
        ↓ Yes
Calculate direction (azimuth + elevation) using GCC-PHAT
        ↓
Convert to absolute compass bearing (N / NE / SW / etc.)
        ↓
Pan camera to that bearing
        ↓
Identify the object visually (YOLO AI)
        ↓
Confirm: camera sees the source → Object identified
        ↓
Predict movement lane using bearing history (LSTM AI)
        ↓
Report: object type · direction · confidence · predicted path
```

---

## 6. Key Components

| Component | What It Does |
|-----------|-------------|
| **Microphone Array** | 4 microphones in a cross pattern — captures sound from all directions simultaneously |
| **Direction Finding (GCC-PHAT)** | Measures the tiny time difference between when each mic hears the sound → calculates exact angle |
| **Digital Compass** | Converts the relative mic angle into an absolute world bearing (e.g. 45° = North-East) |
| **Audio AI (CNN)** | Classifies the sound — is it a drone, vehicle, bird, or background noise? Acts as the gatekeeper |
| **Camera Pan/Tilt** | Rotates the camera to face the sound source direction |
| **Visual AI (YOLO)** | Identifies the object in the camera frame once pointed at it |
| **Audio-Visual Fusion** | Confirms the detection — what we heard + what we see = identified object |
| **Lane Predictor (LSTM)** | Watches the direction readings over time and predicts which way the object is moving |

---

## 7. Current Status

### ✅ Completed

| Milestone | Detail |
|-----------|--------|
| System architecture | Full pipeline designed and documented |
| Direction-finding (GCC-PHAT) | **0.4° mean error** — verified across all 8 compass directions |
| Digital compass integration | Relative angles → absolute world bearings |
| End-to-end simulation | Full pipeline running on laptop — no hardware required |
| Audio CNN trained | **98% precision, 98% recall** on validation set (49,738 samples, Kaggle T4 GPU) |
| YOLOv8 integration | Pretrained object detection — identifies person, car, bird, airplane, etc. |
| Audio-visual fusion | Confirms detection by matching sound source to visible object |
| LSTM lane predictor | **93% sector accuracy**, 7.2° mean bearing error — all 8 directions |
| Live visualization | Real-time dashboard — compass, camera FOV, object panel, bearing history |
| Multi-object handling | Primary + secondary objects ranked by confidence + frame centrality |

### 🔲 Remaining

| Milestone | Detail |
|-----------|--------|
| Hardware integration | Real 4-mic array, pan/tilt gimbal, magnetometer |
| Live drone feed | Replace simulation with real sensor data |

---

## 8. Proposed Project Timeline

| Week | Phase | Deliverable |
|------|-------|-------------|
| **Week 1–2** | ✅ Architecture & Simulation | Working pipeline, direction finding proven (0.4° error) |
| **Week 3–4** | ✅ Data Pipeline | 49,738 samples preprocessed, ready for training |
| **Week 5–6** | ✅ Model Training | Audio CNN (98% recall), YOLO integrated, LSTM (93% accuracy) |
| **Week 7–8** | ✅ Demo & Visualization | Full real-time dashboard, all directions verified |
| **Week 9–10** | 🔲 Hardware | Real mic array, gimbal, live drone feed |

---

## 9. Technical Approach

### Why sound-first?
Sound reaches the drone from all directions simultaneously. A camera can only see what it is already pointing at. By using sound to trigger and direct the camera, the system reacts faster and covers 360° — the drone never misses something because it was looking the wrong way.

### Why simulation first?
The full pipeline was built and tested in simulation before any hardware was purchased. This proved the core algorithms work (0.4° direction accuracy) and de-risked the project completely before spending on hardware.

### Why Kaggle for training?
Training AI models requires significant GPU compute. We used Kaggle's free GPU tier (16 GB T4, 30 hrs/week) with datasets already hosted there — zero cost, no local hardware needed.

### Why GCC-PHAT for direction finding?
GCC-PHAT (Generalised Cross-Correlation with Phase Transform) is the industry standard for acoustic direction finding. It is lightweight (runs in milliseconds on CPU), has no training requirement, and achieves sub-degree accuracy — making it ideal for real-time drone deployment.

---

## 10. Success Metrics

| Metric | Target | Achieved |
|--------|--------|---------|
| Direction accuracy | < 5° error | ✅ **0.4° mean error** |
| Audio detection precision | > 90% | ✅ **98%** |
| Audio detection recall | > 85% | ✅ **98%** |
| Lane prediction accuracy | > 80% correct sector | ✅ **93%** |
| Camera pan response | < 1 second after sound | ✅ Instant (simulation) |
| All compass directions | All 8 sectors working | ✅ Verified |

---

## 11. Known Limitations

| Limitation | Detail | Plan |
|-----------|--------|------|
| Cross-domain audio generalisation | Model trained on specific drone recordings; performance varies on different drone types/mic setups | Fine-tune on target drone audio during hardware phase |
| Simulation vs real world | All results from simulation; real-world performance not yet measured | Hardware integration phase |
| LSTM trained on synthetic data | Trajectory data is synthetically generated; real flight paths may differ | Collect real trajectory data during hardware testing |

---

## 12. Out of Scope (Current Phase)

- Specific hardware selection (drone model, mic array model)
- Deployment to production drone
- Multi-drone tracking
- GPS integration
- Night vision / thermal camera

These will be addressed once the core AI pipeline is validated on real hardware.

---

*Document prepared by the DroneEcho intern team, June 2026.*
