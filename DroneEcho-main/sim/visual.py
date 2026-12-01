"""
visual.py
---------
YOLOv8-based visual object detector.

When the audio CNN hears a drone, the camera pans to that direction and this
module runs on the captured frame to identify WHAT is making the sound.

In simulation mode:  FakeCamera returns a list of objects — this module wraps
                     them in the same format as real YOLO output so the rest
                     of the pipeline stays identical.

In live mode:        A real camera frame (numpy array) is passed in and YOLO
                     runs inference on it.

YOLO classes we care about (subset of COCO 80-class):
  - person, bicycle, car, motorcycle, bus, truck  (vehicles/people)
  - bird, cat, dog                                (animals)
  - airplane, helicopter                          (aerial)
  - drone is NOT in COCO — we handle that via audio confirmation

Usage:
  detector = VisualDetector()           # downloads yolov8n.pt (~6MB) on first run
  results  = detector.detect(frame)     # frame = numpy HxWx3 BGR image
"""

import numpy as np

# Objects YOLO might see that are relevant to our use case
RELEVANT_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "bird", "cat", "dog", "airplane", "helicopter", "boat",
    "kite", "sports ball",
}

# Map YOLO class names → our simplified labels for fusion
YOLO_TO_LABEL = {
    "airplane":   "airplane",
    "helicopter": "helicopter",
    "bird":       "bird",
    "person":     "person",
    "car":        "car",
    "truck":      "truck",
    "motorcycle": "motorcycle",
    "bus":        "bus",
    "bicycle":    "bicycle",
    "boat":       "boat",
    "kite":       "kite",
}


class VisualDetector:
    """
    Real YOLOv8 detector. Downloads yolov8n.pt (~6 MB) on first use.
    Use yolov8s.pt or yolov8m.pt for better accuracy (larger download).
    """
    def __init__(self, model_size="yolov8n.pt", conf_threshold=0.3):
        """
        model_size options:
          yolov8n.pt  — nano,  fastest,  least accurate  (~6 MB)
          yolov8s.pt  — small, balanced                  (~22 MB)
          yolov8m.pt  — medium, more accurate            (~50 MB)
        """
        from ultralytics import YOLO
        print(f"  [VisualDetector] loading {model_size} ...")
        self.model = YOLO(model_size)
        self.conf  = conf_threshold
        print(f"  [VisualDetector] ready | conf threshold: {conf_threshold}")

    def detect(self, frame):
        """
        frame   : numpy array (H x W x 3, BGR or RGB)
        returns : list of dicts sorted by confidence
                  [{"class": "bird", "confidence": 0.87, "bbox": [x1,y1,x2,y2]}, ...]
        """
        results = self.model(frame, verbose=False, conf=self.conf)
        objects = []
        for r in results:
            for box in r.boxes:
                label = self.model.names[int(box.cls)]
                mapped = YOLO_TO_LABEL.get(label, label)
                objects.append({
                    "class":      mapped,
                    "confidence": round(float(box.conf), 3),
                    "bbox":       [round(v, 1) for v in box.xyxy[0].tolist()],
                })
        return sorted(objects, key=lambda x: -x["confidence"])

    def detect_center_object(self, frame):
        """
        Returns the highest-confidence object near the frame centre.
        Useful when the camera has already panned to the sound source —
        the target should be roughly centred in frame.
        """
        all_objects = self.detect(frame)
        if not all_objects:
            return None

        h, w = frame.shape[:2]
        cx, cy = w / 2, h / 2

        def centre_dist(obj):
            x1, y1, x2, y2 = obj["bbox"]
            ox, oy = (x1 + x2) / 2, (y1 + y2) / 2
            return ((ox - cx) ** 2 + (oy - cy) ** 2) ** 0.5

        # weight by confidence and proximity to centre
        scored = sorted(all_objects,
                        key=lambda o: -o["confidence"] / (1 + centre_dist(o) / 100))
        return scored[0]


class VisualDetectorStub:
    """
    Simulation stub — wraps FakeCamera output in the same dict format as
    the real detector so the pipeline doesn't need to change.
    """
    def detect(self, camera_objects):
        # camera_objects already in the right format from FakeCamera.capture()
        return camera_objects

    def detect_center_object(self, camera_objects):
        return camera_objects[0] if camera_objects else None


def make_fake_frame(width=640, height=480):
    """
    Generate a blank fake camera frame for simulation.
    In live mode this is replaced by a real camera capture.
    """
    return np.zeros((height, width, 3), dtype=np.uint8)
