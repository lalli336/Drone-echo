"""
server.py
---------
FastAPI WebSocket server that streams the DroneEcho pipeline in real time.
The frontend (dashboard_live.html) connects and receives JSON frames.

RUN:
  pip install fastapi uvicorn
  python server.py                        # default: NE direction, single scenario
  python server.py --scenario multi_class
  python server.py --scenario crossing --steps 40 --speed 0.5

Then open dashboard_live.html in a browser (or serve it via the /ui route).

WebSocket protocol
------------------
Client connects to ws://localhost:8765/ws
Server sends one JSON frame per pipeline step:

{
  "step":         1,
  "abs_az":       45.3,
  "error":        0.7,
  "came_from":    "NE",
  "going_to":     "SW",
  "sound_class":  "drone",
  "confirmed":    true,
  "source":       "airplane",
  "confidence":   0.87,
  "pan":          45.3,
  "tilt":         10.0,
  "look_bearing": 45.3,
  "lane_sector":  "NE",
  "lane_bearing": 47.2,
  "all_objects":  [{"class": "bird", "confidence": 0.61}],
  "sources":      [{"label": "drone", "azimuth": 45.3}]   // all active sources
}

After the last step, the server sends: {"done": true, "total_steps": N}
Client can send  {"cmd": "restart"}  to restart the simulation.
Client can send  {"cmd": "scenario", "name": "crossing"}  to switch scenarios.
"""

import asyncio
import json
import argparse
import numpy as np

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from sim.world       import FakeMicArray, FakeCamera
from sim.direction   import estimate_azimuth, DigitalCompass
from sim.recognition import AudioClassifierStub, fuse
from sim.visual      import VisualDetectorStub
from sim.lane        import LanePredictor
from sim.scenarios   import get_scenario, list_scenarios, Scenario

app = FastAPI(title="DroneEcho Live Server")

# ── Serve the live dashboard ──────────────────────────────────────────────────

@app.get("/")
async def root():
    return FileResponse("dashboard_live.html")


# ── Pipeline runner ───────────────────────────────────────────────────────────

class PipelineRunner:
    def __init__(self, scenario_name="single", n_steps=30,
                 direction=45.0, drone_heading=0.0):
        self.scenario_name  = scenario_name
        self.n_steps        = n_steps
        self.direction      = direction
        self.drone_heading  = drone_heading
        self._reset()

    def _reset(self):
        self.mics     = FakeMicArray()
        self.compass  = DigitalCompass()
        self.vision   = VisualDetectorStub()
        self.audio    = AudioClassifierStub()
        self.lane     = LanePredictor(model_path="models/lane_lstm.pt")
        self.fake_cam = FakeCamera(fov_deg=60)
        self.history  = []
        self.step_num = 0

        self.scenario = get_scenario(
            self.scenario_name, drone_heading=self.drone_heading)

        # default camera scene for single mode
        self.fake_cam.set_scene([
            ("airplane", 45), ("bird", 55),
            ("car", 200), ("person", 210), ("bird", 300),
        ])

    def set_scenario(self, name: str):
        self.scenario_name = name
        self._reset()

    async def run(self, send_fn):
        """Run pipeline, calling send_fn(dict) for each step."""
        self._reset()

        for step in range(self.n_steps):
            self.step_num = step + 1
            np.random.seed(step)

            # ── advance scenario ───────────────────────────────────────────
            moving_sources  = self.scenario.step()
            current_heading = self.scenario.drone_heading
            primary         = self.scenario.primary
            if primary is None:
                continue

            src       = primary.to_sound_source()
            all_srcs  = [m.to_sound_source() for m in moving_sources]
            true_bearing = primary.azimuth

            self.compass.set_heading(current_heading)

            # update camera scene dynamically
            self.fake_cam.set_scene(
                [(m.label, m.azimuth) for m in moving_sources])

            # ── audio ──────────────────────────────────────────────────────
            signals = (self.mics.record_multi(all_srcs, current_heading, snr_db=20)
                       if len(all_srcs) > 1
                       else self.mics.record(src, current_heading, snr_db=20))

            sound_class  = self.audio.predict(signals, true_label=src.label)
            rel_az       = estimate_azimuth(signals, self.mics.fs)
            heading      = self.compass.get_bearing()
            abs_az       = self.compass.relative_to_absolute(rel_az, heading)
            came_from    = self.compass.angle_to_direction(abs_az)
            going_to     = self.compass.angle_to_direction((abs_az + 180) % 360)

            pan = (abs_az - heading) % 360
            if pan > 180:
                pan -= 360
            look_bearing = self.compass.relative_to_absolute(pan, heading)

            # ── visual ────────────────────────────────────────────────────
            detected = self.vision.detect(self.fake_cam.capture(look_bearing))
            result   = fuse(sound_class, detected)

            # ── lane ──────────────────────────────────────────────────────
            tilt = float(getattr(src, "elevation", 10.0))
            self.lane.update(abs_az, tilt, heading)
            lane_sector, lane_bearing = self.lane.predict()
            self.history.append(abs_az)

            frame = {
                "step":         self.step_num,
                "abs_az":       round(float(abs_az), 2),
                "error":        round(abs((abs_az - true_bearing + 180) % 360 - 180), 2),
                "came_from":    came_from,
                "going_to":     going_to,
                "sound_class":  sound_class,
                "confirmed":    bool(result["confirmed"]),
                "class_match":  bool(result.get("class_match", False)),
                "mismatch":     result.get("mismatch"),
                "source":       result.get("source") or "",
                "confidence":   round(float(result.get("confidence", 0)), 3),
                "pan":          round(float(pan), 2),
                "tilt":         round(tilt, 2),
                "look_bearing": round(float(look_bearing), 2),
                "lane_sector":  lane_sector,
                "lane_bearing": lane_bearing,
                "all_objects":  result.get("all_objects", []),
                "sources": [
                    {"label": m.label, "azimuth": round(m.azimuth, 1)}
                    for m in moving_sources
                ],
                "history":      [round(b, 1) for b in self.history[-20:]],
                "drone_heading": round(float(current_heading), 1),
            }
            await send_fn(frame)
            await asyncio.sleep(0.05)  # small yield so other tasks can run

        await send_fn({"done": True, "total_steps": self.n_steps})


# ── WebSocket endpoint ────────────────────────────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    runner = PipelineRunner()

    async def send(data: dict):
        await ws.send_text(json.dumps(data))

    # send available scenarios on connect
    await send({"type": "init", "scenarios": list_scenarios()})

    run_task = asyncio.create_task(runner.run(send))

    try:
        while True:
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=0.05)
                msg = json.loads(raw)

                if msg.get("cmd") == "restart":
                    run_task.cancel()
                    runner._reset()
                    run_task = asyncio.create_task(runner.run(send))

                elif msg.get("cmd") == "scenario":
                    name = msg.get("name", "single")
                    if name in list_scenarios():
                        run_task.cancel()
                        runner.set_scenario(name)
                        await send({"type": "scenario_changed", "name": name})
                        run_task = asyncio.create_task(runner.run(send))

                elif msg.get("cmd") == "stop":
                    run_task.cancel()

            except asyncio.TimeoutError:
                pass  # no message, keep running

    except WebSocketDisconnect:
        run_task.cancel()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario",  default="single",
                    choices=list_scenarios())
    ap.add_argument("--steps",     type=int,   default=30)
    ap.add_argument("--direction", type=float, default=45.0)
    ap.add_argument("--heading",   type=float, default=0.0)
    ap.add_argument("--host",      default="127.0.0.1")
    ap.add_argument("--port",      type=int,   default=8765)
    args = ap.parse_args()

    print(f"DroneEcho live server → ws://{args.host}:{args.port}/ws")
    print(f"Dashboard            → http://{args.host}:{args.port}/")
    print(f"Scenario: {args.scenario}  |  Steps: {args.steps}\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
