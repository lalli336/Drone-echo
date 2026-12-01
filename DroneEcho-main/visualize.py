"""
visualize.py  —  DroneEcho live dashboard
Run:
  python visualize.py                   # drone → NE (default)
  python visualize.py --direction 200   # drone → S
  python visualize.py --speed 0.8       # slower for demo
"""

import argparse, time
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import matplotlib.patheffects as pe

from sim.world       import SoundSource, FakeMicArray, FakeCamera
from sim.direction   import estimate_azimuth, DigitalCompass
from sim.visual      import VisualDetectorStub
from sim.recognition import AudioClassifierStub, fuse
from sim.lane        import LanePredictor, sector_to_name
from sim.scenarios   import get_scenario, list_scenarios

# ── palette ───────────────────────────────────────────────────────────────────
BG      = "#0a0e1a"
PANEL   = "#0d1424"
BORDER  = "#1a2744"
TEXT    = "#e2e8f0"
DIM     = "#4a5568"
ACCENT  = "#38bdf8"
GREEN   = "#4ade80"
RED     = "#f87171"
YELLOW  = "#fbbf24"
ORANGE  = "#fb923c"
PURPLE  = "#a78bfa"
LANE_C  = "#fb923c"
CAM_C   = "#fbbf24"

SECTORS = ['N','NE','E','SE','S','SW','W','NW']

# class → accent color
CLASS_COLOR = {
    "drone":   "#f87171",
    "vehicle": "#fbbf24",
    "person":  "#38bdf8",
    "animal":  "#4ade80",
    "ambient": "#4a5568",
}


class DroneEchoViz:
    def __init__(self, speed=0.5):
        self.speed   = speed
        self.history = []
        self.step    = 0

        self.mics     = FakeMicArray()
        self.compass  = DigitalCompass()
        self.vision   = VisualDetectorStub()
        self.audio    = AudioClassifierStub()
        self.lane     = LanePredictor(model_path="models/lane_lstm.pt")
        self.fake_cam = FakeCamera(fov_deg=60)
        self.scene    = [
            ("airplane", 45), ("bird", 55),
            ("car", 200), ("person", 210),
            ("bird", 300),
        ]
        self.fake_cam.set_scene(self.scene)

    # ── layout ────────────────────────────────────────────────────────────────
    def setup_figure(self):
        plt.style.use("dark_background")
        self.fig = plt.figure(figsize=(15, 8), facecolor=BG)
        self.fig.canvas.manager.set_window_title(
            "DroneEcho — Acoustic Detection System")

        # header
        self.fig.text(0.5, 0.97,
                      "DroneEcho  |  Acoustic Detection & Direction Finding",
                      ha="center", va="top", color=TEXT,
                      fontsize=13, fontweight="bold", fontfamily="monospace")

        gs = GridSpec(1, 2, figure=self.fig,
                      left=0.03, right=0.97,
                      top=0.91, bottom=0.05,
                      wspace=0.06)

        # left: compass (large)
        self.ax_polar = self.fig.add_subplot(gs[0, 0], projection="polar")

        # right: info column split into 3 rows
        gs_right = gs[0, 1].subgridspec(3, 1, hspace=0.35,
                                         height_ratios=[1.2, 1.6, 1.6])
        self.ax_status  = self.fig.add_subplot(gs_right[0])
        self.ax_details = self.fig.add_subplot(gs_right[1])
        self.ax_history = self.fig.add_subplot(gs_right[2])

        for ax in [self.ax_status, self.ax_details]:
            ax.set_facecolor(PANEL)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(BORDER); s.set_linewidth(1.2)

        self.ax_history.set_facecolor(PANEL)
        for s in self.ax_history.spines.values():
            s.set_color(BORDER); s.set_linewidth(1.2)

        self._setup_polar()
        plt.ion()
        plt.show()

    def _setup_polar(self):
        ax = self.ax_polar
        ax.set_facecolor(BG)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xticks(np.radians([0,45,90,135,180,225,270,315]))
        ax.set_xticklabels(SECTORS, color=TEXT, fontsize=11,
                           fontfamily="monospace")
        ax.grid(color=BORDER, linewidth=0.8, linestyle="--", alpha=0.7)
        for s in ax.spines.values():
            s.set_color(BORDER)

    # ── update ────────────────────────────────────────────────────────────────
    def update(self, d):
        self._draw_polar(d)
        self._draw_status(d)
        self._draw_details(d)
        self._draw_history(d)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        time.sleep(self.speed)

    # ── compass ───────────────────────────────────────────────────────────────
    def _draw_polar(self, d):
        ax = self.ax_polar
        ax.cla()
        self._setup_polar()
        ax.set_title(f"Compass  [step {self.step}]",
                     color=TEXT, pad=12, fontsize=11,
                     fontfamily="monospace")

        # fading history trail
        for i, b in enumerate(self.history[:-1]):
            alpha = 0.08 + 0.35 * (i / max(len(self.history), 1))
            ax.plot(np.radians(b), 0.80, "o",
                    color=ACCENT, markersize=5, alpha=alpha)

        if not d:
            return

        br  = np.radians(d["abs_az"])
        pr  = np.radians(d["look_bearing"])
        fov = np.radians(30)

        # camera FOV wedge
        thetas = np.linspace(pr - fov, pr + fov, 60)
        ax.fill_between(thetas, 0, 0.95, color=CAM_C, alpha=0.07)
        for edge in [pr - fov, pr + fov]:
            ax.plot([edge, edge], [0, 0.95],
                    color=CAM_C, lw=0.8, alpha=0.4, linestyle="--")

        # lane arrow
        if d["lane_sector"]:
            li  = SECTORS.index(d["lane_sector"])
            lr  = np.radians(li * 45)
            ax.annotate("", xy=(lr, 0.68), xytext=(lr, 0.08),
                        arrowprops=dict(arrowstyle="-|>",
                                        color=LANE_C, lw=1.8,
                                        mutation_scale=13))
            ax.text(lr, 0.72, d["lane_sector"],
                    ha="center", va="bottom", color=LANE_C,
                    fontsize=8, fontfamily="monospace", fontweight="bold",
                    path_effects=[pe.withStroke(linewidth=2, foreground=BG)])

        # bearing arrow
        cls_col = CLASS_COLOR.get(d["sound_class"], ACCENT)
        col     = GREEN if d["confirmed"] else cls_col
        ax.annotate("", xy=(br, 0.90), xytext=(br, 0.06),
                    arrowprops=dict(arrowstyle="-|>", color=col,
                                    lw=3, mutation_scale=18))
        ax.plot(br, 0.90, "o", color=col, markersize=10,
                markeredgecolor=BG, markeredgewidth=1.5, zorder=6)
        ax.text(br, 0.95, f"{d['abs_az']:.0f}°",
                ha="center", va="bottom", color=col,
                fontsize=8, fontfamily="monospace", fontweight="bold",
                path_effects=[pe.withStroke(linewidth=2, foreground=BG)])

        # legend
        handles = [
            mpatches.Patch(color=ACCENT,  label="Bearing"),
            mpatches.Patch(color=CAM_C,   label="Camera FOV"),
            mpatches.Patch(color=LANE_C,  label="Predicted lane"),
        ]
        ax.legend(handles=handles, loc="lower left",
                  bbox_to_anchor=(-0.12, -0.10),
                  fontsize=8, framealpha=0.15,
                  labelcolor=TEXT, frameon=True)

    # ── status banner ─────────────────────────────────────────────────────────
    def _draw_status(self, d):
        ax = self.ax_status
        ax.cla()
        ax.set_facecolor(PANEL)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(BORDER); s.set_linewidth(1.2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)

        if not d:
            ax.text(0.5, 0.5, "● LISTENING",
                    ha="center", va="center", color=DIM,
                    fontsize=14, fontfamily="monospace", fontweight="bold")
            return

        cls   = d["sound_class"].upper()
        col   = CLASS_COLOR.get(d["sound_class"], ACCENT)
        icon  = "✔" if d["confirmed"] else "◉"
        state = "IDENTIFIED" if d["confirmed"] else "TRACKING"
        bg    = "#0a1a0a" if d["confirmed"] else PANEL

        ax.set_facecolor(bg)
        ax.text(0.5, 0.68, f"{icon}  {cls}  {state}",
                ha="center", va="center",
                color=GREEN if d["confirmed"] else col,
                fontsize=14, fontfamily="monospace", fontweight="bold")
        ax.text(0.5, 0.26,
                f"{d['came_from']}  →  {d['going_to']}   ·   "
                f"bearing {d['abs_az']:.1f}°   ·   "
                f"err {d['error']:.1f}°",
                ha="center", va="center", color=DIM,
                fontsize=9, fontfamily="monospace")

    # ── detection details ─────────────────────────────────────────────────────
    def _draw_details(self, d):
        ax = self.ax_details
        ax.cla()
        ax.set_facecolor(PANEL)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(BORDER); s.set_linewidth(1.2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)

        # section title
        ax.text(0.5, 0.96, "Detection Details",
                ha="center", va="top", color=DIM,
                fontsize=8, fontfamily="monospace")

        if not d:
            return

        # left: camera info | right: object info
        # divider
        ax.plot([0.5, 0.5], [0.05, 0.88],
                color=BORDER, lw=1, alpha=0.6)

        # LEFT column — direction & camera
        left = [
            ("CAM PAN",  f"{d['pan']:.1f}°",       CAM_C),
            ("CAM TILT", f"{d['tilt']:.1f}°",       CAM_C),
            ("LANE",     d["lane_sector"] or "...",  LANE_C),
            ("LANE BRG", f"~{d['lane_bearing']}°"
                         if d["lane_bearing"] else "—", LANE_C),
        ]
        # RIGHT column — object
        obj_label = d.get("source", "none") if d["confirmed"] else "searching..."
        obj_col   = GREEN if d["confirmed"] else DIM
        others    = d.get("all_objects", [])

        y = 0.82
        for label, val, col in left:
            ax.text(0.04, y, label, color=DIM, fontsize=8,
                    fontfamily="monospace", va="center")
            ax.text(0.30, y, val,   color=col, fontsize=8,
                    fontfamily="monospace", va="center", fontweight="bold")
            y -= 0.185

        # right column
        ax.text(0.54, 0.82, "PRIMARY OBJECT", color=DIM,
                fontsize=7, fontfamily="monospace", va="center")
        ax.text(0.54, 0.64, f"▶  {obj_label.upper()}",
                color=obj_col, fontsize=10,
                fontfamily="monospace", fontweight="bold", va="center")

        # confidence bar
        if d["confirmed"]:
            conf = d.get("confidence", 0)
            ax.add_patch(plt.Rectangle((0.54, 0.50), 0.40, 0.06,
                                        color=BORDER, zorder=2))
            ax.add_patch(plt.Rectangle((0.54, 0.50), 0.40 * conf, 0.06,
                                        color=GREEN, alpha=0.85, zorder=3))
            ax.text(0.95, 0.53, f"{conf*100:.0f}%",
                    color=GREEN, fontsize=8, fontfamily="monospace",
                    va="center", ha="left", fontweight="bold")

        # secondary objects
        if others:
            ax.text(0.54, 0.38, "ALSO IN FRAME", color=DIM,
                    fontsize=7, fontfamily="monospace", va="center")
            y2 = 0.26
            for obj in others[:2]:
                ax.text(0.54, y2,
                        f"◦  {obj['class']}  {obj['confidence']*100:.0f}%",
                        color=DIM, fontsize=8,
                        fontfamily="monospace", va="center")
                y2 -= 0.14

    # ── bearing history ───────────────────────────────────────────────────────
    def _draw_history(self, d):
        ax = self.ax_history
        ax.cla()
        ax.set_facecolor(PANEL)
        for s in ax.spines.values():
            s.set_color(BORDER); s.set_linewidth(1.2)
        ax.tick_params(colors=DIM, labelsize=8)
        ax.set_xlabel("Timestep", color=DIM, fontsize=8)
        ax.set_ylabel("Bearing (°)", color=DIM, fontsize=8)
        ax.grid(color=BORDER, linewidth=0.4, linestyle="--", alpha=0.5)
        ax.set_title("Bearing History", color=DIM,
                     fontsize=8, fontfamily="monospace", pad=4)

        if len(self.history) < 2:
            return

        steps     = list(range(len(self.history)))
        unwrapped = np.degrees(np.unwrap(np.radians(self.history)))

        # lane shading
        if d and d["lane_sector"]:
            li     = SECTORS.index(d["lane_sector"])
            centre = unwrapped[-1] + (
                ((li * 45 - unwrapped[-1] + 180) % 360) - 180)
            ax.axhspan(centre - 22.5, centre + 22.5,
                       color=LANE_C, alpha=0.10,
                       label=f"Lane ({d['lane_sector']})")
            ax.axhline(centre, color=LANE_C, lw=1,
                       linestyle="--", alpha=0.5)

        ax.plot(steps, unwrapped, color=ACCENT, lw=2,
                marker="o", markersize=4,
                markeredgecolor=BG, markeredgewidth=1,
                label="Bearing", zorder=4)
        ax.plot(steps[-1], unwrapped[-1], "o",
                color=GREEN, markersize=8,
                markeredgecolor=BG, markeredgewidth=1.5, zorder=5)

        ax.set_xlim(-0.5, max(len(self.history), 15) - 0.5)
        ax.set_ylim(unwrapped.min() - 25, unwrapped.max() + 25)
        ax.legend(fontsize=7, framealpha=0.15,
                  labelcolor=TEXT, loc="upper left", frameon=True)

    # ── simulation loop ───────────────────────────────────────────────────────
    def run(self, true_direction=45, n_steps=20, drone_heading=0,
            scenario_name="single"):
        self.setup_figure()

        scenario = get_scenario(scenario_name,
                                drone_heading=drone_heading) \
                   if scenario_name != "single" else None

        if scenario:
            print(f"\nScenario: {scenario_name}  ·  {n_steps} steps\n")
        else:
            print(f"\nSimulating → "
                  f"{sector_to_name(int(true_direction/45))} "
                  f"({true_direction}°) · {n_steps} steps\n")

        for step in range(n_steps):
            self.step = step + 1
            np.random.seed(step)

            # ── get sources from scenario or build a simple one ────────────
            if scenario:
                moving_sources = scenario.step()
                current_heading = scenario.drone_heading
                primary = scenario.primary
                if primary is None:
                    continue
                src         = primary.to_sound_source()
                true_bearing = primary.azimuth
                all_srcs    = [m.to_sound_source() for m in moving_sources]
            else:
                start       = (true_direction - 15) % 360
                true_bearing = (start + step * (30 / n_steps)) % 360
                current_heading = drone_heading
                src         = SoundSource("drone", azimuth_deg=true_bearing,
                                          elevation_deg=10, freq=180)
                all_srcs    = [src]

            self.compass.set_heading(current_heading)

            # ── audio + direction ──────────────────────────────────────────
            signals = (self.mics.record_multi(all_srcs, current_heading, snr_db=20)
                       if len(all_srcs) > 1
                       else self.mics.record(src, current_heading, snr_db=20))

            sound_class  = self.audio.predict(signals, true_label=src.label)
            rel_az       = estimate_azimuth(signals, self.mics.fs)
            heading      = self.compass.get_bearing()
            abs_az       = self.compass.relative_to_absolute(rel_az, heading)
            came_from    = self.compass.angle_to_direction(abs_az)
            going_to     = self.compass.angle_to_direction(
                               (abs_az + 180) % 360)

            pan = (abs_az - heading) % 360
            if pan > 180: pan -= 360
            look_bearing = self.compass.relative_to_absolute(pan, heading)

            # update camera scene with all active source positions
            if scenario:
                self.fake_cam.set_scene(
                    [(m.label, m.azimuth) for m in moving_sources])

            detected = self.vision.detect(
                self.fake_cam.capture(look_bearing))
            result   = fuse(sound_class, detected)

            self.lane.update(abs_az, src.elevation if hasattr(src, "elevation")
                             else 10.0, heading)
            lane_sector, lane_bearing = self.lane.predict()
            self.history.append(abs_az)

            d = {
                "abs_az":       abs_az,
                "error":        abs((abs_az - true_bearing + 180) % 360 - 180),
                "came_from":    came_from,
                "going_to":     going_to,
                "sound_class":  sound_class,
                "pan":          pan,
                "tilt":         src.elevation if hasattr(src, "elevation") else 10.0,
                "look_bearing": look_bearing,
                "source":       result.get("source", "none"),
                "confidence":   result.get("confidence", 0),
                "confirmed":    result["confirmed"],
                "all_objects":  result.get("all_objects", []),
                "lane_sector":  lane_sector,
                "lane_bearing": lane_bearing,
            }

            status = "✅" if d["confirmed"] else "🔍"
            n_src_str = f" [{len(all_srcs)} src]" if len(all_srcs) > 1 else ""
            print(f"Step {step+1:2d}: {abs_az:.1f}°  "
                  f"{came_from:4s}→{going_to:4s}  "
                  f"lane:{lane_sector or '...':3s}  {status}{n_src_str}")

            self.update(d)

        print("\nDone. Close the window to exit.")
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", type=float, default=45)
    ap.add_argument("--steps",     type=int,   default=20)
    ap.add_argument("--heading",   type=float, default=0)
    ap.add_argument("--speed",     type=float, default=0.4)
    ap.add_argument("--scenario",  type=str,   default="single",
                    choices=list_scenarios(),
                    help="Simulation scenario (default: single)")
    args = ap.parse_args()

    viz = DroneEchoViz(speed=args.speed)
    viz.run(true_direction=args.direction,
            n_steps=args.steps,
            drone_heading=args.heading,
            scenario_name=args.scenario)
