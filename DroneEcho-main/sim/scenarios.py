"""
scenarios.py
------------
Predefined multi-source simulation scenarios for DroneEcho.

Each scenario is a callable that returns a list of MovingSource objects.
visualize.py and eval.py iterate over scenario.step() each timestep.

Usage:
  from sim.scenarios import get_scenario
  scenario = get_scenario("intercept")
  for step in range(30):
      sources = scenario.step()
      # sources[0] is the primary (loudest) source
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple


# ── MovingSource ──────────────────────────────────────────────────────────────

@dataclass
class MovingSource:
    """A sound source that can move each timestep."""
    label:      str
    azimuth:    float          # current absolute bearing (deg)
    elevation:  float  = 0.0
    freq:       float  = 200.0
    speed:      float  = 1.5   # deg/step angular velocity
    direction:  float  = 0.0   # direction of travel (deg/step, signed)
    snr_db:     float  = 20.0
    active:     bool   = True

    def step(self, noise_std: float = 0.5):
        """Advance one timestep. Returns self for chaining."""
        if not self.active:
            return self
        drift = np.random.randn() * noise_std
        self.azimuth = (self.azimuth + self.direction + drift) % 360
        self.elevation = float(
            np.clip(self.elevation + np.random.randn() * 0.5, -60, 60))
        return self

    def to_sound_source(self):
        """Convert to world.SoundSource for mic array simulation."""
        from sim.world import SoundSource
        return SoundSource(self.label, self.azimuth, self.elevation, self.freq)


# ── Base scenario ─────────────────────────────────────────────────────────────

class Scenario:
    def __init__(self, name: str, drone_heading: float = 0.0,
                 snr_db: float = 20.0):
        self.name          = name
        self.drone_heading = drone_heading  # can change each step
        self.snr_db        = snr_db
        self._sources: List[MovingSource] = []
        self._step         = 0

    def add(self, src: MovingSource):
        self._sources.append(src)
        return self

    def step(self) -> List[MovingSource]:
        """Advance all sources one timestep. Returns active sources."""
        self._step += 1
        for s in self._sources:
            s.step()
        return [s for s in self._sources if s.active]

    @property
    def primary(self) -> MovingSource:
        """Loudest active source (highest SNR)."""
        active = [s for s in self._sources if s.active]
        return max(active, key=lambda s: s.snr_db) if active else None

    def reset(self):
        self._step = 0


# ── Named scenario factory ────────────────────────────────────────────────────

def single(direction: float = 45.0, label: str = "drone",
           drone_heading: float = 0.0) -> Scenario:
    """One source approaching from a fixed direction. Default scenario."""
    sc = Scenario("single", drone_heading=drone_heading)
    sc.add(MovingSource(label, azimuth=direction - 10,
                        direction=1.0, snr_db=20))
    return sc


def crossing(drone_heading: float = 0.0) -> Scenario:
    """Two sources crossing each other — tests which one is primary."""
    sc = Scenario("crossing", drone_heading=drone_heading)
    sc.add(MovingSource("drone",   azimuth=20,  direction= 2.0, snr_db=22))
    sc.add(MovingSource("vehicle", azimuth=340, direction=-2.0, snr_db=18))
    return sc


def approach_retreat(drone_heading: float = 0.0) -> Scenario:
    """One source approaches then retreats (U-turn). Tests lane reversal."""
    sc = Scenario("approach_retreat", drone_heading=drone_heading)
    src = MovingSource("drone", azimuth=0.0, elevation=5.0,
                       direction=2.0, snr_db=20)
    sc.add(src)
    sc._ut_source = src
    sc._ut_step   = 0
    original_step = sc.step

    def step_with_uturn() -> List[MovingSource]:
        sc._ut_step += 1
        # reverse direction at step 10
        if sc._ut_step == 10:
            src.direction = -2.0
        original_step()
        return [s for s in sc._sources if s.active]

    sc.step = step_with_uturn
    return sc


def multi_class(drone_heading: float = 0.0) -> Scenario:
    """Four sources from different directions, different classes."""
    sc = Scenario("multi_class", drone_heading=drone_heading)
    sc.add(MovingSource("drone",   azimuth=45,  direction= 1.5, snr_db=22,
                        elevation=10))
    sc.add(MovingSource("vehicle", azimuth=200, direction=-1.0, snr_db=19,
                        elevation=-5))
    sc.add(MovingSource("person",  azimuth=130, direction= 0.5, snr_db=15,
                        elevation=0))
    sc.add(MovingSource("animal",  azimuth=300, direction=-0.8, snr_db=14,
                        elevation=2))
    return sc


def dynamic_heading(start_bearing: float = 45.0) -> Scenario:
    """Source stays fixed but DRONE rotates — tests compass math."""
    sc = Scenario("dynamic_heading", drone_heading=0.0)
    sc.add(MovingSource("drone", azimuth=start_bearing,
                        direction=0.0, snr_db=20))
    sc._heading_step = 0

    original_step = sc.step
    def step_with_rotation() -> List[MovingSource]:
        sc._heading_step += 1
        sc.drone_heading = (sc._heading_step * 5.0) % 360  # rotate 5°/step
        return original_step()

    sc.step = step_with_rotation
    return sc


def spiral_approach(drone_heading: float = 0.0) -> Scenario:
    """Source spirals in (increasing elevation, slow bearing change)."""
    sc = Scenario("spiral_approach", drone_heading=drone_heading)
    src = MovingSource("drone", azimuth=0.0, elevation=-20.0,
                       direction=1.2, snr_db=18)
    sc.add(src)
    sc._sp_step = 0
    original_step = sc.step

    def step_spiral():
        sc._sp_step += 1
        src.elevation = min(30.0, src.elevation + 2.0)  # ascending
        return original_step()

    sc.step = step_spiral
    return sc


# ── Registry ──────────────────────────────────────────────────────────────────

_REGISTRY = {
    "single":           single,
    "crossing":         crossing,
    "approach_retreat": approach_retreat,
    "multi_class":      multi_class,
    "dynamic_heading":  dynamic_heading,
    "spiral_approach":  spiral_approach,
}


def get_scenario(name: str, **kwargs) -> Scenario:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown scenario '{name}'. "
                         f"Available: {list(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)


def list_scenarios() -> List[str]:
    return list(_REGISTRY)
