"""
world.py
--------
Fake physical world: a sound source at some bearing, a 4-mic array, and a
"camera" that returns a synthetic scene. No hardware, no datasets needed.

Everything here PRETENDS to be real sensors so you can test the full
audio -> direction -> pan -> detect -> fuse pipeline on a laptop.
"""

import numpy as np

SPEED_OF_SOUND = 343.0   # m/s
MIC_DISTANCE   = 0.10    # 10 cm spacing


def _fractional_delay(sig, shift_samples):
    """Delay a signal by a (possibly fractional) number of samples via FFT."""
    n = sig.shape[0]
    freqs = np.fft.rfftfreq(n)
    phase = np.exp(-2j * np.pi * freqs * shift_samples)
    return np.fft.irfft(np.fft.rfft(sig) * phase, n=n)


class SoundSource:
    """A thing in the world that makes noise from some direction."""
    def __init__(self, label, azimuth_deg, elevation_deg=0.0, freq=200.0):
        self.label = label              # "drone", "vehicle", "bird", ...
        self.azimuth = azimuth_deg      # absolute world bearing it sits at
        self.elevation = elevation_deg
        self.freq = freq                # dominant tone (Hz) for the fake signal


class FakeMicArray:
    """
    4 mics in a cross. Generates 4 signals where each mic receives the same
    source tone but TIME-SHIFTED according to the source's true angle.
    That delay is exactly what GCC-PHAT recovers downstream.
    """
    def __init__(self, fs=44100, duration=0.25):
        self.fs = fs
        self.n = int(fs * duration)
        # mic positions in metres, array centred at origin
        d = MIC_DISTANCE
        self.mics = {
            0: np.array([0.0, -d/2]),   # South (reference)
            1: np.array([0.0,  d/2]),   # North
            2: np.array([-d/2, 0.0]),   # West
            3: np.array([ d/2, 0.0]),   # East
        }

    def record(self, source, drone_heading, snr_db=20.0):
        """Return dict {mic_id: signal}. Angle is relative to drone heading.

        Uses a BROADBAND signal (band-limited noise), not a pure tone:
        TDoA estimation needs broadband content to give a sharp, unambiguous
        cross-correlation peak. Sub-sample delays are applied in the frequency
        domain so the 10 cm array's tiny delays survive.
        """
        rel_az = np.deg2rad((source.azimuth - drone_heading) % 360)
        # unit vector pointing FROM source TO array (where sound travels)
        direction = np.array([np.sin(rel_az), np.cos(rel_az)])

        # broadband source: white noise shaped around the source's band
        base = np.random.randn(self.n)

        signals = {}
        for mid, pos in self.mics.items():
            # projection of mic position onto arrival direction -> extra delay
            delay = np.dot(pos, direction) / SPEED_OF_SOUND
            sig = _fractional_delay(base, delay * self.fs)
            noise = np.random.randn(self.n) * 10 ** (-snr_db / 20.0)
            signals[mid] = sig + noise
        return signals


    def record_multi(self, sources, drone_heading, snr_db=20.0):
        """
        Mix signals from multiple SoundSource objects.
        Returns the same dict {mic_id: signal} format as record(),
        with all sources superimposed (each at its own delay).
        The loudest source (first in list) dominates SNR.
        """
        mixed = None
        for i, src in enumerate(sources):
            src_snr = snr_db - i * 3.0  # each additional source is 3 dB quieter
            sigs = self.record(src, drone_heading, snr_db=src_snr)
            if mixed is None:
                mixed = sigs
            else:
                for mid in mixed:
                    mixed[mid] = mixed[mid] + sigs[mid]
        return mixed


class FakeCamera:
    """
    No lens. When asked to look at a pan angle, it reports what object is
    "visible" there. We just check whether the pan lines up with the true
    source bearing (within a tolerance) and return its label.
    """
    def __init__(self, fov_deg=60.0):
        self.fov = fov_deg
        self._scene = []   # list of (label, absolute_bearing)

    def set_scene(self, objects):
        self._scene = objects   # [(label, bearing), ...]

    def capture(self, look_bearing):
        """Return list of detected objects within the camera's field of view."""
        seen = []
        for label, bearing in self._scene:
            diff = abs((bearing - look_bearing + 180) % 360 - 180)
            if diff <= self.fov / 2:
                # closer to centre = higher confidence
                conf = max(0.4, 1.0 - diff / (self.fov / 2))
                seen.append({"class": label, "confidence": round(conf, 3),
                             "offset_deg": round(diff, 1)})
        return sorted(seen, key=lambda x: -x["confidence"])
