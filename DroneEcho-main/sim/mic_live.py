"""
mic_live.py
-----------
Real microphone input — drop-in replacement for FakeMicArray.

LiveMicArray records from a multi-channel USB/built-in mic array and returns
signals in the exact same dict format as FakeMicArray.record(), so nothing
else in the pipeline needs to change.

Usage
-----
  from sim.mic_live import LiveMicArray, list_mic_devices

  # see what's available
  list_mic_devices()

  # use device index (e.g. 2 = Intel Smart Sound Array)
  mics = LiveMicArray(device=2, n_channels=4, fs=44100, duration=0.25)
  signals = mics.record()    # same format as FakeMicArray.record()

  # then feed into the pipeline exactly as before:
  from sim.direction import estimate_azimuth
  azimuth = estimate_azimuth(signals, mics.fs)

Mic channel mapping
-------------------
The pipeline expects:
  0 = South (reference)
  1 = North
  2 = West
  3 = East

For a new array, run calibrate() first to figure out which physical channel
maps to which position, then pass channel_map accordingly.

For the Intel Smart Sound built-in array (device 2 on this machine):
  channels are roughly front-left, front-right, back-left, back-right —
  use channel_map=[0,1,2,3] as a starting point, then adjust after testing.

Install
-------
  pip install sounddevice
"""

import numpy as np

try:
    import sounddevice as sd
    _SD_AVAILABLE = True
except ImportError:
    _SD_AVAILABLE = False


def list_mic_devices():
    """Print all input devices with their channel counts."""
    if not _SD_AVAILABLE:
        print("sounddevice not installed. Run: pip install sounddevice")
        return

    print(f"{'ID':>4}  {'Channels':>8}  {'API':<20}  Name")
    print("-" * 70)
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] >= 2:
            api = sd.query_hostapis(d["hostapi"])["name"]
            print(f"{i:>4}  {d['max_input_channels']:>8}  {api:<20}  {d['name']}")


def get_device_info(device_id):
    """Return (name, max_channels, default_samplerate) for a device."""
    if not _SD_AVAILABLE:
        raise RuntimeError("sounddevice not installed.")
    d = sd.query_devices(device_id)
    return d["name"], int(d["max_input_channels"]), int(d["default_samplerate"])


class LiveMicArray:
    """
    Records from a real multi-channel microphone array.
    Drop-in replacement for FakeMicArray — same .record() return format.

    Parameters
    ----------
    device      : int or str — sounddevice device index or name substring
    n_channels  : how many channels to record (must be <= device max_input_channels)
    fs          : sample rate (Hz)
    duration    : recording duration per frame (seconds)
    channel_map : list of length 4 mapping [S, N, W, E] to physical channels.
                  e.g. [0, 1, 2, 3] means ch0=South, ch1=North, ch2=West, ch3=East.
                  Adjust based on your physical mic layout.
    """

    def __init__(self, device=None, n_channels=4, fs=44100,
                 duration=0.25, channel_map=None):
        if not _SD_AVAILABLE:
            raise RuntimeError("sounddevice not installed. Run: pip install sounddevice")

        self.device      = device
        self.n_channels  = n_channels
        self.fs          = fs
        self.duration    = duration
        self.n_samples   = int(fs * duration)
        # default: identity mapping [S=0, N=1, W=2, E=3]
        self.channel_map = channel_map or list(range(min(n_channels, 4)))

        name, max_ch, default_sr = get_device_info(device)
        print(f"[LiveMicArray] Device  : {name}")
        print(f"[LiveMicArray] Channels: {n_channels} / {max_ch} available")
        print(f"[LiveMicArray] Rate    : {fs} Hz  |  Frame: {duration*1000:.0f} ms")
        print(f"[LiveMicArray] Map     : S={self.channel_map[0]}, "
              f"N={self.channel_map[1]}, "
              f"W={self.channel_map[2]}, "
              f"E={self.channel_map[3]}")

        if n_channels > max_ch:
            raise ValueError(
                f"Device only has {max_ch} input channels, requested {n_channels}.")

    def record(self, *args, **kwargs):
        """
        Record one frame from the mic array.

        Ignores any positional args (source, drone_heading, snr_db) so it's
        a drop-in replacement for FakeMicArray.record() — just don't pass them.

        Returns dict {0: S_signal, 1: N_signal, 2: W_signal, 3: E_signal}
        as float32 numpy arrays of length n_samples.
        """
        raw = sd.rec(
            self.n_samples,
            samplerate=self.fs,
            channels=self.n_channels,
            dtype="float32",
            device=self.device,
            blocking=True,
        )
        # raw shape: (n_samples, n_channels)
        # map physical channels to logical mic positions
        signals = {}
        for logical_idx, physical_ch in enumerate(self.channel_map):
            if physical_ch < raw.shape[1]:
                signals[logical_idx] = raw[:, physical_ch].copy()
            else:
                signals[logical_idx] = np.zeros(self.n_samples, dtype=np.float32)
        return signals

    def record_stream(self):
        """
        Generator that yields one frame of signals continuously.
        Use in a loop:
            for signals in mics.record_stream():
                azimuth = estimate_azimuth(signals, mics.fs)
        Press Ctrl+C to stop.
        """
        print("[LiveMicArray] Streaming... Ctrl+C to stop.")
        try:
            while True:
                yield self.record()
        except KeyboardInterrupt:
            print("[LiveMicArray] Stopped.")

    def calibrate(self, n_frames=10):
        """
        Records n_frames and prints RMS energy per channel.
        Make noise in a known direction to identify which channel is which.
        """
        print(f"[LiveMicArray] Calibration — recording {n_frames} frames...")
        energies = np.zeros(self.n_channels)
        for _ in range(n_frames):
            raw = sd.rec(
                self.n_samples,
                samplerate=self.fs,
                channels=self.n_channels,
                dtype="float32",
                device=self.device,
                blocking=True,
            )
            energies += np.sqrt(np.mean(raw ** 2, axis=0))
        energies /= n_frames
        print("\nRMS energy per physical channel:")
        for ch, e in enumerate(energies):
            bar = "#" * int(e * 200)
            print(f"  ch {ch}: {e:.4f}  {bar}")
        print("\nMake noise from a known direction and see which channel responds most.")
        return energies


# ── Convenience: test live direction finding ──────────────────────────────────

def test_live(device=None, n_channels=4, duration=0.25, n_frames=20):
    """
    Quick live test — records continuously and prints estimated azimuth.
    Run from command line:  python -m sim.mic_live --device 2
    """
    from sim.direction import estimate_azimuth, DigitalCompass

    mics    = LiveMicArray(device=device, n_channels=n_channels,
                           duration=duration)
    compass = DigitalCompass()
    compass.set_heading(0.0)

    print(f"\nLive direction finding — {n_frames} frames\n")
    errors = []
    for i, signals in enumerate(mics.record_stream()):
        if i >= n_frames:
            break
        az      = estimate_azimuth(signals, mics.fs)
        abs_az  = compass.relative_to_absolute(az, compass.get_bearing())
        direction = compass.angle_to_direction(abs_az)
        print(f"  Frame {i+1:2d}: {abs_az:6.1f}°  {direction}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--list",     action="store_true", help="List mic devices")
    ap.add_argument("--device",   type=int, default=None)
    ap.add_argument("--channels", type=int, default=4)
    ap.add_argument("--calibrate",action="store_true")
    ap.add_argument("--test",     action="store_true")
    ap.add_argument("--frames",   type=int, default=20)
    args = ap.parse_args()

    if args.list or args.device is None:
        list_mic_devices()
    elif args.calibrate:
        mics = LiveMicArray(device=args.device, n_channels=args.channels)
        mics.calibrate()
    elif args.test:
        test_live(device=args.device, n_channels=args.channels,
                  n_frames=args.frames)
