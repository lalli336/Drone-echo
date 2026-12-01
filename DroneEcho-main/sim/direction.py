"""
direction.py
------------
Real signal processing: GCC-PHAT time-delay estimation + angle conversion,
plus the digital-compass math. This is the SAME code you'll use on live
drone audio later -- only the input source changes.
"""

import numpy as np

SPEED_OF_SOUND = 343.0
MIC_DISTANCE   = 0.10


def _gcc_phat_cc(sig1, sig2, fs, max_tau=None):
    """Return the centred cross-correlation array and max_shift."""
    n = sig1.shape[0] + sig2.shape[0]
    SIG1 = np.fft.rfft(sig1, n=n)
    SIG2 = np.fft.rfft(sig2, n=n)
    R    = SIG1 * np.conj(SIG2)
    cc   = np.fft.irfft(R / (np.abs(R) + 1e-8), n=n)
    max_shift = int(fs * max_tau) if max_tau else n // 2
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift + 1]))
    return cc, max_shift


def _peak_interp(cc_abs, peak):
    """Parabolic sub-sample interpolation around a peak index."""
    if 0 < peak < len(cc_abs) - 1:
        y0, y1, y2 = cc_abs[peak - 1], cc_abs[peak], cc_abs[peak + 1]
        denom = y0 - 2 * y1 + y2
        return 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    return 0.0


def gcc_phat(sig1, sig2, fs, max_tau=None):
    """Generalised Cross-Correlation with Phase Transform -> time delay (s)."""
    cc, max_shift = _gcc_phat_cc(sig1, sig2, fs, max_tau)
    cc_abs = np.abs(cc)
    peak   = int(np.argmax(cc_abs))
    shift  = (peak + _peak_interp(cc_abs, peak)) - max_shift
    return shift / float(fs)


def _gcc_phat_peaks(sig1, sig2, fs, max_tau=None, n_peaks=4):
    """Return top n_peaks (delay_s, amplitude) pairs from the cross-correlation."""
    cc, max_shift = _gcc_phat_cc(sig1, sig2, fs, max_tau)
    cc_abs  = np.abs(cc)
    results = []
    work    = cc_abs.copy()
    for _ in range(n_peaks):
        peak = int(np.argmax(work))
        amp  = float(work[peak])
        if amp < 1e-10:
            break
        offset = _peak_interp(work, peak)
        delay  = ((peak + offset) - max_shift) / float(fs)
        results.append((delay, amp))
        # suppress this peak so the next iteration finds a different one
        lo = max(0, peak - 4)
        hi = min(len(work), peak + 5)
        work[lo:hi] = 0.0
    return results


def tau_to_angle(tau, mic_distance=MIC_DISTANCE):
    """Time delay -> angle (deg) along the axis of that mic pair."""
    sin_theta = np.clip((tau * SPEED_OF_SOUND) / mic_distance, -1, 1)
    return np.degrees(np.arcsin(sin_theta))


def estimate_azimuth(signals, fs):
    """
    Combine two orthogonal mic pairs into a full 0-360 azimuth.

    Uses multi-peak GCC-PHAT: finds the top candidate delays on each axis,
    then selects the NS×EW combination that satisfies the physical constraint
    ns² + ew² ≈ 1 (a real source must lie on the unit circle).  This rejects
    cross-source interference peaks that arise when multiple sound sources
    overlap, giving much better accuracy in multi-source scenarios.

    mic 1=N, 0=S, 3=E, 2=W  (see world.FakeMicArray)
    """
    max_tau  = MIC_DISTANCE / SPEED_OF_SOUND
    ns_peaks = _gcc_phat_peaks(signals[1], signals[0], fs, max_tau=max_tau)
    ew_peaks = _gcc_phat_peaks(signals[3], signals[2], fs, max_tau=max_tau)

    best_az    = 0.0
    best_score = -1.0

    for tau_ns, amp_ns in ns_peaks:
        ns = float(np.clip(tau_ns * SPEED_OF_SOUND / MIC_DISTANCE, -1.0, 1.0))
        for tau_ew, amp_ew in ew_peaks:
            ew = float(np.clip(tau_ew * SPEED_OF_SOUND / MIC_DISTANCE, -1.0, 1.0))
            # physical validity: ns = cos(θ), ew = sin(θ)  →  ns²+ew² = 1
            residual = abs(ns ** 2 + ew ** 2 - 1.0)
            if residual > 0.25:          # too far from unit circle → skip
                continue
            validity = 1.0 / (1.0 + residual * 4)
            score    = amp_ns * amp_ew * validity
            if score > best_score:
                best_score = score
                best_az    = float(np.degrees(np.arctan2(ew, ns)) % 360)

    # fallback: if no valid combination found, use strongest single-peak estimate
    if best_score < 0:
        tau_ns = ns_peaks[0][0] if ns_peaks else 0.0
        tau_ew = ew_peaks[0][0] if ew_peaks else 0.0
        ns = float(np.clip(tau_ns * SPEED_OF_SOUND / MIC_DISTANCE, -1.0, 1.0))
        ew = float(np.clip(tau_ew * SPEED_OF_SOUND / MIC_DISTANCE, -1.0, 1.0))
        best_az = float(np.degrees(np.arctan2(ew, ns)) % 360)

    return best_az


class DigitalCompass:
    def __init__(self, declination=0.0):
        self.declination = declination
        self._heading = 0.0

    def set_heading(self, deg):
        self._heading = deg % 360

    def get_bearing(self):
        return (self._heading + self.declination) % 360

    @staticmethod
    def relative_to_absolute(relative_angle, heading):
        return (heading + relative_angle) % 360

    @staticmethod
    def angle_to_direction(angle):
        names = ['N','NNE','NE','ENE','E','ESE','SE','SSE',
                 'S','SSW','SW','WSW','W','WNW','NW','NNW']
        return names[round(angle / 22.5) % 16]
