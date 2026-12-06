"""Detect speech and estimate pitch in a WAV file.

Usage:  python analyze.py clip.wav [more.wav ...] [--no-show]

Several files are joined in order and analysed as one session.
Sound levels are estimates; run calibrate.py to set the offset.
"""
import argparse
import glob
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, sosfiltfilt

FRAME_SEC = 0.030               # 30 ms frames, no overlap
PITCH_MIN, PITCH_MAX = 70, 500  # pitch search range (Hz)
MIN_RMS = 0.01                  # frames quieter than this are never speech
NOISE_MARGIN = 2.0              # threshold = noise floor x this (about +6 dB)
LOCAL_PEAK_SEC = 0.100          # look this far each side for the local peak
LOCAL_PEAK_RATIO = 0.5          # frame RMS must exceed this share of that peak
MIN_RUN_SEC = 0.060             # shorter voiced runs are discarded
MAX_GAP_SEC = 0.040             # shorter gaps inside speech are filled
PERIODICITY_THRESHOLD = 0.5     # minimum autocorrelation peak (0..1)
ALERT_WINDOW_SEC = 30.0         # test value; the real rule uses 30 minutes
ALERT_FRACTION = 0.6            # alert if voiced more than this share of a window
LOUD_DB = 70.0                  # voiced frames above this level are "loud"
LOUD_ALERT_FRACTION = 0.2       # optional alert: loud for this share of a window
DEFAULT_CAL_OFFSET = 90.0       # placeholder until calibrate.py is run
CAL_FILE = Path(__file__).parent / "calibration.json"


def load_wav(path):
    """Load a WAV file as a mono float signal."""
    x, fs = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, fs


def bandpass(x, fs, low=70, high=1000):
    """Zero-phase Butterworth band-pass filter."""
    sos = butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def autocorr_pitch(frame, fs):
    """Return (peak strength 0..1, pitch in Hz) for one frame."""
    frame = frame - frame.mean()
    min_lag = int(fs / PITCH_MAX)
    max_lag = min(int(np.ceil(fs / PITCH_MIN)), len(frame) - 2)

    # Normalised correlation between the frame and a delayed copy of itself.
    # One extra lag on each side so peaks at the range edges can be found.
    lags = np.arange(min_lag - 1, max_lag + 2)
    r = np.zeros(len(lags))
    for i, lag in enumerate(lags):
        a, b = frame[:-lag], frame[lag:]
        r[i] = np.dot(a, b) / (np.sqrt(np.dot(a, a) * np.dot(b, b)) + 1e-12)

    # Local maxima inside the search range
    peaks = [i for i in range(1, len(r) - 1) if r[i] >= r[i - 1] and r[i] > r[i + 1]]
    if not peaks or max(r[i] for i in peaks) <= 0:
        return 0.0, 0.0     # no positive peak means no periodicity

    # Take the shortest lag that is nearly as strong as the best one.
    # This avoids reporting half the true pitch (an "octave error").
    best = max(r[i] for i in peaks)
    i = next(i for i in peaks if r[i] >= 0.9 * best)

    # Parabolic interpolation gives a lag finer than one sample
    denom = r[i - 1] - 2 * r[i] + r[i + 1]
    shift = 0.5 * (r[i - 1] - r[i + 1]) / denom if denom != 0 else 0.0
    return float(r[i]), float(fs / (lags[i] + shift))


def energy_threshold(rms):
    """Adaptive threshold: noise floor from the quietest 10% of frames + margin."""
    quietest = np.sort(rms)[:max(1, len(rms) // 10)]
    floor = quietest.mean()
    # If even the quiet frames are close to the loud ones there is no pause to
    # measure the noise in (steady noise or non-stop voice): use the minimum
    if floor > 0.5 * np.percentile(rms, 95):
        return MIN_RMS
    return max(MIN_RMS, NOISE_MARGIN * floor)


def runs(mask):
    """Yield (start, end) of each run of True values; end is exclusive."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return zip(edges[::2], edges[1::2])


def smooth(mask):
    """Fill short gaps, then remove voiced runs that are still too short."""
    mask = mask.copy()
    for start, end in runs(~mask):
        inside = start > 0 and end < len(mask)      # speech on both sides
        if inside and (end - start) * FRAME_SEC < MAX_GAP_SEC:
            mask[start:end] = True
    for start, end in runs(mask):
        if (end - start) * FRAME_SEC < MIN_RUN_SEC - 1e-9:
            mask[start:end] = False
    return mask


def analyze(x, fs):
    """Filter the signal and classify each frame as speech or not."""
    y = bandpass(x, fs)
    size = int(FRAME_SEC * fs)
    n_frames = len(y) // size
    frames = y[:n_frames * size].reshape(n_frames, size)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))

    # Energy tests: above the noise, and not on the faint edge of a syllable
    reach = int(round(LOCAL_PEAK_SEC / FRAME_SEC))
    local_peak = maximum_filter1d(rms, 2 * reach + 1)
    loud = (rms > energy_threshold(rms)) & (rms > LOCAL_PEAK_RATIO * local_peak)

    # Periodicity test
    is_speech = np.zeros(n_frames, dtype=bool)
    pitch = np.full(n_frames, np.nan)       # NaN where there is no speech
    for k in np.flatnonzero(loud):
        strength, f0 = autocorr_pitch(frames[k], fs)
        if strength >= PERIODICITY_THRESHOLD and PITCH_MIN <= f0 <= PITCH_MAX:
            is_speech[k] = True
            pitch[k] = f0

    is_speech = smooth(is_speech)
    pitch[~is_speech] = np.nan
    # Filled gaps have no measured pitch: interpolate from their neighbours
    missing = is_speech & np.isnan(pitch)
    if missing.any():
        known = is_speech & ~missing
        pitch[missing] = np.interp(np.flatnonzero(missing), np.flatnonzero(known), pitch[known])

    return y, is_speech, pitch


def load_calibration():
    """Return (CAL_OFFSET, True if it comes from calibrate.py)."""
    if CAL_FILE.exists():
        return float(json.loads(CAL_FILE.read_text())["cal_offset"]), True
    return DEFAULT_CAL_OFFSET, False


def frame_levels(y, fs, cal_offset):
    """Estimated sound level in dB of every frame of the filtered signal."""
    size = int(FRAME_SEC * fs)
    frames = y[:len(y) // size * size].reshape(-1, size)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-9)) + cal_offset


def loudness(levels, is_speech):
    """Return (mean dB of voiced frames or None, % of voiced frames that are loud)."""
    if not is_speech.any():
        return None, 0.0
    voiced = levels[is_speech]
    return float(voiced.mean()), float(100 * np.mean(voiced > LOUD_DB))


def vocal_dose(is_speech, pitch):
    """Return (time dose in seconds, cycle dose in vocal fold cycles)."""
    time_dose = is_speech.sum() * FRAME_SEC
    cycle_dose = np.sum(pitch[is_speech] * FRAME_SEC)
    return float(time_dose), float(cycle_dose)


def count_alerts(is_speech, fraction=ALERT_FRACTION):
    """Count the times a sliding window becomes more than 60% (`fraction`) voiced.

    Consecutive over-limit windows count as one alert. A recording shorter
    than the window is judged against the full window length.
    """
    window = int(round(ALERT_WINDOW_SEC / FRAME_SEC))     # frames per window
    total = np.concatenate([[0], np.cumsum(is_speech)])
    ends = np.arange(1, len(total))
    voiced = total[ends] - total[np.maximum(ends - window, 0)]
    over = voiced > fraction * window
    return int(np.sum(over & ~np.concatenate([[False], over[:-1]])))


def write_summary(path, files, duration, is_speech, pitch, extra):
    """Save the session results as JSON for the dashboard."""
    time_dose, cycle_dose = vocal_dose(is_speech, pitch)
    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "files": [Path(f).name for f in files],
        "duration_s": round(duration, 2),
        "speaking_pct": round(100 * time_dose / duration, 1) if duration else 0,
        "average_pitch_hz": round(float(np.nanmean(pitch)), 1) if is_speech.any() else None,
        "time_dose_s": round(time_dose, 2),
        "cycle_dose": round(cycle_dose),
        "alert_count": count_alerts(is_speech),
        **extra,
    }
    path.write_text(json.dumps(summary, indent=2))
    print(f"Summary saved to {path}")


def plot(y, fs, is_speech, pitch, title, out_path):
    """Plot the filtered signal with speech regions, and the pitch track."""
    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(11, 6))
    ax1.plot(np.arange(len(y)) / fs, y, lw=0.6)
    for k in np.flatnonzero(is_speech):
        ax1.axvspan(k * FRAME_SEC, (k + 1) * FRAME_SEC, color="orange", alpha=0.25, lw=0)
    ax1.set_title(f"{title} (shaded = speech)")
    ax1.set_ylabel("Amplitude")

    centres = (np.arange(len(pitch)) + 0.5) * FRAME_SEC
    ax2.plot(centres, pitch, ".", color="crimson")
    ax2.set_ylim(PITCH_MIN, PITCH_MAX)
    ax2.set_ylabel("Pitch (Hz)")
    ax2.set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Plot saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard clip analysis")
    parser.add_argument("wav", nargs="+", help="WAV file(s) or wildcard pattern")
    parser.add_argument("--no-show", action="store_true", help="save the plot only")
    parser.add_argument("--loud-alert", action="store_true",
                        help="also alert when loud speech exceeds 20%% of a window")
    parser.add_argument("--cal-offset", type=float, help="override the calibration offset")
    args = parser.parse_args()

    # Windows shells do not expand wildcards, so do it here
    paths = [p for pattern in args.wav for p in (sorted(glob.glob(pattern)) or [pattern])]
    clips = [load_wav(p) for p in paths]
    fs = clips[0][1]
    if any(rate != fs for _, rate in clips):
        raise SystemExit("All files must have the same sample rate.")
    x = np.concatenate([clip for clip, _ in clips])
    y, is_speech, pitch = analyze(x, fs)

    speaking = is_speech.sum() * FRAME_SEC
    total = len(x) / fs
    print(f"Speaking time: {speaking:.2f} s of {total:.2f} s ({100 * speaking / total:.0f}%)")
    if is_speech.any():
        print(f"Average pitch: {np.nanmean(pitch):.1f} Hz")
    else:
        print("Average pitch: n/a (no speech detected)")

    time_dose, cycle_dose = vocal_dose(is_speech, pitch)
    print(f"Time dose: {time_dose:.2f} s voiced")
    print(f"Cycle dose: {cycle_dose:.0f} cycles")
    print(f"Alerts (>{ALERT_FRACTION:.0%} voiced in {ALERT_WINDOW_SEC:.0f} s): "
          f"{count_alerts(is_speech)}")

    offset, calibrated = load_calibration()
    if args.cal_offset is not None:
        offset, calibrated = args.cal_offset, True
    levels = frame_levels(y, fs, offset)
    mean_db, loud_pct = loudness(levels, is_speech)
    note = "" if calibrated else "  (NOT CALIBRATED: run calibrate.py)"
    print(f"Mean level: {'n/a' if mean_db is None else f'{mean_db:.1f} dB'}{note}")
    print(f"Loud speech (>{LOUD_DB:.0f} dB): {loud_pct:.1f}% of voiced frames")
    loud_alerts = None
    if args.loud_alert:
        loud_alerts = count_alerts(is_speech & (levels > LOUD_DB), LOUD_ALERT_FRACTION)
        print(f"Loud-speech alerts (>{LOUD_ALERT_FRACTION:.0%} of {ALERT_WINDOW_SEC:.0f} s): {loud_alerts}")

    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)
    name = Path(paths[0]).stem + (f"_session{len(paths)}" if len(paths) > 1 else "")
    write_summary(out_dir / "session_summary.json", paths, total, is_speech, pitch,
                  {"mean_db": None if mean_db is None else round(mean_db, 1),
                   "loud_pct": round(loud_pct, 1), "loud_alert_count": loud_alerts,
                   "calibrated": calibrated})
    plot(y, fs, is_speech, pitch, name, out_dir / f"{name}_analysis.png")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
