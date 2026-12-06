"""Create synthetic labelled clips for the VoiceGuard neck-worn monitor."""
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

FS = 4000                       # sample rate (Hz)
DURATION = 5.0                  # clip length (s)
N = int(FS * DURATION)
T = np.arange(N) / FS
CLIPS_PER_CLASS = 40            # per sound class, shared between the SNR levels
SNR_LEVELS = [20, 10, 5]        # dB
OUT_DIR = Path(__file__).parent / "data" / "synthetic"
LOUDNESS = {"soft": 0.05, "normal": 0.15, "loud": 0.4}   # peak amplitude
# "silence" has no signal, so its noise is set relative to this reference RMS
# (about the level of normal speech)
SILENCE_REF_RMS = 0.07

rng = np.random.default_rng(42)  # fixed seed: same data every run


def ramp_window(length, ramp):
    """Flat window with smooth raised-cosine edges (avoids clicks)."""
    w = np.ones(length)
    r = min(ramp, length // 2)
    edge = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
    w[:r] = edge
    w[length - r:] = edge[::-1]
    return w


def harmonics(f0, n_harmonics=6):
    """Harmonic tone (peak 1) that follows the pitch contour f0."""
    phase = 2 * np.pi * np.cumsum(f0) / FS
    x = sum(np.sin(k * phase) / k for k in range(1, n_harmonics + 1))
    return x / np.max(np.abs(x))


def pitch_contour(low, high, depth):
    """Slowly wandering pitch that stays within low..high Hz."""
    base = rng.uniform(low + depth, high - depth)
    wobble = depth * np.sin(2 * np.pi * rng.uniform(0.2, 0.7) * T + rng.uniform(0, 6.28))
    return np.clip(base + wobble, low, high)


def bursts(on_range, off_range, ramp=0.02, start_max=0.3, end=DURATION):
    """On/off envelope with random on and off durations (seconds)."""
    env = np.zeros(N)
    i = int(rng.uniform(0, start_max) * FS)
    stop = int(end * FS)
    while i < stop:
        on = min(int(rng.uniform(*on_range) * FS), stop - i)
        env[i:i + on] = ramp_window(on, int(ramp * FS))
        i += on + int(rng.uniform(*off_range) * FS)
    return env


# Voiced sounds return (signal, envelope, f0). The envelope and f0 give the
# ground truth for speaking time and pitch.

def speech(loudness="normal"):
    """Harmonic signal with varying pitch and syllable-like envelope."""
    f0 = pitch_contour(90, 280, 20)
    env = bursts((0.12, 0.30), (0.05, 0.30))
    return LOUDNESS[loudness] * harmonics(f0) * env, env, f0


def humming():
    """Long, smooth, closed-mouth notes with weak upper harmonics."""
    f0 = pitch_contour(100, 280, 12)
    env = bursts((0.8, 2.0), (0.2, 0.6), ramp=0.08)
    return rng.uniform(0.08, 0.2) * harmonics(f0, 3) * env, env, f0


def laughing():
    """Groups of short, breathy voiced bursts ("ha-ha-ha")."""
    f0 = pitch_contour(180, 380, 30)
    env = np.zeros(N)
    for group_start in (rng.uniform(0.1, 0.8), rng.uniform(2.6, 3.3)):
        t = group_start
        for _ in range(rng.integers(4, 8)):
            i, on = int(t * FS), int(rng.uniform(0.08, 0.14) * FS)
            env[i:i + on] = ramp_window(on, int(0.015 * FS))[:len(env[i:i + on])]
            t += on / FS + rng.uniform(0.06, 0.12)
    tone = harmonics(f0, 4) + 0.15 * rng.standard_normal(N)   # breathiness
    return rng.uniform(0.15, 0.35) * tone * env, env, f0


def cough():
    """One to three short broadband bursts with fast attack and decay."""
    x = np.zeros(N)
    for _ in range(rng.integers(1, 4)):
        length = int(rng.uniform(0.15, 0.35) * FS)
        start = rng.integers(0, N - length)
        t = np.arange(length) / FS
        shape = np.minimum(t / 0.01, 1) * np.exp(-t / 0.07)
        x[start:start + length] += rng.uniform(0.15, 0.4) * shape * rng.standard_normal(length)
    return x


def swallow():
    """A single smooth low-frequency bump (energy below 20 Hz)."""
    centre = rng.uniform(1.0, 4.0)
    width = rng.uniform(0.06, 0.12)   # Gaussian std dev in seconds
    return rng.uniform(0.2, 0.5) * np.exp(-0.5 * ((T - centre) / width) ** 2)


def chewing():
    """Rhythmic low-frequency bumps at 1-2 Hz."""
    rate = rng.uniform(1.0, 2.0)
    x = np.zeros(N)
    for centre in np.arange(rng.uniform(0, 1 / rate), DURATION, 1 / rate):
        x += rng.uniform(0.1, 0.3) * np.exp(-0.5 * ((T - centre) / 0.07) ** 2)
    return x


def head_movement():
    """Slow drift made of a few sine waves below 5 Hz."""
    x = sum(np.sin(2 * np.pi * rng.uniform(0.2, 4.5) * T + rng.uniform(0, 6.28))
            for _ in range(3))
    return rng.uniform(0.1, 0.5) * x / np.max(np.abs(x))


def silence():
    """Nothing but the sensor noise added later."""
    return np.zeros(N)


def throat_clearing():
    """One or two rough bursts: irregular glottal pulses plus noise."""
    x = np.zeros(N)
    for start_s in (rng.uniform(0.3, 1.8), rng.uniform(2.5, 4.2))[:rng.integers(1, 3)]:
        length = int(rng.uniform(0.25, 0.6) * FS)
        pulses = np.zeros(length)
        i = 0
        while i < length:                      # random spacing, so not periodic
            pulses[i] = rng.uniform(0.5, 1.0)
            i += int(rng.uniform(1 / 110, 1 / 45) * FS)
        sos = butter(2, [150, 900], btype="bandpass", fs=FS, output="sos")
        rough = sosfilt(sos, pulses + 0.25 * rng.standard_normal(length))
        rough /= np.max(np.abs(rough))
        i0 = int(start_s * FS)
        x[i0:i0 + length] += rng.uniform(0.15, 0.4) * rough * ramp_window(length, int(0.04 * FS))
    return x


def walking():
    """Step impacts repeating at 1-2 Hz, with a little body sway."""
    rate = rng.uniform(1.0, 2.0)
    x = rng.uniform(0.03, 0.08) * np.sin(2 * np.pi * rate * T + rng.uniform(0, 6.28))
    for centre in np.arange(rng.uniform(0, 1 / rate), DURATION, 1 / rate):
        x += rng.uniform(0.08, 0.2) * np.exp(-0.5 * ((T - centre) / 0.04) ** 2)
    return x


def add_noise(x, reference, snr_db):
    """Add white noise at snr_db relative to the active part of `reference`."""
    peak = np.max(np.abs(reference))
    if peak > 0:
        active = reference[np.abs(reference) > 0.05 * peak]
        rms = np.sqrt(np.mean(active ** 2))
    else:
        rms = SILENCE_REF_RMS
    return x + rms / 10 ** (snr_db / 20) * rng.standard_normal(N)


# Sound classes. Those in VOICED are labelled "speech".
VOICED = ["speech", "speech_motion", "humming", "laughing"]
UNVOICED = [cough, swallow, chewing, head_movement, silence, throat_clearing]


def remove_old_clips():
    """Delete clips listed in a previous labels.csv so stale files do not linger."""
    labels = OUT_DIR / "labels.csv"
    if labels.exists():
        with open(labels, newline="") as f:
            for row in csv.DictReader(f):
                (OUT_DIR / row["file"]).unlink(missing_ok=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    remove_old_clips()
    makers = {"speech": speech, "speech_motion": speech, "humming": humming,
              "laughing": laughing, **{f.__name__: f for f in UNVOICED}}
    rows = []

    for kind, make in makers.items():
        for i in range(CLIPS_PER_CLASS):
            snr = SNR_LEVELS[i % 3]
            loudness, pitch, speaking = "", "", 0.0

            if kind in VOICED:
                if kind.startswith("speech"):
                    # changes every 3 clips, so each loudness meets each SNR
                    loudness = list(LOUDNESS)[(i // 3) % 3]
                    clean, env, f0 = make(loudness)
                else:
                    clean, env, f0 = make()
                voiced = env > 0.5
                speaking = voiced.sum() / FS
                pitch = f"{f0[voiced].mean():.1f}"
            else:
                clean = make()

            # Motion is added on top; the SNR still refers to the voice alone
            mix = clean + head_movement() + walking() if kind == "speech_motion" else clean
            x = add_noise(mix, clean, snr)

            name = f"{kind}_{i:02d}_snr{snr}.wav"
            sf.write(OUT_DIR / name, np.clip(x, -1, 1), FS, subtype="PCM_16")
            label = "speech" if kind in VOICED else "not_speech"
            rows.append([name, label, kind, snr, loudness, pitch, f"{speaking:.3f}"])

    with open(OUT_DIR / "labels.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "kind", "snr_db", "loudness",
                         "true_pitch_hz", "true_speaking_s"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} clips and labels.csv to {OUT_DIR}")


if __name__ == "__main__":
    main()
