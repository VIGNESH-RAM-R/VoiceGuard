"""Guided recording from the ESP32 (STREAM mode) and the laptop mic together.

    python analysis/guided_session.py --port COM3 --name alice
    python analysis/guided_session.py --port sim --name test --time-scale 0.2

Saves data/real/<name>/<step>_sensor.wav (4 kHz), <step>_mic.wav and labels.csv
(same columns as data/synthetic/labels.csv; it lists the sensor files).
Simulated sessions go to data/simulated/<name>/ instead.
"""
import argparse
import csv
import re
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import parselmouth
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from sensor import FS, MicReader, SensorReader, to_audio   # noqa: E402

# (file name, prompt, seconds, label, kind, loudness)
STEPS = [
    ("read_normal", "Read aloud normally", 20, "speech", "speech", "normal"),
    ("read_loud", "Read loudly", 15, "speech", "speech", "loud"),
    ("hum", "Hum", 10, "speech", "humming", ""),
    ("silent", "Stay silent", 10, "not_speech", "silence", ""),
    ("cough", "Cough 3 times", 10, "not_speech", "cough", ""),
    ("sip", "Sip water", 10, "not_speech", "swallow", ""),
    ("chew", "Chew", 10, "not_speech", "chewing", ""),
    ("head", "Turn head left-right", 10, "not_speech", "head_movement", ""),
    ("walk_talk", "Talk while walking", 15, "speech", "speech_motion", ""),
]
HEADER = ["file", "label", "kind", "snr_db", "loudness", "true_pitch_hz", "true_speaking_s"]
GET_READY_SEC = 4


def mic_truth(audio, fs):
    """Reference (mean pitch or None, voiced seconds) from Praat's pitch tracker."""
    step = 0.01
    pitch = parselmouth.Sound(audio, sampling_frequency=fs).to_pitch(
        time_step=step, pitch_floor=70, pitch_ceiling=500)
    f0 = pitch.selected_array["frequency"]
    voiced = f0[f0 > 0]
    return (float(voiced.mean()) if len(voiced) else None), len(voiced) * step


class Screen:
    """Large on-screen prompt."""

    def __init__(self, simulated):
        self.fig = plt.figure(figsize=(12, 7))
        self.prompt = self.fig.text(0.5, 0.68, "", ha="center", va="center", fontsize=44, wrap=True)
        self.count = self.fig.text(0.5, 0.38, "", ha="center", va="center", fontsize=110)
        self.info = self.fig.text(0.5, 0.08, "", ha="center", fontsize=18)
        if simulated:
            self.fig.text(0.5, 0.94, "SIMULATED DATA", ha="center", fontsize=18)
        plt.show(block=False)

    def show(self, prompt, count="", info="", colour="black"):
        if not plt.fignum_exists(self.fig.number):
            raise KeyboardInterrupt                    # window closed by the user
        self.prompt.set_text(prompt)
        self.count.set_text(count)
        self.count.set_color(colour)
        self.info.set_text(info)
        plt.pause(0.1)


def check_sensor(sensor):
    if sensor.silent_for() > 3:
        raise SystemExit("Sensor data stopped. Completed steps are saved.")


def record_step(screen, sensor, mic, prompt, seconds, progress):
    """Count down, then capture `seconds` from both sources at once."""
    end = time.time() + GET_READY_SEC
    while time.time() < end:
        check_sensor(sensor)
        mic.total
        screen.show(f"Next: {prompt}", f"{end - time.time():.0f}", f"Get ready. {progress}", "grey")

    sensor_start, mic_start = sensor.buffer.total, mic.total
    dropped_before = sensor.dropped_samples
    n_sensor, n_mic = int(seconds * FS), int(seconds * mic.fs)
    end = time.time() + seconds
    while sensor.buffer.total < sensor_start + n_sensor or mic.total < mic_start + n_mic:
        check_sensor(sensor)
        if time.time() > end + 5:
            raise SystemExit("A source is delivering too slowly. Completed steps are saved.")
        screen.show(prompt, f"{max(end - time.time(), 0):.0f}", f"RECORDING. {progress}", "#c0392b")

    return (sensor.buffer.get(sensor_start, n_sensor), mic.buffer.get(mic_start, n_mic),
            sensor.dropped_samples - dropped_before)


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard guided recording")
    parser.add_argument("--port", required=True, help="e.g. COM3, or sim")
    parser.add_argument("--name", required=True, help="person name or code (letters, digits, - _)")
    parser.add_argument("--time-scale", type=float, default=1.0, help="shorten steps (sim only)")
    args = parser.parse_args()

    simulated = args.port == "sim"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        raise SystemExit("--name may contain only letters, digits, - and _")
    if args.time_scale != 1.0 and not simulated:
        raise SystemExit("--time-scale is only for --port sim")
    folder = ROOT / "data" / ("simulated" if simulated else "real") / args.name
    if (folder / "labels.csv").exists():
        raise SystemExit(f"{folder} already has a session. Use another --name.")

    sensor = SensorReader(args.port)
    mic = MicReader(simulated)
    try:
        screen = Screen(simulated)
        deadline = time.time() + 120
        while sensor.silent_for() > 0.5:
            if time.time() > deadline:
                raise SystemExit("No sensor data received.")
            screen.show("Press the ESP32 button", "", "Waiting for STREAM mode (LED stays on)")

        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, (step, prompt, seconds, label, kind, loudness) in enumerate(STEPS):
            counts, audio, dropped = record_step(
                screen, sensor, mic, prompt, seconds * args.time_scale,
                f"Step {i + 1} of {len(STEPS)}")
            sf.write(folder / f"{step}_sensor.wav", np.clip(to_audio(counts), -1, 1), FS, subtype="PCM_16")
            sf.write(folder / f"{step}_mic.wav", np.clip(audio, -1, 1), mic.fs, subtype="PCM_16")

            pitch, speaking = mic_truth(audio, mic.fs) if label == "speech" else (None, 0.0)
            rows.append([f"{step}_sensor.wav", label, kind, "", loudness,
                         "" if pitch is None else f"{pitch:.1f}", f"{speaking:.3f}"])
            with open(folder / "labels.csv", "w", newline="") as f:    # saved after every step
                csv.writer(f).writerows([HEADER] + rows)

            print(f"{step}: dropped {dropped}, sensor RMS {counts.std():.1f} counts, "
                  f"mic voiced {speaking:.1f} s")
            if label == "speech" and pitch is None:
                print("  WARNING: the mic heard no voice. Check the microphone.")
        if mic.overflows:
            print(f"WARNING: the microphone reported {mic.overflows} overflow(s).")
        screen.show("Finished", "", f"Saved to {folder.relative_to(ROOT)}")
        plt.pause(2)
        print(f"Saved {len(rows)} steps to {folder}")
    except KeyboardInterrupt:
        print("Stopped. Completed steps are saved.")
    finally:
        sensor.close()
        mic.close()
        plt.close("all")


if __name__ == "__main__":
    main()
