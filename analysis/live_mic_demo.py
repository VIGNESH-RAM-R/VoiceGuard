"""Backup live demo: the VoiceGuard detector on the laptop microphone.

This uses an AIR microphone, not the neck-worn sensor. It shows how the software
behaves; its numbers say nothing about the sensor.

    python analysis/live_mic_demo.py
    python analysis/live_mic_demo.py --window 30 --save
    python analysis/live_mic_demo.py --simulate "data/synthetic/humming_*_snr20.wav" --speed 4

The detector is analyze.py's: every 0.5 s it is run on the last 10 s of audio, and
a frame is added to the running totals once it is 240 ms behind the newest audio.
"""
import argparse
import glob
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import matplotlib
BACKEND = matplotlib.get_backend()      # ml_classify switches to Agg when imported
import matplotlib.pyplot as plt         # noqa: E402
import numpy as np                      # noqa: E402
import soundfile as sf                  # noqa: E402
from scipy.signal import ellip, ellipord, resample_poly, sosfilt   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import analyze                          # noqa: E402
from record_serial import write_summary   # noqa: E402

FS = 4000
FRAME = 120                             # 30 ms
CONTEXT_FRAMES = 333                    # analysed context, about 10 s
LAG_FRAMES = 8                          # frames not yet counted into the totals
STEP_SEC = 0.5                          # analysis interval (also the ML window)
SUMMARY_SEC = 3.0
ORANGE, BLUE, GREY = "#eb6834", "#2a78d6", "#6b6a65"
MODEL_PATH = ROOT / "outputs" / "ml_demo_model.joblib"


# ---- Audio sources -----------------------------------------------------------

class Downsampler:
    """Streaming conversion from the microphone rate to 4 kHz.

    A sharp elliptic low-pass (flat to 1.85 kHz, 50 dB down from 2.1 kHz), then
    linear interpolation. The position of the next output sample is carried from
    one chunk to the next. The classifier looks at the whole 0-2 kHz spectrum, so a
    gentler filter would change what it sees.
    """

    def __init__(self, fs_in):
        self.step = fs_in / FS
        self.passthrough = fs_in == FS
        order, edge = ellipord(1850, 2100, 0.5, 50, fs=fs_in)
        self.sos = ellip(order, 0.5, 50, edge, fs=fs_in, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2))
        self.carry = 0.0                    # last filtered sample of the previous chunk
        self.pos = 1.0                      # next output position (0 = carry)

    def process(self, chunk):
        if self.passthrough:
            return chunk
        filtered, self.zi = sosfilt(self.sos, chunk, zi=self.zi)
        signal = np.concatenate([[self.carry], filtered])
        positions = np.arange(self.pos, len(signal) - 1 + 1e-9, self.step)
        out = np.interp(positions, np.arange(len(signal)), signal)
        next_pos = (positions[-1] + self.step) if len(positions) else self.pos
        self.pos = next_pos - (len(signal) - 1)
        self.carry = signal[-1]
        return out


class MicSource:
    """The default (or chosen) microphone through sounddevice."""

    simulated = False
    label = "Laptop microphone (air microphone, live demo)"

    def __init__(self, device=None):
        import sounddevice as sd
        info = sd.query_devices(device, kind="input")
        self.fs = int(info["default_samplerate"])
        sd.check_input_settings(device=device, channels=1, samplerate=self.fs)
        self.name = info["name"]
        self.queue = queue.Queue()
        self.overflows = 0
        self.stream = sd.InputStream(device=device, samplerate=self.fs, channels=1,
                                     callback=self._callback)
        self.stream.start()

    def _callback(self, data, frames, time_info, status):
        if status:
            self.overflows += 1
        self.queue.put(data[:, 0].astype(np.float64))

    def read(self):
        chunks = []
        while not self.queue.empty():
            chunks.append(self.queue.get())
        return chunks

    @property
    def finished(self):
        return False

    def close(self):
        self.stream.stop()
        self.stream.close()


class SimSource:
    """WAV clips played in real time (times `speed`), as a 48 kHz "microphone"."""

    simulated = True
    label = "Laptop microphone (SIMULATED input)"
    name = "simulated"
    overflows = 0

    def __init__(self, patterns, speed=1.0):
        paths = [p for pattern in patterns for p in (sorted(glob.glob(pattern)) or [pattern])]
        if not paths:
            raise SystemExit("No files match --simulate.")
        signal = np.concatenate([analyze.load_wav(p)[0] for p in paths])
        self.fs = 48000
        self.signal = resample_poly(signal, 12, 1)       # 4 kHz to 48 kHz
        self.speed, self.sent, self.start = speed, 0, time.time()

    def read(self):
        due = min(int((time.time() - self.start) * self.fs * self.speed), len(self.signal))
        chunk = self.signal[self.sent:due]
        self.sent = due
        return [chunk] if len(chunk) else []

    @property
    def finished(self):
        return self.sent >= len(self.signal)

    def close(self):
        pass


# ---- Detector and statistics -------------------------------------------------

class Monitor:
    """Runs analyze.py's detector on a sliding context and keeps running totals."""

    def __init__(self, cal_offset):
        self.cal = cal_offset
        self.recent = np.zeros(0)           # latest 4 kHz samples
        self.base = 0                       # absolute index of recent[0]
        self.total = 0                      # samples received
        self.pcm = []                       # everything, as int16, for --save
        self.speech = np.zeros(0, bool)     # counted frames
        self.pitch = np.zeros(0)
        self.db = np.zeros(0)

    def add(self, samples):
        if not len(samples):
            return
        self.pcm.append((np.clip(samples, -1, 1) * 32767).astype(np.int16))
        self.recent = np.concatenate([self.recent, samples])
        self.total += len(samples)
        keep = (CONTEXT_FRAMES + 10) * FRAME
        if len(self.recent) > keep:
            self.base += len(self.recent) - keep
            self.recent = self.recent[-keep:]

    def analyse(self, final=False):
        """Analyse the context. Returns what the window needs to draw."""
        frames = self.total // FRAME
        if frames < 12:
            return None
        start = max(0, frames - CONTEXT_FRAMES)
        x = self.recent[start * FRAME - self.base:frames * FRAME - self.base]
        y, speech, pitch = analyze.analyze(x, FS)
        levels = analyze.frame_levels(y, FS, self.cal)

        upto = frames if final else frames - LAG_FRAMES
        counted = len(self.speech)
        if upto > counted:
            if counted < start:             # fell far behind: treat the gap as unvoiced
                gap = start - counted
                self.speech = np.concatenate([self.speech, np.zeros(gap, bool)])
                self.pitch = np.concatenate([self.pitch, np.full(gap, np.nan)])
                self.db = np.concatenate([self.db, np.full(gap, -120.0)])
                counted = start
            a, b = counted - start, upto - start
            self.speech = np.concatenate([self.speech, speech[a:b]])
            self.pitch = np.concatenate([self.pitch, pitch[a:b]])
            self.db = np.concatenate([self.db, levels[a:b]])
        return x, speech, pitch

    def stats(self):
        n, voiced = len(self.speech), self.speech.sum()
        out = {"duration_s": round(n * analyze.FRAME_SEC, 2)}
        out["speaking_pct"] = round(100 * voiced / n, 1) if n else 0.0
        out["average_pitch_hz"] = round(float(np.nanmean(self.pitch[self.speech])), 1) if voiced else None
        out["time_dose_s"] = round(float(voiced * analyze.FRAME_SEC), 2)
        out["cycle_dose"] = round(float(np.nansum(self.pitch[self.speech]) * analyze.FRAME_SEC))
        out["alert_count"] = analyze.count_alerts(self.speech) if n else 0
        levels = self.db[self.speech]
        out["mean_db"] = round(float(levels.mean()), 1) if voiced else None
        out["loud_pct"] = round(float(100 * np.mean(levels > analyze.LOUD_DB)), 1) if voiced else 0.0
        out["loud_alert_count"] = None
        return out


def load_model(retrain):
    """The random forest of the exported firmware model (20 trees, depth 10)."""
    import joblib
    import ml_classify as ml                # also needed later for the features
    plt.switch_backend(BACKEND)             # undo the Agg that ml_classify selects
    if MODEL_PATH.exists() and not retrain:
        return joblib.load(MODEL_PATH)
    print("Training the sound classifier once (about a minute)...")
    X, y, _, _ = ml.build_windows()
    model = ml.forest(20, 10).fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


def beep():
    def run():
        try:
            import winsound
            winsound.Beep(1000, 500)
        except ImportError:
            print("\a", end="", flush=True)
    threading.Thread(target=run, daemon=True).start()


# ---- Window and main loop ----------------------------------------------------

class Demo:
    def __init__(self, source, monitor, model, args, calibrated):
        self.source, self.monitor, self.model, self.args = source, monitor, model, args
        self.calibrated = calibrated
        self.down = Downsampler(source.fs)
        self.last_analysis = 0
        self.last_write = 0.0
        self.alerts_seen = 0
        self.flash_until = 0.0
        self.ml_text = "starting..."
        self.patches = []
        self.summary_path = args.summary_out
        self.build_window()

    def build_window(self):
        self.fig = plt.figure(figsize=(12, 7))
        grid = self.fig.add_gridspec(3, 3, height_ratios=[2, 1.2, 0.6])
        self.ax_sig = self.fig.add_subplot(grid[0, :2])
        self.ax_pitch = self.fig.add_subplot(grid[1, :2], sharex=self.ax_sig)
        self.ax_txt = self.fig.add_subplot(grid[0:2, 2])
        self.ax_ml = self.fig.add_subplot(grid[2, :])
        self.ax_txt.axis("off")
        self.ax_ml.axis("off")
        self.sig_line, = self.ax_sig.plot([], [], lw=0.5, color=BLUE)
        self.ax_sig.set(xlim=(-10, 0), ylabel="Amplitude", title="Signal (shaded = speech), last 10 s")
        self.pitch_line, = self.ax_pitch.plot([], [], ".", color=ORANGE)
        self.ax_pitch.set(ylim=(50, 500), ylabel="Pitch (Hz)", xlabel="Seconds ago")
        self.text = self.ax_txt.text(0, 1, "", va="top", family="monospace", fontsize=12,
                                     transform=self.ax_txt.transAxes)
        self.ml = self.ax_ml.text(0.5, 0.5, "", ha="center", va="center", fontsize=24)
        tag = "SIMULATED INPUT. " if self.source.simulated else ""
        self.fig.suptitle(f"{tag}Microphone demo: air microphone, NOT the neck sensor",
                          color="#c0392b", fontsize=13)
        self.fig.tight_layout(rect=(0, 0, 1, 0.95))

    def predict(self):
        """Sound class of the latest 0.5 s."""
        if self.model is None or len(self.monitor.recent) < 2000:
            return "off" if self.model is None else "starting..."
        import ml_classify as ml
        window = self.monitor.recent[-2000:]
        features = ml.window_features(window).reshape(1, -1)
        proba = self.model.predict_proba(features)[0]
        best = int(np.argmax(proba))
        return f"{ml.CLASSES[self.model.classes_[best]].replace('_', ' ')} ({proba[best]:.0%})"

    def draw(self, view, stats):
        x, speech, pitch = view
        t = (np.arange(len(x)) - len(x)) / FS
        self.sig_line.set_data(t, x - x.mean())
        limit = max(0.02, float(np.abs(x - x.mean()).max()) * 1.1)
        self.ax_sig.set_ylim(-limit, limit)
        for patch in self.patches:
            patch.remove()
        self.patches = []
        for a, b in analyze.runs(speech):
            self.patches.append(self.ax_sig.axvspan(t[0] + a * FRAME / FS, t[0] + b * FRAME / FS,
                                                    color=ORANGE, alpha=0.25, lw=0))
        self.pitch_line.set_data(t[0] + (np.arange(len(pitch)) + 0.5) * FRAME / FS, pitch)

        db = "n/a" if stats["mean_db"] is None else f"{stats['mean_db']:.1f} dB"
        pitch_text = "n/a" if stats["average_pitch_hz"] is None else f"{stats['average_pitch_hz']:.0f} Hz"
        seconds = int(stats["duration_s"])
        self.text.set_text(
            f"Speaking time  {stats['speaking_pct']:5.1f} %\n"
            f"Average pitch  {pitch_text:>7}\n"
            f"Time dose      {stats['time_dose_s']:5.1f} s\n"
            f"Cycle dose     {stats['cycle_dose']:>7}\n"
            f"Mean level     {db}\n"
            f"  {'calibrated' if self.calibrated else 'NOT CALIBRATED'}\n"
            f"Alerts         {stats['alert_count']:>7}\n"
            f"  (voiced > {analyze.ALERT_FRACTION:.0%} of {analyze.ALERT_WINDOW_SEC:.0f} s)\n"
            f"Elapsed        {seconds // 60:02d}:{seconds % 60:02d}")
        self.ml.set_text(f"Sound now: {self.ml_text}")

    def step(self):
        """Take in new audio; every 0.5 s analyse, update the window and the alerts."""
        for chunk in self.source.read():
            self.monitor.add(self.down.process(chunk))
        now = time.time()
        if self.monitor.total - self.last_analysis >= STEP_SEC * FS:
            self.last_analysis = self.monitor.total
            view = self.monitor.analyse()
            if view is not None:
                stats = self.monitor.stats()
                self.ml_text = self.predict()
                if stats["alert_count"] > self.alerts_seen:
                    self.alerts_seen = stats["alert_count"]
                    self.flash_until = now + 2.0
                    print(f"ALERT at {stats['duration_s']:.0f} s: voiced time above "
                          f"{analyze.ALERT_FRACTION:.0%} of {analyze.ALERT_WINDOW_SEC:.0f} s")
                    if not self.args.no_beep:
                        beep()
                self.draw(view, stats)
        flashing = now < self.flash_until
        self.fig.set_facecolor("#f2a2a2" if flashing else "white")
        if now - self.last_write >= SUMMARY_SEC and len(self.monitor.speech):
            self.last_write = now
            self.write()
        self.fig.canvas.draw_idle()

    def write(self):
        data = {**self.monitor.stats(), "calibrated": self.calibrated}
        write_summary(data, self.source.label, self.summary_path)

    def finish(self):
        """Count the last frames, write the summary, save the session if asked."""
        self.monitor.analyse(final=True)
        if len(self.monitor.speech):
            self.write()
            stats = self.monitor.stats()
            print(f"Final: speaking {stats['speaking_pct']}%, pitch {stats['average_pitch_hz']} Hz, "
                  f"time dose {stats['time_dose_s']} s, cycle dose {stats['cycle_dose']}, "
                  f"alerts {stats['alert_count']}, mean level {stats['mean_db']} dB"
                  f"{'' if self.calibrated else ' (not calibrated)'}")
        if self.args.save and self.monitor.pcm:
            folder = ROOT / "recordings"
            folder.mkdir(exist_ok=True)
            name = f"live_{datetime.now():%Y%m%d_%H%M%S}"
            sf.write(folder / f"{name}.wav", np.concatenate(self.monitor.pcm), FS, subtype="PCM_16")
            write_summary({**self.monitor.stats(), "calibrated": self.calibrated},
                          self.source.label, folder / f"{name}.json")
            print(f"Saved {folder / (name + '.wav')} and {name}.json")
        if self.source.overflows:
            print(f"Warning: the microphone reported {self.source.overflows} overflow(s).")

    def run(self):
        end = time.time() + self.args.duration if self.args.duration else None
        if self.args.snapshot:                           # test mode: no window, one picture
            while not self.source.finished and (end is None or time.time() < end):
                time.sleep(0.1)
                self.step()
            time.sleep(0.2)
            self.step()
            self.fig.savefig(self.args.snapshot, dpi=100)
            print(f"Snapshot saved to {self.args.snapshot}")
            return
        timer = self.fig.canvas.new_timer(interval=100)
        timer.add_callback(self.step)
        timer.start()
        if end:
            closer = self.fig.canvas.new_timer(interval=int(self.args.duration * 1000))
            closer.single_shot = True
            closer.add_callback(plt.close, self.fig)
            closer.start()
        plt.show()
        timer.stop()


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard live microphone demo")
    parser.add_argument("--window", type=float, default=30.0, help="alert window in seconds")
    parser.add_argument("--device", help="input device number or name")
    parser.add_argument("--save", action="store_true", help="save the session to recordings/")
    parser.add_argument("--no-ml", action="store_true", help="skip the sound classifier")
    parser.add_argument("--retrain", action="store_true", help="retrain the cached classifier")
    parser.add_argument("--cal-offset", type=float, help="dB calibration offset for this microphone")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--simulate", nargs="+", metavar="WAV", help="play WAV files instead of the mic")
    parser.add_argument("--speed", type=float, default=1.0, help="speed of --simulate")
    parser.add_argument("--duration", type=float, help="stop after this many seconds")
    parser.add_argument("--snapshot", help="test mode: no window; save a picture at the end")
    parser.add_argument("--no-beep", action="store_true")
    parser.add_argument("--summary-out", type=Path, default=ROOT / "outputs" / "session_summary.json")
    args = parser.parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    if args.window <= 0:
        raise SystemExit("--window must be positive.")
    analyze.ALERT_WINDOW_SEC = args.window

    offset, calibrated = analyze.load_calibration()
    if args.cal_offset is not None:
        offset, calibrated = args.cal_offset, True

    model = None if args.no_ml else load_model(args.retrain)
    plt.switch_backend("Agg" if args.snapshot else BACKEND)
    device = None
    if args.device:
        device = int(args.device) if args.device.isdigit() else args.device
    source = SimSource(args.simulate, args.speed) if args.simulate else MicSource(device)
    if not source.simulated:
        print(f"Listening on: {source.name} ({source.fs} Hz). Close the window to stop.")

    demo = Demo(source, Monitor(offset), model, args, calibrated)
    try:
        demo.run()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        source.close()
        demo.finish()


if __name__ == "__main__":
    main()
