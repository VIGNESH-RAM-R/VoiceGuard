"""Connect the VoiceGuard ESP32 to the dashboard over USB serial.

    python analysis/device_bridge.py                  # finds the board by itself
    python analysis/device_bridge.py --port COM3
    python analysis/device_bridge.py --fake           # no board: STREAM mode from synthetic clips
    python analysis/device_bridge.py --fake run       # no board: RUN mode

Both board modes are handled, and the button can be pressed at any time:
  STREAM (LED on)    raw samples arrive and analyze.py's detector runs here
  RUN (LED blinks)   the board analyses and sends a summary line every 10 s

outputs/session_summary.json is rewritten every 3 s while data keeps arriving.
Only one program can use the port: close the Arduino Serial Monitor first.
"""
import argparse
import glob
import json
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import serial
from serial.tools import list_ports

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
import analyze                                                      # noqa: E402
from live_mic_demo import Monitor                                   # noqa: E402
from record_serial import SAMPLES, SYNC, open_port, parse_frames, write_summary   # noqa: E402
from sensor import to_audio                                         # noqa: E402

FS = 4000
WRITE_SEC = 3.0
QUIET_SEC = 15.0                 # the board sends a RUN line every 10 s
RUN_LINE_SEC = 10.0
# USB-serial chips found on ESP32 boards: CP210x, CH340/CH9102, FTDI, Espressif
USB_IDS = {0x10C4, 0x1A86, 0x0403, 0x303A}
# What the dashboard reads, besides "generated" and "files" (as analyze.py writes it)
DASHBOARD_KEYS = ["duration_s", "speaking_pct", "average_pitch_hz", "time_dose_s", "cycle_dose",
                  "alert_count", "mean_db", "loud_pct", "loud_alert_count", "calibrated"]
SIMULATED_LABEL = "ESP32 (SIMULATED data)"      # the dashboard translates this text


# ---- Serial format (see sendFrame and printSummary in voiceguard.ino) --------

def parse_line(line):
    """One text line from the board: ("summary", dict), ("ml", dict) or None."""
    start = line.rfind(b"{")     # skips boot messages and left-over STREAM bytes
    if start < 0:
        return None
    try:
        data = json.loads(line[start:].decode("ascii").strip())
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if all(key in data for key in DASHBOARD_KEYS):
        return "summary", data
    if "ml_class" in data:
        return "ml", data
    return None


class Parser:
    """Split the byte stream into STREAM frames and RUN-mode lines."""

    def __init__(self):
        self.binary = bytearray()
        self.text = bytearray()

    def feed(self, data):
        self.binary += data
        self.text += data
        events = [("frame", frame) for frame in parse_frames(self.binary)]
        *lines, rest = bytes(self.text).split(b"\n")
        self.text = bytearray(rest[-1000:])      # binary data may hold no newline
        return events + [event for event in map(parse_line, lines) if event]


# ---- Session -----------------------------------------------------------------

class SensorMonitor(Monitor):
    """analyze.py's detector on a sliding context, without the demo's pitch cleaning."""

    def _clean_new_frames(self):
        self.clean = self.pitch.copy()
        self.corrected = np.zeros(len(self.pitch), bool)


class Session:
    """Keeps the numbers for the dashboard, whichever mode the board is in."""

    def __init__(self):
        self.mode = None             # "STREAM" or "RUN" once data has arrived
        self.monitor = None
        self.summary = None          # latest RUN line, in dashboard form
        self.offset, self.calibrated = analyze.load_calibration()
        self.alerts = 0
        self.last_seq = None
        self.lost = 0                # frames lost on the serial link
        self.dropped = 0             # samples the board says it dropped
        self.raw = np.zeros(0)       # last 3 s of ADC counts, for the signal check
        self.analysed = 0

    def new_mode(self, mode):
        self.mode, self.alerts, self.lost, self.summary = mode, 0, 0, None
        self.last_seq, self.raw, self.analysed = None, np.zeros(0), 0
        self.monitor = SensorMonitor(self.offset, analyze.ALERT_FRACTION) if mode == "STREAM" else None
        print(f"Board is in {mode} mode.", flush=True)

    def frame(self, seq, dropped, counts):
        gap = 0 if self.last_seq is None else (seq - self.last_seq - 1) & 0xFFFF
        if self.mode != "STREAM" or gap > 1000:      # large jump: STREAM was restarted
            self.new_mode("STREAM")
            gap = 0
        self.last_seq, self.dropped = seq, dropped
        if gap:                                      # keep the timing of lost frames
            self.lost += gap
            self.monitor.add(np.zeros(gap * SAMPLES))
        self.raw = np.concatenate([self.raw, counts])[-3 * FS:]
        self.monitor.add(to_audio(counts))
        self.monitor.pcm.clear()                     # raw audio is not kept
        if self.monitor.total - self.analysed >= FS // 2:
            self.analysed = self.monitor.total
            self.monitor.analyse()
            self.check_alerts()

    def run_line(self, data):
        if self.mode != "RUN":
            self.new_mode("RUN")
        elif self.summary and data["duration_s"] < self.summary["duration_s"]:
            self.alerts = 0                          # the board restarted
        self.dropped = data.get("dropped_samples", 0)
        self.summary = {"generated": datetime.now().isoformat(timespec="seconds"),
                        **{key: data[key] for key in DASHBOARD_KEYS}}
        self.check_alerts()
        print(self.describe(), flush=True)

    def data(self, final=False):
        """The dashboard values, or None if there is nothing to show yet."""
        if self.mode == "RUN":
            return self.summary
        if self.mode != "STREAM":
            return None
        if final:
            self.monitor.analyse(final=True)
        if not len(self.monitor.speech):
            return None
        stats = {**self.monitor.stats(), "calibrated": self.calibrated}
        return {key: stats[key] for key in DASHBOARD_KEYS}

    def check_alerts(self):
        data = self.data()
        if data and data["alert_count"] > self.alerts:
            self.alerts = data["alert_count"]
            print(f"ALERT at {data['duration_s']:.0f} s "
                  f"(voiced > {analyze.ALERT_FRACTION:.0%} of the window)", flush=True)

    def describe(self):
        d = self.data()
        if d is None:
            return "Waiting for enough data..."
        pitch = "n/a" if d["average_pitch_hz"] is None else f"{d['average_pitch_hz']:.0f} Hz"
        text = (f"{self.mode:<6} {d['duration_s']:7.1f} s | speaking {d['speaking_pct']:5.1f}% | "
                f"pitch {pitch} | alerts {d['alert_count']}")
        if self.mode == "STREAM":
            text += f" | signal centre {self.raw.mean():.0f}, level {self.raw.std():.0f} counts"
        if self.lost or self.dropped:
            text += f" | LOST frames {self.lost}, dropped samples {self.dropped}"
        return text

    def signal_warnings(self):
        """Obvious wiring problems, seen in the raw STREAM samples."""
        if self.mode != "STREAM" or len(self.raw) < FS:
            return []
        warnings = []
        if self.raw.std() < 3:
            warnings.append("signal is almost flat: check the sensor's power and output wire")
        if not 1200 <= self.raw.mean() <= 2900:
            warnings.append(f"signal centre is {self.raw.mean():.0f}, expected near 2048: check the bias")
        if np.mean((self.raw <= 5) | (self.raw >= 4090)) > 0.005:
            warnings.append("signal is clipping at the edge of the ADC range")
        return warnings


# ---- Simulated board ---------------------------------------------------------

class FakeBoard:
    """Behaves like the board's serial port, using the synthetic clips as the sensor."""

    def __init__(self, mode, patterns, speed=1.0):
        paths = [p for pattern in patterns for p in sorted(glob.glob(pattern))]
        if not paths:
            raise SystemExit("No clips found for --fake. Run: python generate_data.py")
        signal = np.concatenate([analyze.load_wav(p)[0] for p in paths])
        self.counts = np.clip(np.round(signal * 2048) + 2048, 0, 4095).astype("<u2")
        self.mode, self.speed = mode, speed
        self.start, self.sent = time.time(), 0          # frames produced so far
        self.pending = bytearray(b"ets Jul 29 2019 12:21:46\r\n\x00\xfe")   # boot noise
        self.monitor = SensorMonitor(analyze.load_calibration()[0], analyze.ALERT_FRACTION)

    def _frame_counts(self):
        index = np.arange(self.sent * SAMPLES, (self.sent + 1) * SAMPLES) % len(self.counts)
        return self.counts[index]

    def _produce(self):
        due = int((time.time() - self.start) * self.speed * FS / SAMPLES)
        due = min(due, self.sent + 100)                 # never more than 3 s at once
        while self.sent < due:
            counts = self._frame_counts()
            if self.mode == "stream":
                payload = counts.tobytes()
                self.pending += (SYNC + struct.pack("<HHH", self.sent & 0xFFFF, SAMPLES, 0)
                                 + payload + struct.pack("<H", sum(payload) & 0xFFFF))
            else:
                self.monitor.add(to_audio(counts))
                if (self.sent + 1) % 16 == 0:
                    self.monitor.analyse()
                if (self.sent + 1) % int(RUN_LINE_SEC * FS / SAMPLES) == 0:
                    self.pending += self.summary_line()
            self.sent += 1

    def summary_line(self):
        """The same text as printSummary() in voiceguard.ino."""
        s = self.monitor.stats()
        number = lambda value: "null" if value is None else f"{value:.1f}"   # noqa: E731
        calibrated = "true" if analyze.load_calibration()[1] else "false"
        return (f'{{"speaking_pct":{s["speaking_pct"]:.1f},'
                f'"average_pitch_hz":{number(s["average_pitch_hz"])},'
                f'"time_dose_s":{s["time_dose_s"]:.2f},"cycle_dose":{s["cycle_dose"]:.0f},'
                f'"alert_count":{s["alert_count"]},"duration_s":{s["duration_s"]:.1f},'
                f'"dropped_samples":0,"mean_db":{number(s["mean_db"])},'
                f'"loud_pct":{s["loud_pct"]:.1f},"loud_alert_count":null,'
                f'"calibrated":{calibrated}}}\n').encode("ascii")

    @property
    def in_waiting(self):
        self._produce()
        return len(self.pending)

    def read(self, n):
        self._produce()
        if not self.pending:
            time.sleep(0.02)
        out = bytes(self.pending[:n])
        del self.pending[:n]
        return out

    def close(self):
        pass


# ---- Connection and main loop ------------------------------------------------

def describe_ports():
    ports = list_ports.comports()
    return "\n".join(f"  {p.device}: {p.description}" for p in ports) or "  (no serial ports)"


def find_port():
    """The one port with an ESP32-type USB chip, or None."""
    found = [p.device for p in list_ports.comports() if p.vid in USB_IDS]
    if len(found) > 1:
        raise SystemExit("Several possible boards. Choose one with --port:\n" + describe_ports())
    return found[0] if found else None


def connect(wanted, end):
    """Wait until the board can be opened. Returns (port, name), or None at `end`."""
    said = None
    while end is None or time.time() < end:
        name = wanted or find_port()
        if name is None:
            message = ("Waiting for the board: plug in the USB cable (use --port if it is not "
                       "found). Ports now:\n" + describe_ports())
        else:
            try:
                return open_port(name), name
            except (serial.SerialException, OSError) as error:
                message = (f"Cannot open {name}. Close the Arduino Serial Monitor and other "
                           f"VoiceGuard tools. ({error})")
        if message != said:
            print(message, flush=True)
            said = message
        time.sleep(1)
    return None


def receive(port, session, label, path, end):
    """Read from one connection until `end` (or an error from an unplugged cable)."""
    parser = Parser()
    last_good, last_write, received, warned = time.time(), 0.0, 0, False
    while end is None or time.time() < end:
        data = port.read(port.in_waiting or 1)
        received += len(data)
        new_line = False
        for kind, value in parser.feed(data):
            last_good, warned = time.time(), False
            if kind == "frame":
                session.frame(*value)
            elif kind == "summary":
                session.run_line(value)
                new_line = True
            else:
                print(f"Sound class: {value['ml_class']} ({value.get('ml_time_ms')} ms)", flush=True)

        now = time.time()
        alive = now - last_good < QUIET_SEC
        if new_line or (alive and now - last_write >= WRITE_SEC):
            values = session.data()
            if values:
                last_write = now
                write_summary(values, label, path)
                if session.mode == "STREAM":
                    print(session.describe(), flush=True)
                    for warning in session.signal_warnings():
                        print(f"  WARNING: {warning}", flush=True)
        if not alive and not warned:
            warned = True
            print(f"No valid data for {QUIET_SEC:.0f} s. " +
                  ("Nothing is arriving: is the sketch uploaded? Press EN on the board."
                   if not received else
                   "Bytes arrive but none are VoiceGuard data: upload voiceguard.ino (921600 baud)."),
                  flush=True)
            received = 0


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard ESP32 to dashboard bridge")
    parser.add_argument("--port", help="serial port, e.g. COM3 (default: find the board)")
    parser.add_argument("--list", action="store_true", help="list serial ports and exit")
    parser.add_argument("--fake", nargs="?", const="stream", choices=["stream", "run"],
                        help="simulate the board in STREAM (default) or RUN mode")
    parser.add_argument("--fake-clips", nargs="+", help="WAV files or patterns for --fake")
    parser.add_argument("--speed", type=float, default=1.0, help="speed of --fake")
    parser.add_argument("--window", type=float, default=analyze.ALERT_WINDOW_SEC,
                        help="alert window in seconds for STREAM and --fake (default 30, as in dsp.h)")
    parser.add_argument("--duration", type=float, help="stop after this many seconds")
    parser.add_argument("--summary-out", type=Path, default=ROOT / "outputs" / "session_summary.json")
    args = parser.parse_args()

    if args.list:
        print(describe_ports())
        return
    analyze.ALERT_WINDOW_SEC = args.window
    end = time.time() + args.duration if args.duration else None
    session = Session()
    label = None
    try:
        if args.fake:
            data_dir = ROOT / "data" / "synthetic"
            clips = args.fake_clips or [str(data_dir / "speech_*_snr20.wav"),
                                        str(data_dir / "humming_*_snr20.wav")]
            print("SIMULATED board: no hardware is being read. Ctrl+C to stop.", flush=True)
            label = SIMULATED_LABEL
            receive(FakeBoard(args.fake, clips, args.speed), session, label, args.summary_out, end)
        else:
            while end is None or time.time() < end:
                connection = connect(args.port, end)
                if connection is None:
                    break
                port, name = connection
                label = f"ESP32 live on {name}"
                print(f"Connected to {name}. Press the board's button to change mode. "
                      "Ctrl+C to stop.", flush=True)
                try:
                    receive(port, session, label, args.summary_out, end)
                except (serial.SerialException, OSError) as error:
                    print(f"Connection lost: {error}", flush=True)
                    session.mode = None
                    time.sleep(1)
                finally:
                    port.close()
    except KeyboardInterrupt:
        print("Stopped.")
    values = session.data(final=True)
    if values and label:
        write_summary(values, label, args.summary_out)
        print(f"Last values saved to {args.summary_out}")


if __name__ == "__main__":
    main()
