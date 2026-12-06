"""Background readers for the ESP32 (STREAM mode) and the laptop microphone.

Use the port name "sim" to get simulated data without any hardware.
"""
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_serial import FS, SAMPLES, SYNC, open_port, parse_frames   # noqa: E402


class Buffer:
    """Thread-safe growing signal, addressed by absolute sample number."""

    def __init__(self, keep):
        self.keep = keep                    # how many samples to remember
        self.data = np.zeros(0)
        self.total = 0                      # samples received so far
        self.lock = threading.Lock()

    def add(self, samples):
        with self.lock:
            self.data = np.concatenate([self.data, samples])[-self.keep:]
            self.total += len(samples)

    def latest(self, n):
        with self.lock:
            return self.data[-n:].copy()

    def get(self, start, n):
        """Samples number start .. start+n-1 (they must still be remembered)."""
        with self.lock:
            first = self.total - len(self.data)
            return self.data[start - first:start - first + n].copy()


class SensorReader:
    """Reads STREAM frames in a thread. The buffer holds raw 12-bit counts."""

    def __init__(self, port_name, keep_seconds=60):
        self.simulated = port_name == "sim"
        self.port = SimulatedPort() if self.simulated else open_port(port_name)
        self.buffer = Buffer(int(keep_seconds * FS))
        self.lost_frames = 0                # frames lost on the serial link
        self.device_dropped = 0             # samples the ESP32 says it dropped
        self.last_frame_time = None
        self.error = None
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        pending, last_seq = bytearray(), None
        try:
            while self.running:
                pending += self.port.read(self.port.in_waiting or 1)
                for seq, dropped, samples in parse_frames(pending):
                    gap = 0 if last_seq is None else (seq - last_seq - 1) & 0xFFFF
                    if 0 < gap <= 1000:     # larger jumps mean the stream restarted
                        self.lost_frames += gap
                        self.buffer.add(np.full(gap * SAMPLES, 2048.0))
                    last_seq = seq
                    self.device_dropped = dropped
                    self.buffer.add(samples.astype(float))
                    self.last_frame_time = time.time()
        except Exception as error:          # e.g. cable unplugged
            self.error = error

    @property
    def dropped_samples(self):
        return self.lost_frames * SAMPLES + self.device_dropped

    def silent_for(self):
        """Seconds since the last frame (infinite before the first one)."""
        if self.error:
            raise SystemExit(f"Serial port failed: {self.error}")
        return float("inf") if self.last_frame_time is None else time.time() - self.last_frame_time

    def close(self):
        self.running = False
        self.thread.join(timeout=2)
        if not self.simulated:
            self.port.close()


def to_audio(counts):
    """12-bit counts to -1..1, the same scaling as the firmware."""
    return (np.asarray(counts) - 2048.0) / 2048.0


def test_tone(first, n, fs, f0=180.0):
    """Syllable-like harmonic signal (0.4 s on, 0.2 s off) for simulation."""
    t = (first + np.arange(n)) / fs
    voice = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 5)) / 1.5
    return voice * ((t % 0.6) < 0.4)


class SimulatedPort:
    """Behaves like the serial port of a board in STREAM mode, in real time."""

    def __init__(self, skip_every=150):
        self.start = time.time()
        self.seq = 0
        self.skip_every = skip_every        # lose a frame now and then
        self.pending = bytearray()
        self.rng = np.random.default_rng(1)

    def _generate(self):
        due = int((time.time() - self.start) * FS / SAMPLES)
        while self.seq < due:
            signal = 0.2 * test_tone(self.seq * SAMPLES, SAMPLES, FS)
            signal += 0.003 * self.rng.standard_normal(SAMPLES)
            counts = np.clip(2048 + 2048 * signal, 0, 4095).astype("<u2").tobytes()
            if not (self.skip_every and self.seq % self.skip_every == self.skip_every - 1):
                self.pending += (SYNC + struct.pack("<HHH", self.seq & 0xFFFF, SAMPLES, 0)
                                 + counts + struct.pack("<H", sum(counts) & 0xFFFF))
            self.seq += 1

    @property
    def in_waiting(self):
        self._generate()
        return len(self.pending)

    def read(self, n):
        self._generate()
        if not self.pending:
            time.sleep(0.01)
        out = bytes(self.pending[:n])
        del self.pending[:n]
        return out


class MicReader:
    """Records the laptop microphone into a buffer (or simulates one)."""

    def __init__(self, simulated=False, keep_seconds=60):
        self.simulated = simulated
        if simulated:
            self.fs = 16000
            self.start = time.time()
        else:
            import sounddevice as sd        # only needed with real hardware
            self.fs = int(sd.query_devices(kind="input")["default_samplerate"])
        self.buffer = Buffer(int(keep_seconds * self.fs))
        self.overflows = 0
        if not simulated:
            self.stream = sd.InputStream(samplerate=self.fs, channels=1, callback=self._callback)
            self.stream.start()

    def _callback(self, data, frames, time_info, status):
        if status:
            self.overflows += 1
        self.buffer.add(data[:, 0].astype(float))

    @property
    def total(self):
        """Samples received so far."""
        if self.simulated:
            due = int((time.time() - self.start) * self.fs) - self.buffer.total
            if due > 0:
                self.buffer.add(0.3 * test_tone(self.buffer.total, due, self.fs))
        return self.buffer.total

    def close(self):
        if not self.simulated:
            self.stream.stop()
            self.stream.close()
