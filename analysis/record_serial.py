"""Receive data from the VoiceGuard ESP32 over USB serial.

Record raw audio (board in STREAM mode):
    python analysis/record_serial.py --port COM3 --seconds 10
Update the dashboard (board in RUN mode):
    python analysis/record_serial.py --port COM3 --live
"""
import argparse
import json
import os
import struct
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import serial
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
FS = 4000
BAUD = 921600
SYNC = b"\xa5\x5a"
SAMPLES = 120                          # samples per frame
FRAME_BYTES = 8 + 2 * SAMPLES + 2      # header, samples, checksum
SUMMARY_KEYS = ["speaking_pct", "average_pitch_hz", "time_dose_s",
                "cycle_dose", "alert_count", "duration_s"]


def parse_frames(buffer):
    """Remove complete frames from `buffer` (a bytearray).

    Returns a list of (sequence number, dropped count, 12-bit samples).
    Bytes that are not part of a valid frame are skipped.
    """
    frames = []
    while True:
        start = buffer.find(SYNC)
        if start < 0:
            del buffer[:-1]            # the last byte may begin a sync word
            return frames
        del buffer[:start]
        if len(buffer) < FRAME_BYTES:
            return frames
        seq, count, dropped = struct.unpack_from("<HHH", buffer, 2)
        payload = bytes(buffer[8:8 + 2 * SAMPLES])
        checksum, = struct.unpack_from("<H", buffer, 8 + 2 * SAMPLES)
        if count != SAMPLES or sum(payload) & 0xFFFF != checksum:
            del buffer[:2]             # false or damaged frame: search again
            continue
        frames.append((seq, dropped, np.frombuffer(payload, "<u2")))
        del buffer[:FRAME_BYTES]


def record(port, seconds, out_path, wait=60):
    """Save `seconds` of STREAM data to a 4 kHz WAV file."""
    needed = int(np.ceil(seconds * FS / SAMPLES))
    buffer, chunks = bytearray(), []
    lost, dropped, last_seq = 0, 0, None
    deadline = time.time() + wait
    print("Waiting for data. Press the button to switch to STREAM mode (LED stays on).")

    while len(chunks) < needed:
        buffer += port.read(port.in_waiting or 1)
        for seq, dropped, samples in parse_frames(buffer):
            if last_seq is not None:
                # Replace missing frames with mid-scale so timing is preserved
                gap = (seq - last_seq - 1) & 0xFFFF
                if gap > 1000:         # the stream was restarted
                    gap = 0
                lost += gap
                chunks += [np.full(SAMPLES, 2048, "<u2")] * gap
            last_seq = seq
            chunks.append(samples)
            deadline = time.time() + 3
        if time.time() > deadline:
            break

    if not chunks:
        raise SystemExit("No frames received. Check the port and that the board is in STREAM mode.")
    raw = np.concatenate(chunks[:needed]).astype(np.int32)
    # 12-bit (0..4095) to 16-bit, the same scaling the firmware uses
    audio = np.clip((raw - 2048) * 16, -32768, 32767).astype(np.int16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, audio, FS, subtype="PCM_16")
    print(f"Saved {len(audio) / FS:.2f} s to {out_path}")
    print(f"Lost frames: {lost}, samples dropped on the ESP32: {dropped}")
    if len(chunks) < needed:
        print("Warning: the stream stopped before the requested length.")


def parse_summary(line):
    """Return the summary dict from a RUN-mode line, or None for other text."""
    try:
        data = json.loads(line.decode("ascii").strip())
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(data, dict) and all(k in data for k in SUMMARY_KEYS):
        return data
    return None


def write_summary(data, source, path):
    """Write the file the dashboard reads, replacing it in one step."""
    summary = {"generated": datetime.now().isoformat(timespec="seconds"),
               "files": [source], **data}
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(summary, indent=2))
    for _ in range(5):
        try:
            os.replace(temp, path)
            return
        except PermissionError:        # Windows: the web server is reading it
            time.sleep(0.1)


def live(port, name):
    """Copy each summary line into outputs/session_summary.json until Ctrl+C."""
    path = ROOT / "outputs" / "session_summary.json"
    print("Listening (a line arrives every 10 s in RUN mode). Ctrl+C to stop.")
    buffer = bytearray()
    while True:
        buffer += port.read(port.in_waiting or 1)
        while b"\n" in buffer:
            line, _, rest = bytes(buffer).partition(b"\n")
            buffer = bytearray(rest)
            data = parse_summary(line)
            if data:
                write_summary(data, f"ESP32 live on {name}", path)
                print(json.dumps(data))
        del buffer[:-1000]             # discard binary noise with no newline


def open_port(name):
    """Open the port without toggling DTR/RTS, which would reset many boards."""
    port = serial.serial_for_url(name, baudrate=BAUD, timeout=0.2, do_not_open=True)
    port.dtr = False
    port.rts = False
    port.open()
    return port


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard serial receiver")
    parser.add_argument("--port", required=True, help="serial port, e.g. COM3")
    parser.add_argument("--live", action="store_true", help="read RUN-mode JSON lines")
    parser.add_argument("--seconds", type=float, default=10, help="recording length")
    parser.add_argument("--out", type=Path, help="output WAV file")
    args = parser.parse_args()

    out = args.out or ROOT / "recordings" / f"rec_{datetime.now():%Y%m%d_%H%M%S}.wav"
    with open_port(args.port) as port:
        try:
            if args.live:
                live(port, args.port)
            else:
                record(port, args.seconds, out)
        except KeyboardInterrupt:
            print("Stopped.")


if __name__ == "__main__":
    main()
