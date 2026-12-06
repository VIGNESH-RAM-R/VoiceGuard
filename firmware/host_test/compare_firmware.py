"""Compare the firmware DSP (dsp.cpp, built for the PC) with analyze.py.

Usage:  python firmware/host_test/compare_firmware.py [--all]

Builds host_test, runs it on 20 clips (2 per sound class, or every clip with
--all) and writes outputs/firmware_comparison.csv.
"""
import argparse
import csv
import io
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from analyze import FRAME_SEC, analyze, load_wav   # noqa: E402

DATA_DIR = ROOT / "data" / "synthetic"
EXE = HERE / ("host_test.exe" if sys.platform == "win32" else "host_test")


def compile_program(exe, sources):
    """Compile with g++ or clang++, else the compiler from `pip install ziglang`."""
    if shutil.which("g++"):
        compiler = ["g++"]
    elif shutil.which("clang++"):
        compiler = ["clang++"]
    else:
        compiler = [sys.executable, "-m", "ziglang", "c++"]
    command = compiler + ["-std=c++17", "-O2", "-Wall", "-Wextra", "-o", str(exe)]
    command += [str(s) for s in sources]
    if subprocess.run(command).returncode != 0:
        raise SystemExit("Build failed. Install g++ or run: pip install ziglang")


def build():
    compile_program(EXE, [HERE / "main.cpp", HERE.parent / "voiceguard" / "dsp.cpp"])


def run_firmware(paths, session=False):
    """Run host_test and return its CSV rows."""
    flags = ["--session"] if session else []
    out = subprocess.run([str(EXE)] + flags + [str(p) for p in paths],
                         capture_output=True, text=True, check=True).stdout
    return list(csv.DictReader(io.StringIO(out)))


def pick_clips(rows):
    """Two clips per sound class, rotating through the noise levels."""
    chosen = []
    for n, kind in enumerate(dict.fromkeys(r["kind"] for r in rows)):
        clips = [r for r in rows if r["kind"] == kind]
        chosen += [clips[(n % 3) + 3], clips[((n + 1) % 3) + 6]]
    return chosen


def main():
    parser = argparse.ArgumentParser(description="Firmware vs analyze.py")
    parser.add_argument("--all", action="store_true", help="compare every clip")
    args = parser.parse_args()

    with open(DATA_DIR / "labels.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if not args.all:
        rows = pick_clips(rows)

    build()
    firmware = run_firmware([DATA_DIR / r["file"] for r in rows])

    table = []
    for row, fw in zip(rows, firmware):
        x, fs = load_wav(DATA_DIR / row["file"])
        _, is_speech, pitch = analyze(x, fs)
        py_time = is_speech.sum() * FRAME_SEC
        py_pitch = float(np.nanmean(pitch)) if is_speech.any() else None
        fw_time = float(fw["speaking_s"])
        fw_pitch = float(fw["average_pitch_hz"]) or None      # 0 means no speech
        both = py_pitch is not None and fw_pitch is not None
        table.append({
            "file": row["file"],
            "true_s": round(float(row["true_speaking_s"]), 2),
            "python_s": round(float(py_time), 2),
            "firmware_s": round(fw_time, 2),
            "diff_s": round(fw_time - float(py_time), 2),
            "python_hz": round(py_pitch, 1) if py_pitch else "",
            "firmware_hz": round(fw_pitch, 1) if fw_pitch else "",
            "diff_hz": round(fw_pitch - py_pitch, 1) if both else "",
        })

    out = ROOT / "outputs" / ("firmware_comparison_all.csv" if args.all else "firmware_comparison.csv")
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    if not args.all:
        print(f"{'file':<32}" + "".join(f"{h:>12}" for h in list(table[0])[1:]))
        for t in table:
            values = list(t.values())
            print(f"{values[0]:<32}" + "".join(f"{v!s:>12}" for v in values[1:]))

    dt = np.abs([t["diff_s"] for t in table])
    dp = np.abs([t["diff_hz"] for t in table if t["diff_hz"] != ""])
    mismatch = sum((t["python_hz"] == "") != (t["firmware_hz"] == "") for t in table)
    voiced = [t for t in table if t["true_s"] > 0]
    print(f"\n{len(table)} clips")
    print(f"Speaking-time difference: mean {dt.mean():.3f} s, max {dt.max():.2f} s")
    if len(dp):
        print(f"Pitch difference: mean {dp.mean():.2f} Hz, max {dp.max():.1f} Hz")
    print(f"Clips where only one side found speech: {mismatch}")
    for name in ("python", "firmware"):
        err = np.mean([abs(t[f"{name}_s"] - t["true_s"]) / t["true_s"] for t in voiced])
        other = sum(t[f"{name}_s"] for t in table if t["true_s"] == 0)
        print(f"{name}: mean speaking-time error vs truth {err:.1%} ({len(voiced)} voiced clips), "
              f"false speech {other:.2f} s ({len(table) - len(voiced)} other clips)")

    # Alert rule on a longer recording (the 14 humming clips at 20 dB)
    session = sorted(DATA_DIR.glob("humming_*_snr20.wav"))
    from analyze import count_alerts
    signal = np.concatenate([load_wav(p)[0] for p in session])
    _, is_speech, _ = analyze(signal, 4000)
    fw = run_firmware(session, session=True)[0]
    print(f"\n70 s humming session: python {is_speech.sum() * FRAME_SEC:.2f} s, "
          f"{count_alerts(is_speech)} alert(s); firmware {float(fw['speaking_s']):.2f} s, "
          f"{fw['alert_count']} alert(s)")
    print(f"Table saved to {out}")


if __name__ == "__main__":
    main()
