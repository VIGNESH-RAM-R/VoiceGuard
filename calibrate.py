"""Set the loudness calibration from a recording with a known sound level.

Record steady speech with the sensor in place while a sound level meter (or phone
app) at a fixed distance reads the average level, then:

    python calibrate.py recordings/cal.wav --db 68

Writes calibration.json (used by analyze.py) and
firmware/voiceguard/calibration.h (upload the sketch again afterwards).
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import analyze

HEADER = analyze.CAL_FILE.parent / "firmware" / "voiceguard" / "calibration.h"


def compute_offset(path, reference_db):
    """CAL_OFFSET such that the mean level of the voiced frames equals reference_db."""
    x, fs = analyze.load_wav(path)
    if np.mean(np.abs(x) >= 0.999) > 0.001:
        raise SystemExit("The recording is clipped. Lower the gain and record again.")
    y, is_speech, _ = analyze.analyze(x, fs)
    seconds = is_speech.sum() * analyze.FRAME_SEC
    if seconds < 1.0:
        raise SystemExit(f"Only {seconds:.1f} s of voice found; at least 1 s is needed.")
    raw = analyze.frame_levels(y, fs, 0.0)[is_speech]
    return reference_db - float(raw.mean()), seconds, float(raw.std())


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard loudness calibration")
    parser.add_argument("wav", help="recording made with the sensor")
    parser.add_argument("--db", type=float, required=True, help="reference level in dB")
    args = parser.parse_args()
    if not 30 <= args.db <= 130:
        raise SystemExit("--db should be a sound level between 30 and 130.")

    offset, seconds, spread = compute_offset(args.wav, args.db)
    analyze.CAL_FILE.write_text(json.dumps({
        "cal_offset": round(offset, 2), "reference_db": args.db,
        "recording": Path(args.wav).name,
        "date": datetime.now().isoformat(timespec="seconds")}, indent=2))
    HEADER.write_text("// Written by calibrate.py\n#pragma once\n"
                      f"#define CAL_OFFSET_DB {offset:.2f}f\n#define CAL_IS_SET 1\n")
    print(f"CAL_OFFSET = {offset:.2f} dB (from {seconds:.1f} s of voice, "
          f"level spread {spread:.1f} dB)")
    print(f"Saved {analyze.CAL_FILE.name} and {HEADER.name}. Upload the sketch again.")


if __name__ == "__main__":
    main()
