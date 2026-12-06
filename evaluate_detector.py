"""Evaluate the rule-based detector of analyze.py on every synthetic clip.

Usage:  python evaluate_detector.py [--no-show] [--data FOLDER]

Columns of the result table:
  time_error_pct     mean |detected - true speaking time| / true, voiced clips
  detected_ratio_pct total detected / total true speaking time, voiced clips
  false_speech_pct   share of not_speech clip time marked as speech
  pitch_error_hz     mean |detected - true average pitch|, voiced clips
  no_pitch_clips     voiced clips with nothing detected (left out of pitch error)
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analyze import analyze, load_wav, vocal_dose
from classify import DATA_DIR, output_dir, read_labels, snr_label

COLUMNS = ["time_error_pct", "detected_ratio_pct", "false_speech_pct",
           "pitch_error_hz", "no_pitch_clips"]


def run_clip(row, data_dir):
    """Run the detector on one clip and compare it with the labels."""
    x, fs = load_wav(data_dir / row["file"])
    _, is_speech, pitch = analyze(x, fs)
    detected, _ = vocal_dose(is_speech, pitch)
    result = {"kind": row["kind"], "snr": int(row["snr_db"] or -1), "detected": detected,
              "true": float(row["true_speaking_s"]), "duration": len(x) / fs,
              "pitch_error": None}
    if row["true_pitch_hz"] and is_speech.any():
        result["pitch_error"] = abs(np.nanmean(pitch) - float(row["true_pitch_hz"]))
    return result


def summarise(results):
    """Turn a list of clip results into the table columns ("" = not applicable)."""
    voiced = [r for r in results if r["true"] > 0]
    other = [r for r in results if r["true"] == 0]
    out = dict.fromkeys(COLUMNS, "")
    if voiced:
        out["time_error_pct"] = np.mean([abs(r["detected"] - r["true"]) / r["true"] for r in voiced]) * 100
        out["detected_ratio_pct"] = sum(r["detected"] for r in voiced) / sum(r["true"] for r in voiced) * 100
        errors = [r["pitch_error"] for r in voiced if r["pitch_error"] is not None]
        if errors:
            out["pitch_error_hz"] = np.mean(errors)
        out["no_pitch_clips"] = len(voiced) - len(errors)
    if other:
        out["false_speech_pct"] = sum(r["detected"] for r in other) / sum(r["duration"] for r in other) * 100
    return {k: round(float(v), 2) if isinstance(v, (float, np.floating)) else v for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description="Evaluate the VoiceGuard detector")
    parser.add_argument("--no-show", action="store_true", help="save the plot only")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="data folder")
    args = parser.parse_args()
    out_dir = output_dir(args.data)

    results = [run_clip(row, args.data) for row in read_labels(args.data)]
    levels = sorted({r["snr"] for r in results}, reverse=True)
    kinds = list(dict.fromkeys(r["kind"] for r in results))

    # One row per noise level for all sounds, then per sound class
    table = []
    for sound in ["all"] + kinds:
        for snr in levels:
            subset = [r for r in results if r["snr"] == snr and sound in ("all", r["kind"])]
            table.append({"sound": sound, "snr_db": "n/a" if snr == -1 else snr, "clips": len(subset), **summarise(subset)})

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "detector_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    print("".join(f"{h:>19}" for h in table[0]))
    for row in table:
        print("".join(f"{v!s:>19}" for v in row.values()))

    # Plot both errors against SNR, one line per voiced sound class
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = [snr_label(s) for s in levels]
    for ax, column, title in [(axes[0], "time_error_pct", "Speaking-time error (%)"),
                              (axes[1], "pitch_error_hz", "Pitch error (Hz)")]:
        for sound in ["all"] + kinds:
            values = [row[column] for row in table if row["sound"] == sound]
            if all(v == "" for v in values):
                continue        # not_speech classes have no such error
            ax.plot(labels, [np.nan if v == "" else v for v in values], marker="o",
                    label=sound, lw=3 if sound == "all" else 1.5)
        ax.set(title=title, xlabel="SNR")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "detector_errors.png", dpi=120)
    print(f"\nTable and plot saved to {out_dir}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
