"""Report-ready figures (300 dpi, Times New Roman) in outputs/figures/.

Run classify.py, evaluate_detector.py and
firmware/host_test/compare_firmware.py --all first.

    python analysis/make_figures.py
    python analysis/make_figures.py --results outputs/real --data data/real
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
from matplotlib.colors import LinearSegmentedColormap   # noqa: E402
from matplotlib.font_manager import findfont            # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analyze import FRAME_SEC, analyze, load_wav   # noqa: E402
from classify import read_labels                   # noqa: E402

BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b"
SNR_COLOURS = {"20": "#86b6ef", "10": "#3987e5", "5": "#184f95", "n/a": BLUE}
BLUES = LinearSegmentedColormap.from_list("vg", ["#f4f8fd", "#86b6ef", "#184f95"])


def set_style():
    try:
        findfont("Times New Roman", fallback_to_default=False)
    except ValueError:
        print("WARNING: Times New Roman not found; a similar serif font is used.")
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 11, "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "grid.color": "#e4e3df", "savefig.dpi": 300,
    })


def read_csv(path):
    if not path.exists():
        print(f"  skipped: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} not found")
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def snr_name(value):
    return "n/a" if value == "n/a" else f"{value} dB"


class Figures:
    def __init__(self, results, out, note):
        self.results, self.out, self.note = results, out, note

    def save(self, fig, name):
        if self.note:                       # so a copied figure still says what it shows
            fig.text(0.995, -0.01, self.note, ha="right", va="top", fontsize=8, color=GREY)
        fig.savefig(self.out / name, bbox_inches="tight")
        plt.close(fig)
        print(f"  {name}")

    def accuracy_and_confusion(self):
        rows = read_csv(self.results / "classifier_report.csv")
        if not rows:
            return
        levels = list(dict.fromkeys(r["snr_db"] for r in rows if r["snr_db"] != "all"))
        picked = [[r for r in rows if r["snr_db"] == s] for s in levels]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        bars = ax.bar([f"{snr_name(s)}\n(n = {sum(int(r['clips']) for r in p)})"
                       for s, p in zip(levels, picked)],
                      [100 * float(p[0]["accuracy"]) for p in picked],
                      color=[SNR_COLOURS.get(s, BLUE) for s in levels], width=0.6)
        ax.bar_label(bars, fmt="%.1f%%", padding=2)
        ax.set(ylabel="Accuracy (%)", xlabel="Signal-to-noise ratio", ylim=(0, 108),
               title="Classifier accuracy vs SNR (test clips)")
        ax.grid(axis="y")
        self.save(fig, "accuracy_vs_snr.png")

        # Rebuild the 2x2 matrix from recall x number of clips of each class
        total = {r["class"]: r for r in rows if r["snr_db"] == "all"}
        names = ["not_speech", "speech"]
        matrix = np.zeros((2, 2), int)
        for i, name in enumerate(names):
            n = int(total[name]["clips"])
            matrix[i, i] = round(float(total[name]["recall"]) * n)
            matrix[i, 1 - i] = n - matrix[i, i]
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        image = ax.imshow(matrix, cmap=BLUES, vmin=0)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, value, ha="center", va="center", fontsize=14,
                    color="white" if value > matrix.max() / 2 else INK)
        labels = ["Not speech", "Speech"]
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=labels, yticklabels=labels,
               xlabel="Predicted", ylabel="True", title="Confusion matrix (test clips)")
        fig.colorbar(image, label="Clips")
        self.save(fig, "confusion_matrix.png")

    def error_per_sound(self, column, ylabel, title, name):
        rows = read_csv(self.results / "detector_results.csv")
        if not rows:
            return
        rows = [r for r in rows if r[column] != ""]       # voiced sounds only
        if not rows:
            print(f"  skipped: no values for {column}")
            return
        sounds = list(dict.fromkeys(r["sound"] for r in rows))
        levels = list(dict.fromkeys(r["snr_db"] for r in rows))
        width = 0.8 / len(levels)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for i, level in enumerate(levels):
            values = {r["sound"]: float(r[column]) for r in rows if r["snr_db"] == level}
            x = np.arange(len(sounds)) + (i - (len(levels) - 1) / 2) * width
            bars = ax.bar(x, [values.get(s, np.nan) for s in sounds], width * 0.9,
                          color=SNR_COLOURS.get(level, BLUE), label=snr_name(level))
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=1)
        ax.set_xticks(range(len(sounds)),
                      ["All voiced" if s == "all" else s.replace("_", " ").capitalize() for s in sounds])
        ax.set(ylabel=ylabel, title=title)
        ax.grid(axis="y")
        if len(levels) > 1:
            ax.legend(title="SNR", frameon=False)
        self.save(fig, name)

    def sample_signal(self, path):
        x, fs = load_wav(path)
        y, is_speech, pitch = analyze(x, fs)
        fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(7, 4.5))
        ax1.plot(np.arange(len(y)) / fs, y, lw=0.5, color=BLUE)
        for k in np.flatnonzero(is_speech):
            ax1.axvspan(k * FRAME_SEC, (k + 1) * FRAME_SEC, color=ORANGE, alpha=0.2, lw=0)
        ax1.set(ylabel="Amplitude", title="Filtered signal with detected speech (shaded)")
        ax2.plot((np.arange(len(pitch)) + 0.5) * FRAME_SEC, pitch, ".", color=ORANGE)
        top = 500 if not is_speech.any() else min(500, np.nanmax(pitch) * 1.4)
        ax2.set(ylim=(50, top), ylabel="Pitch (Hz)", xlabel="Time (s)", title="Pitch track")
        ax2.grid(axis="y")
        fig.tight_layout()
        self.save(fig, "sample_signal.png")

    def firmware_scatter(self):
        path = ROOT / "outputs" / "firmware_comparison_all.csv"
        if not path.exists():
            path = ROOT / "outputs" / "firmware_comparison.csv"
        rows = read_csv(path)
        if not rows:
            return
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
        for ax, key, unit, title in [(axes[0], "s", "s", "Speaking time"),
                                     (axes[1], "hz", "Hz", "Average pitch")]:
            pairs = np.array([(float(r[f"python_{key}"]), float(r[f"firmware_{key}"]))
                              for r in rows if r[f"python_{key}"] and r[f"firmware_{key}"]])
            low, high = (0, pairs.max() * 1.05) if key == "s" else (pairs.min() - 15, pairs.max() + 15)
            ax.plot([low, high], [low, high], color=GREY, lw=1, label="Equal values")
            ax.scatter(*pairs.T, s=12, color=BLUE, alpha=0.6, lw=0)
            ax.set(xlim=(low, high), ylim=(low, high), aspect="equal",
                   xlabel=f"Python ({unit})", ylabel=f"Firmware DSP on PC ({unit})",
                   title=f"{title} (n = {len(pairs)})")
            ax.grid(True)
        axes[0].legend(frameon=False, loc="upper left")
        fig.tight_layout()
        self.save(fig, "firmware_vs_python.png")


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard report figures")
    parser.add_argument("--results", type=Path, default=ROOT / "outputs",
                        help="folder with the classifier and detector CSV files")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "synthetic",
                        help="data folder for the sample signal")
    parser.add_argument("--sample", help="clip (relative to --data) for the sample signal")
    args = parser.parse_args()

    results, data = args.results.resolve(), args.data.resolve()
    default = results == ROOT / "outputs"
    out = ROOT / "outputs" / "figures" if default else results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    set_style()

    synthetic = data == ROOT / "data" / "synthetic"
    figures = Figures(results, out, "Synthetic data" if default else f"Results: {results.name}")
    print(f"Writing to {out}")
    figures.accuracy_and_confusion()
    figures.error_per_sound("time_error_pct", "Speaking-time error (%)",
                            "Speaking-time error per sound", "speaking_time_error.png")
    figures.error_per_sound("pitch_error_hz", "Pitch error (Hz)",
                            "Pitch error per sound", "pitch_error.png")

    sample = args.sample or ("speech_01_snr10.wav" if synthetic else
                             next(r["file"] for r in read_labels(data) if r["label"] == "speech"))
    figures.note = "Synthetic data" if synthetic else f"Data: {sample}"
    figures.sample_signal(data / sample)
    figures.note = "Synthetic data; firmware DSP run on a PC, not on the ESP32"
    figures.firmware_scatter()


if __name__ == "__main__":
    main()
