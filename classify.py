"""Train a Random Forest to tell speech from not_speech.

Usage:  python classify.py [--no-show]
        python classify.py --data data/real                    # 80/20 on that data
        python classify.py --data data/real --train-synthetic  # train synthetic, test real
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

from analyze import FRAME_SEC, autocorr_pitch, load_wav

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "synthetic"
OUT_DIR = ROOT / "outputs"
LABELS = ["not_speech", "speech"]


def features(x, fs):
    """RMS, zero-crossing rate, autocorrelation peak strength, spectral centroid."""
    x = x - x.mean()
    rms = np.sqrt(np.mean(x ** 2))
    zcr = np.mean(np.signbit(x[1:]) != np.signbit(x[:-1]))

    # Periodicity: average over the louder half of the 30 ms frames,
    # so that pauses do not dilute the value
    size = int(FRAME_SEC * fs)
    frames = x[:len(x) // size * size].reshape(-1, size)
    energy = np.sqrt(np.mean(frames ** 2, axis=1))
    loud = frames[energy >= np.median(energy)]
    peak = np.mean([autocorr_pitch(f, fs)[0] for f in loud])

    # Spectral centroid: the "centre of mass" of the spectrum
    mag = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    centroid = np.sum(freqs * mag) / (np.sum(mag) + 1e-12)

    return [rms, zcr, peak, centroid]


def read_labels(data_dir=DATA_DIR):
    """Return the rows of labels.csv as dictionaries.

    If data_dir has no labels.csv, those of its subfolders (one per person) are
    combined. "file" is always relative to data_dir.
    """
    data_dir = Path(data_dir)
    top = data_dir / "labels.csv"
    files = [top] if top.exists() else sorted(data_dir.rglob("labels.csv"))
    if not files:
        raise SystemExit(f"No labels.csv found in {data_dir}. "
                         "Run generate_data.py or analysis/guided_session.py first.")
    rows = []
    for labels_file in files:
        folder = labels_file.parent.relative_to(data_dir)
        with open(labels_file, newline="") as f:
            for row in csv.DictReader(f):
                row["file"] = (folder / row["file"]).as_posix()
                rows.append(row)
    return rows


def output_dir(data_dir, suffix=""):
    """outputs/ for the synthetic data, a subfolder for anything else."""
    data_dir = Path(data_dir).resolve()
    if data_dir == DATA_DIR.resolve() and not suffix:
        return OUT_DIR
    return OUT_DIR / (data_dir.name + suffix)


def load_set(data_dir):
    """Features, labels, sound kinds and SNR (-1 = unknown) of a data folder."""
    rows = read_labels(data_dir)
    X = np.array([features(*load_wav(Path(data_dir) / r["file"])) for r in rows])
    y = np.array([r["label"] for r in rows])
    kind = np.array([r["kind"] for r in rows])
    snr = np.array([int(r["snr_db"] or -1) for r in rows])
    return rows, X, y, kind, snr


def split(y, kind, snr):
    """80/20 split, stratified as finely as the number of clips allows."""
    for strata in ([f"{k}_{s}" for k, s in zip(kind, snr)], y):
        try:
            return train_test_split(np.arange(len(y)), test_size=0.2,
                                    stratify=strata, random_state=42)
        except ValueError:
            continue
    raise SystemExit("Too few clips for an 80/20 split. Use --train-synthetic.")


def snr_label(level, unit=" dB"):
    return "n/a" if level == -1 else f"{level}{unit}"


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard classifier")
    parser.add_argument("--no-show", action="store_true", help="save the plots only")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="data folder")
    parser.add_argument("--train-synthetic", action="store_true",
                        help="train on all synthetic clips, test on all of --data")
    args = parser.parse_args()

    rows, X, y, kind, snr = load_set(args.data)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    if args.train_synthetic:
        if args.data.resolve() == DATA_DIR.resolve():
            raise SystemExit("--train-synthetic needs --data with other (real) recordings.")
        _, X_train, y_train, _, _ = load_set(DATA_DIR)
        test = np.arange(len(rows))
        out_dir = output_dir(args.data, "_synthtrain")
    else:
        # 80/20 split with every sound class and noise level in both parts
        train, test = split(y, kind, snr)
        X_train, y_train = X[train], y[train]
        out_dir = output_dir(args.data)

    model.fit(X_train, y_train)
    pred = model.predict(X[test])
    truth, kind, snr = y[test], kind[test], snr[test]

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Train clips: {len(y_train)}, test clips: {len(test)}")

    # Precision, recall and F1 for each label, overall and per noise level
    levels = sorted(set(snr), reverse=True)
    report = []
    for level in ["all"] + levels:
        mask = np.ones(len(truth), bool) if level == "all" else snr == level
        acc = accuracy_score(truth[mask], pred[mask])
        p, r, f1, n = precision_recall_fscore_support(
            truth[mask], pred[mask], labels=LABELS, zero_division=0)
        for i, label in enumerate(LABELS):
            report.append(["n/a" if level == -1 else level, label, int(n[i]), round(float(acc), 3),
                           round(float(p[i]), 3), round(float(r[i]), 3),
                           round(float(f1[i]), 3)])

    header = ["snr_db", "class", "clips", "accuracy", "precision", "recall", "f1"]
    print("\n" + "".join(f"{h:>12}" for h in header))
    for row in report:
        print("".join(f"{v!s:>12}" for v in row))

    # A single sound class has only one true label, so the useful figure is the
    # share of its clips classified correctly (its recall)
    sound_rows = []
    print(f"\nShare correct per sound class:\n{'sound':<16}" +
          "".join(f"{snr_label(s):>8}" for s in levels) + f"{'all':>8}")
    for k in dict.fromkeys(r["kind"] for r in rows):
        ok = pred == truth
        masks = [(kind == k) & (snr == s) for s in levels] + [kind == k]
        scores = [float(ok[m].mean()) if m.any() else None for m in masks]   # None = not tested
        sound_rows.append([k] + ["" if v is None else round(v, 3) for v in scores])
        print(f"{k:<16}" + "".join(f"{'-':>8}" if v is None else f"{v:>8.0%}" for v in scores))

    for name, head, data in [
            ("classifier_report.csv", header, report),
            ("classifier_by_sound.csv", ["sound"] + [f"snr{snr_label(s, '')}" for s in levels] + ["all"], sound_rows)]:
        with open(out_dir / name, "w", newline="") as f:
            csv.writer(f).writerows([head] + data)

    # Bar chart of accuracy against SNR
    accs = [100 * accuracy_score(truth[snr == s], pred[snr == s]) for s in levels]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([snr_label(s) for s in levels], accs, color="#2a78d6")
    ax.bar_label(bars, fmt="%.1f%%")
    ax.set(xlabel="SNR", ylabel="Accuracy (%)", ylim=(0, 108), title="Accuracy vs SNR (test clips)")
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_vs_snr.png", dpi=120)

    accuracy = accuracy_score(truth, pred)
    cm = confusion_matrix(truth, pred, labels=LABELS)
    print(f"\nOverall accuracy: {accuracy:.1%}")
    print(f"Confusion matrix (rows = true, columns = predicted), order {LABELS}:\n{cm}")
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(cmap="Blues")
    plt.title(f"Test accuracy {accuracy:.1%}")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=120)
    print(f"Plots and CSV files saved to {out_dir}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
