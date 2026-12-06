"""Nine-class sound classifier on 0.5 s windows (classify.py is left as it is).

    python ml_classify.py

1. Rebuilds the clean signals by replaying generate_data.py's random numbers,
   so each window can be labelled by what it really contains.
2. Compares logistic regression, random forest and SVM (5-fold, grouped by clip).
3. Exports a small random forest to firmware/voiceguard/ml_model.h with emlearn
   and checks the C code against Python.
"""
import csv
import io
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
from scipy.ndimage import uniform_filter1d                   # noqa: E402
from sklearn.ensemble import RandomForestClassifier          # noqa: E402
from sklearn.inspection import permutation_importance        # noqa: E402
from sklearn.linear_model import LogisticRegression          # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score   # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold     # noqa: E402
from sklearn.pipeline import make_pipeline                   # noqa: E402
from sklearn.preprocessing import StandardScaler             # noqa: E402
from sklearn.svm import SVC                                  # noqa: E402

import generate_data as gen                                  # noqa: E402
from analyze import autocorr_pitch, load_wav                 # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis"))
from make_figures import BLUES, set_style                    # noqa: E402

DATA_DIR = ROOT / "data" / "synthetic"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIRMWARE = ROOT / "firmware" / "voiceguard"
HOST = ROOT / "firmware" / "host_test"

FS = 4000
WINDOW = 2000                      # 0.5 s
NFFT, HOP = 512, 248               # 7 spectra per window
N_MELS, N_MFCC = 20, 13
CLASSES = ["speech", "humming", "laughing", "cough", "throat_clearing",
           "swallow", "chewing", "movement", "silence"]
CLASS_OF_KIND = {"speech_motion": "speech", "head_movement": "movement"}
FEATURES = ["rms_db", "zcr_pct", "autocorr_pct", "pitch_hz", "centroid_hz",
            "flatness_db", "rolloff_hz", "band_0_70_pct", "band_70_500_pct",
            "band_500_1000_pct"] + [f"mfcc_{i}" for i in range(N_MFCC)]


# ---- Features (ml_features.cpp computes the same ones) ----------------------

def mel_filterbank():
    """Triangular filters from 20 to 2000 Hz, evenly spaced on the mel scale."""
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edges = 700 * (10 ** (np.linspace(mel(20), mel(2000), N_MELS + 2) / 2595) - 1)
    freqs = np.arange(NFFT // 2 + 1) * FS / NFFT
    low, mid, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0, np.minimum((freqs - low) / (mid - low), (high - freqs) / (high - mid)))


FILTERS = mel_filterbank()
FREQS = np.arange(NFFT // 2 + 1) * FS / NFFT
HANN = np.hanning(NFFT)
DCT = np.cos(np.pi * np.arange(N_MFCC)[:, None] * (2 * np.arange(N_MELS) + 1) / (2 * N_MELS))
DCT *= np.sqrt(2 / N_MELS)
DCT[0] /= np.sqrt(2)


def window_features(w):
    """The 23 features of one 0.5 s window (samples -1..1)."""
    x = w - w.mean()
    rms_db = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-6)
    zcr = 100 * np.mean(np.signbit(x[1:]) != np.signbit(x[:-1]))

    # Periodicity and pitch from the louder half of the 30 ms frames
    frames = x[:len(x) // 120 * 120].reshape(-1, 120)
    energy = np.sqrt(np.mean(frames ** 2, axis=1))
    loud = frames[energy >= np.median(energy)]
    results = [autocorr_pitch(f, FS) for f in loud]
    strength = 100 * np.mean([s for s, _ in results])
    pitches = [f0 for s, f0 in results if s >= 0.5]
    pitch = np.median(pitches) if pitches else 0.0

    # Average power spectrum
    power = np.mean([np.abs(np.fft.rfft(x[i:i + NFFT] * HANN)) ** 2
                     for i in range(0, len(x) - NFFT + 1, HOP)], axis=0)
    total = power.sum() + 1e-12
    magnitude = np.sqrt(power)
    centroid = np.sum(FREQS * magnitude) / (magnitude.sum() + 1e-12)
    flatness = 10 * np.log10(np.exp(np.mean(np.log(power + 1e-12))) / np.mean(power + 1e-12))
    rolloff = FREQS[np.argmax(np.cumsum(power) >= 0.85 * power.sum())]
    bands = [100 * power[(FREQS >= a) & (FREQS < b)].sum() / total
             for a, b in [(0, 70), (70, 500), (500, 1000)]]
    mfcc = DCT @ np.log(FILTERS @ power + 1e-10)

    return np.array([rms_db, zcr, strength, pitch, centroid, flatness, rolloff, *bands, *mfcc],
                    dtype=np.float32)


# ---- Labelled windows --------------------------------------------------------

def replay_clean_signals():
    """Yield (file name, kind, clean signal) exactly as generate_data.py made them."""
    gen.rng = np.random.default_rng(42)                  # same seed, same order
    makers = {"speech": gen.speech, "speech_motion": gen.speech, "humming": gen.humming,
              "laughing": gen.laughing, **{f.__name__: f for f in gen.UNVOICED}}
    for kind, make in makers.items():
        for i in range(gen.CLIPS_PER_CLASS):
            snr = gen.SNR_LEVELS[i % 3]
            if kind in gen.VOICED:
                if kind.startswith("speech"):
                    clean = make(list(gen.LOUDNESS)[(i // 3) % 3])[0]
                else:
                    clean = make()[0]
            else:
                clean = make()
            mix = clean + gen.head_movement() + gen.walking() if kind == "speech_motion" else clean
            noisy = np.clip(gen.add_noise(mix, clean, snr), -1, 1)
            yield f"{kind}_{i:02d}_snr{snr}.wav", kind, clean, noisy


def window_label(kind, active_fraction):
    """Class of a window, or None if it is too ambiguous to use."""
    if kind == "silence":
        return "silence"
    if active_fraction >= 0.2:                           # at least 0.1 s of the sound
        return CLASS_OF_KIND.get(kind, kind)
    if active_fraction == 0 and kind != "speech_motion":
        return "silence"                                 # only noise in this window
    return None


def build_windows():
    X, y, groups, files = [], [], [], []
    for clip, (name, kind, clean, noisy) in enumerate(replay_clean_signals()):
        x, _ = load_wav(DATA_DIR / name)
        if np.max(np.abs(x - noisy)) > 2 / 32768:
            raise SystemExit(f"{name} does not match generate_data.py. Run generate_data.py again.")
        # (rounding can leave tiny negatives, which sqrt would turn into NaN)
        envelope = np.sqrt(np.maximum(uniform_filter1d(clean ** 2, 80), 0))
        active = envelope > 0.05 * envelope.max() if envelope.max() > 0 else envelope > 0
        for start in range(0, len(x) - WINDOW + 1, WINDOW):
            label = window_label(kind, active[start:start + WINDOW].mean())
            if label is None:
                continue
            X.append(window_features(x[start:start + WINDOW]))
            y.append(CLASSES.index(label))
            groups.append(clip)
            files.append((name, start))
    return np.array(X), np.array(y), np.array(groups), files


# ---- Comparison --------------------------------------------------------------

def cross_validate(model, X, y, folds):
    """Out-of-fold predictions plus accuracy and macro-F1 of every fold."""
    pred = np.zeros_like(y)
    scores = []
    for train, test in folds:
        model.fit(X[train], y[train])
        pred[test] = model.predict(X[test])
        scores.append((accuracy_score(y[test], pred[test]),
                       f1_score(y[test], pred[test], average="macro")))
    return pred, np.array(scores)


def forest(trees, depth=None):
    return RandomForestClassifier(n_estimators=trees, max_depth=depth,
                                  class_weight="balanced", random_state=42)


def write_csv(name, header, rows):
    with open(OUT_DIR / name, "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)


def figures(results, y, importance):
    set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = [c.replace("_", " ").capitalize() for c in CLASSES]

    # Per-class F1 of the three models
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, ((model, r), colour) in enumerate(zip(results.items(), ["#2a78d6", "#eb6834", "#1baf7a"])):
        ax.bar(np.arange(len(CLASSES)) + (i - 1) * 0.27, r["class_f1"], 0.25, color=colour, label=model)
    ax.set_xticks(range(len(CLASSES)), names, rotation=30, ha="right")
    ax.set(ylabel="F1 score", ylim=(0, 1.18), title="Per-class F1, 5-fold cross-validation (synthetic data)")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.grid(axis="y")
    fig.savefig(FIG_DIR / "ml_per_class_f1.png", bbox_inches="tight")
    plt.close(fig)

    # Confusion matrix of the best model, as shares of each true class
    best = max(results, key=lambda m: results[m]["macro_f1"])
    cm = confusion_matrix(y, results[best]["pred"], labels=range(len(CLASSES)))
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for (i, j), n in np.ndenumerate(cm):
        if n:
            ax.text(j, i, n, ha="center", va="center", fontsize=9,
                    color="white" if share[i, j] > 0.5 else "#0b0b0b")
    ax.set_xticks(range(len(CLASSES)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(CLASSES)), names)
    ax.set(xlabel="Predicted", ylabel="True", title=f"{best}: window counts (synthetic data)")
    fig.colorbar(image, label="Share of true class", shrink=0.8)
    fig.savefig(FIG_DIR / "ml_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    order = np.argsort(importance)[-15:]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh([FEATURES[i] for i in order], importance[order], color="#2a78d6")
    ax.set(xlabel="Drop in macro-F1 when shuffled",
           title="Random forest feature importance, top 15 (synthetic data)")
    ax.grid(axis="x")
    fig.savefig(FIG_DIR / "ml_feature_importance.png", bbox_inches="tight")
    plt.close(fig)


# ---- Export and verification -------------------------------------------------

def export(model):
    """Write the forest as C code (8-bit leaf probabilities)."""
    import emlearn
    path = FIRMWARE / "ml_model.h"
    emlearn.convert(model, method="inline", dtype="float", leaf_bits=8).save(
        name="vg_model", file=str(path))
    names = ", ".join(f'"{c}"' for c in CLASSES)
    code = path.read_text()
    path.write_text("// Generated by ml_classify.py. Do not edit.\n#pragma once\n"
                    '#pragma GCC diagnostic ignored "-Wunused-parameter"\n' + code +
                    f"\n#define VG_MODEL_CLASSES {len(CLASSES)}\n"
                    f"static const char *const VG_CLASS_NAMES[] = {{{names}}};\n")


def build_host():
    from importlib import util
    spec = util.spec_from_file_location("compare_firmware", HOST / "compare_firmware.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    exe = HOST / ("ml_test.exe" if sys.platform == "win32" else "ml_test")
    module.compile_program(exe, [HOST / "ml_main.cpp", FIRMWARE / "ml_features.cpp",
                                 FIRMWARE / "dsp.cpp"])
    return exe


def verify(model, X, files):
    """Compare C with Python: (a) same features in, (b) from the WAV samples."""
    exe = build_host()
    python = model.predict(X)

    text = "\n".join(" ".join(f"{v:.9g}" for v in row) for row in X)
    out = subprocess.run([str(exe), "--features"], input=text, capture_output=True,
                         text=True, check=True).stdout
    same_input = np.array(out.split(), int)

    names = list(dict.fromkeys(name for name, _ in files))
    out = subprocess.run([str(exe)] + [str(DATA_DIR / n) for n in names],
                         capture_output=True, text=True, check=True).stdout
    c_rows = {(r[0], int(r[1])): r[2:] for r in csv.reader(io.StringIO(out))}
    c_pred = np.array([int(c_rows[key][0]) for key in files])
    c_features = np.array([c_rows[key][1:] for key in files], float)

    proba = np.sort(model.predict_proba(X), axis=1)
    margin = proba[:, -1] - proba[:, -2]                 # how close the vote was
    rows = []
    for label, pred in [("same features", same_input), ("C features + C model", c_pred)]:
        wrong = pred != python
        rows.append([label, len(python), int(wrong.sum()), round(float(100 * np.mean(~wrong)), 3),
                     round(float(margin[wrong].max()), 4) if wrong.any() else ""])
    difference = np.abs(c_features - X).max(axis=0)
    worst = int(np.argmax(difference))
    print(f"\nC vs Python ({exe.name}):")
    print(f"{'test':<24}{'windows':>8}{'differ':>8}{'agree %':>9}{'largest vote margin among differences':>40}")
    for r in rows:
        print(f"{r[0]:<24}{r[1]:>8}{r[2]:>8}{r[3]:>9}{r[4]!s:>40}")
    print(f"Largest feature difference C vs Python: {difference[worst]:.4g} ({FEATURES[worst]})")
    write_csv("ml_c_verification.csv", ["test", "windows", "differ", "agree_pct", "max_margin"], rows)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    X, y, groups, files = build_windows()
    print(f"{len(X)} windows of 0.5 s, {X.shape[1]} features")
    print("Windows per class: " + ", ".join(f"{c} {np.sum(y == i)}" for i, c in enumerate(CLASSES)))

    # All windows of one clip stay in the same fold
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))
    models = {
        "Logistic regression": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=5000, class_weight="balanced")),
        "Random forest": forest(200),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced")),
    }
    results = {}
    for name, model in models.items():
        pred, scores = cross_validate(model, X, y, folds)
        results[name] = {"pred": pred, "scores": scores,
                         "accuracy": scores[:, 0].mean(), "macro_f1": scores[:, 1].mean(),
                         "class_f1": f1_score(y, pred, labels=range(len(CLASSES)), average=None)}

    # Small forests for the ESP32
    sizes = {}
    for trees in (10, 20):
        for depth in (6, 8, 10):
            sizes[trees, depth] = cross_validate(forest(trees, depth), X, y, folds)
    best_f1 = max(s[:, 1].mean() for _, s in sizes.values())
    # Smallest one within 0.01 of the best small forest
    trees, depth = min((k for k, (_, s) in sizes.items() if s[:, 1].mean() >= best_f1 - 0.01),
                       key=lambda k: k[0] * 2 ** k[1])
    pred, scores = sizes[trees, depth]
    small_name = f"Small forest ({trees} trees, depth {depth})"
    small = {"pred": pred, "accuracy": scores[:, 0].mean(), "macro_f1": scores[:, 1].mean(),
             "scores": scores,
             "class_f1": f1_score(y, pred, labels=range(len(CLASSES)), average=None)}

    table = {**results, small_name: small}
    print(f"\n{'model':<36}{'accuracy':>16}{'macro-F1':>16}")
    for name, r in table.items():
        s = r["scores"]
        print(f"{name:<36}{s[:, 0].mean():>9.3f} +/-{s[:, 0].std():.3f}"
              f"{s[:, 1].mean():>9.3f} +/-{s[:, 1].std():.3f}")
    write_csv("ml_model_comparison.csv",
              ["model", "accuracy", "accuracy_std", "macro_f1", "macro_f1_std"],
              [[n, *np.round([r["scores"][:, 0].mean(), r["scores"][:, 0].std(),
                              r["scores"][:, 1].mean(), r["scores"][:, 1].std()], 4)]
               for n, r in table.items()])
    print(f"\nPer-class F1: " + "".join(f"{n[:14]:>16}" for n in table))
    for i, c in enumerate(CLASSES):
        print(f"{c:<14}" + "".join(f"{r['class_f1'][i]:>16.3f}" for r in table.values()))
    write_csv("ml_per_class_f1.csv", ["class"] + list(table),
              [[c] + [round(float(r["class_f1"][i]), 4) for r in table.values()]
               for i, c in enumerate(CLASSES)])
    write_csv("ml_confusion_matrices.csv", ["model", "true"] + CLASSES,
              [[n, CLASSES[i], *row] for n, r in table.items()
               for i, row in enumerate(confusion_matrix(y, r["pred"], labels=range(len(CLASSES))))])

    # Permutation importance of the random forest, measured on the held-out folds
    importance = np.mean([
        permutation_importance(forest(200).fit(X[train], y[train]), X[test], y[test],
                               scoring="f1_macro", n_repeats=3, random_state=42,
                               n_jobs=-1).importances_mean
        for train, test in folds], axis=0)
    order = np.argsort(importance)[::-1]
    print("\nMost important features: " +
          ", ".join(f"{FEATURES[i]} {importance[i]:.3f}" for i in order[:6]))
    write_csv("ml_feature_importance.csv", ["feature", "importance"],
              [[FEATURES[i], round(float(importance[i]), 5)] for i in order])
    figures(results, y, importance)

    final = forest(trees, depth).fit(X, y)
    export(final)
    verify(final, X, files)
    print(f"\nModel written to {FIRMWARE / 'ml_model.h'}; figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
