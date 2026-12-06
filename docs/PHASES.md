# VoiceGuard phases

All results are on synthetic data unless stated. Nothing has run on the ESP32 yet.

| Phase | Scope | Status |
|-------|-------|--------|
| P1 | Base project: synthetic clips, `analyze.py`, `classify.py`, dashboard, README | Done |
| P2 | Harder data (motion, humming, laughing, throat clearing, three SNRs), vocal doses, alert rule, `evaluate_detector.py` | Done |
| P3 | More accurate speaking time (adaptive threshold, edge trimming, run/gap rules); dashboard reads `session_summary.json` | Done |
| P4 | ESP32 firmware, host test, serial recorder, hardware-day tools, report figures | Done (not run on a board) |
| P5 | Loudness (dB, calibration, loud-speech alert) and multi-class ML with C export | Done |
| P6 | Backup live demo with the laptop microphone | In progress |

The phase names P1-P4 were assigned afterwards from the history of the work.

## P5: loudness and ML (done)

**Loudness.** `dB = 20*log10(rms) + CAL_OFFSET` per voiced frame. `calibrate.py`
sets the offset from a recording and a reference level. Mean dB and the share of
voiced frames above 70 dB are in `analyze.py`, `session_summary.json`, the
dashboard and the firmware JSON. An optional loud-speech alert is off by default.

| Check | Result |
|-------|--------|
| Calibrate a clip against 65 dB, then analyse it | 65.0 dB |
| Firmware vs Python mean level (160 voiced clips) | mean 0.09 dB, max 0.36 dB |
| Loud-speech alert, loud / soft session | Python 1 / 0, firmware 1 / 0 |

**Multi-class classifier** (`ml_classify.py`): 3831 windows of 0.5 s, 23 features,
nine classes, 5-fold cross-validation grouped by clip.

| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| Logistic regression | 0.804 | 0.720 |
| Random forest (200 trees) | 0.922 | 0.831 |
| SVM (RBF) | 0.839 | 0.754 |
| Small forest (20 trees, depth 10), exported | 0.913 | 0.829 |

Weak classes: swallow (F1 about 0.3), chewing, movement. The C model agrees with
Python on 3830 of 3831 windows (one near-tie, caused by 8-bit leaf rounding). With
ML mode on, the firmware needs about 83 kB more flash and 23 kB more RAM; its
speed on the board is untested.

Previous results (detector errors, classifier, firmware comparison) are unchanged.

## P6: backup live demo (in progress)

Laptop microphone version of the monitor for a demonstration without hardware.
See README, "Backup demo (no hardware)".
