# VoiceGuard phases

All results are on synthetic data unless stated. Nothing has run on the ESP32 yet.

| Phase | Scope | Status |
|-------|-------|--------|
| P1 | Base project: synthetic clips, `analyze.py`, `classify.py`, dashboard, README | Done |
| P2 | Harder data (motion, humming, laughing, throat clearing, three SNRs), vocal doses, alert rule, `evaluate_detector.py` | Done |
| P3 | More accurate speaking time (adaptive threshold, edge trimming, run/gap rules); dashboard reads `session_summary.json` | Done |
| P4 | ESP32 firmware, host test, serial recorder, hardware-day tools, report figures | Done (not run on a board) |
| P5 | Loudness (dB, calibration, loud-speech alert) and multi-class ML with C export | Done |
| P6 | Backup live demo with the laptop microphone | Done |
| P6b | Dashboard in English, Tamil and Hindi | Done (wording not yet reviewed) |
| P7 | Device bridge (ESP32 to dashboard) and hardware-day checklist | Done (tested with a simulated board only) |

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

## P6: backup live demo (done)

`analysis/live_mic_demo.py`: the detector on the laptop's air microphone, for a
demonstration without hardware. It is not the neck sensor. See README, "Backup
demo (no hardware)".

- Live window: signal with speech shaded, pitch track, speaking %, mean dB (marked
  uncalibrated without `calibration.json`), time and cycle dose, alert count, and
  the sound class every 0.5 s. It flashes red and beeps on an alert.
- Writes `outputs/session_summary.json` every 3 s; `--save` keeps WAV and summary.
- Tested with simulated input only, not a live microphone.

| Check (70 s humming session) | Result |
|------------------------------|--------|
| Live vs offline time dose | 50.91 s vs 50.94 s |
| Live vs offline pitch | 202.4 Hz vs 202.3 Hz |
| Alerts | 1 vs 1 |
| Resampler (44.1, 48, 16 kHz) | levels within 5%; alias below 0.002 |
| Sound class on 8 mixed clips | speech, humming, chewing, silence, movement correct |
| Dashboard | shows the demo data, then mid-run, then final values |

Found and fixed: a 1.5 kHz anti-alias filter changed the spectrum so much that the
classifier called silence "throat clearing"; the filter now stays flat to 1.85 kHz.
Cough, throat clearing and laughing windows are often read as silence, chewing or
laughing, because most 0.5 s of such clips contain no event.

## P6b: dashboard languages (done)

A dropdown in the top corner switches between English, Tamil and Hindi; English is
the default and the choice is kept in `localStorage` when the browser allows it.
All page text is in one `translations` object in `dashboard/index.html`. The
service worker cache is now `voiceguard-v2`.

| Check (headless Edge) | Result |
|-----------------------|--------|
| 3 languages x 3 data states x 320, 480, 860, 1300 px | no overflow or split words |
| Numbers and units across languages | identical |
| Choice after reload; offline; storage blocked | kept; kept; English, still switches |
| Upgrade from the previous app version | new page on the second open, old cache removed |

Still to do: a native speaker should check the Tamil and Hindi wording. The live
demo window (Python) is in English only.

## P7: ready for hardware (done, not yet run with a board)

`analysis/device_bridge.py` reads the ESP32 over USB in STREAM or RUN mode and
feeds the dashboard; `--fake` simulates the board. `start_voiceguard.bat 3` starts
server, bridge and dashboard. The plan for 19 December is in
[HARDWARE_DAY.md](HARDWARE_DAY.md). `dsp.cpp`, the ML code and the generator are
unchanged.

| Check (no hardware) | Result |
|---------------------|--------|
| Firmware's `sendFrame` / `printSummary`, built for the PC, read by the bridge | all frames, samples and lines identical; `null` handled |
| STREAM time dose vs `analyze.py` (one clip) | 2.61 s vs 2.61 s |
| Mode changes, alert, unplug and replug (socket in place of the COM port) | handled |
| Flat and badly biased signal | warned |
| `start_voiceguard.bat 3 --fake`, both modes, to the dashboard | numbers update |

Not tested: a real board, USB driver, COM port auto-detection with a device
attached, and any real sensor signal.
