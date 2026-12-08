# VoiceGuard

Prototype software for a neck-worn voice-load monitor (4 kHz sample rate).

- **Team:** Vignesh Ram R (software), Ruben Samuel S (hardware)
- **Guide:** Ms. Shrinidhi G S
- **Institution:** Chennai Institute of Technology

> **All results so far use synthetic data.** Nothing has been tested with a real
> neck sensor or on an ESP32 board yet, and nothing here is a medical device or a
> vocal-health assessment.

## Getting started

Needs Windows, Git, Python 3 (developed with 3.14) and Microsoft Edge. In
PowerShell:

    git clone https://github.com/VIGNESH-RAM-R/VoiceGuard.git
    cd VoiceGuard
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python generate_data.py
    .\start_voiceguard.bat

If PowerShell refuses to run `Activate.ps1`, first run
`Set-ExecutionPolicy -Scope Process RemoteSigned`. The dashboard shows demo data
until you run an analysis (below) or choose option 2 in `start_voiceguard.bat`.

## Run

    python generate_data.py
    python analyze.py data/synthetic/speech_01_snr10.wav
    python analyze.py "data/synthetic/humming_*_snr20.wav"   # 70 s session, raises an alert
    python classify.py
    python evaluate_detector.py

Add `--no-show` to save plots without opening a window. Plots and CSV files are
saved in `outputs/`.

## Dashboard

`analyze.py` writes `outputs/session_summary.json` after each run, replacing the
previous one. Browsers do not let a page opened from disk read that file, so serve
the project folder on your own computer:

    python -m http.server 8000 --bind 127.0.0.1

Then open http://localhost:8000/dashboard/. The page re-reads the file every 3 s,
so no reload is needed. If the file cannot be loaded (including when you
double-click `index.html`), the cards show demo data and say so. The 7-day chart
is always demo data and needs internet access the first time, to load Chart.js.

### Languages

Choose **English**, **தமிழ்** (Tamil) or **हिन्दी** (Hindi) in the top right corner.
English is the default and the choice is remembered in the browser. Numbers, units
and file names are the same in every language. All text is in the `translations`
object in `dashboard/index.html`; the Tamil and Hindi wording has not yet been
reviewed by a native speaker for this project.

If the installed app still shows the old page after an update, start the server
with `start_voiceguard.bat`, then close and reopen the app.

## Install as app

1. Run `start_voiceguard.bat` (double-click it in the project folder) and wait for
   the dashboard to open in Edge. Keep the server window open.
2. In that tab, open the menu (…) → **More tools** → **Apps** → **Install this site
   as an app**, check the name is VoiceGuard and press **Install**.
3. Right-click the app's icon on the taskbar → **Pin to taskbar**.

The app opens in its own window with the VoiceGuard icon. Menu wording checked in
Edge 158. Do not use **More tools → Pin to taskbar**: that pins the web page, not
the app. Installing is not offered in an InPrivate window.

**If there is no "Install this site as an app", or the app does not open:**

- Open `edge://apps`. If VoiceGuard is listed, it is already installed: remove it
  there (⋯ → **Uninstall**), reload the dashboard and install again.
- In Windows **Settings → Apps → Installed apps**, uninstall any old VoiceGuard
  entry, then close all Edge windows and start again at step 1.
- The app shows demo data or an error page: the server is not running. Run
  `start_voiceguard.bat` first.

`start_voiceguard.bat` needs the `.venv` from Getting started. It starts the web server in a
minimised window and opens the dashboard in Edge. It asks which option to run
(option 1 is chosen after 15 s):

1. Dashboard only.
2. Dashboard and the live mic demo
   (`python analysis/live_mic_demo.py --threshold 40`).
3. Dashboard and the ESP32 device bridge (see below).

You can also pass the number, for example `start_voiceguard.bat 2`. Words after
`3` go to the bridge: `start_voiceguard.bat 3 --port COM3` or `3 --fake`.

**Live numbers need the server.** The pinned app does not start it, so run
`start_voiceguard.bat` first; close the server window to stop it. Without the
server the app still opens, but shows demo data. The server only accepts
connections from this computer.

## Device bridge (ESP32 to dashboard)

`analysis/device_bridge.py` connects the board to the dashboard. For a step-by-step
checklist see [docs/HARDWARE_DAY.md](docs/HARDWARE_DAY.md).

    python analysis/device_bridge.py                 # finds the board; --port to choose
    python analysis/device_bridge.py --fake          # no hardware: STREAM mode
    python analysis/device_bridge.py --fake run      # no hardware: RUN mode

- **STREAM** (LED on): raw samples arrive and `analyze.py`'s detector runs on the
  laptop. The window warns about a flat, badly biased or clipping signal.
- **RUN** (LED blinks): the board's summary line (every 10 s) is passed on.
- The button can be pressed at any time; totals restart at each mode change.
- `outputs/session_summary.json` is rewritten every 3 s while data arrives, with
  the same fields as `analyze.py`. If data stops, the file is left as it was.
- It waits for the board and reconnects after the cable is unplugged.
- `--fake` plays the synthetic clips as the sensor (run `generate_data.py` first)
  and is labelled **SIMULATED data** on the dashboard. `--speed` plays it faster.
- STREAM uses a 30 s alert window, as `dsp.h` does; change it with `--window`.

**Tested without hardware only.** `python firmware/host_test/compare_serial.py`
builds the sketch's own `sendFrame` and `printSummary` for the PC and checks that
the bridge reads their output exactly.

## Speech detection

1. Band-pass 70-1000 Hz, 30 ms frames.
2. Energy above an adaptive threshold: mean RMS of the quietest 10% of frames x 2,
   never below 0.01. If a recording has no clear pauses, 0.01 is used.
3. Energy above 50% of the highest frame within +/-100 ms (trims syllable edges).
4. Autocorrelation peak of at least 0.5.
5. Fill gaps shorter than 40 ms, then drop voiced runs shorter than 60 ms. With
   30 ms frames this fills single-frame gaps and drops single-frame runs.

## ESP32 firmware

### Wiring (ESP32 DevKit V1)

| Part | Connection |
|------|------------|
| Sensor output | GPIO34. Signal must stay within 0-3.3 V, biased near 1.65 V |
| Sensor power | 3V3 and GND |
| Motor driver | GPIO26 -> 1 kOhm -> 2N2222 base; emitter -> GND; collector -> motor (-) |
| Motor power | motor (+) -> supply matching the motor's rating, ground shared with the ESP32 |
| Flyback diode | 1N4001 across the motor, stripe (cathode) on the (+) side |
| Button | GPIO27 -> push button -> GND (internal pull-up, no resistor needed) |
| LED | GPIO2 (on-board LED on most DevKit V1 boards) |

Never drive the motor from the GPIO pin directly. Check your 2N2222's pinout in
its datasheet, as packages differ. A 10 kOhm resistor from base to GND keeps the
motor off while the board boots.

### Flash with Arduino IDE

1. In **File > Preferences > Additional boards manager URLs** add
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`.
2. In **Boards Manager** install **esp32 by Espressif Systems**, version 3.x
   (version 2.x will not compile: the timer functions differ).
3. Open `firmware/voiceguard/voiceguard.ino`.
4. Select board **DOIT ESP32 DEVKIT V1** and your port, then **Upload**. If it
   stops at "Connecting...", hold the BOOT button.
5. Serial Monitor must be set to **921600** baud.

For real use change `ALERT_WINDOW_SEC` in `dsp.h` from 30 to 1800 (30 minutes).

### Modes

The board starts in RUN mode. Each button press switches mode.

- **RUN** (LED blinks): prints a JSON line every 10 s and pulses the motor for
  500 ms when an alert starts. Totals start again each time RUN is entered, and
  are lost on reset. Besides the five summary values the line has `duration_s`
  and `dropped_samples` (should stay 0).
- **STREAM** (LED on): sends frames of
  `A5 5A | seq u16 | count u16 (120) | dropped u16 | 120 x u16 samples | checksum u16`,
  little-endian; the checksum is the sum of the sample bytes modulo 65536.

### Record and live dashboard

Close the Serial Monitor first. Replace COM3 with your port.

    python analysis/record_serial.py --port COM3 --seconds 10   # then press the button
    python analysis/device_bridge.py --port COM3                # live dashboard, both modes

Recordings go to `recordings/`. For the live dashboard also run the web server
(see Dashboard), or use `start_voiceguard.bat 3` for both. Opening the port may
reset the board on some computers, which returns it to RUN mode.

### Host test (no hardware)

    python firmware/host_test/compare_firmware.py          # 20 clips
    python firmware/host_test/compare_firmware.py --all    # every clip

The script builds the test itself using g++, clang++ or `pip install ziglang`.
To build by hand with g++:

    g++ -std=c++17 -O2 -o firmware/host_test/host_test firmware/host_test/main.cpp firmware/voiceguard/dsp.cpp
    firmware/host_test/host_test data/synthetic/speech_00_snr20.wav

### How the firmware differs from analyze.py

- Causal band-pass filter (analyze.py filters forwards and backwards).
- Noise floor from the last 5 s only, not the whole recording.
- Decisions lag the input by 150 ms.
- Input is 12-bit ADC data; the host test uses the 16-bit WAV samples.

## Backup demo (no hardware)

`analysis/live_mic_demo.py` runs the detector on the **laptop's air microphone**.
It is a stand-in for a demonstration when the board or the neck sensor is not
available. **It is not the neck sensor:** an air microphone picks up room sound,
other voices and the loudspeaker, so its numbers say nothing about how the sensor
behaves.

    python generate_data.py                  # once; the classifier is trained from this data
    python analysis/live_mic_demo.py
    python analysis/live_mic_demo.py --window 15 --threshold 50 --save

The window shows the last 10 s with speech shaded, the pitch track, running
speaking %, average pitch, time dose, cycle dose, mean level, alert count, and the
predicted sound class every 0.5 s. When voiced time exceeds 50% of the last 15 s
(`--threshold`, `--window`) the window flashes red and an alert sounds. Close the
window to stop. The pitch panel draws a line only while speech is detected, so
breaks at pauses are expected.

**15 s / 50% is a demonstration setting only**, chosen so that an alert can be shown
in class. It is not a vocal-health limit. The device rule is unchanged: 60% of a
window set by `ALERT_WINDOW_SEC` in `dsp.h`, which is 1800 (30 minutes) for real use.
**The firmware as shipped is still at the 30 s test value**, so set 1800 before real
use. `analyze.py` also keeps 60% of 30 s.

**Ordinary speech is close to the 50% line.** The synthetic normal speech is 45-52%
voiced: at 20 dB SNR it alerted by 14.5 s in every test, at 10 dB in 2 of 4 sessions
within 15 s (latest 19 s), and at 5 dB never. Pauses count against it, so read
continuously, and if no alert comes use `--threshold 40`.

**Pitch cleaning (demo only):** a value about twice or half the median of its
neighbours within 200 ms is halved or doubled, then a 5-point median is applied
within each voiced run. The plot, average pitch and cycle dose use the cleaned
values, and the console reports how many frames were octave-corrected. If a wrong
octave lasts longer than about 200 ms it is not recognised as a jump.

**Check the sound before a demonstration:**

    python analysis/live_mic_demo.py --test-beep

The default is a 1 kHz tone on the default output device. If you hear nothing, check
the output device and volume mixer, or try `--beep-method system` (Windows
"Exclamation" sound) or `--beep-method beep`; use the same option for the demo.
Because the microphone also hears the alert, the demo does not count the next
1-2 s as speech (anything you say then is not counted either).

- **Detector:** `analyze.py`'s, run every 0.5 s on the last 10 s. A frame is added
  to the totals once it is 240 ms old, so the totals lag by that much and, apart
  from that, closely follow the offline result (below).
- **Microphone to 4 kHz:** a sharp low-pass (flat to 1.85 kHz) and interpolation.
  The classifier looks at the whole 0-2 kHz spectrum, and a gentler filter made
  silence look like throat clearing.
- **Dashboard:** the totals are written to `outputs/session_summary.json` every 3 s,
  labelled "Laptop microphone", so the dashboard (see Dashboard) updates live.
- **`--save`:** saves the 4 kHz session and its summary in `recordings/`.
- **Level:** shown as NOT CALIBRATED unless `calibration.json` exists. That file
  was made for the neck sensor. For the microphone use `--cal-offset`.
- **Sound class:** the same forest as the firmware (20 trees, depth 10), trained
  once on the synthetic windows (about 40 s) and cached in
  `outputs/ml_demo_model.joblib`; `--retrain` rebuilds it. It never saw a
  microphone, so treat the class as a guide; it is wrong for sounds unlike the
  synthetic ones, and depends on the microphone gain.
- **Options:** `--device` (see `--list-devices`), `--no-ml`, `--no-beep`.

Tested with simulated input (`--simulate`, which plays clips as a 48 kHz
microphone), not with a live microphone. On the 70 s humming session:

| | Live demo | `analyze.py` |
|---|---|---|
| Time dose | 50.91 s | 50.94 s |
| Average pitch | 202.3 Hz | 202.3 Hz |
| Cycle dose | 10301 | 10306 |

Silence and chewing (40 clips each, 200 s) raised no alert. No pitch above 400 Hz
appeared on any synthetic speech or humming clip, with or without cleaning, so the
octave fix was checked with deliberately injected errors (7 of 7 corrected).

## Hardware day

Run `pip install -r requirements.txt` first. Close the Arduino Serial Monitor.
Every command below needs the board in **STREAM** mode (press the button; LED stays
on). Start the script first, then press the button. Replace COM3 with your port.
`--port sim` rehearses without hardware.

### Check these before choosing a sensor

- **ADXL335 bandwidth:** many breakout boards fit 0.1 uF output capacitors, which
  limits the output to about 50 Hz and removes the voice signal. The cutoff is
  about 5 uF / C Hz, so 0.01 uF gives 500 Hz. Check your board. The Z axis is
  limited to about 550 Hz; X and Y reach about 1600 Hz. Power it from 3V3.
- **Piezo disc:** do not connect it straight to GPIO34. It needs a bias to about
  1.65 V (e.g. two equal high-value resistors from 3V3 and GND) and protection
  against voltage spikes (e.g. a series resistor and clamp diodes). A weak signal
  may need an amplifier.

### 1. Bring-up

    python analysis/bringup.py --port COM3
    python analysis/bringup.py --port COM3 --compare --name adxl335
    python analysis/bringup.py --port COM3 --compare --name piezo

The live window shows the raw signal, RMS level, spectrum with detected pitch, and
dropped samples. A resting signal should sit near 2048 counts without clipping.
`--compare` records 10 s and prints levels in the voice band (70-500 Hz), noise
band (1-2 kHz) and motion band (1-70 Hz). For a fair comparison use the same
position and sentence, and also record each sensor once in silence: the better
sensor has the larger rise in voice-band level from silence to speech. The
recordings are saved in `recordings/`.

### 2. Guided session

    python analysis/guided_session.py --port COM3 --name p01

Nine prompted steps (about 2.5 minutes). The ESP32 and the laptop's default
microphone record together into `data/real/p01/`: `<step>_sensor.wav`,
`<step>_mic.wav` and `labels.csv` (lists the sensor files). Use a quiet room, and
carry the laptop at a steady distance for the walking step.

- True pitch and speaking time come from Praat (parselmouth) on the mic signal.
  They are reference estimates, not exact truth: background voices or noise affect
  them, and Praat's idea of "voiced" differs from this detector's.
- Labels assume the person did what the prompt said. Non-speech steps get 0 s.
- `snr_db` is left blank (unknown). The two sources start within roughly 0.1 s of
  each other; they are not sample-aligned.
- Voice recordings are personal data. Get consent and prefer codes to names.

### 3. Evaluate on real data

    python evaluate_detector.py --data data/real
    python classify.py --data data/real --train-synthetic
    python classify.py --data data/real

`--data` takes one person's folder or a parent folder holding several. Results go
to `outputs/<folder name>/` (`_synthtrain` added with `--train-synthetic`), so the
synthetic results are kept. The last command does an 80/20 split of real clips,
which means little until there are many people: one session is only 9 clips. It
also splits clips of the same person between training and testing.

### 4. Report figures

    python evaluate_detector.py
    python classify.py
    python firmware/host_test/compare_firmware.py --all
    python analysis/make_figures.py
    python analysis/make_figures.py --results outputs/real --data data/real

300 dpi PNG files in Times New Roman, written to `outputs/figures/` (or
`outputs/real/figures/`). For classifier figures from synthetic training use
`--results outputs/real_synthtrain`. The firmware scatter plot always shows the
synthetic comparison run on the PC.

## Data

400 clips of 5 s: 40 per sound class, split 14/13/13 across SNR 20, 10 and 5 dB.

| Label | Sound classes |
|-------|---------------|
| speech | speech, speech_motion (speech + head movement + walking), humming, laughing |
| not_speech | cough, swallow, chewing, head_movement, silence, throat_clearing |

`labels.csv` holds label, class, SNR, loudness, true pitch and true speaking time
(time the clean voice envelope is above half its full height).

SNR is white noise relative to the RMS of the active part of the clean sound. For
speech_motion it is relative to the voice only. Silence uses a reference RMS of
0.07 (about normal speech).

## Vocal dose and alerts (`analyze.py`)

- **Time dose:** total seconds detected as voiced.
- **Cycle dose:** sum of pitch x frame duration (vocal fold cycles).
- **Alert:** voiced time above 60% of a sliding 30 s window (more than 18 s). One
  alert is counted each time the limit is crossed. The real rule uses 30 minutes;
  change `ALERT_WINDOW_SEC`. Several files given together are joined into one session.

## Loudness (estimated dB SPL)

Each voiced frame gets `dB = 20*log10(rms) + CAL_OFFSET`, where rms is of the
band-passed frame (full scale = 1). `analyze.py` prints and saves the mean dB of
voiced frames and the share of them above 70 dB ("loud speech"). The dashboard
shows both, and the firmware adds `mean_db`, `loud_pct`, `loud_alert_count` and
`calibrated` to its JSON line.

**Calibrate before trusting the numbers.** Until `calibrate.py` has been run the
offset is a placeholder (90) and everything is labelled NOT CALIBRATED.

1. With the sensor worn, speak steadily for 10 s or more at a fixed distance from
   a sound level meter or phone app, and note its average level (say 68 dB).
2. Record it (`record_serial.py`, STREAM mode), then run
   `python calibrate.py recordings/cal.wav --db 68`.
3. This writes `calibration.json` (used by `analyze.py`) and
   `firmware/voiceguard/calibration.h`. Upload the sketch again.

The offset makes the mean level of the voiced frames equal your reference, so it
is only as good as that reading. A neck sensor measures vibration of the skin, not
the sound at the mouth, so the figure depends on the sensor and its position:
calibrate for each sensor and wearer, and do not compare with room-level dB SPL.

**Optional loud-speech alert** (off by default): alert when loud voiced frames are
more than 20% of the alert window. Use `python analyze.py ... --loud-alert`, or
set `LOUD_ALERT_ENABLED` to 1 in `dsp.h`; the motor then pulses for it too.

## Multi-class classifier (`ml_classify.py`)

Classifies 0.5 s windows into speech, humming, laughing, cough, throat clearing,
swallow, chewing, movement and silence (`classify.py` is unchanged).

- **Labels:** most windows of a cough or swallow clip contain only noise, so
  `ml_classify.py` replays `generate_data.py`'s random numbers to recover the clean
  signals and labels each window by what it contains. Windows with under 0.1 s of
  the sound are left out; noise-only windows are "silence". It stops if the clips
  no longer match the generator.
- **Features (23):** RMS (dB), zero-crossing rate, autocorrelation peak, pitch,
  spectral centroid, flatness, rolloff, energy shares in 0-70, 70-500 and
  500-1000 Hz, and 13 MFCCs. Units are dB or percent so the exported thresholds
  keep their precision.
- **Evaluation:** 5-fold cross-validation with all windows of a clip in one fold.
  Class weights are balanced and macro-F1 is reported because the classes are
  uneven.
- **Export:** a random forest of at most 20 trees and depth 10 is written to
  `firmware/voiceguard/ml_model.h` with emlearn (float thresholds, 8-bit leaf
  probabilities), and `ml_features.cpp` computes the same features on the board.
  The best-in-cross-validation size is chosen within 0.01 macro-F1 of the best.
- **ML mode in the sketch:** set `ML_MODE` to 1. In RUN mode it then prints
  `{"ml_class": ..., "ml_time_ms": ...}` every 0.5 s. It adds about 83 kB of
  flash and 23 kB of RAM. Check `ml_time_ms` on the board: it must stay well below
  500.

Results on the synthetic data (3831 windows, mean over 5 folds):

| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| Logistic regression | 0.804 | 0.720 |
| Random forest (200 trees) | 0.922 | 0.831 |
| SVM (RBF) | 0.839 | 0.754 |
| Small forest (20 trees, depth 10), exported | 0.913 | 0.829 |

Swallow (F1 about 0.3) and, to a lesser degree, chewing and movement are the weak
classes: all three are slow low-frequency bumps. Throat clearing scores 1.0 because
the generator makes it the only sound with rough pulses in the 150-900 Hz band,
which real throat clearing may not share. Run the script to see every class.

The C model and Python agree on 3830 of 3831 windows. The one difference is a
near-tie (vote margin 0.0001) that the 8-bit leaf rounding decides the other way.
The C features differ from Python's by at most 0.0013 (in pitch).

## Outputs

| File | Contents |
|------|----------|
| `ml_model_comparison.csv`, `ml_per_class_f1.csv`, `ml_confusion_matrices.csv`, `ml_feature_importance.csv`, `ml_c_verification.csv` | `ml_classify.py` results |
| `figures/ml_per_class_f1.png`, `ml_confusion_matrix.png`, `ml_feature_importance.png` | `ml_classify.py` figures |
| `classifier_report.csv` | Accuracy, precision, recall, F1 per label, overall and per SNR |
| `classifier_by_sound.csv` | Share of test clips correct per sound class and SNR |
| `accuracy_vs_snr.png`, `confusion_matrix.png` | Classifier plots |
| `detector_results.csv`, `detector_errors.png` | Rule-based detector errors per SNR and sound class |
| `detector_results_before.csv`, `detector_before_after.csv` | Snapshot comparing the old fixed-threshold detector with the current one |
| `session_summary.json` | Latest session, read by the dashboard |

## Limitations

- Loudness is an estimate that is only meaningful after calibration (see above),
  and the multi-class model has only been trained on synthetic sounds. Neither has
  been tested on a real sensor or on the board.
- The hardware-day tools have been tested with simulated serial and microphone
  data only, not with a board or a real recording.
- The firmware has been compiled but not run on a board. Sampling timing,
  processing speed, wiring and serial transfer still need testing on hardware.
- The 4 kHz rate is set by a hardware timer, but the ADC is read by a task, so
  individual sample times can vary by some microseconds.
- `MIN_RMS` (0.01 of full scale, about 20 ADC counts) must be calibrated for the
  real sensor. There is no analogue anti-alias filter in the wiring above; add a
  low-pass below 2 kHz if the sensor passes higher frequencies.
- All data is synthetic. Results say little about real neck-sensor recordings.
- The classifier test set is 80 clips, only 2-3 per sound class and SNR, so one
  mistake moves a figure a lot.
- Speaking time is still overestimated by a few percent for speech and by about
  9-14% for laughing, which matters close to the 60% alert limit.
- Detector settings were checked on the same synthetic clips used to report the
  errors, and will need tuning on real sensor data.
- One noise floor is estimated per recording, so noise that changes during a long
  session is not tracked. A very loud sound can also hide quieter speech within
  100 ms of it.
- Joined 5 s clips are not a realistic model of a day's voice use.

## License

MIT, see [LICENSE](LICENSE).
