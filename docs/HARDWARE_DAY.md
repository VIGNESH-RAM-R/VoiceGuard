# Hardware day: 19 December

Goal: sensor → ESP32 → USB → laptop → dashboard app, with real signals.

**Nothing has run on a real board yet.** The software has been tested with a
simulated board only, so expect to debug. Work through the steps in order and do
not move on until the "Pass" line is true.

Commands are for PowerShell in the `VoiceGuard` folder, after
`.venv\Scripts\Activate.ps1`. Only **one program can use the COM port** at a time:
close the Serial Monitor, the bridge or other tools before starting the next.

## Before the day (needs internet)

- [ ] `git pull`, then `pip install -r requirements.txt` and `python generate_data.py`.
- [ ] Install Arduino IDE. In **File > Preferences > Additional boards manager URLs**
      add `https://espressif.github.io/arduino-esp32/package_esp32_index.json`, then
      in **Boards Manager** install **esp32 by Espressif Systems 3.3.x**
      (2.x will not compile).
- [ ] Open `firmware/voiceguard/voiceguard.ino` and press **Verify**. It must compile.
- [ ] Rehearse without hardware: `.\start_voiceguard.bat 3 --fake`. The dashboard
      should show changing numbers labelled **SIMULATED data**. Close the bridge and
      server windows afterwards.
- [ ] Pack: ESP32 DevKit V1, a USB cable that carries **data** (not charge-only),
      sensor, breadboard, wires, push button, motor, 2N2222, 1N4001, 1 kΩ and 10 kΩ
      resistors, multimeter, medical tape, insulating tape or heat shrink, a phone
      with a sound level meter app, charged laptop.
- [ ] Check the USB chip on your board (CP2102 or CH340, printed near the USB
      socket) and install its Windows driver if Windows does not add one.

## 1. Wiring check (USB unplugged)

| Part | Connection | Checked |
|------|------------|---------|
| Sensor output | **GPIO34** | [ ] |
| Sensor power | **3V3** and **GND** (not 5 V) | [ ] |
| Button | **GPIO27** → button → **GND** (no resistor needed) | [ ] |
| Motor driver | **GPIO26** → 1 kΩ → 2N2222 **base** | [ ] |
| | 2N2222 **emitter** → GND | [ ] |
| | 2N2222 **collector** → motor (−) | [ ] |
| | 10 kΩ from base → GND | [ ] |
| Motor power | motor (+) → supply matching the motor's rating, **ground shared** with the ESP32 | [ ] |
| Flyback diode | 1N4001 across the motor, **stripe to motor (+)** | [ ] |
| LED | GPIO2 (on-board on most DevKit V1) | nothing to wire |

- [ ] Check the 2N2222's pin order in its datasheet; packages differ.
- [ ] The motor is **never** connected straight to a GPIO pin.
- [ ] Power the board and measure sensor output to GND: it must stay between **0 and
      3.3 V**, and sit around **1.65 V** at rest (an accelerometer axis pointing up or
      down reads about 0.3 V above or below that).

Sensor notes:

- **ADXL335:** many breakout boards have 0.1 µF output capacitors, which limit the
  output to about 50 Hz and **remove the voice signal**. The cutoff is about
  5 µF / C Hz, so 0.01 µF gives 500 Hz. Use the Z axis facing the skin (up to about
  550 Hz).
- **Piezo disc:** never straight to GPIO34. It needs a bias to about 1.65 V and
  protection against spikes (series resistor and clamp diodes), and may need an
  amplifier.

**Pass:** every row ticked and the sensor output voltage is in range.

## 2. Flash the firmware

1. [ ] Plug in the USB cable. `python analysis/device_bridge.py --list` should show
       a port such as `COM3`. Write it here: COM____
2. [ ] In Arduino IDE open `firmware/voiceguard/voiceguard.ino`, board
       **DOIT ESP32 DEVKIT V1**, select the port, **Upload**. If it stops at
       "Connecting...", hold **BOOT** until it starts writing.
3. [ ] Leave `ALERT_WINDOW_SEC` at **30** in `dsp.h` (test value) and `ML_MODE` at 0.
4. [ ] Open Serial Monitor at **921600** baud. The LED blinks (RUN mode) and a line
       starting `{"speaking_pct":` appears every 10 s.
5. [ ] Press the button: the LED stays on (STREAM mode) and unreadable characters
       scroll. That is correct. Press again to return to RUN.
6. [ ] **Close the Serial Monitor.**

**Pass:** the blink, the JSON line and the button all work.

## 3. Signal check (sensor on the neck)

### Placement

- [ ] Front of the neck, **below the Adam's apple, just above the notch** at the top
      of the breastbone.
- [ ] Flat side against the skin, held firmly with tape or a snug band. A loose
      sensor gives a weak, scratchy signal.
- [ ] **Safety:** insulate all bare metal from the skin, and **run the laptop on
      battery** (charger unplugged) whenever the sensor is on a person.
- [ ] Tape the wires to the collar so they do not tug the sensor.
- [ ] Keep the motor well away from the sensor: its buzz is picked up as signal.

### Look at it

    python analysis/bringup.py --port COM3

Start the command, then press the button (STREAM, LED on).

- [ ] Quiet: trace centred near 2048 counts, no clipping, small level.
- [ ] Say a steady "aaah": the level rises clearly and the pitch reads a believable
      value (roughly 85-255 Hz for adults).
- [ ] Swallow, cough, turn your head: note what each looks like.

For numbers, record 10 s of silence and 10 s of speech:

    python analysis/bringup.py --port COM3 --compare --name quiet
    python analysis/bringup.py --port COM3 --compare --name speech

**Pass:** the voice-band level (70-500 Hz) is several times higher when speaking
than when quiet, and well above 20 counts. Dropped samples stay at 0.

## 4. Calibrate the loudness

Sit still, hold the phone's sound level meter about 30 cm from your mouth, and
speak steadily for 15 s at a normal level. Note the **average** dB.

    python analysis/record_serial.py --port COM3 --seconds 15 --out recordings/cal.wav
    python calibrate.py recordings/cal.wav --db 68        # use your own reading

- [ ] Start the first command, then press the button for STREAM.
- [ ] **Upload the sketch again** so that the board uses the new value, then close
      the Arduino IDE's Serial Monitor.

Calibrate again if the sensor, its position or the wearer changes. A phone app is
only approximate, so treat the dB figures the same way.

**Pass:** `calibration.json` exists and the dashboard no longer says NOT calibrated.

## 5. Run the bridge and open the app

    .\start_voiceguard.bat 3

This starts the server, the bridge and the dashboard. To force a port:
`.\start_voiceguard.bat 3 --port COM3`. The installed VoiceGuard app can be used
instead of the browser tab.

- [ ] The bridge window says `Connected to COM3`.
- [ ] **STREAM mode** (press the button, LED on): a status line every 3 s, and the
      dashboard follows within a few seconds. The laptop does the analysis. The
      motor does not buzz in this mode.
- [ ] **RUN mode** (press again, LED blinks): the board does the analysis; a line
      arrives every 10 s.
- [ ] Dashboard line reads **ESP32 live on COM3** (not SIMULATED).
- [ ] **Motor test:** in RUN mode talk without stopping for about 30 s. The motor
      pulses once when voiced time passes 60% of the last 30 s.

Totals start from zero at each mode change. Opening the port may reset the board
to RUN mode, so press the button after the bridge has connected.

**Pass:** speaking raises the speaking time, silence does not, and the motor pulses.

## If there is no signal

| What you see | Check |
|--------------|-------|
| No COM port in `--list` | Try another USB cable (many are charge-only) and port; install the CP210x or CH340 driver |
| `Cannot open COM3` | Close the Serial Monitor, bring-up window and any other bridge |
| `Several possible boards` | Add `--port COM3` |
| `Nothing is arriving` | Press **EN** on the board; upload the sketch again |
| `Bytes arrive but none are VoiceGuard data` | Wrong sketch on the board, or an old one: upload again |
| `signal is almost flat` | Sensor powered from 3V3? Output really on GPIO34? Common ground? |
| `signal centre is ...` far from 2048 | Bias wrong or output shorted: measure it with the multimeter |
| ADXL335 moves with tilt but ignores voice | The output capacitors (see step 1) |
| Button does nothing | Wired between GPIO27 and GND? On a 4-pin button use diagonal pins |
| Dashboard shows demo data | Is the bridge window running and printing? Was it started from this folder? |
| Motor never buzzes | RUN mode only; check driver wiring and motor supply |

## If the signal is noisy

Try one change at a time and compare with `bringup.py --compare` while quiet.

1. Laptop **on battery**, and move away from chargers, power strips and fluorescent
   lights (mains hum at 50 Hz and its multiples).
2. Shorter sensor wires, twisted with the ground wire; shared ground at one point.
3. A 0.1 µF and a 10 µF capacitor across the sensor's power pins.
4. Press the sensor more firmly; stop wires and clothing rubbing it.
5. Motor and its wires away from the sensor, preferably on a separate supply with a
   shared ground. If the board resets when the motor pulses, this is why.
6. `signal is clipping`: reduce the amplifier gain or fix the bias.
7. **Silence counted as speech:** the noise is above the minimum level of 20 counts.
   Reduce the noise first.
8. **Speech not detected:** the signal is too weak. Improve contact or gain.

Changing `MIN_RMS` is a last resort: it is in `dsp.h` and `analyze.py` and both
must match. Write down what was changed.

## 6. If there is time: record data

Get the wearer's consent first and use a code, not a name.

    python analysis/guided_session.py --port COM3 --name p01
    python evaluate_detector.py --data data/real

Before leaving, write down the sensor used, its position, the calibration reading,
anything changed, and what did not work. Copy `recordings/` and `data/real/` to a
safe place: they are **not** stored in git.
