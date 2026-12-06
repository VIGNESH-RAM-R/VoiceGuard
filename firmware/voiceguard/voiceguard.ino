// VoiceGuard firmware for ESP32 DevKit V1 (Arduino-ESP32 core 3.x).
//
// A button on GPIO27 toggles between:
//   RUN    (default, LED blinks) - analyse speech, print JSON, buzz on alert
//   STREAM (LED on)              - send raw samples to the PC in binary frames
#include "dsp.h"

#ifndef ML_MODE
#define ML_MODE 0                // 1: also classify each 0.5 s window (run ml_classify.py first)
#endif
#if ML_MODE
#include "ml_features.h"
#include "ml_model.h"
#endif

#define PIN_SENSOR 34            // ADC1 channel, input only
#define PIN_BUTTON 27            // to GND, internal pull-up
#define PIN_LED    2
#define PIN_MOTOR  26            // drives the 2N2222 base through 1 kOhm

#define BAUD            921600
#define MOTOR_PULSE_MS  500
#define SUMMARY_MS      10000
#define SETTLE_SAMPLES  1000     // ignore the first 0.25 s after a mode change
#define RING_SIZE       2048     // about 0.5 s of samples (power of two)

// Declared up here because Arduino adds function prototypes near the top
enum Mode { RUN, STREAM };

// ---- Sampling: hardware timer -> interrupt -> high-priority task -> ring ----
// The timer sets the 4 kHz rate. analogRead() is not safe inside an interrupt,
// so the interrupt only wakes a task that does the conversion.
static volatile uint16_t ring[RING_SIZE];
static volatile uint32_t ringHead = 0, ringTail = 0;
static volatile uint32_t droppedSamples = 0;
static TaskHandle_t samplerHandle = nullptr;
static hw_timer_t *timer = nullptr;

void IRAM_ATTR onTimer() {
  BaseType_t woken = pdFALSE;
  vTaskNotifyGiveFromISR(samplerHandle, &woken);
  if (woken) portYIELD_FROM_ISR();
}

void samplerTask(void *) {
  for (;;) {
    uint32_t ticks = ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    if (ticks > 1) droppedSamples = droppedSamples + ticks - 1;     // fell behind the timer
    uint16_t value = analogRead(PIN_SENSOR);
    if (ringHead - ringTail < RING_SIZE) {
      ring[ringHead % RING_SIZE] = value;
      ringHead = ringHead + 1;
    } else {
      droppedSamples = droppedSamples + 1;          // main loop too slow
    }
  }
}

// ---- State ----
static Mode mode = RUN;
static vg::Detector detector;
static uint32_t settle = 0, lastSummary = 0, motorStart = 0;
static bool motorOn = false;
static uint16_t streamSeq = 0;
#if ML_MODE
static float mlWindow[vg::ML_WINDOW];
static int mlCount = 0;

// Collect 0.5 s of audio, then print the most likely sound
void mlProcess(const float *frame) {
  for (int i = 0; i < vg::FRAME_LEN; i++) {
    mlWindow[mlCount++] = frame[i];
    if (mlCount < vg::ML_WINDOW) continue;
    mlCount = 0;
    float features[vg::ML_FEATURES];
    uint32_t start = micros();
    vg::mlFeatures(mlWindow, features);
    int c = vg_model_predict(features, vg::ML_FEATURES);
    if (c >= 0 && c < VG_MODEL_CLASSES)
      Serial.printf("{\"ml_class\":\"%s\",\"ml_time_ms\":%.1f}\n", VG_CLASS_NAMES[c],
                    (micros() - start) / 1000.0f);
  }
}
#endif

void startMode(Mode next) {
  mode = next;
  ringTail = ringHead;                              // discard old samples
  droppedSamples = 0;
  settle = SETTLE_SAMPLES;
  detector.reset();                                 // each RUN is a new session
#if ML_MODE
  mlCount = 0;
#endif
  streamSeq = 0;
  lastSummary = millis();
  digitalWrite(PIN_MOTOR, LOW);
  motorOn = false;
}

// True once per button press (30 ms debounce)
bool buttonPressed() {
  static bool stable = HIGH, last = HIGH;
  static uint32_t changed = 0;
  bool now = digitalRead(PIN_BUTTON);
  if (now != last) {
    last = now;
    changed = millis();
  }
  if (now != stable && millis() - changed > 30) {
    stable = now;
    return stable == LOW;
  }
  return false;
}

// Frame: A5 5A | seq u16 | count u16 | dropped u16 | count x u16 | checksum u16
// All little-endian. Checksum = sum of the sample bytes, modulo 65536.
void sendFrame(const uint16_t *samples) {
  uint8_t header[8] = {0xA5, 0x5A};
  uint32_t dropped = droppedSamples;
  uint16_t fields[3] = {streamSeq++, vg::FRAME_LEN,
                        (uint16_t)(dropped > 65535 ? 65535 : dropped)};
  memcpy(header + 2, fields, sizeof(fields));

  const uint8_t *bytes = (const uint8_t *)samples;
  uint16_t checksum = 0;
  for (int i = 0; i < vg::FRAME_LEN * 2; i++) checksum += bytes[i];

  Serial.write(header, sizeof(header));
  Serial.write(bytes, vg::FRAME_LEN * 2);
  Serial.write((const uint8_t *)&checksum, 2);
}

void printSummary() {
  char pitch[16] = "null";
  if (detector.averagePitch() > 0) snprintf(pitch, sizeof(pitch), "%.1f", detector.averagePitch());
  char meanDb[16] = "null", loudAlerts[16] = "null";
  if (detector.timeDoseSec() > 0) snprintf(meanDb, sizeof(meanDb), "%.1f", detector.meanDb());
#if LOUD_ALERT_ENABLED
  snprintf(loudAlerts, sizeof(loudAlerts), "%lu", (unsigned long)detector.loudAlertCount());
#endif
  Serial.printf("{\"speaking_pct\":%.1f,\"average_pitch_hz\":%s,\"time_dose_s\":%.2f,"
                "\"cycle_dose\":%.0f,\"alert_count\":%lu,\"duration_s\":%.1f,"
                "\"dropped_samples\":%lu,"
                "\"mean_db\":%s,\"loud_pct\":%.1f,\"loud_alert_count\":%s,\"calibrated\":%s}\n",
                detector.speakingPct(), pitch, detector.timeDoseSec(),
                detector.cycleDose(), (unsigned long)detector.alertCount(),
                detector.durationSec(), (unsigned long)droppedSamples,
                meanDb, detector.loudPct(), loudAlerts, CAL_IS_SET ? "true" : "false");
}

// Take one 30 ms frame out of the ring, if there is one
bool readFrame(uint16_t *out) {
  while (settle > 0 && ringHead != ringTail) {
    ringTail = ringTail + 1;
    settle--;
  }
  if (ringHead - ringTail < (uint32_t)vg::FRAME_LEN) return false;
  for (int i = 0; i < vg::FRAME_LEN; i++) {
    out[i] = ring[ringTail % RING_SIZE];
    ringTail = ringTail + 1;
  }
  return true;
}

void setup() {
  Serial.setTxBufferSize(2048);
  Serial.begin(BAUD);
  pinMode(PIN_BUTTON, INPUT_PULLUP);
  pinMode(PIN_LED, OUTPUT);
  pinMode(PIN_MOTOR, OUTPUT);
  digitalWrite(PIN_MOTOR, LOW);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_SENSOR, ADC_11db);    // about 0 to 3.1 V

  startMode(RUN);
  xTaskCreatePinnedToCore(samplerTask, "sampler", 4096, nullptr,
                          configMAX_PRIORITIES - 1, &samplerHandle, 1);
  timer = timerBegin(1000000);                      // 1 MHz tick
  timerAttachInterrupt(timer, &onTimer);
  timerAlarm(timer, 1000000 / vg::FS, true, 0);     // every 250 us = 4 kHz
}

void loop() {
  if (buttonPressed()) startMode(mode == RUN ? STREAM : RUN);
  digitalWrite(PIN_LED, mode == STREAM || (millis() / 500) % 2);

  uint16_t raw[vg::FRAME_LEN];
  if (readFrame(raw)) {
    if (mode == STREAM) {
      sendFrame(raw);
    } else {
      float frame[vg::FRAME_LEN];
      for (int i = 0; i < vg::FRAME_LEN; i++) frame[i] = (raw[i] - 2048) / 2048.0f;
#if ML_MODE
      mlProcess(frame);
#endif
      if (detector.processFrame(frame)) {           // new alert
        digitalWrite(PIN_MOTOR, HIGH);
        motorStart = millis();
        motorOn = true;
      }
    }
  } else {
    delay(1);                                       // nothing to do yet
  }

  if (motorOn && millis() - motorStart >= MOTOR_PULSE_MS) {
    digitalWrite(PIN_MOTOR, LOW);
    motorOn = false;
  }
  if (mode == RUN && millis() - lastSummary >= SUMMARY_MS) {
    lastSummary += SUMMARY_MS;
    printSummary();
  }
}
