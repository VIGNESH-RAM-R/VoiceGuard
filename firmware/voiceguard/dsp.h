// VoiceGuard signal processing. Plain C++, no Arduino dependencies.
// Streaming version of the detector in analyze.py.
#pragma once
#include <stdint.h>

#ifndef ALERT_WINDOW_SEC
#define ALERT_WINDOW_SEC 30      // 30 s for testing; use 1800 (30 min) for real use
#endif

// calibration.h is written by calibrate.py
#if defined(__has_include)
#if __has_include("calibration.h")
#include "calibration.h"
#endif
#endif
#ifndef CAL_OFFSET_DB
#define CAL_OFFSET_DB 90.0f      // placeholder: NOT calibrated
#define CAL_IS_SET 0
#endif
#ifndef LOUD_ALERT_ENABLED
#define LOUD_ALERT_ENABLED 0     // 1: also alert on too much loud speech
#endif

namespace vg {

const int   FS = 4000;                  // sample rate (Hz)
const int   FRAME_LEN = 120;            // 30 ms
const float FRAME_SEC = 0.030f;
const float PITCH_MIN = 70.0f, PITCH_MAX = 500.0f;
const float PERIODICITY_THRESHOLD = 0.5f;
const float MIN_RMS = 0.01f;            // full scale = 1.0; calibrate for the sensor
const float NOISE_MARGIN = 2.0f;
const float LOCAL_PEAK_RATIO = 0.5f;
const int   PEAK_REACH = 3;             // frames each side (about +/-100 ms)
const int   NOISE_HISTORY = 166;        // "recent frames" for the noise floor (5 s)
const float ALERT_FRACTION = 0.6f;
const float LOUD_DB = 70.0f;                 // voiced frames above this are "loud"
const float LOUD_ALERT_FRACTION = 0.2f;      // of the alert window
// Gap fill (<40 ms) is 1 frame and minimum run (60 ms) is 2 frames.

const int ALERT_FRAMES = (int)(ALERT_WINDOW_SEC / 0.030 + 0.5);

class Detector {
public:
  Detector() { reset(); }
  void reset();

  // Feed one frame of FRAME_LEN samples in the range -1..1.
  // Returns true if this made a new alert (voiced time or loud speech) start.
  bool processFrame(const float *samples);
  // Decide the last few buffered frames (end of a recording).
  bool finish();

  // Results over all frames decided so far (decisions lag input by 150 ms)
  float durationSec() const { return nFinal * FRAME_SEC; }
  float timeDoseSec() const { return voicedFrames * FRAME_SEC; }
  double cycleDose() const { return cycles; }
  float speakingPct() const { return nFinal ? 100.0f * voicedFrames / nFinal : 0.0f; }
  float averagePitch() const { return voicedFrames ? (float)(pitchSum / voicedFrames) : 0.0f; }
  uint32_t alertCount() const { return alerts; }
  float meanDb() const { return voicedFrames ? (float)(dbSum / voicedFrames) : 0.0f; }
  float loudPct() const { return voicedFrames ? 100.0f * loudFrames / voicedFrames : 0.0f; }
  uint32_t loudAlertCount() const { return loudAlerts; }

private:
  static const int SLOTS = 16;          // small ring for frames awaiting a decision

  struct Biquad { float z1, z2; } filter[4];

  float rmsHist[NOISE_HISTORY];
  float pitch[SLOTS];
  bool periodic[SLOTS], raw[SLOTS], filled[SLOTS];
  uint32_t nIn, nRaw, nGap, nFinal;     // frames completed by each stage

  uint8_t window[(ALERT_FRAMES + 7) / 8];  // one bit per frame
  int windowVoiced;
  bool overLimit;

  uint32_t voicedFrames, alerts, loudFrames, loudAlerts;
  double pitchSum, cycles, dbSum;
#if LOUD_ALERT_ENABLED
  uint8_t loudWindow[(ALERT_FRAMES + 7) / 8];
  int windowLoud;
  bool overLoud;
#endif

  float bandpass(float x);
  float energyThreshold() const;
  bool advance(bool flush);
  bool emit(bool voiced, float f0);
};

// Returns the autocorrelation peak strength (0..1) and sets f0 in Hz.
float autocorrPitch(const float *frame, float *f0);

}  // namespace vg
