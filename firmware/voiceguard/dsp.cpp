#include "dsp.h"
#include <math.h>
#include <string.h>
#include <algorithm>

namespace vg {

// 70-1000 Hz Butterworth band-pass at 4 kHz as four biquads {b0, b1, b2, a1, a2}.
// From scipy.signal.butter(4, [70, 1000], "bandpass", fs=4000, output="sos").
static const float SOS[4][5] = {
  {7.482839811e-02f, 1.496567962e-01f, 7.482839811e-02f, -1.044263253e-01f, 5.306005141e-02f},
  {1.0f, 2.0f, 1.0f, -1.999681027e-02f, 4.849113914e-01f},
  {1.0f, -2.0f, 1.0f, -1.789395320e+00f, 8.026696645e-01f},
  {1.0f, -2.0f, 1.0f, -1.913758015e+00f, 9.257039366e-01f},
};

void Detector::reset() {
  memset(filter, 0, sizeof(filter));
  memset(window, 0, sizeof(window));
  nIn = nRaw = nGap = nFinal = 0;
  windowVoiced = 0;
  overLimit = false;
  voicedFrames = alerts = 0;
  pitchSum = cycles = 0.0;
  loudFrames = loudAlerts = 0;
  dbSum = 0.0;
#if LOUD_ALERT_ENABLED
  memset(loudWindow, 0, sizeof(loudWindow));
  windowLoud = 0;
  overLoud = false;
#endif
}

// One sample through the four sections (direct form II transposed).
// Causal, unlike the zero-phase filter in analyze.py.
float Detector::bandpass(float x) {
  for (int s = 0; s < 4; s++) {
    const float *c = SOS[s];
    float y = c[0] * x + filter[s].z1;
    filter[s].z1 = c[1] * x - c[3] * y + filter[s].z2;
    filter[s].z2 = c[2] * x - c[4] * y;
    x = y;
  }
  return x;
}

float autocorrPitch(const float *frame, float *f0) {
  const int minLag = (int)(FS / PITCH_MAX);          // 8
  const int maxLag = (int)ceilf(FS / PITCH_MIN);     // 58
  const int first = minLag - 1;                      // one extra lag each side
  const int count = maxLag - minLag + 3;
  *f0 = 0.0f;

  float x[FRAME_LEN], mean = 0.0f;
  for (int i = 0; i < FRAME_LEN; i++) mean += frame[i];
  mean /= FRAME_LEN;
  for (int i = 0; i < FRAME_LEN; i++) x[i] = frame[i] - mean;

  float r[64];
  for (int k = 0; k < count; k++) {
    int lag = first + k;
    float ab = 0, aa = 0, bb = 0;
    for (int i = 0; i < FRAME_LEN - lag; i++) {
      float a = x[i], b = x[i + lag];
      ab += a * b;
      aa += a * a;
      bb += b * b;
    }
    r[k] = ab / (sqrtf(aa * bb) + 1e-12f);
  }

  // Shortest-lag peak that is nearly as strong as the best (avoids octave errors)
  float best = 0.0f;
  for (int i = 1; i < count - 1; i++)
    if (r[i] >= r[i - 1] && r[i] > r[i + 1] && r[i] > best) best = r[i];
  if (best <= 0.0f) return 0.0f;

  for (int i = 1; i < count - 1; i++) {
    if (r[i] >= r[i - 1] && r[i] > r[i + 1] && r[i] >= 0.9f * best) {
      float denom = r[i - 1] - 2 * r[i] + r[i + 1];
      float shift = denom != 0.0f ? 0.5f * (r[i - 1] - r[i + 1]) / denom : 0.0f;
      *f0 = FS / (first + i + shift);
      return r[i];
    }
  }
  return 0.0f;
}

// Noise floor = mean of the quietest 10% of recent frames
float Detector::energyThreshold() const {
  int n = nIn < (uint32_t)NOISE_HISTORY ? (int)nIn : NOISE_HISTORY;
  float sorted[NOISE_HISTORY];
  memcpy(sorted, rmsHist, n * sizeof(float));
  std::sort(sorted, sorted + n);

  int quiet = n / 10 > 0 ? n / 10 : 1;
  float noise = 0.0f;
  for (int i = 0; i < quiet; i++) noise += sorted[i];
  noise /= quiet;

  // 95th percentile, interpolated like numpy
  float pos = 0.95f * (n - 1);
  int lo = (int)pos;
  int hi = lo + 1 < n ? lo + 1 : lo;
  float p95 = sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);

  // No clear pauses: the floor cannot be measured, so use the minimum
  if (noise > 0.5f * p95) return MIN_RMS;
  return std::max(MIN_RMS, NOISE_MARGIN * noise);
}

bool Detector::processFrame(const float *samples) {
  float y[FRAME_LEN], energy = 0.0f;
  for (int i = 0; i < FRAME_LEN; i++) {
    y[i] = bandpass(samples[i]);
    energy += y[i] * y[i];
  }
  int slot = nIn % SLOTS;
  rmsHist[nIn % NOISE_HISTORY] = sqrtf(energy / FRAME_LEN);

  float f0;
  float strength = autocorrPitch(y, &f0);
  periodic[slot] = strength >= PERIODICITY_THRESHOLD && f0 >= PITCH_MIN && f0 <= PITCH_MAX;
  pitch[slot] = f0;
  nIn++;
  return advance(false);
}

bool Detector::finish() { return advance(true); }

// Three stages, each waiting for the later frames it needs
bool Detector::advance(bool flush) {
  bool alerted = false;

  // 1. Energy, local peak (needs PEAK_REACH later frames) and periodicity
  while (nRaw + (flush ? 0 : PEAK_REACH) < nIn) {
    uint32_t k = nRaw;
    uint32_t from = k >= (uint32_t)PEAK_REACH ? k - PEAK_REACH : 0;
    float peak = 0.0f;
    for (uint32_t j = from; j <= k + PEAK_REACH && j < nIn; j++)
      peak = std::max(peak, rmsHist[j % NOISE_HISTORY]);
    float rms = rmsHist[k % NOISE_HISTORY];
    raw[k % SLOTS] = periodic[k % SLOTS] && rms > energyThreshold()
                     && rms > LOCAL_PEAK_RATIO * peak;
    nRaw++;
  }

  // 2. Fill a single-frame gap (needs one later frame)
  while (nGap + (flush ? 0 : 1) < nRaw) {
    uint32_t k = nGap;
    bool gap = !raw[k % SLOTS] && k > 0 && k + 1 < nRaw
               && raw[(k - 1) % SLOTS] && raw[(k + 1) % SLOTS];
    if (gap) pitch[k % SLOTS] = 0.5f * (pitch[(k - 1) % SLOTS] + pitch[(k + 1) % SLOTS]);
    filled[k % SLOTS] = raw[k % SLOTS] || gap;
    nGap++;
  }

  // 3. Drop single-frame runs (needs one later frame)
  while (nFinal + (flush ? 0 : 1) < nGap) {
    uint32_t k = nFinal;
    bool neighbour = (k > 0 && filled[(k - 1) % SLOTS])
                     || (k + 1 < nGap && filled[(k + 1) % SLOTS]);
    alerted |= emit(filled[k % SLOTS] && neighbour, pitch[k % SLOTS]);
  }
  return alerted;
}

// Add one final decision to the doses and the alert window
bool Detector::emit(bool voiced, float f0) {
  int pos = nFinal % ALERT_FRAMES;
  uint8_t bit = 1 << (pos % 8);
  float db = 20.0f * log10f(std::max(rmsHist[nFinal % NOISE_HISTORY], 1e-9f)) + CAL_OFFSET_DB;
  bool loud = voiced && db > LOUD_DB;
  if (voiced) {
    dbSum += db;
    if (loud) loudFrames++;
  }
  if (window[pos / 8] & bit) windowVoiced--;       // oldest frame leaves
  if (voiced) {
    window[pos / 8] |= bit;
    windowVoiced++;
    voicedFrames++;
    pitchSum += f0;
    cycles += f0 * FRAME_SEC;
  } else {
    window[pos / 8] &= ~bit;
  }
  nFinal++;

  bool over = windowVoiced > ALERT_FRACTION * ALERT_FRAMES;
  bool started = over && !overLimit;
  overLimit = over;
  if (started) alerts++;

#if LOUD_ALERT_ENABLED
  if (loudWindow[pos / 8] & bit) windowLoud--;
  if (loud) {
    loudWindow[pos / 8] |= bit;
    windowLoud++;
  } else {
    loudWindow[pos / 8] &= ~bit;
  }
  bool overL = windowLoud > LOUD_ALERT_FRACTION * ALERT_FRAMES;
  if (overL && !overLoud) {
    loudAlerts++;
    started = true;
  }
  overLoud = overL;
#endif
  return started;
}

}  // namespace vg
