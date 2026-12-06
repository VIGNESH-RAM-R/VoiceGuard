#include "ml_features.h"
#include <math.h>
#include <string.h>
#include <algorithm>
#include "dsp.h"

namespace vg {

static const int NFFT = 512, HOP = 248, BINS = NFFT / 2 + 1;
static const int MELS = 20, MFCCS = 13;
static const float PI_F = 3.14159265358979f;

// In-place radix-2 FFT of NFFT points
static void fft(float *re, float *im) {
  static float cosT[NFFT / 2], sinT[NFFT / 2];
  static bool ready = false;
  if (!ready) {
    for (int i = 0; i < NFFT / 2; i++) {
      cosT[i] = cosf(2 * PI_F * i / NFFT);
      sinT[i] = -sinf(2 * PI_F * i / NFFT);
    }
    ready = true;
  }
  for (int i = 1, j = 0; i < NFFT; i++) {          // bit-reversed order
    int bit = NFFT >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j |= bit;
    if (i < j) {
      std::swap(re[i], re[j]);
      std::swap(im[i], im[j]);
    }
  }
  for (int len = 2; len <= NFFT; len <<= 1) {
    for (int i = 0; i < NFFT; i += len) {
      for (int k = 0; k < len / 2; k++) {
        float c = cosT[k * (NFFT / len)], s = sinT[k * (NFFT / len)];
        int a = i + k, b = a + len / 2;
        float tr = re[b] * c - im[b] * s, ti = re[b] * s + im[b] * c;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
      }
    }
  }
}

static float hzToMel(float f) { return 2595.0f * log10f(1.0f + f / 700.0f); }
static float melToHz(float m) { return 700.0f * (powf(10.0f, m / 2595.0f) - 1.0f); }

void mlFeatures(const float *window, float *out) {
  static float x[ML_WINDOW], re[NFFT], im[NFFT], power[BINS];

  float mean = 0;
  for (int i = 0; i < ML_WINDOW; i++) mean += window[i];
  mean /= ML_WINDOW;
  float energy = 0;
  int crossings = 0;
  for (int i = 0; i < ML_WINDOW; i++) {
    x[i] = window[i] - mean;
    energy += x[i] * x[i];
    if (i && signbit(x[i]) != signbit(x[i - 1])) crossings++;
  }
  out[0] = 20.0f * log10f(sqrtf(energy / ML_WINDOW) + 1e-6f);
  out[1] = 100.0f * crossings / (ML_WINDOW - 1);

  // Periodicity and pitch from the louder half of the 30 ms frames
  const int FRAMES = ML_WINDOW / FRAME_LEN;        // 16
  float rms[FRAMES], sorted[FRAMES], pitches[FRAMES];
  for (int f = 0; f < FRAMES; f++) {
    float e = 0;
    for (int i = 0; i < FRAME_LEN; i++) e += x[f * FRAME_LEN + i] * x[f * FRAME_LEN + i];
    rms[f] = sorted[f] = sqrtf(e / FRAME_LEN);
  }
  std::sort(sorted, sorted + FRAMES);
  float median = 0.5f * (sorted[FRAMES / 2 - 1] + sorted[FRAMES / 2]);
  float strength = 0;
  int used = 0, voiced = 0;
  for (int f = 0; f < FRAMES; f++) {
    if (rms[f] < median) continue;
    float f0;
    float s = autocorrPitch(x + f * FRAME_LEN, &f0);
    strength += s;
    used++;
    if (s >= 0.5f) pitches[voiced++] = f0;
  }
  out[2] = 100.0f * strength / used;
  std::sort(pitches, pitches + voiced);
  out[3] = voiced ? 0.5f * (pitches[(voiced - 1) / 2] + pitches[voiced / 2]) : 0.0f;

  // Average power spectrum
  memset(power, 0, sizeof(power));
  int spectra = 0;
  for (int start = 0; start + NFFT <= ML_WINDOW; start += HOP, spectra++) {
    for (int i = 0; i < NFFT; i++) {
      re[i] = x[start + i] * (0.5f - 0.5f * cosf(2 * PI_F * i / (NFFT - 1)));
      im[i] = 0;
    }
    fft(re, im);
    for (int k = 0; k < BINS; k++) power[k] += re[k] * re[k] + im[k] * im[k];
  }

  float total = 0, magSum = 0, weighted = 0, logSum = 0, band[3] = {0, 0, 0};
  const float step = (float)FS / NFFT;
  for (int k = 0; k < BINS; k++) {
    power[k] /= spectra;
    float f = k * step, mag = sqrtf(power[k]);
    total += power[k];
    magSum += mag;
    weighted += f * mag;
    logSum += logf(power[k] + 1e-12f);
    if (f < 70) band[0] += power[k];
    else if (f < 500) band[1] += power[k];
    else if (f < 1000) band[2] += power[k];
  }
  out[4] = weighted / (magSum + 1e-12f);
  out[5] = 10.0f * log10f(expf(logSum / BINS) / (total / BINS + 1e-12f));
  float cumulative = 0, rolloff = 0;
  for (int k = 0; k < BINS; k++) {
    cumulative += power[k];
    if (cumulative >= 0.85f * total) {
      rolloff = k * step;
      break;
    }
  }
  out[6] = rolloff;
  for (int b = 0; b < 3; b++) out[7 + b] = 100.0f * band[b] / (total + 1e-12f);

  // MFCC: mel filter energies, log, DCT-II (orthonormal)
  float logMel[MELS];
  float low = hzToMel(20.0f), width = (hzToMel(2000.0f) - low) / (MELS + 1);
  for (int m = 0; m < MELS; m++) {
    float a = melToHz(low + width * m), b = melToHz(low + width * (m + 1)),
          c = melToHz(low + width * (m + 2)), e = 0;
    for (int k = 0; k < BINS; k++) {
      float f = k * step;
      float w = std::min((f - a) / (b - a), (c - f) / (c - b));
      if (w > 0) e += w * power[k];
    }
    logMel[m] = logf(e + 1e-10f);
  }
  for (int i = 0; i < MFCCS; i++) {
    float sum = 0;
    for (int m = 0; m < MELS; m++) sum += logMel[m] * cosf(PI_F * i * (2 * m + 1) / (2 * MELS));
    out[10 + i] = sum * sqrtf((i ? 2.0f : 1.0f) / MELS);
  }
}

}  // namespace vg
