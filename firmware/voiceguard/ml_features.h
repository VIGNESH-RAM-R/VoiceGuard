// Features of a 0.5 s window, matching window_features() in ml_classify.py.
// Plain C++, no Arduino dependencies.
#pragma once

namespace vg {

const int ML_WINDOW = 2000;      // samples
const int ML_FEATURES = 23;

// window: ML_WINDOW samples in -1..1. Not re-entrant (uses static buffers).
void mlFeatures(const float *window, float *out);

}  // namespace vg
