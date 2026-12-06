// Run the exported model on the PC (used by ml_classify.py).
//   ml_test --features        read 23 numbers per window from stdin, print classes
//   ml_test a.wav b.wav ...   print file,start,class,23 features for each window
#include <string>
#include "../voiceguard/ml_features.h"
#include "../voiceguard/ml_model.h"
#include "wav.h"

int main(int argc, char **argv) {
  float f[vg::ML_FEATURES];
  if (argc > 1 && !strcmp(argv[1], "--features")) {
    for (;;) {
      for (int i = 0; i < vg::ML_FEATURES; i++)
        if (scanf("%f", &f[i]) != 1) return 0;
      printf("%d\n", (int)vg_model_predict(f, vg::ML_FEATURES));
    }
  }
  for (int a = 1; a < argc; a++) {
    std::vector<float> clip;
    if (!readWav(argv[a], clip)) {
      fprintf(stderr, "cannot read %s\n", argv[a]);
      return 1;
    }
    std::string path = argv[a];
    std::string name = path.substr(path.find_last_of("/\\") + 1);
    for (size_t s = 0; s + vg::ML_WINDOW <= clip.size(); s += vg::ML_WINDOW) {
      vg::mlFeatures(&clip[s], f);
      printf("%s,%u,%d", name.c_str(), (unsigned)s, (int)vg_model_predict(f, vg::ML_FEATURES));
      for (int i = 0; i < vg::ML_FEATURES; i++) printf(",%.9g", f[i]);
      printf("\n");
    }
  }
  return 0;
}
