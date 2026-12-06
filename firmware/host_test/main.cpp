// Run the firmware DSP on 16-bit mono 4 kHz WAV files on the PC.
//
//   host_test a.wav b.wav ...           one result line per file
//   host_test --session a.wav b.wav ... files joined into one recording
//
// Output (CSV): file,speaking_s,average_pitch_hz,cycle_dose,alert_count,mean_db,loud_pct
#include <stdio.h>
#include <string.h>
#include <string>
#include <vector>
#include "../voiceguard/dsp.h"
#include "wav.h"

static void report(const std::string &name, const vg::Detector &d) {
  printf("%s,%.3f,%.2f,%.0f,%u,%.2f,%.2f\n", name.c_str(), d.timeDoseSec(), d.averagePitch(),
         d.cycleDose(), (unsigned)d.alertCount(), d.meanDb(), d.loudPct());
}

int main(int argc, char **argv) {
  bool session = argc > 1 && !strcmp(argv[1], "--session");
  int first = session ? 2 : 1;
  if (first >= argc) {
    fprintf(stderr, "usage: host_test [--session] file.wav ...\n");
    return 2;
  }

  static vg::Detector detector;
  std::vector<float> samples;
  printf("file,speaking_s,average_pitch_hz,cycle_dose,alert_count,mean_db,loud_pct\n");
  for (int i = first; i < argc; i++) {
    std::vector<float> clip;
    if (!readWav(argv[i], clip)) {
      fprintf(stderr, "cannot read %s (need 16-bit mono 4 kHz WAV)\n", argv[i]);
      return 1;
    }
    samples.insert(samples.end(), clip.begin(), clip.end());
    if (session && i + 1 < argc) continue;

    detector.reset();
    for (size_t s = 0; s + vg::FRAME_LEN <= samples.size(); s += vg::FRAME_LEN)
      detector.processFrame(&samples[s]);
    detector.finish();

    std::string path = argv[i];
    report(session ? "session" : path.substr(path.find_last_of("/\\") + 1), detector);
    samples.clear();
  }
  return 0;
}
