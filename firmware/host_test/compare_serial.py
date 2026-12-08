"""Check that device_bridge.py reads exactly what the firmware sends.

Usage:  python firmware/host_test/compare_serial.py

sendFrame() and printSummary() are copied out of voiceguard.ino, built for the PC
with dsp.cpp, and run on synthetic clips. Their output goes through the bridge's
parser. Needs the clips from generate_data.py and a C++ compiler (see
compare_firmware.py).
"""
import io
import json
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "analysis")]
import analyze                                                  # noqa: E402
import device_bridge as bridge                                  # noqa: E402
from compare_firmware import compile_program                    # noqa: E402

SKETCH = HERE.parent / "voiceguard" / "voiceguard.ino"
DATA = ROOT / "data" / "synthetic"

HARNESS = r"""
#include <stdarg.h>
#include <stdlib.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "wav.h"

static struct {
  void printf(const char *format, ...) {
    va_list args; va_start(args, format); vprintf(format, args); va_end(args);
  }
  void write(const uint8_t *bytes, size_t n) { fwrite(bytes, 1, n, stdout); }
} Serial;
static vg::Detector detector;
static uint32_t droppedSamples = 0;
static uint16_t streamSeq = 0;

@FUNCTIONS@

int main(int argc, char **argv) {
#ifdef _WIN32
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  std::vector<float> x;
  if (argc < 3 || !readWav(argv[2], x)) return 1;
  bool stream = argv[1][0] == 's';
  int frames = 0;
  for (size_t pos = 0; pos + vg::FRAME_LEN <= x.size(); pos += vg::FRAME_LEN) {
    uint16_t raw[vg::FRAME_LEN];
    float frame[vg::FRAME_LEN];
    for (int i = 0; i < vg::FRAME_LEN; i++) {
      float v = x[pos + i] * 2048.0f + 2048.5f;
      raw[i] = (uint16_t)(v < 0 ? 0 : v > 4095 ? 4095 : v);
      frame[i] = (raw[i] - 2048) / 2048.0f;
    }
    if (stream) { sendFrame(raw); continue; }
    detector.processFrame(frame);
    if (++frames % 100 == 0) printSummary();
  }
  if (!stream) printSummary();
  return 0;
}
"""


def function(source, name):
    """The text of `void name(...) {...}` in the sketch."""
    start = source.index(f"void {name}(")
    depth = 0
    for i in range(source.index("{", start), len(source)):
        depth += {"{": 1, "}": -1}.get(source[i], 0)
        if depth == 0:
            return source[start:i + 1]
    raise SystemExit(f"Cannot find the end of {name}")


def build(folder, loud_alert):
    source = SKETCH.read_text(encoding="utf-8")
    code = HARNESS.replace("@FUNCTIONS@", function(source, "sendFrame") + "\n\n"
                           + function(source, "printSummary"))
    cpp = folder / f"serial_{loud_alert}.cpp"
    cpp.write_text(f"#define LOUD_ALERT_ENABLED {loud_alert}\n" + code, encoding="utf-8")
    exe = folder / f"serial_{loud_alert}.exe"
    compile_program(exe, [cpp, HERE.parent / "voiceguard" / "dsp.cpp",
                          f"-I{HERE}", f"-I{HERE.parent / 'voiceguard'}"])
    return exe


def check(ok, what):
    print(("pass  " if ok else "FAIL  ") + what)
    if not ok:
        check.failed += 1


check.failed = 0


def parse(data, chunk=None):
    """Feed bytes to the bridge's parser, optionally in random small pieces."""
    parser, events, rng, pos = bridge.Parser(), [], np.random.default_rng(0), 0
    while pos < len(data):
        n = len(data) if chunk is None else int(rng.integers(1, chunk))
        events += parser.feed(data[pos:pos + n])
        pos += n
    return events


def main():
    clips = {name: DATA / name for name in ("speech_00_snr20.wav", "silence_00_snr20.wav")}
    if not all(p.exists() for p in clips.values()):
        clips = {p.name: p for p in [sorted(DATA.glob("speech_*_snr20.wav"))[0],
                                     sorted(DATA.glob("silence_*_snr20.wav"))[0]]}
    speech, silence = clips.values()

    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        normal, loud = build(folder, 0), build(folder, 1)
        run = lambda exe, mode, wav: subprocess.run(          # noqa: E731
            [str(exe), mode, str(wav)], capture_output=True, check=True).stdout
        stream = run(normal, "stream", speech)
        lines = run(normal, "run", speech)
        quiet = run(normal, "run", silence)
        loud_lines = run(loud, "run", speech)

        # The dashboard format, as analyze.py itself writes it
        reference = folder / "analyze_summary.json"
        x, fs = analyze.load_wav(speech)
        _, is_speech, pitch = analyze.analyze(x, fs)
        with redirect_stdout(io.StringIO()):
            analyze.write_summary(reference, [speech], len(x) / fs, is_speech, pitch,
                                  {"mean_db": 60.0, "loud_pct": 0.0, "loud_alert_count": None,
                                   "calibrated": False})
        wanted = list(json.loads(reference.read_text()))

    # STREAM frames
    frames = [value for kind, value in parse(stream, chunk=300) if kind == "frame"]
    counts = np.clip(np.floor(x.astype(np.float32) * 2048 + 2048.5), 0, 4095)
    check(len(frames) == len(x) // 120, f"every STREAM frame decoded ({len(frames)})")
    check([f[0] for f in frames] == list(range(len(frames))), "sequence numbers in order")
    check(np.array_equal(np.concatenate([f[2] for f in frames]), counts[:len(frames) * 120]),
          "samples identical to what the firmware sent")

    # RUN lines
    events = parse(lines, chunk=40)
    count = lines.count(b"\n")
    check(len(events) == count and all(k == "summary" for k, _ in events),
          f"every RUN line parsed ({len(events)} of {count})")
    last = events[-1][1]
    fake = bridge.FakeBoard("run", [str(speech)])
    fake.monitor.add(x)
    fake.monitor.analyse(final=True)
    simulated = json.loads(fake.summary_line())
    check(list(simulated) == list(last), "--fake sends the same fields in the same order")
    check([type(v) for v in simulated.values()] == [type(v) for v in last.values()],
          "--fake sends the same value types")
    silent = parse(quiet)[-1][1]
    check(silent["average_pitch_hz"] is None and silent["mean_db"] is None, "silence gives null")
    check(isinstance(parse(loud_lines)[-1][1]["loud_alert_count"], int), "loud alerts on: a number")

    # Switching modes: left-over binary bytes must not swallow the next line
    mixed = b"\x00boot\r\n" + stream + lines + stream[:1000] + lines
    events = parse(mixed, chunk=500)
    check(sum(k == "summary" for k, _ in events) == 2 * count,
          "no line lost after boot noise or a mode change")

    # What reaches the dashboard, from both modes
    for mode, items in (("RUN", parse(lines)), ("STREAM", parse(stream))):
        with redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as name:
            session = bridge.Session()
            for kind, value in items:
                session.frame(*value) if kind == "frame" else session.run_line(value)
            path = Path(name) / "session_summary.json"
            bridge.write_summary(session.data(final=True), "x", path)
            written = json.loads(path.read_text())
        check(sorted(written) == sorted(wanted), f"{mode}: same fields as analyze.py writes")
        if mode == "STREAM":
            expected = round(float(is_speech.sum() * analyze.FRAME_SEC), 2)
            check(abs(written["time_dose_s"] - expected) <= 0.15,
                  f"STREAM time dose {written['time_dose_s']} s, analyze.py {expected} s")

    print("All checks passed." if not check.failed else f"{check.failed} check(s) FAILED.")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
