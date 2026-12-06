"""Hardware bring-up: live view of the sensor, or a 10 s signal comparison.

Put the board in STREAM mode (button; LED stays on).
    python analysis/bringup.py --port COM3
    python analysis/bringup.py --port COM3 --compare --name adxl335
    python analysis/bringup.py --port sim          # no hardware needed
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from analyze import MIN_RMS, PERIODICITY_THRESHOLD, autocorr_pitch, bandpass   # noqa: E402
from sensor import FS, SensorReader, to_audio   # noqa: E402

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#6b6a65"


def current_pitch(counts):
    """Pitch of the latest 30 ms frame, or None if it does not look voiced."""
    if len(counts) < 800:
        return None
    frame = bandpass(to_audio(counts[-800:]), FS)[-220:-100]   # away from the filter edge
    strength, f0 = autocorr_pitch(frame, FS)
    voiced = np.sqrt(np.mean(frame ** 2)) > MIN_RMS and strength >= PERIODICITY_THRESHOLD
    return f0 if voiced else None


def live_view(reader, snapshot=None, duration=None):
    """Window updating 5 times a second. snapshot/duration are for testing."""
    import matplotlib.pyplot as plt

    fig, (ax_raw, ax_rms, ax_spec) = plt.subplots(3, 1, figsize=(10, 8))
    raw_line, = ax_raw.plot([], [], lw=0.6, color=BLUE)
    ax_raw.set(xlim=(-2, 0), ylim=(0, 4095), ylabel="ADC counts", title="Raw signal, last 2 s")
    rms_line, = ax_rms.plot([], [], color=BLUE)
    ax_rms.axhline(MIN_RMS, color=GREY, ls="--", lw=1, label="minimum speech level")
    ax_rms.set(xlim=(-10, 0), ylabel="RMS (full scale = 1)", yscale="log", ylim=(1e-4, 1))
    ax_rms.legend(loc="upper left")
    spec_line, = ax_spec.plot([], [], lw=0.8, color=BLUE)
    marker = ax_spec.axvline(0, color=ORANGE, lw=2, visible=False)
    ax_spec.set(xlim=(0, 1000), ylim=(-100, 0), xlabel="Frequency (Hz)", ylabel="Level (dB)")
    status = fig.suptitle("")
    history = []                              # (time, rms)

    def update():
        counts = reader.buffer.latest(2 * FS)
        silent = reader.silent_for()
        rms = 0.0
        if len(counts):
            raw_line.set_data((np.arange(len(counts)) - len(counts)) / FS, counts)
            recent = to_audio(counts[-FS // 5:])             # last 200 ms
            rms = float(np.std(recent))
            now = time.time()
            history.append((now, max(rms, 1e-4)))
            del history[:-60]
            rms_line.set_data([t - now for t, _ in history], [v for _, v in history])
        pitch = current_pitch(counts)
        if len(counts) >= FS // 2:
            x = to_audio(counts[-FS // 2:])
            window = np.hanning(len(x))
            mag = np.abs(np.fft.rfft((x - x.mean()) * window)) * 2 / window.sum()
            spec_line.set_data(np.fft.rfftfreq(len(x), 1 / FS), 20 * np.log10(mag + 1e-9))
        marker.set_visible(pitch is not None)
        if pitch is not None:
            marker.set_xdata([pitch, pitch])
        ax_rms.set_title(f"RMS level: {rms:.4f} ({rms * 2048:.0f} counts)")
        ax_spec.set_title(f"Spectrum. Pitch: {f'{pitch:.0f} Hz' if pitch else 'none'}")
        text = (f"Dropped samples: {reader.dropped_samples} "
                f"(serial frames lost {reader.lost_frames}, on ESP32 {reader.device_dropped})")
        if silent > 1:
            text = "NO DATA: check the port and press the button for STREAM mode\n" + text
        if reader.simulated:
            text = "SIMULATED DATA\n" + text
        status.set_text(text)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    if snapshot:                              # test mode: run, save a picture, exit
        end = time.time() + (duration or 3)
        while time.time() < end:
            time.sleep(0.2)
            update()
        fig.savefig(snapshot, dpi=100)
        print(f"Snapshot saved to {snapshot}; dropped samples {reader.dropped_samples}")
        return

    timer = fig.canvas.new_timer(interval=200)
    timer.add_callback(lambda: (update(), fig.canvas.draw_idle()))
    timer.start()
    if duration:
        closer = fig.canvas.new_timer(interval=int(duration * 1000))
        closer.single_shot = True
        closer.add_callback(plt.close, fig)
        closer.start()
    plt.show()
    timer.stop()


def signal_report(counts):
    """Level and band measurements of a recording in ADC counts."""
    counts = np.asarray(counts, float)
    ac = counts - counts.mean()
    freqs, psd = welch(ac, FS, nperseg=2048)

    def band(low, high):
        """(RMS in counts, mean power per Hz) between two frequencies."""
        mask = (freqs >= low) & (freqs < high)
        step = freqs[1] - freqs[0]
        return np.sqrt(psd[mask].sum() * step), psd[mask].mean() + 1e-12

    voice, noise, motion = band(70, 500), band(1000, 2000), band(1, 70)
    return {
        "dc_offset": counts.mean(),
        "rms": ac.std(),
        "peak_to_peak": np.ptp(counts),
        "clipped_pct": 100 * np.mean((counts <= 0) | (counts >= 4095)),
        "voice_rms": voice[0],
        "noise_rms": noise[0],
        "motion_rms": motion[0],
        "voice_vs_noise_db": 10 * np.log10(voice[1] / noise[1]),
    }


def compare(reader, seconds, name):
    """Record and print the signal level and voice-band strength."""
    print("Waiting for data. Press the button for STREAM mode.")
    deadline = time.time() + 60
    while reader.silent_for() > 0.5:
        if time.time() > deadline:
            raise SystemExit("No data received.")
        time.sleep(0.1)

    print(f"Recording {seconds:.0f} s. Say the same sentence in the same way for each sensor.")
    start, dropped_before = reader.buffer.total, reader.dropped_samples
    n = int(seconds * FS)
    while reader.buffer.total < start + n:
        if reader.silent_for() > 3:
            raise SystemExit("The stream stopped during the recording.")
        time.sleep(0.1)
    counts = reader.buffer.get(start, n)

    r = signal_report(counts)
    print(f"\nSensor: {name}{'  (SIMULATED DATA)' if reader.simulated else ''}")
    print(f"  DC offset            {r['dc_offset']:8.0f} counts (about 2048 is centred)")
    print(f"  Signal level (RMS)   {r['rms']:8.1f} counts")
    print(f"  Peak to peak         {r['peak_to_peak']:8.0f} counts")
    print(f"  Clipped samples      {r['clipped_pct']:8.2f} %")
    print(f"  Voice band 70-500 Hz {r['voice_rms']:8.1f} counts RMS")
    print(f"  Noise band 1-2 kHz   {r['noise_rms']:8.1f} counts RMS")
    print(f"  Motion band 1-70 Hz  {r['motion_rms']:8.1f} counts RMS")
    print(f"  Voice vs noise       {r['voice_vs_noise_db']:8.1f} dB (per Hz; higher is better)")
    print(f"  Dropped samples      {reader.dropped_samples - dropped_before:8d}")
    print(f"  Speech detector needs more than {MIN_RMS * 2048:.0f} counts RMS in its band.")

    folder = ROOT / "recordings"
    folder.mkdir(exist_ok=True)
    path = folder / f"compare_{name}{'_sim' if reader.simulated else ''}.wav"
    sf.write(path, np.clip(to_audio(counts), -1, 1), FS, subtype="PCM_16")
    print(f"Recording saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="VoiceGuard hardware bring-up")
    parser.add_argument("--port", required=True, help="e.g. COM3, or sim")
    parser.add_argument("--compare", action="store_true", help="record and print band levels")
    parser.add_argument("--seconds", type=float, default=10, help="length for --compare")
    parser.add_argument("--name", default="sensor", help="sensor name for --compare")
    parser.add_argument("--snapshot", help="test mode: save one picture and exit")
    parser.add_argument("--duration", type=float, help="close the view after this many seconds")
    args = parser.parse_args()

    if args.snapshot:
        import matplotlib
        matplotlib.use("Agg")
    reader = SensorReader(args.port)
    try:
        if args.compare:
            compare(reader, args.seconds, "".join(c for c in args.name if c.isalnum() or c in "-_"))
        else:
            live_view(reader, args.snapshot, args.duration)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        reader.close()


if __name__ == "__main__":
    main()
