"""Record the configured JACK microphone without creating playback ports."""

import argparse
from contextlib import contextmanager
import time

import numpy as np

from .settings import BENCH_DATA, MAYA44, PCM2902, RUNS
from .core import audio_quality, unique_id, write_json, write_wav


DURATION = 5


def capture(client, sample_rate, duration=DURATION, on_poll=None):
    recording = np.zeros(round(duration * sample_rate), dtype=np.float32)
    client.set_input_data(0, recording)
    try:
        client.process()
        deadline = time.monotonic() + duration + 5
        while client.get_state() == client.PROCESS:
            if time.monotonic() > deadline:
                raise RuntimeError("Microphone recording timed out.")
            if on_poll is not None:
                on_poll()
            time.sleep(0.02)
        if client.get_state() < 0:
            raise RuntimeError("JACK stopped during recording.")
        if client.get_position()[1] < len(recording):
            raise RuntimeError("JACK did not finish recording.")
        if not np.all(np.isfinite(recording)):
            raise RuntimeError("Recording contains invalid samples.")
        return recording
    finally:
        if client.get_state() >= 0:
            client.silence()
            client.set_input_data(0, None)


@contextmanager
def microphone(settings):
    from jacktools.jacksignal import JackSignal

    client = JackSignal("microphone_check")
    try:
        if client.get_state() < 0:
            raise RuntimeError("Cannot create JACK client. Run through pw-jack.")
        _, rate, _ = client.get_jack_info()
        if rate != settings.sample_rate:
            raise RuntimeError(f"JACK is at {rate} Hz; expected {settings.sample_rate} Hz.")
        if client.create_input(0, "in_0") != 0:
            raise RuntimeError("Cannot create microphone input.")
        client.silence()
        result = client.connect_input(0, settings.capture_port)
        if result != 0:
            raise RuntimeError(f"Cannot connect microphone (code {result}).")

        yield client, rate
    finally:
        if client.get_state() >= 0:
            client.silence()
            client.disconn_input(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcm2902", action="store_true", help="check the PCM2902 binary setup")
    args = parser.parse_args()
    settings = PCM2902 if args.pcm2902 else MAYA44
    parent = RUNS if args.pcm2902 else BENCH_DATA.parent
    folder = parent / "microphone_checks" / unique_id()
    print(f"Microphone input: {settings.capture_port}")
    print("Disconnect only the speaker; leave the microphone and all USB power connected.")
    print("Close Ubuntu Sound Settings and other recording applications first.")
    print("This check creates no playback ports and plays no sound.")
    with microphone(settings) as (client, rate):
        measurements = {}
        for name, instruction in (
            ("quiet_before", "Keep quiet and hold the finger still"),
            ("speaking", "Speak continuously close to the microphone/finger, without moving it"),
            ("quiet_after", "Keep quiet and hold the finger still again"),
        ):
            answer = input(f"\n{instruction}. Enter=start {DURATION}s capture, q=quit: ")
            if answer.strip().lower() == "q":
                return
            print(f"Recording {DURATION} seconds...", flush=True)
            recording = capture(client, rate)
            quality = audio_quality(recording)
            # Remove DC for the level comparison so a fixed offset cannot mimic sound.
            centered = recording.astype(np.float64) - float(recording.mean())
            quality["ac_rms_dbfs"] = audio_quality(centered)["rms_dbfs"]
            measurements[name] = quality
            write_wav(folder / f"{name}.wav", recording, settings)
            write_json(folder / f"{name}.json", quality)
            print(f"AC RMS {quality['ac_rms_dbfs']:.1f} dBFS; "
                  f"peak {quality['peak']:.6f}; "
                  f"clipped {100 * quality['clipped_fraction']:.2f}%")
            print(f"Saved: {folder / (name + '.wav')}")

        for name in ("quiet_before", "quiet_after"):
            rise = measurements["speaking"]["ac_rms_dbfs"] - measurements[name]["ac_rms_dbfs"]
            print(f"Speaking minus {name}: {rise:+.1f} dB")
        write_json(folder / "report.json", {
            "capture_port": settings.capture_port,
            "sample_rate": rate,
            "duration_seconds": DURATION,
            "measurements": measurements,
        })
        print("A repeatable level rise plus audible speech in speaking.wav supports microphone pickup.")
        print("A flat result needs further diagnosis; it does not identify the faulty component.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped; completed recordings are retained.")
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from None
