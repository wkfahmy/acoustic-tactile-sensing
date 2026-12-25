"""Shared acquisition and reporting for the two standalone bench checks."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
from scipy.io import wavfile

from contact_classifier.audio import AudioSettings, JackAudio, make_excitation
from contact_classifier.core import audio_quality, speaker_evidence


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    defaults = AudioSettings()
    cli.add_argument("--capture-port", default=defaults.capture_port,
                     help="physical JACK microphone port (default: %(default)s)")
    cli.add_argument("--playback-port", default=defaults.playback_port,
                     help="physical JACK speaker port (default: %(default)s)")
    cli.add_argument("--gain", type=float, default=defaults.gain,
                     help="sweep amplitude, greater than 0 and at most 1 (default: %(default)s)")
    cli.add_argument("--output", type=Path, default=Path("bench_runs"),
                     help="parent directory for new timestamped runs (default: %(default)s)")
    cli.add_argument("--notes", help="optional short setup note")
    return cli


def count(value):
    n = int(value)
    if n < 2:
        raise argparse.ArgumentTypeError("use at least two trials")
    return n


def prompt(instruction):
    if input(f"{instruction}\nPress Enter when ready, or q to stop: ").strip().lower() == "q":
        raise KeyboardInterrupt


def write_json(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


class Run:
    def __init__(self, name, args):
        self.settings = AudioSettings(capture_port=args.capture_port, playback_port=args.playback_port,
                                      gain=args.gain)
        self.sweep = make_excitation(self.settings)
        self.silence = np.zeros_like(self.sweep)
        self.flags = []
        notes = args.notes if args.notes is not None else input("Setup note (optional): ")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.folder = args.output.expanduser().resolve() / f"{name}_{timestamp}"
        self.folder.mkdir(parents=True, exist_ok=False)
        print(f"Saving to {self.folder}\nMicrophone: {args.capture_port}\nSpeaker: {args.playback_port}", flush=True)
        options = {k: v for k, v in vars(args).items() if k not in ("notes", "output")}
        write_json(self.folder / "setup.json", {"check": name, "started_utc": timestamp,
                   "audio": asdict(self.settings), "options": options, "notes": notes})
        wavfile.write(self.folder / "excitation.wav", self.settings.sample_rate, self.sweep)

    def capture(self, audio, name, playback):
        time.sleep(0.35)  # allow previous sweep and keyboard/handling noise to settle
        samples = audio.capture(playback)
        if samples.shape != playback.shape or not np.isfinite(samples).all():
            raise ValueError(f"{name}: incomplete or non-finite capture")
        wavfile.write(self.folder / f"{name}.wav", self.settings.sample_rate, samples)
        quality = audio_quality(samples)
        centered = samples.astype(float) - samples.mean(dtype=float)
        quality["ac_dbfs"] = audio_quality(centered)["rms_dbfs"]
        # A long run of exact digital zeros can indicate a missing audio buffer.
        edges = np.flatnonzero(np.diff(samples == 0, prepend=False, append=False))
        longest = int(max(edges[1::2] - edges[::2], default=0))
        quality["longest_zero_ms"] = 1000 * longest / self.settings.sample_rate
        issues = []
        if quality["clipped_fraction"] > 0:
            issues.append("clipping")
        if quality["ac_dbfs"] <= -100:
            issues.append("near-silent or constant input")
        if quality["longest_zero_ms"] >= 10:
            issues.append("at least 10 ms of digital zeros")
        if issues:
            self.flags.append(name)
            print(f"  Check {name}: {', '.join(issues)}")
        write_json(self.folder / f"{name}.json", {"quality": quality, "issues": issues})
        return samples, quality

    def finish(self, report, reasons):
        if self.flags:
            reasons.append(f"Inspect flagged captures ({len(self.flags)}); see per-WAV quality files.")
        report.update(status="REVIEW" if reasons else "PASS", reasons=reasons,
                      flagged_captures=self.flags)
        write_json(self.folder / "report.json", report)
        print(f"\n{report['status']}  {self.folder / 'report.json'}")
        for reason in reasons:
            print(f"  - {reason}")
        return 2 if reasons else 0


def run_cli(main):
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Completed WAV files are retained.")
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Bench check stopped: {exc}") from None
