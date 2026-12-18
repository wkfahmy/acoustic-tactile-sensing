import argparse
import csv
from dataclasses import asdict, replace
from itertools import count
from pathlib import Path
import time

import numpy as np

from .audio import JackAudio, make_excitation
from .core import audio_quality, unique_id, write_json, write_wav
from .three_class import AUDIO


DATA_DIR = Path(__file__).resolve().parent / "runs" / "panda"
SWEEP_COUNT = 5
JOINT_NAMES = [f"q{i}_rad" for i in range(1, 8)]


def record_session(robot, audio, session, passive_seconds):
    settings = audio.settings
    silence = np.zeros(round(passive_seconds * settings.sample_rate), dtype=np.float32)
    sweep = make_excitation(settings)

    for index in count(1):
        folder = session / f"config_{index:03d}"
        answer = input(f"Enter to record {folder.name}, q to quit: ").strip().lower()
        if answer == "q":
            return

        state = robot.state
        write_json(folder / "configuration.json", {
            "q_rad": joint_positions(state),
            "base_T_ee": np.asarray(state.O_T_EE.matrix).tolist(),
            "audio": asdict(settings),
        })

        record_take(robot, audio, folder / "passive.wav", silence)
        for repeat in range(1, SWEEP_COUNT + 1):
            time.sleep(1)
            record_take(robot, audio, folder / f"sweep_{repeat:02d}.wav", sweep)
        print(f"{folder.name} complete. Ready for the next pose.")


def joint_positions(state):
    angles = np.asarray(state.q, dtype=float).reshape(7)
    if not np.isfinite(angles).all():
        raise ValueError("Invalid joint positions.")
    return angles.tolist()


def record_take(robot, audio, wav, playback):
    """Sample the joints before, during and after microphone capture."""
    print(f"Recording {wav.name}...", flush=True)
    samples = []
    start = time.monotonic()

    def sample_joints():
        state = robot.state
        samples.append([time.monotonic() - start, *joint_positions(state)])
        return state

    initial = sample_joints()
    recording = audio.capture(playback, on_poll=sample_joints)
    sample_joints()
    if not np.isfinite(recording).all():
        raise ValueError("Invalid microphone samples.")

    write_wav(wav, recording, audio.settings)
    save_measurements(wav, audio.settings, recording, initial, samples)


def save_measurements(wav, settings, recording, initial, samples):
    joints = np.asarray(samples)[:, 1:]
    mean_angles = joints.mean(axis=0).tolist()
    joint_range = float(np.ptp(joints, axis=0).max())
    quality = audio_quality(recording)
    centered = recording.astype(float) - float(recording.mean())
    level = audio_quality(centered)["rms_dbfs"]

    metadata = {
        "configuration": wav.parent.name,
        "wav": wav.name,
        "ac_rms_dbfs": level,
        **quality,
        "max_joint_range_rad": joint_range,
        "capture_port": settings.capture_port,
        "sample_rate_hz": settings.sample_rate,
        "duration_s": len(recording) / settings.sample_rate,
        "initial_base_T_ee": np.asarray(initial.O_T_EE.matrix).tolist(),
        "mean_q_rad": mean_angles,
        "columns": ["elapsed_s", *JOINT_NAMES],
        "samples": samples,
    }
    write_json(wav.with_suffix(".json"), metadata)

    session = wav.parent.parent
    fields = ["configuration", "wav", "ac_rms_dbfs", "clipped_fraction", "max_joint_range_rad"]
    with (session / "summary.csv").open("a", newline="") as handle:
        writer = csv.writer(handle)
        if handle.tell() == 0:
            writer.writerow(fields + [f"mean_{name}" for name in JOINT_NAMES])
        writer.writerow([metadata[key] for key in fields] + mean_angles)

    print(f"  {level:.1f} dBFS | largest joint range {np.degrees(joint_range):.3f}°")
    if quality["clipped_fraction"] or level < -100:
        print("Check microphone routing and gain. Recording is clipped or nearly silent.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default="192.168.100.11")
    parser.add_argument("--port", default=AUDIO.capture_port)
    parser.add_argument("--playback-port", default=AUDIO.playback_port)
    parser.add_argument("--seconds", type=float, default=5, help="Passive recording duration")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 0.1:
        parser.error("--seconds must be finite and at least 0.1")

    from franky import Robot

    settings = replace(AUDIO, capture_port=args.port, playback_port=args.playback_port)
    session = DATA_DIR / unique_id()
    print(f"Panda {args.ip} | microphone {args.port} | speaker {args.playback_port}")
    print(f"Each configuration: {args.seconds:g} s passive, then {SWEEP_COUNT} speaker sweeps.")
    print("Keep the arm still and the finger free of contact until complete.")
    print(f"Session folder: {session}")
    with JackAudio(settings) as audio:
        record_session(Robot(args.ip), audio, session, args.seconds)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from None
