"""Run from the workspace: python -B -m experiments.contact_classifier."""

from pathlib import Path
import random
import time

import numpy as np

from .audio import AudioSettings, JackAudio
from .core import (LABELS, audio_quality, evaluate, features,
                   load_dataset, load_model, safe_path, speaker_evidence, train,
                   unique_id, write_json, write_wav)


# Edit these settings for your experiment.
DATA_DIR = Path(__file__).resolve().parent / "runs" / "poc_mic_right"
AUDIO = AudioSettings(
    capture_port="PCM2902 Audio Codec Analog Stereo:capture_FR",
    playback_port="PCM2902 Audio Codec Analog Stereo:playback_FL",
)
TRAIN_SAMPLES = 20
TEST_SAMPLES = 10
CONTINUOUS = False


def prompt(message):
    answer = input(message + " [Enter=continue, q=quit] ").strip().lower()
    return answer != "q"


def quality_message(audio):
    quality = audio_quality(audio)
    print(f"  RMS {quality['rms_dbfs']:.1f} dBFS, peak {quality['peak']:.4f}, "
          f"clipped {100 * quality['clipped_fraction']:.2f}%")
    valid = quality["rms_dbfs"] > -100 and quality["clipped_fraction"] == 0
    if not valid:
        print("  Silent or clipped capture: check microphone routing/gain and retry.")
    return valid


def check_speaker(root, settings, excitation, trials):
    print("Keep the sensor still and the room quiet throughout the off/on comparison.")
    if not prompt("Ready to check speaker detection?"):
        return
    folder = root / "checks" / unique_id()
    results = []
    with JackAudio(settings) as audio:
        for trial in range(trials):
            captures = {}
            order = ["silence", "excited"]
            random.shuffle(order)
            for name in order:
                time.sleep(0.3)
                captures[name] = audio.capture(excitation if name == "excited" else np.zeros_like(excitation))
                write_wav(folder / f"{trial + 1}_{name}.wav", captures[name], settings)
            result = speaker_evidence(captures["silence"], captures["excited"], excitation, settings)
            results.append(result)
            print(f"Trial {trial + 1}: {result['status']}; "
                  f"level rise {result['level_rise_db']:.1f} dB; "
                  f"correlation off/on {result['silence_correlation']:.3f}/"
                  f"{result['excited_correlation']:.3f}; delay {result['delay_seconds']:.3f} s")
    detected = sum(r["status"] == "evidence_detected" for r in results)
    write_json(folder / "report.json", {"trials": results})
    print(f"Excitation detected in {detected}/{trials} trials. This is a heuristic check; "
          "confirm physical microphone routing to rule out electrical loopback.")
    print(f"Evidence saved to {folder}")


def record(root, settings, excitation, split, per_class, labels=LABELS):
    session = unique_id()
    order = list(labels) * per_class
    random.shuffle(order)
    print(f"Recording {per_class} NEW samples per class into {split}; manual labels.")
    print("Establish the requested state, release/reapply contact between trials, then wait "
          "for handling noise to settle before pressing Enter. Keep still during capture.")
    if split == "test":
        print("These recordings are held out. Collect after training, ideally in a later session.")
    with JackAudio(settings) as audio:
        for index, label in enumerate(order, 1):
            while True:
                if not prompt(f"{index}/{len(order)}: set {label}"):
                    return
                captured = audio.capture(excitation)
                if not quality_message(captured):
                    continue
                answer = input("  Enter=save, r=retry, q=quit: ").strip().lower()
                if answer == "q":
                    return
                if answer != "":
                    continue
                path = root / split / label / f"{session}_{index:03d}.wav"
                write_wav(path, captured, settings)
                print(f"  Saved {path.relative_to(root)}")
                break


def latest_model(root):
    paths = list((root / "models").glob("*.pkl"))
    if not paths:
        raise ValueError("No saved model; run train first.")
    return max(paths, key=lambda p: p.stat().st_mtime_ns)


def live(root, settings, excitation, path, continuous, labels=LABELS):
    model = load_model(path, settings, excitation, labels)
    clf = model["classifier"]
    session = unique_id()
    print(f"Using {path}. Live recordings will be saved under live/{session}.")
    if continuous and not prompt("Ready for repeated excitation and prediction?"):
        return
    with JackAudio(settings) as audio:
        while True:
            if not continuous and not prompt("Set the contact state, then sense"):
                return
            captured = audio.capture(excitation)
            prediction = None
            if quality_message(captured):
                prediction = str(clf.predict([features(captured, settings.sample_rate)])[0])
                print(f"  {prediction}")
            path_wav = root / "live" / session / (unique_id() + ".wav")
            write_wav(path_wav, captured, settings)
            write_json(path_wav.with_suffix(".json"), {"prediction": prediction, "model": str(path)})
            if continuous:
                time.sleep(0.3)


def run(data_dir, audio_settings, train_samples, test_samples, continuous, labels=LABELS):
    root = safe_path(data_dir)
    print(f"Classes: {', '.join(labels)}")
    print(f"Training: {train_samples} per class ({train_samples * len(labels)} total); "
          f"test: {test_samples} per class ({test_samples * len(labels)} total).")
    print(f"Recordings and models: {root}")
    while True:
        print("\n1 Check speaker\n2 Record training samples\n3 Train model"
              "\n4 Record test samples\n5 Evaluate\n6 Live predictions\nq Quit")
        choice = input("Choose: ").strip().lower()
        if choice == "q":
            return
        if choice not in ("1", "2", "3", "4", "5", "6"):
            print("Choose 1–6 or q.")
            continue
        settings, excitation = load_dataset(root, audio_settings)
        if choice == "1":
            check_speaker(root, settings, excitation, trials=3)
        elif choice == "2":
            record(root, settings, excitation, "train", train_samples, labels)
        elif choice == "3":
            path, counts = train(root, labels)
            print(f"Training counts: {dict(counts)}\nSaved model: {path}")
        elif choice == "4":
            record(root, settings, excitation, "test", test_samples, labels)
        elif choice == "5":
            report, path = evaluate(root, latest_model(root), labels)
            print("Confusion matrix: rows=true, columns=predicted; order="
                  + ", ".join(report["labels"]))
            print(np.array(report["confusion_matrix"]))
            print(f"Accuracy: {report['accuracy']:.1%} on {report['test_count']} unseen recordings")
            print(report["limitations"])
            print(f"Report saved: {path}")
        elif choice == "6":
            live(root, settings, excitation, latest_model(root), continuous, labels)


def main():
    run(DATA_DIR, AUDIO, TRAIN_SAMPLES, TEST_SAMPLES, CONTINUOUS)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped; saved recordings are retained.")
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        raise SystemExit(f"Error: {exc}") from None
