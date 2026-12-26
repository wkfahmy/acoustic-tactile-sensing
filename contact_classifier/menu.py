"""Interactive recording, training and prediction for both contact experiments."""

import random
import time

import numpy as np

from .audio import JackAudio
from .core import (
    LABELS as BINARY_LABELS,
    audio_quality,
    evaluate,
    features,
    latest_model,
    load_dataset,
    load_model,
    safe_path,
    speaker_evidence,
    train,
    unique_id,
    write_json,
    write_wav,
)


TRAIN_SAMPLES = 20  # Per class
TEST_SAMPLES = 10
CONTINUOUS = False

MENU = """
1  Check the speaker
2  Record training samples
3  Train the classifier
4  Record test samples
5  Evaluate the model
6  Make live predictions
q  Quit
"""

PLACEMENT = {
    "no_contact": "Keep the finger clear of the object.",
    "contact": "Touch the object with the finger.",
    "tip": "Touch the object with the tip of the finger.",
    "middle": "Touch the object with the middle of the finger.",
}


def prompt(message):
    answer = input(f"{message} [Enter to continue, q to stop] ").strip().lower()
    return answer != "q"


def check_levels(audio):
    levels = audio_quality(audio)
    print(
        f"  RMS {levels['rms_dbfs']:.1f} dBFS, peak {levels['peak']:.4f}, "
        f"clipped {levels['clipped_fraction']:.2%}"
    )
    if levels["clipped_fraction"] > 0:
        print("Recording clipped. Lower the input gain and try again.")
        return False
    if not np.isfinite(levels["rms_dbfs"]) or levels["rms_dbfs"] <= -100:
        print("No usable signal. Check the microphone input and try again.")
        return False
    return True


def check_speaker(root, settings, excitation, trials=3):
    print("Keep the finger still and the room quiet.")
    if not prompt("Start the speaker check?"):
        return

    folder = root / "checks" / unique_id()
    signals = {"silence": np.zeros_like(excitation), "excited": excitation}
    results = []
    with JackAudio(settings) as audio:
        for trial in range(1, trials + 1):
            order = list(signals)
            random.shuffle(order)
            captures = {}
            for name in order:
                time.sleep(0.3)
                captures[name] = audio.capture(signals[name])
                write_wav(folder / f"{trial}_{name}.wav", captures[name], settings)

            result = speaker_evidence(captures["silence"], captures["excited"], excitation, settings)
            results.append(result)
            print(
                f"Trial {trial}: {result['status']}, level rise {result['level_rise_db']:.1f} dB, "
                f"correlation off/on {result['silence_correlation']:.3f}/"
                f"{result['excited_correlation']:.3f}, delay {result['delay_seconds']:.3f} s"
            )

    write_json(folder / "report.json", {"trials": results})
    detected = sum(result["status"] == "evidence_detected" for result in results)
    print(f"Detected the sweep in {detected} of {trials} trials.")
    print("Check the microphone routing to rule out electrical loopback.")
    print(f"Recordings and report: {folder}")


def record(root, settings, excitation, split, per_class, labels):
    session = unique_id()
    order = list(labels) * per_class
    random.shuffle(order)
    print(f"Recording {per_class} samples per class in {root / split}.")
    print("Release the finger between trials. Wait for handling noise to settle, then hold still.")
    if split == "test":
        print("Use fresh contacts for testing, ideally in a later session.")

    with JackAudio(settings) as audio:
        for index, label in enumerate(order, start=1):
            instruction = PLACEMENT.get(label, f"Set {label}")
            while True:
                if not prompt(f"{index}/{len(order)}: {instruction}"):
                    return
                captured = audio.capture(excitation)
                if not check_levels(captured):
                    continue

                answer = input("  [Enter to save, r to retry, q to stop] ").strip().lower()
                if answer == "q":
                    return
                if answer:
                    continue

                path = root / split / label / f"{session}_{index:03d}.wav"
                write_wav(path, captured, settings)
                print(f"  Saved {path.relative_to(root)}")
                break


def live(root, settings, excitation, path, continuous, labels):
    model = load_model(path, settings, excitation, labels)
    folder = root / "live" / unique_id()
    print(f"Using {path}. Saving live recordings in {folder}.")
    if continuous and not prompt("Start continuous prediction?"):
        return

    with JackAudio(settings) as audio:
        while continuous or prompt("Position the finger and hold it still."):
            captured = audio.capture(excitation)
            prediction = None
            if check_levels(captured):
                sample = features(captured, settings.sample_rate)
                prediction = str(model["classifier"].predict([sample])[0])
                print(f"  Prediction: {prediction}")

            wav = folder / f"{unique_id()}.wav"
            write_wav(wav, captured, settings)
            write_json(wav.with_suffix(".json"), {"prediction": prediction, "model": str(path)})
            if continuous:
                time.sleep(0.3)


def print_results(report):
    labels = report["labels"]
    matrix = report["confusion_matrix"]
    print("Confusion matrix (rows = actual, columns = predicted)")
    print(", ".join(labels))
    print(np.array(matrix))

    if labels == BINARY_LABELS:
        (clear, false_alarms), (missed, detected) = matrix
        print(f"No contact: {clear}/{clear + false_alarms} correct. False alarms: {false_alarms}.")
        print(f"Contact: {detected}/{detected + missed} correct. Missed touches: {missed}.")
    else:
        names = [label.replace("_", " ") for label in labels]
        for index, row in enumerate(matrix):
            print(f"{names[index].capitalize()}: {row[index]}/{sum(row)} correct")
            for column, count in enumerate(row):
                if column != index and count:
                    print(f"  Predicted as {names[column]}: {count}")

    print(f"Accuracy: {report['accuracy']:.1%} on {report['test_count']} unseen recordings")
    print(report["limitations"])


def run(root, settings, labels, model=None):
    """Open the menu without starting JACK until the user requests audio."""
    try:
        _run_menu(safe_path(root), settings, labels, model)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Completed recordings are saved.")
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        raise SystemExit(f"Error: {exc}") from None


def _run_menu(root, settings, labels, model):
    print(f"Recordings and models: {root}")
    print(f"Classes: {', '.join(labels)}")
    print(f"Training: {TRAIN_SAMPLES} per class ({TRAIN_SAMPLES * len(labels)} total)")
    print(f"Testing: {TEST_SAMPLES} per class ({TEST_SAMPLES * len(labels)} total)")
    if model is not None:
        print(f"Model for evaluation and live predictions: {model}")

    while True:
        print(MENU)
        choice = input("Choose: ").strip().lower()
        if choice == "q":
            return
        if choice not in ("1", "2", "3", "4", "5", "6"):
            print("Choose 1–6 or q.")
            continue

        # Check the selected audio settings against the run before each action.
        settings, excitation = load_dataset(root, settings)
        if choice == "1":
            check_speaker(root, settings, excitation)
        elif choice == "2":
            record(root, settings, excitation, "train", TRAIN_SAMPLES, labels)
        elif choice == "3":
            path, counts = train(root, labels)
            print(f"Training counts: {dict(counts)}")
            print(f"Saved model: {path}")
        elif choice == "4":
            record(root, settings, excitation, "test", TEST_SAMPLES, labels)
        elif choice == "5":
            report, path = evaluate(root, model or latest_model(root), labels)
            print_results(report)
            print(f"Report saved: {path}")
        elif choice == "6":
            live(root, settings, excitation, model or latest_model(root), CONTINUOUS, labels)
