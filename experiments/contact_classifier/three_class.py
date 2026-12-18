"""Run: python -B -m experiments.contact_classifier.three_class."""

from pathlib import Path

from .__main__ import run
from .audio import AudioSettings


# Edit these settings for your experiment.
DATA_DIR = Path(__file__).resolve().parent / "runs" / "poc_three_class"
AUDIO = AudioSettings(
    capture_port="MAYA44 USB+ Analog Surround 4.0:capture_FL",   # Input 1.
    playback_port="MAYA44 USB+ Analog Surround 4.0:playback_FL",  # Output 1.
)
LABELS = ["no_contact", "tip_contact", "middle_contact"]
TRAIN_SAMPLES = 20  # Per class: 60 training samples total.
TEST_SAMPLES = 10   # Per class: 30 separate test samples total.
CONTINUOUS = False


def main():
    print("Three-class contact experiment")
    print("no_contact: nothing touching; tip_contact: contact at the tip; "
          "middle_contact: contact at the middle.")
    run(DATA_DIR, AUDIO, TRAIN_SAMPLES, TEST_SAMPLES, CONTINUOUS, LABELS)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped; saved recordings are retained.")
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        raise SystemExit(f"Error: {exc}") from None
