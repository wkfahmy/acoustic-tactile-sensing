"""Run: python -B -m contact_classifier.three_class."""

from .__main__ import run
from .settings import MAYA44, RUNS


# Edit these settings for your experiment.
DATA_DIR = RUNS / "poc_three_class"
AUDIO = MAYA44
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
