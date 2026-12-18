"""Classify no contact, fingertip contact and contact at the middle of the finger."""
from pathlib import Path

from contact_classifier.__main__ import run_cli


DATA_DIR = Path(__file__).resolve().parent.parent / "contact_location_runs" / "finger_1"
LABELS = ("no_contact", "tip", "middle")


if __name__ == "__main__":
    run_cli(data_dir=DATA_DIR, labels=LABELS, description=__doc__)
