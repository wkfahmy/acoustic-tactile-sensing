"""Classify no contact, fingertip contact and contact at the middle of the finger."""
from contact_classifier.__main__ import run_cli
from contact_classifier.settings import LOCATION_DATA


DATA_DIR = LOCATION_DATA
LABELS = ("no_contact", "tip", "middle")


if __name__ == "__main__":
    run_cli(data_dir=DATA_DIR, labels=LABELS, description=__doc__)
