"""Classify no contact, fingertip contact and contact at the middle of the finger."""

from . import menu
from .settings import LOCATION_DATA, MAYA44, run_options


LABELS = ["no_contact", "tip", "middle"]


def main():
    root, model = run_options(__doc__, LOCATION_DATA)
    menu.run(root, MAYA44, LABELS, model=model)


if __name__ == "__main__":
    main()
