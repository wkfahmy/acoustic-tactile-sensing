"""Detect whether the finger is touching an object."""

from . import menu
from .core import LABELS
from .settings import BENCH_DATA, MAYA44, run_options


def main():
    root, model = run_options(__doc__, BENCH_DATA)
    menu.run(root, MAYA44, LABELS, model=model)


if __name__ == "__main__":
    main()
