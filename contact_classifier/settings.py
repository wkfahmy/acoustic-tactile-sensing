"""Acquisition defaults and dataset locations for the classifier workflows."""
import argparse
from pathlib import Path

from .audio import AudioSettings


CLASSIFIER_DIR = Path(__file__).resolve().parent
LOCAL_RUNS = CLASSIFIER_DIR / "runs"
BENCH_DATA = LOCAL_RUNS / "binary" / "finger_1_bench"
LOCATION_DATA = LOCAL_RUNS / "contact_locations" / "finger_1"
# Continue using an existing experiments run tree when reopening an older checkout.
_previous_runs = CLASSIFIER_DIR.parent / "experiments" / "contact_classifier" / "runs"
RUNS = _previous_runs if _previous_runs.is_dir() else LOCAL_RUNS

MAYA44 = AudioSettings(
    capture_port="MAYA44 USB+ Analog Surround 4.0:capture_FL",
    playback_port="MAYA44 USB+ Analog Surround 4.0:playback_FL",
)


def run_options(description, default_dir):
    """Read the optional run folder and saved model for a classifier command."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run", metavar="NAME", help="use a different run folder")
    parser.add_argument("--model", type=Path, metavar="PATH", help="use a saved model")
    args = parser.parse_args()

    root = default_dir
    if args.run is not None:
        if args.run in ("", ".", "..") or Path(args.run).name != args.run:
            parser.error("--run must be a single folder name")
        root = default_dir.with_name(args.run)

    if args.model is not None:
        args.model = args.model.expanduser().resolve()
        if not args.model.is_file():
            parser.error(f"Model file does not exist: {args.model}")
    return root, args.model
