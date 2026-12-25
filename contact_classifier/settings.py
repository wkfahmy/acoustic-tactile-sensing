"""Acquisition defaults and dataset locations for the classifier workflows."""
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
PCM2902 = AudioSettings(
    capture_port="PCM2902 Audio Codec Analog Stereo:capture_FR",
    playback_port="PCM2902 Audio Codec Analog Stereo:playback_FL",
)
