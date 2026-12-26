"""Persistent datasets, shared features, speaker diagnostics, and classifier."""

from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from scipy import signal
from scipy.io import wavfile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .audio import AudioSettings, make_excitation


LABELS = ["no_contact", "contact"]  # Class order for binary predictions.
BAND_EDGES = np.geomspace(200, 20000, 25)
STARTER = Path(__file__).resolve().parents[2] / "acoustic_sensing_starter_kit"


def safe_path(path):
    path = Path(path).expanduser().resolve()
    if path == STARTER or STARTER in path.parents:
        raise ValueError("Output paths must be outside acoustic_sensing_starter_kit.")
    return path


def unique_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")


def write_json(path, value):
    path = safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def audio_hash(audio):
    return hashlib.sha256(np.asarray(audio, dtype="<f4").tobytes()).hexdigest()


def write_wav(path, audio, settings):
    path = safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        wavfile.write(handle, settings.sample_rate, np.asarray(audio, dtype=np.float32))


def read_wav(path, settings):
    rate, audio = wavfile.read(path)
    expected = round(settings.sample_rate * (settings.duration + settings.tail))
    if rate != settings.sample_rate or audio.ndim != 1 or len(audio) != expected:
        raise ValueError(f"{path}: expected mono {expected} samples at {settings.sample_rate} Hz.")
    if audio.dtype.kind != "f":
        raise ValueError(f"{path}: expected a floating-point WAV recorded by this prototype.")
    audio = audio.astype(np.float32)
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"{path}: audio contains NaN or infinity.")
    return audio


def load_dataset(root, settings=None):
    """Load saved audio settings and excitation, creating them on the first use."""
    root = safe_path(root)
    if not (root / "config.json").exists():
        if root.exists() and any(root.iterdir()):
            raise ValueError("Dataset folder has files but no config.json. Choose a new DATA_DIR.")
        settings = settings or AudioSettings()
        excitation = make_excitation(settings)
        write_wav(root / "excitation.wav", excitation, settings)
        write_json(root / "config.json", {"audio": asdict(settings),
                                         "excitation_sha256": audio_hash(excitation)})
        return settings, excitation
    config = json.loads((root / "config.json").read_text())
    if settings is not None and config["audio"] != asdict(settings):
        raise ValueError("Audio settings differ from saved recordings. Choose a new DATA_DIR.")
    settings = AudioSettings(**config["audio"])
    excitation = read_wav(root / "excitation.wav", settings)
    if audio_hash(excitation) != config["excitation_sha256"]:
        raise ValueError("Saved excitation has changed. Create a new dataset for new settings.")
    return settings, excitation


def audio_quality(audio):
    audio = np.asarray(audio, dtype=np.float64)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    return {
        "rms_dbfs": float(20 * np.log10(max(rms, 1e-12))),
        "peak": float(np.max(np.abs(audio))),
        "clipped_fraction": float(np.mean(np.abs(audio) >= 0.999)),
    }


def features(audio, sample_rate):
    """Log power in 24 bands, plus RMS level; shared by train/test/live."""
    frequencies, psd = signal.welch(audio, fs=sample_rate, nperseg=2048)
    bands = []
    for low, high in zip(BAND_EDGES[:-1], BAND_EDGES[1:]):
        power = np.mean(psd[(frequencies >= low) & (frequencies < high)])
        bands.append(10 * np.log10(max(float(power), 1e-20)))
    return np.array(bands + [audio_quality(audio)["rms_dbfs"]])


def speaker_evidence(silent, excited, excitation, settings):
    """Indicative matched-filter evidence, allowing delay up to the saved tail."""
    reference = excitation[:round(settings.sample_rate * settings.duration)].astype(np.float64)
    reference -= reference.mean()

    def correlation(audio):
        audio = audio.astype(np.float64)
        audio -= audio.mean()
        scores = signal.correlate(audio, reference, mode="valid", method="fft")
        energies = signal.convolve(audio ** 2, np.ones(len(reference)),
                                   mode="valid", method="fft")
        denominator = np.sqrt(np.maximum(energies, 0) * np.sum(reference ** 2))
        scores = np.abs(scores) / np.maximum(denominator, 1e-20)
        index = int(np.argmax(scores))
        return float(np.clip(scores[index], 0, 1)), index / settings.sample_rate

    off_corr, _ = correlation(silent)
    on_corr, lag = correlation(excited)
    off_quality = audio_quality(silent)
    on_quality = audio_quality(excited)
    rise = on_quality["rms_dbfs"] - off_quality["rms_dbfs"]
    # Heuristic, deliberately requires both level rise and reference similarity.
    detected = rise >= 3 and on_corr >= 0.05 and on_corr >= 2 * max(off_corr, 0.005)
    clipped = off_quality["clipped_fraction"] > 0 or on_quality["clipped_fraction"] > 0
    status = "evidence_detected" if detected else "inconclusive"
    return {
        "silence": off_quality,
        "excited": on_quality,
        "level_rise_db": rise,
        "silence_correlation": off_corr,
        "excited_correlation": on_corr,
        "delay_seconds": lag,
        "status": "clipped" if clipped else status,
    }


def load_split(root, split, settings, labels=LABELS):
    records = []
    for label in labels:
        for path in sorted((root / split / label).glob("*.wav")):
            audio = read_wav(path, settings)
            quality = audio_quality(audio)
            if quality["rms_dbfs"] <= -100 or quality["clipped_fraction"] > 0:
                raise ValueError(f"{path}: silent or clipped audio; recollect this sample.")
            records.append({
                "path": str(path.relative_to(root)),
                "label": label,
                "sha256": audio_hash(audio),
                "features": features(audio, settings.sample_rate),
            })
    counts = Counter(record["label"] for record in records)
    if any(counts[label] < 2 for label in labels):
        raise ValueError(f"Need at least two recordings per class in {split}; found {dict(counts)}.")
    hashes = [record["sha256"] for record in records]
    if len(set(hashes)) != len(hashes):
        raise ValueError(f"Duplicate audio in {split}; use independently recorded samples.")
    return records


def train(root, labels=LABELS):
    """Fit on training recordings only and save the model for this acquisition setup."""
    root = safe_path(root)
    settings, excitation = load_dataset(root)
    records = load_split(root, "train", settings, labels)
    x_train = [record["features"] for record in records]
    y_train = [record["label"] for record in records]
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000),
    )
    classifier.fit(x_train, y_train)
    model = {
        "classifier": classifier,
        "labels": list(labels),
        "audio": asdict(settings),
        "excitation_sha256": audio_hash(excitation),
        "training_hashes": [record["sha256"] for record in records],
    }
    path = safe_path(root / "models" / (unique_id() + ".pkl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return path, Counter(y_train)


def latest_model(root):
    paths = list((root / "models").glob("*.pkl"))
    if not paths:
        raise ValueError(f"No saved model in {root}. Train the classifier first.")
    return max(paths, key=lambda path: path.stat().st_mtime_ns)


def load_model(path, settings, excitation, labels=LABELS):
    # Pickle must only be loaded from experiments you trust.
    with Path(path).open("rb") as handle:
        model = pickle.load(handle)
    if model["audio"] != asdict(settings) or model["excitation_sha256"] != audio_hash(excitation):
        raise ValueError("Model and dataset acquisition settings/excitation do not match.")
    if set(model["classifier"].classes_) != set(labels):
        raise ValueError(f"Model classes do not match {list(labels)}. "
                         "Choose the correct DATA_DIR or train a new model.")
    return model


def evaluate(root, model_path, labels=LABELS):
    """Evaluate the saved model on separately recorded test samples."""
    root = safe_path(root)
    settings, excitation = load_dataset(root)
    model = load_model(model_path, settings, excitation, labels)
    records = load_split(root, "test", settings, labels)
    training_hashes = set(model["training_hashes"])
    if any(record["sha256"] in training_hashes for record in records):
        raise ValueError("Test audio overlaps training audio. Record a separate unseen test set.")
    truth = [record["label"] for record in records]
    predicted = model["classifier"].predict([record["features"] for record in records])
    report = {
        "model": str(Path(model_path).resolve()),
        "labels": list(labels),
        "matrix_convention": "rows=true, columns=predicted",
        "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist(),
        "accuracy": float(accuracy_score(truth, predicted)),
        "test_count": len(records),
        "predictions": [
            {"path": record["path"], "true": record["label"], "predicted": str(prediction)}
            for record, prediction in zip(records, predicted)
        ],
        "limitations": "Small dataset; same-session samples may be correlated. Use fresh "
                       "test recordings after tuning or changing the sensor.",
    }
    path = root / "reports" / ("evaluation_" + unique_id() + ".json")
    write_json(path, report)
    return report, path
