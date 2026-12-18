"""Excitation and the same JackSignal playback/capture API as A_record/C_sense."""

from dataclasses import dataclass
import time

import numpy as np
from scipy import signal


@dataclass(frozen=True)
class AudioSettings:
    sample_rate: int = 48000
    duration: float = 1.0
    tail: float = 0.15
    gain: float = 0.2
    sound: str = "sweep"
    capture_port: str = "system:capture_1"
    playback_port: str = "system:playback_1"

    def __post_init__(self):
        if self.sample_rate != 48000 or self.duration != 1.0:
            raise ValueError("This prototype uses one-second excitation at 48000 Hz.")
        if not 0 <= self.tail <= 1 or not 0 < self.gain <= 1:
            raise ValueError("Tail must be 0–1 s and gain must be >0 and <=1.")
        if self.sound not in ("sweep", "white_noise"):
            raise ValueError("Sound must be sweep or white_noise.")


def make_excitation(settings):
    n = round(settings.sample_rate * settings.duration)
    t = np.arange(n) / settings.sample_rate
    if settings.sound == "sweep":
        # Same logarithmic 20 Hz–20 kHz sweep family as librosa.core.chirp.
        sound = signal.chirp(t, f0=20, f1=20000, t1=settings.duration,
                             method="logarithmic", phi=-90)
    else:
        sound = np.random.default_rng(42).uniform(-1, 1, n)
    # Short ramps avoid a sharp playback click becoming a classification cue.
    ramp = np.linspace(0, 1, round(settings.sample_rate * 0.005))
    sound[:len(ramp)] *= ramp
    sound[-len(ramp):] *= ramp[::-1]
    return np.concatenate([settings.gain * sound,
                           np.zeros(round(settings.sample_rate * settings.tail))]).astype(np.float32)


def audio_quality(audio):
    audio = np.asarray(audio, dtype=np.float64)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    return {
        "rms_dbfs": float(20 * np.log10(max(rms, 1e-12))),
        "peak": float(np.max(np.abs(audio))),
        "clipped_fraction": float(np.mean(np.abs(audio) >= 0.999)),
    }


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


class JackAudio:
    """One channel; no dependency on the starter scripts or robot libraries."""

    def __init__(self, settings):
        try:
            from jacktools.jacksignal import JackSignal
        except ImportError as exc:
            raise RuntimeError("jacktools is unavailable. Use the starter kit's JACK-enabled "
                               "Python environment; see README.md for setup.") from exc
        self.settings = settings
        self.jack = JackSignal("binary_contact")
        if self.jack.get_state() < 0:
            raise RuntimeError("Cannot create JACK client. Start JACK/QjackCtl first.")
        _, rate, _ = self.jack.get_jack_info()
        if rate != settings.sample_rate:
            self.close()
            raise ValueError(f"JACK is at {rate} Hz; configure it for {settings.sample_rate} Hz.")
        try:
            self._check(self.jack.create_output(0, "out_0"), "create output")
            self._check(self.jack.create_input(0, "in_0"), "create input")
            self.jack.silence()
            self._check(self.jack.connect_input(0, settings.capture_port),
                        f"connect microphone {settings.capture_port}")
            self._check(self.jack.connect_output(0, settings.playback_port),
                        f"connect speaker {settings.playback_port}")
        except Exception:
            self.close()
            raise

    @staticmethod
    def _check(result, operation):
        if result != 0:
            raise RuntimeError(f"JACK could not {operation} (code {result}). Check port routing.")

    def capture(self, excitation):
        self.output = np.ascontiguousarray(excitation, dtype=np.float32)
        self.input = np.zeros_like(self.output)
        self.jack.set_output_data(0, self.output)
        self.jack.set_input_data(0, self.input)
        self.jack.process()
        # JackSignal.wait has no timeout; poll the same states with a deadline.
        deadline = time.monotonic() + len(self.output) / self.settings.sample_rate + 5
        try:
            while self.jack.get_state() == self.jack.PROCESS:
                if time.monotonic() > deadline:
                    raise RuntimeError("JACK capture timed out.")
                time.sleep(0.02)
            if self.jack.get_state() < 0:
                raise RuntimeError("JACK failed during capture.")
            if self.jack.get_position()[1] < len(self.input):
                raise RuntimeError("JACK stopped before the recording was complete.")
            return self.input.copy()
        finally:
            self.jack.silence()

    def close(self):
        if self.jack.get_state() >= 0:
            self.jack.silence()
            self.jack.disconn_input(0)
            self.jack.disconn_output(0)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
