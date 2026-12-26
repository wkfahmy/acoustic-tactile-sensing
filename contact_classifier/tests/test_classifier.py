"""Synthetic end-to-end checks; no physical audio device is opened."""

from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import pickle
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from .. import menu
from ..core import LABELS as BINARY_LABELS
from ..core import evaluate, load_dataset, load_model, train, write_wav
from ..menu import TRAIN_SAMPLES
from ..three_class import LABELS


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.settings, self.excitation = load_dataset(self.root)
        self.rng = np.random.default_rng(42)

    def sample(self, class_index):
        t = np.arange(len(self.excitation)) / self.settings.sample_rate
        frequency = (800, 3000, 9000)[class_index]
        audio = 0.1 * np.sin(2 * np.pi * frequency * t + self.rng.uniform(0, 6))
        audio += self.rng.normal(0, 0.002, len(t))
        return audio.astype(np.float32)

    def populate(self, split, labels, count):
        for index, label in enumerate(labels):
            for number in range(count):
                write_wav(self.root / split / label / f"{number}.wav",
                          self.sample(index), self.settings)

    def test_three_class_train_save_reload_and_evaluate(self):
        self.populate("train", LABELS, 4)
        self.populate("test", LABELS, 2)
        path, counts = train(self.root, LABELS)
        self.assertEqual(counts, Counter({label: 4 for label in LABELS}))
        model = load_model(path, self.settings, self.excitation, LABELS)
        self.assertEqual(model["labels"], LABELS)
        report, report_path = evaluate(self.root, path, LABELS)
        self.assertEqual(report["labels"], ["no_contact", "tip", "middle"])
        self.assertEqual(report["test_count"], 6)
        self.assertEqual(report["confusion_matrix"], [[2, 0, 0], [0, 2, 0], [0, 0, 2]])
        self.assertEqual(json.loads(report_path.read_text()), report)

    def test_existing_binary_model_without_labels_still_works(self):
        self.populate("train", BINARY_LABELS, 3)
        self.populate("test", BINARY_LABELS, 2)
        path, _ = train(self.root)
        model = load_model(path, self.settings, self.excitation)
        del model["labels"]  # Older saved models did not have this metadata.
        path.write_bytes(pickle.dumps(model))
        report, _ = evaluate(self.root, path)
        self.assertEqual(report["labels"], BINARY_LABELS)
        self.assertEqual(report["confusion_matrix"], [[2, 0], [0, 2]])

    def test_binary_model_rejected_by_three_class_evaluation_and_live(self):
        self.populate("train", BINARY_LABELS, 3)
        path, _ = train(self.root)
        with self.assertRaisesRegex(ValueError, "Model classes do not match"):
            evaluate(self.root, path, LABELS)
        with patch.object(menu, "JackAudio") as jack:
            with self.assertRaisesRegex(ValueError, "Model classes do not match"):
                menu.live(self.root, self.settings, self.excitation, path, False, LABELS)
            jack.assert_not_called()

    def test_training_requires_all_three_classes(self):
        self.populate("train", LABELS[:2], 3)
        with self.assertRaisesRegex(ValueError, "at least two recordings per class"):
            train(self.root, LABELS)

    def test_training_audio_cannot_be_reused_as_test_audio(self):
        self.populate("train", LABELS, 3)
        self.populate("test", LABELS, 2)
        path, _ = train(self.root, LABELS)
        shutil.copyfile(self.root / "train" / LABELS[0] / "0.wav",
                        self.root / "test" / LABELS[0] / "0.wav")
        with self.assertRaisesRegex(ValueError, "overlaps training audio"):
            evaluate(self.root, path, LABELS)

    def test_recording_collects_60_samples_and_appends_on_repeat(self):
        client = MagicMock()
        client.__enter__.return_value = client
        client.capture.side_effect = lambda _: self.sample(0)
        with patch.object(menu, "JackAudio", return_value=client), \
                patch("builtins.input", return_value=""), redirect_stdout(io.StringIO()):
            menu.record(self.root, self.settings, self.excitation,
                        "train", TRAIN_SAMPLES, LABELS)
            counts = Counter(path.parent.name for path in (self.root / "train").glob("*/*.wav"))
            self.assertEqual(counts, Counter({label: 20 for label in LABELS}))
            self.assertEqual(client.capture.call_count, 60)
            menu.record(self.root, self.settings, self.excitation, "train", 1, LABELS)
        counts = Counter(path.parent.name for path in (self.root / "train").glob("*/*.wav"))
        self.assertEqual(counts, Counter({label: 21 for label in LABELS}))

    def test_live_prediction_saves_three_class_result(self):
        self.populate("train", LABELS, 4)
        path, _ = train(self.root, LABELS)
        client = MagicMock()
        client.__enter__.return_value = client
        client.capture.return_value = self.sample(1)
        with patch.object(menu, "JackAudio", return_value=client), \
                patch.object(menu, "prompt", side_effect=[True, False]), \
                redirect_stdout(io.StringIO()):
            menu.live(self.root, self.settings, self.excitation, path, False, LABELS)
        results = list((self.root / "live").glob("*/*.json"))
        self.assertEqual(len(results), 1)
        self.assertEqual(json.loads(results[0].read_text())["prediction"], "tip")
        self.assertTrue(results[0].with_suffix(".wav").exists())


if __name__ == "__main__":
    unittest.main()
