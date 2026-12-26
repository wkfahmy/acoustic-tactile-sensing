"""Offline checks for paired robot and microphone recordings."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, PropertyMock, patch

import numpy as np
from scipy.io import wavfile

from ..record_panda import AUDIO, JackAudio, make_excitation, record_session


class PandaRecordingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.audio = JackAudio.__new__(JackAudio)
        self.audio.settings = AUDIO
        self.client = self.audio.jack = Mock(PROCESS=1)
        self.client.get_state.side_effect = [1, 0, 0] * 12
        self.client.get_position.side_effect = lambda: (0, len(self.audio.input))

        def fill_buffer(channel, buffer):
            buffer[::2] = 0.25
            buffer[1::2] = -0.25

        self.client.set_input_data.side_effect = fill_buffer
        self.robot = Mock()
        states = [SimpleNamespace(q=np.full((7, 1), angle),
                                  O_T_EE=SimpleNamespace(matrix=np.eye(4)))
                  for angle in [0] + [0, 0.02, 0] * 6]
        type(self.robot).state = PropertyMock(side_effect=states * 2)

    @patch("builtins.input", side_effect=["", "", "q"])
    def test_two_configurations(self, prompt):
        record_session(self.robot, self.audio, self.folder, 5)
        with (self.folder / "summary.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 12)
        outputs = self.client.set_output_data.call_args_list
        self.assertEqual(len(outputs), 12)
        sweep = make_excitation(AUDIO)
        for i, row in enumerate(rows):
            config = f"config_{i // 6 + 1:03d}"
            take = i % 6
            name = f"sweep_{take:02d}.wav" if take else "passive.wav"
            self.assertEqual((row["configuration"], row["wav"]), (config, name))
            path = self.folder / config / name
            self.assertTrue((path.parent / "configuration.json").exists())
            expected = sweep if take else np.zeros(240000)
            np.testing.assert_array_equal(outputs[i].args[1], expected)
            rate, audio = wavfile.read(path)
            self.assertEqual(rate, AUDIO.sample_rate)
            self.assertEqual(len(audio), 55200 if take else 240000)
            np.testing.assert_array_equal(audio[:2], [0.25, -0.25])
            data = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(data["max_joint_range_rad"], 0.02)
            self.assertEqual(len(data["samples"]), 3)

    @patch("builtins.input", return_value="")
    def test_interrupted_sweep_preserves_passive(self, prompt):
        self.client.get_state.side_effect = [1, 0, 0, KeyboardInterrupt]
        with self.assertRaises(KeyboardInterrupt):
            record_session(self.robot, self.audio, self.folder, 5)
        self.assertEqual(self.client.silence.call_count, 2)
        self.assertEqual(list(self.folder.rglob("*.wav")),
                         [self.folder / "config_001" / "passive.wav"])
