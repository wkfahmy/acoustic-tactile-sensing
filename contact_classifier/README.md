# Binary acoustic contact prototype

A simple contact/no-contact experiment using the starter kit's `JackSignal`
audio API. The starter kit stays unchanged; no robot is used.

## Setup and run

From the starter kit directory:

```bash
pw-jack .venv/bin/python -B -m contact_classifier
```

For **no contact, tip, or middle** predictions, start the contact location script
from the same directory:

```bash
pw-jack .venv/bin/python -B contact_location_classifier.py
```

Choose **2** to record 20 training trials per class in shuffled order. Follow each
prompt using the same object. Choose **3** to train. In a fresh session, choose
**4** to record 10 new trials per class, then **5** for overall accuracy and a
breakdown of which locations were confused. Choose **6** for live predictions.
This script saves its recordings, models, and reports under
`../contact_location_runs/finger_1/`. The binary command above opens its own dataset.

Recording requires the starter kit's native `jacktools`/zita dependencies.
Use a Python environment where `from jacktools.jacksignal import JackSignal`
works. If building dependencies, use a copy of the starter sources outside the
starter directory. Start JACK/QjackCtl at **48000 Hz**, selecting the physical
microphone and speaker interface.

The program displays this menu:

```text
1 Check speaker
2 Record training samples
3 Train model
4 Record test samples
5 Evaluate
6 Live predictions
q Quit
```

Follow the numbered steps. The dataset and excitation waveform are created
automatically on first use. To train with both tip and middle touches in a separate
dataset, launch with `--run tip_middle` and use options 2, 3, 4 and 5. Relaunch
without that flag to return to the original experiment. To evaluate an exact
saved model against the active run's test recordings, add `--model PATH_TO_PKL`.
`-B` prevents Python from creating `__pycache__` files.

## Settings

Edit the few settings at the top of `__main__.py`:

- `DATA_DIR`: default experiment (`../classifier_runs/finger_1_bench` from the starter kit).
- `TRAIN_SAMPLES`: new recordings per class (default 20).
- `TEST_SAMPLES`: separate test recordings per class (default 10).
- `CONTINUOUS`: set to `True` for repeated live predictions.
- `AUDIO`: acquisition settings, for example:

  ```python
  AUDIO = AudioSettings(gain=0.2, sound="sweep",
                        capture_port="system:capture_1",
                        playback_port="system:playback_1")
  ```

Each excitation lasts one second; recordings include a delay tail (default
0.15 seconds, adjustable with `AudioSettings(tail=0.3)`). Use a new `DATA_DIR`
when changing audio settings. Evaluation and live sensing use the newest model.

## Recording and results

To check microphone pickup independently of speaker playback, close other recording
applications, disconnect only the speaker (keep USB power connected), and run:

```bash
pw-jack python -B -m experiments.contact_classifier.check_microphone
```

The check uses the configured `AUDIO.capture_port` and creates no playback ports.
Follow three five-second prompts: quiet, speaking near the microphone/finger without
moving it, then quiet again. WAV files and levels are saved separately under
`runs/microphone_checks/`. Compare the speaking level with both quiet recordings
and listen for recognizable speech. This is a diagnostic, not an automatic hardware
pass/fail test; it does not alter training or test recordings.

Establish the displayed contact state and let handling noise settle before
pressing Enter. After capture, Enter saves, `r` retries, and `q` stops. Samples
are shuffled and appended to `train/contact/`, `train/no_contact/`, or the
corresponding `test/` folders. Release and reapply contact between trials.
Collect test recordings independently, preferably in a later session.

The speaker check saves three silent/excited capture pairs and compares their
levels and correlation with the excitation. Detection is a heuristic; weak or
filtered responses can be inconclusive, and electrical loopback can mimic a
working speaker. Inspect the saved recordings and physical routing.

Training uses log power in 24 frequency bands plus RMS level, standard scaling,
and regularized logistic regression. Evaluation reports accuracy and a confusion
matrix with **rows=true, columns=predicted**, ordered **no_contact, contact**.
Recordings, models, evaluation reports, and live predictions are saved under
`DATA_DIR`. Silent/clipped samples and exact training/test duplicates are rejected.
Only load trusted model pickles.

A small dataset gives preliminary results. Handling noise, ambient sound, and
correlated samples can inflate accuracy. Use fresh test recordings after tuning;
the final finger requires its own evaluation.

## Software checks

```bash
python -B -m unittest experiments.contact_classifier.test_prototype -v
```

Tests use synthetic audio and a fake JACK client. Physical speaker detection and
classification accuracy require real recordings.
