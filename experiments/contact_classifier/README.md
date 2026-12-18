# Acoustic contact prototypes

Contact/no-contact and three-class contact-location experiments using the starter
kit's `JackSignal` audio API. The classifiers work without a robot.

## Record the Panda configuration and finger microphone

From the repository root, with the Panda accessible through FCI, run

```bash
conda activate franky
pw-jack python -B -m experiments.contact_classifier.record_panda
```

The defaults are `--ip 192.168.100.11` and MAYA44 input 1 and output 1.
Check the speaker routing before recording. Use `pw-jack jack_lsp` to list
ports and override them with `--port` and `--playback-port`.

Position the arm separately, leave the finger free of contact and let handling
noise settle. Press Enter once and hold still until the configuration is
complete. The script sends no motion commands. Enter `q` at the prompt to quit.

Each session under `experiments/contact_classifier/runs/panda/` starts at
`config_001/`. Each new configuration folder contains

- `configuration.json` with the initial joint angles in radians, end-effector
  transform in the base frame (translation in metres) and audio settings.
- `passive.wav` with five seconds of microphone audio during silent output
  (adjustable with `--seconds`).
- `sweep_01.wav` through `sweep_05.wav` with the microphone response to the
  classifier's one-second sweep followed by 0.15 seconds of decay.
- A matching JSON for each mono 48 kHz WAV with joint readings and levels.

The session's `summary.csv` lists each take's mean joint angles, largest joint
range, clipping fraction and DC-removed RMS in dBFS.

Joint readings bracket the recording and are polled about every 20 ms plus
read time. Elapsed seconds use the host clock from just before the first
state read. They are approximate and have no sample-level audio synchronization.

## Three-class experiment: no contact, tip, middle

From `/home/waleed/franka_ws`, use the existing `franky` environment on this PC:

```bash
conda activate franky
pw-jack python -B -m experiments.contact_classifier.three_class
```

Settings are at the top of `three_class.py`. The classes, in confusion-matrix
order, are `no_contact`, `tip_contact`, and `middle_contact`. Each training pass
collects **60 new samples total (20 per class)** in shuffled order. A test pass
collects **30 separate samples (10 per class)**. Repeating a recording option
appends new samples; training uses all saved training recordings.

Use menu **1** to check the speaker, **2** to record training samples, **3** to
train, **4** to record test samples, **5** to evaluate, and **6** for live predictions.
For `tip_contact`, touch only the tip; for `middle_contact`, touch only the middle.
Release and reapply contact between trials and keep still during each capture.

The new dataset and models are saved in `runs/poc_three_class/`. Existing binary
recordings and models remain in their original folders. A model trained for the
other set of classes is rejected during evaluation and live prediction.

The script uses MAYA44 USB+ input 1 and output 1 on this PC:
`MAYA44 USB+ Analog Surround 4.0:capture_FL` and
`MAYA44 USB+ Analog Surround 4.0:playback_FL`, at 48000 Hz. Edit `AUDIO`
if your interface ports differ. Choose a new `DATA_DIR` if you change audio
settings after recording. Set `CONTINUOUS = True` for repeated live predictions.
To inspect available ports on another machine, run `pw-jack jack_lsp -A -p`.

### Export evaluation plots

After training and recording test samples, use the `franky` environment (with
Matplotlib installed) to evaluate the newest three-class model and export plots:

```bash
python -B -m experiments.contact_classifier.plot_evaluation
```

This uses saved recordings and requires no audio hardware. The output folder
`runs/poc_three_class/reports/plots_<model ID>/` contains a one-page PDF report,
300 dpi PNG plots, SVG plots, a metrics CSV, and a JSON summary with provenance.
The plots show the confusion matrix and precision, recall, and F1 score for each
class. Training counts are checked against the selected model's saved audio
hashes; exact training/test overlap is rejected. Running again replaces the
plots for that model with results on the current test set.

## Binary experiment: setup and run

From `/home/waleed/franka_ws`, using Python 3.10+:

```bash
python -m pip install -r experiments/contact_classifier/requirements.txt
python -B -m experiments.contact_classifier
```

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
automatically on first use. There is no separate setup command or argument parser.
`-B` prevents Python from creating `__pycache__` files.

## Settings

Edit the few settings at the top of `__main__.py`:

- `DATA_DIR`: recordings and models directory (default `runs/poc_mic_right`).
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
