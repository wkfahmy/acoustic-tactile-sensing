# Acoustic Tactile Sensing

This bachelor's thesis investigates whether a soft robotic finger can detect contact through sound. A speaker plays a frequency sweep and a microphone records the response. The experiment compares recordings taken with the finger touching an object and with the finger held clear of it.

The recording and training code builds on the work of Vincent Wall and Gabriel Zöller at TU Berlin's Robotics and Biology Lab. [Acoustic Sensing Starter Kit](https://www.robotics.tu-berlin.de/menue/software_and_tutorials/acoustic_sensing_starter_kit)

![Acoustic Sensing](img/active_acoustic_sensing.png "Acoustic Sensor embedded into a PneuFlex actuator")
Fig. 1: An acoustic sensor consisting of a microphone (left) and a speaker (right) embedded into a PneuFlex actuator

### Related publications:
* Gabriel Zöller, and Vincent Wall and Oliver Brock. [“Active Acoustic Contact Sensing for Soft Pneumatic Actuators.”](http://www.robotics.tu-berlin.de/fileadmin/fg170/Publikationen_pdf/Zoeller-20-ICRA_activeacoustic.pdf) IEEE International Conference on Robotics and Automation (ICRA). IEEE, 2020.
* Gabriel Zöller and Vincent Wall and Oliver Brock. ["Acoustic Sensing for Soft Pneumatic Actuators."](http://www.robotics.tu-berlin.de/fileadmin/fg170/Publikationen_pdf/Zoeller-18-IROS_acousticsensing.pdf) IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pp. 6986–6991, 2018.

### Notes

The starter kit uses `zita-jacktools` on Linux. Its authors tested it on Ubuntu 18.04 and Debian 10.
If you replace the audio library, the rest of the code should work on other systems with a current Python version.

### Prerequisites

1. Install `zita-jacktools`
    * From the repository root, run `(cd zita_tools && bash install.sh)`.
    * Install the Python package with `python -m pip install ./zita_tools/zita-jacktools`.
2. Install the Python dependencies.
    * `python -m pip install -r requirements.txt`
    * If you run into build errors and you're using conda, try one of these:
        * `conda install <package>`
        * `conda install -c conda-forge <package>`

### Bench checks before classifier validation

From this directory, start the audio interface at 48 kHz. Under PipeWire JACK, run
the commands below in order. With native JACK already running, omit `pw-jack`.

```bash
pw-jack jack_lsp -A
pw-jack .venv/bin/python check_signal_chain.py
pw-jack .venv/bin/python check_repeatability.py
```

Both scripts default to `system:capture_1` and `system:playback_1`. Check the
physical channels for the finger in the port listing. If needed, pass
`--capture-port 'actual microphone port' --playback-port 'actual speaker port'`
to both commands. Use the same routing and gain throughout. You can enter a short
setup note, such as “Finger 1, 3D-printed object.” Each script creates a fresh directory under `bench_runs/` and
saves its settings, excitation, individual WAVs, capture quality and final
`report.json`. Use `--output PATH` to change the parent directory.

1. **Check the signal chain.** The script records quiet, speech near the finger,
   then quiet again with playback silent. Listen to `speech.wav` to confirm the
   expected sound and verify the selected microphone. Leave the SPW2430 and
   Knowles speaker connected at the same volume. The script alternates silence
   and a sweep in software and compares three recording pairs. A pass covers
   microphone pickup and sweep response. The report records whether a separate
   physical mute control was performed. For setups with an independent speaker
   mute downstream of the interface, `--with-muted-control` adds a check for
   electrical feedthrough.
2. **Check repeatability.** For contact, touch the finger to the object. For
   no contact, keep them apart. Hold each state steady for 20 sweeps.
   Then follow the shuffled prompts, making a fresh touch for each contact trial. The script
   releases the audio connection and prompts you to restart the audio system,
   restore its settings, and repeat five placements per state. It records a
   speaker-off reference for each state in each block. For a short rehearsal,
   use `--trials 3 --restart-trials 2`. Use the default counts for your bench record.

Read the status and reasons in the terminal. **REVIEW** identifies what to inspect
before collecting classifier data. The signal check looks for speech at least
6 dB above both quiet recordings and uses the kit's sweep correlation and level
rise checks. Both scripts flag near-silent input, full-scale clipping and runs
of digital zeros lasting at least 10 ms. Also check JACK's xrun counter during
recording, since some dropouts leave no digital zeros in the WAV.

Open `repeatability.png` for example waveforms, spectra with trial variation,
and individual recording levels. The repeatability screen compares mean spectra
over frequency bands at least 6 dB above background in one or both contact
states in every block. Within each block, the contact/no-contact difference
should exceed the spread of repeated measurements in either state. After
restart, each state's mean should shift less than the contact difference.
**PASS** means this setup met these preliminary checks. Classifier performance
requires fresh, independently labeled trials.

### Running the scripts

Run these commands from the repository root so the scripts can find the recordings.

1. Open QjackCtl with `qjackctl`. Select your audio interface and set the sample rate to 48000 Hz, frames per period to 2048, and periods per buffer to 2. Press Play.
2. Run `python A_record.py`. The window shows the contact to record next. For example, when it shows `base`, touch the base of the finger. Click Record or press `r`. The speaker plays the sound while the microphone records it. Repeat for each sample.
3. Run `python B_train.py` to train the model on those recordings.
4. Run `python C_sense.py`. Touch and release the finger and watch which class the model predicts. To trigger each reading with Enter, set `CONTINUOUSLY = False` in the script.

### Contact
Vincent Wall
https://www.robotics.tu-berlin.de/menue/team/vincent_wall/

```
@author: Vincent Wall, Gabriel Zöller
@copyright 2020 Robotics and Biology Lab, TU Berlin
@licence: BSD Licence
```
