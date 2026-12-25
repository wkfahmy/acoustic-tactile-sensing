# Disentangling Geometric Contact Information from Nuisance Variations in Acoustic Tactile Sensing

Bachelor’s thesis at the Robotics and Biology Laboratory, TU Berlin

## Research goal

This thesis investigates how a soft robotic finger can use sound to identify where and how it touches an object. The goal is to isolate acoustic features that reveal contact position and geometry while reducing their sensitivity to the robot’s configuration, motor vibrations and environmental noise.

A speaker inside the pneumatic finger plays a frequency sweep, and a microphone records the response. A useful feature would change when the finger moves from a flat surface to an edge, yet remain stable when the arm changes pose and the finger makes the same contact with the edge.

<p align="center">
  <img src="docs/images/active_acoustic_sensing.png" width="560" alt="Cutaway of the soft finger showing the microphone on the left and the speaker on the right"><br>
  <em>The microphone sits near the base of the finger and the speaker near the tip.</em>
</p>

## Planned experiments

The Franka Panda will hold the finger still during each measurement. The experiments will use three objects made of the same material and will control or record the force and angle of each contact.

<p align="center">
  <img src="docs/images/acoustic_finger_attached_to_franka_panda.png" width="420" alt="Franka Panda wrist with the blue pneumatic finger projecting from a white mount"><br>
  <em>The pneumatic finger mounted on the Franka Panda.</em>
</p>

| Task | What the classifier should distinguish |
| --- | --- |
| Contact detection | Contact or no contact |
| Contact position | Tip or middle of the finger |
| Contact geometry | Flat surface or edge |

Recordings with the speaker off will help identify frequencies affected by motor vibrations and background noise. The study will first test whether filtering out those frequencies or giving them less weight improves classification. It will then explore variational autoencoders and supervised contrastive learning. For each method, the study will measure how much classification accuracy changes across arm poses and noise conditions.

For the final demonstration, the robot will combine predictions at predefined positions into a coarse tactile map.

## Repository structure

| Directory | Contents |
| --- | --- |
| [contact_classifier/](contact_classifier/) | Contact detection and position classifiers, evaluation plots, tests and Panda recording scripts |
| [bench/](bench/) | Microphone, speaker and repeatability checks |
| [starter_kit/](starter_kit/) | Original scripts for recording (`A_record.py`), training (`B_train.py`) and live prediction (`C_sense.py`) |
| [3d_print/](3d_print/) | STEP assembly and STL files for the enclosure |
| [docs/images/](docs/images/) | Photos of the finger’s internal components and the Panda setup |
| [third_party/zita_tools/](third_party/zita_tools/) | Zita audio libraries and installer |

## Setup

Run these commands from the repository root on Ubuntu. The installer uses `sudo` to install system packages and build the Zita libraries.

```bash
(cd third_party/zita_tools && bash install.sh)
python -m pip install ./third_party/zita_tools/zita-jacktools
python -m pip install -r requirements.txt
```

## Recording and classification

Connect the microphone to input 1 and the speaker to output 1 on the MAYA44 USB+. Set JACK to 48 kHz, 2048 frames per period and 2 periods per buffer. The commands below use PipeWire. For native JACK, omit `pw-jack`.

```bash
pw-jack jack_lsp -A
PYTHONPATH=. pw-jack python bench/check_signal_chain.py
PYTHONPATH=. pw-jack python bench/check_repeatability.py
```

Check the port names in the `jack_lsp` output. If needed, pass `--capture-port` and `--playback-port` to both bench scripts. Keep gain and routing fixed and review the results in `bench_runs/` before recording training samples.

```bash
# Contact or no contact
pw-jack python -m contact_classifier

# No contact, tip or middle
pw-jack python -m contact_classifier.contact_location_classifier
```

The [classifier README](contact_classifier/README.md) lists the menu options and dataset paths under `contact_classifier/runs/`.

## Credits

The recording and training code builds on the [Acoustic Sensing Starter Kit](https://www.robotics.tu-berlin.de/menue/software_and_tutorials/acoustic_sensing_starter_kit) by Vincent Wall and Gabriel Zöller. Original code © 2020 Robotics and Biology Lab, TU Berlin. BSD license.

Related papers by Gabriel Zöller, Vincent Wall and Oliver Brock include [Acoustic Sensing for Soft Pneumatic Actuators](http://www.robotics.tu-berlin.de/fileadmin/fg170/Publikationen_pdf/Zoeller-18-IROS_acousticsensing.pdf) (IROS 2018) and [Active Acoustic Contact Sensing for Soft Pneumatic Actuators](http://www.robotics.tu-berlin.de/fileadmin/fg170/Publikationen_pdf/Zoeller-20-ICRA_activeacoustic.pdf) (ICRA 2020).
