# Contact classifier

Start JACK at 48 kHz with the MAYA44 USB+. The microphone uses input 1 and the speaker uses output 1. Run these commands from the repository root in an environment with `jacktools` installed.

```bash
# Contact / no contact
pw-jack python -m contact_classifier

# No contact / tip / middle
pw-jack python -m contact_classifier.contact_location_classifier
```

The binary run is in `contact_classifier/runs/binary/finger_1_bench/`.
The location run is in `contact_classifier/runs/contact_locations/finger_1/`.
Git ignores both directories.

Use menu options 2–5 to record training trials, train, record separate test trials, and evaluate. Choose 6 for live predictions.
