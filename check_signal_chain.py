"""Check microphone pickup, electrical feedthrough and active sweep response on the bench."""
import random

import numpy as np

from bench_common import JackAudio, Run, count, parser, prompt, run_cli, speaker_evidence


def main():
    cli = parser(__doc__)
    cli.add_argument("--pairs", type=count, default=3, help="off/on pairs per speaker condition (default: 3)")
    control = cli.add_mutually_exclusive_group()
    control.add_argument("--with-muted-control", action="store_true",
                         help="also test for electrical feedthrough using a separate physical speaker mute")
    control.add_argument("--skip-muted-control", action="store_false", dest="with_muted_control",
                         help="leave the speaker connected at normal volume (default)")
    cli.set_defaults(with_muted_control=False)
    args = cli.parse_args()
    run = Run("signal_chain", args)
    reasons = []
    levels = {}
    controls = {}
    with JackAudio(run.settings) as audio:
        if args.with_muted_control:
            prompt("Keep the microphone and interface powered. Physically mute only the speaker downstream "
                   "of the interface (e.g. at the amplifier). Leave JACK playback and mixer settings unchanged.")
        else:
            print("Leave the finger connected and keep the volume unchanged. The script controls playback.")
        silent_5s = np.zeros(5 * run.settings.sample_rate, dtype=np.float32)
        for name, instruction in [("quiet_before", "Keep quiet"), ("speech", "Speak near the still finger for five seconds"),
                                  ("quiet_after", "Keep quiet again")]:
            prompt(f"{instruction}. Keep hands and cables still")
            _, quality = run.capture(audio, name, silent_5s)
            levels[name] = quality["ac_dbfs"]
            print(f"  {name}: {levels[name]:.1f} dBFS (AC RMS)")
        rise = levels["speech"] - max(levels["quiet_before"], levels["quiet_after"])
        print(f"Speech above louder quiet recording: {rise:.1f} dB")
        if rise < 6:
            reasons.append("Speech rose less than 6 dB above quiet. Check input routing and microphone pickup.")

        conditions = [("enabled", "Keep the finger still at the same volume.")]
        if args.with_muted_control:
            conditions = [("muted", "Keep the physical speaker muted and the interface playing normally."),
                          ("enabled", "Enable the physical speaker at its normal setting. Keep the fixture still.")]
        for condition, instruction in conditions:
            prompt(f"{instruction} The script will record {args.pairs} silent/sweep pairs.")
            pairs = []
            for trial in range(1, args.pairs + 1):
                order = ["off", "on"]
                random.shuffle(order)
                captures = {}
                for state in order:
                    captures[state], _ = run.capture(audio, f"{condition}_{trial:02}_{state}",
                                                     run.sweep if state == "on" else run.silence)
                evidence = speaker_evidence(captures["off"], captures["on"], run.sweep, run.settings)
                pairs.append(dict(evidence, order=order))
                print(f"  {condition} {trial}: {evidence['status']}, {evidence['level_rise_db']:+.1f} dB, "
                      f"correlation {evidence['excited_correlation']:.3f}")
            controls[condition] = pairs
    if args.with_muted_control and any(p["status"] == "evidence_detected" for p in controls["muted"]):
        reasons.append("Sweep detected with the physical speaker muted. Check loopback, crosstalk and routing.")
    if any(p["status"] != "evidence_detected" for p in controls["enabled"]):
        reasons.append("Enabled sweep detection was inconsistent. Inspect speaker output, capture port, gain and saved WAVs.")
    if not args.with_muted_control:
        print("Electrical feedthrough: untested. The status covers microphone pickup and sweep response.")
    return run.finish({"microphone_ac_dbfs": levels, "speech_rise_db": rise, "pairs": controls,
                       "physical_mute_control_performed": args.with_muted_control}, reasons)


if __name__ == "__main__":
    run_cli(main)
