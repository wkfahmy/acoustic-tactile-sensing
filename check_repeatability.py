"""Measure fixed-state variation, placement variation and drift after an audio restart."""
import hashlib
import random

import numpy as np
from scipy import signal

from bench_common import JackAudio, Run, count, parser, prompt, run_cli, speaker_evidence


STATES = ("no_contact", "contact")
BLOCKS = ("fixed", "reapplied", "restart")
EDGES = np.geomspace(200, 20000, 25)


def band_levels(samples, rate):
    freq, psd = signal.welch(samples, fs=rate, nperseg=2048)
    power = [psd[(freq >= lo) & (freq < hi)].mean() for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    return 10 * np.log10(np.maximum(power, 1e-20))


def placement(state):
    if state == "contact":
        return "Touch the finger to the object."
    return "Keep the finger and object apart."


def collect(run, audio, block, n, rows, backgrounds, examples, seen):
    states = list(STATES)
    random.shuffle(states)
    if block == "fixed":
        order = [state for state in states for _ in range(n)]
    else:
        order = list(STATES) * n
        random.shuffle(order)
    ambient = {}
    for trial, state in enumerate(order, 1):
        if block != "fixed" or state not in ambient:
            instruction = placement(state)
            if block != "fixed" and state == "contact" and trial > 1 and order[trial - 2] == "contact":
                instruction = "Lift the finger and touch the object again."
            hold = f"Hold still for {n} sweeps." if block == "fixed" else "Hold still."
            prompt(f"{block} {trial}/{len(order)} — {state}. {instruction} {hold}")
        if state not in ambient:
            # One passive reference for this block/state, with identical physical contact.
            name = f"{block}_{state}_speaker_off"
            ambient[state], _ = run.capture(audio, name, run.silence)
            backgrounds[block, state] = band_levels(ambient[state], run.settings.sample_rate)
        name = f"{block}_{trial:03}_{state}"
        samples, quality = run.capture(audio, name, run.sweep)
        digest = hashlib.sha256(samples.tobytes()).digest()
        if digest in seen:
            run.flags.append(name)
            print(f"  Check {name}: exact duplicate of {seen[digest]}")
        seen[digest] = name
        evidence = speaker_evidence(ambient[state], samples, run.sweep, run.settings)
        spectrum = band_levels(samples, run.settings.sample_rate)
        rows.append(dict(file=name + ".wav", block=block, state=state, trial=trial,
                         ac_dbfs=quality["ac_dbfs"], sweep_status=evidence["status"],
                         band_db=spectrum.tolist()))
        examples.setdefault((block, state), samples)
        print(f"  {name}: {quality['ac_dbfs']:.1f} dBFS, sweep {evidence['status']}", flush=True)


def summarize(rows, backgrounds):
    groups = {}
    for block in BLOCKS:
        groups[block] = {}
        for state in STATES:
            group = [r for r in rows if r["block"] == block and r["state"] == state]
            bands = np.array([r["band_db"] for r in group])
            levels = np.array([r["ac_dbfs"] for r in group])
            groups[block][state] = dict(n=len(group), mean_band_db=bands.mean(axis=0).tolist(),
                                        sd_band_db=bands.std(axis=0, ddof=1).tolist(),
                                        background_band_db=backgrounds[block, state].tolist(),
                                        mean_ac_dbfs=float(levels.mean()), sd_ac_db=float(levels.std(ddof=1)))
    # Compare on the same bands throughout. Require a measurable active response in
    # at least one state of every block to avoid apparent effects in the noise floor.
    usable = np.ones(len(EDGES) - 1, dtype=bool)
    for block in BLOCKS:
        usable &= np.any([np.array(groups[block][s]["mean_band_db"]) - backgrounds[block, s] >= 6
                          for s in STATES], axis=0)
    reasons = []
    weak = sum(r["sweep_status"] != "evidence_detected" for r in rows)
    if weak:
        reasons.append(f"{weak}/{len(rows)} sweeps lacked clean detection. Check their WAVs and passive references.")
    comparisons = {}
    drift = {}
    if not usable.any():
        reasons.append("No common band rose 6 dB above the passive reference in every block.")
    else:
        def rms_db(values):
            return float(np.sqrt(np.mean(np.square(np.asarray(values)[usable]))))

        for block, by_state in groups.items():
            gap = rms_db(np.subtract(by_state["contact"]["mean_band_db"], by_state["no_contact"]["mean_band_db"]))
            spread = {s: rms_db(by_state[s]["sd_band_db"]) for s in STATES}
            comparisons[block] = dict(contact_gap_db=gap, within_state_spread_db=spread)
            print(f"  {block}: contact difference {gap:.2f} dB, within-state spread "
                  f"{spread['no_contact']:.2f} / {spread['contact']:.2f} dB (no contact / contact)")
            if gap <= max(spread.values()):
                reasons.append(f"{block}: the contact difference did not exceed both within-state spreads.")
        for state in STATES:
            drift[state] = rms_db(np.subtract(groups["restart"][state]["mean_band_db"],
                                              groups["reapplied"][state]["mean_band_db"]))
            if drift[state] >= min(comparisons[b]["contact_gap_db"] for b in ("reapplied", "restart")):
                reasons.append(f"{state}: change after restart was as large as a contact difference or larger.")
        print(f"  Drift after restart: {drift['no_contact']:.2f} / {drift['contact']:.2f} dB (no contact / contact)")
    report = dict(groups=groups, band_edges_hz=EDGES.tolist(), usable_bands=usable.tolist(),
                  comparisons=comparisons, restart_drift_db=drift, trials=rows)
    return report, reasons


def plot_results(run, report, rows, examples):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(3, 3, sharex="row", sharey="row")
    centers = np.sqrt(EDGES[:-1] * EDGES[1:])
    for col, block in enumerate(BLOCKS):
        axes[0, col].set_title(block.capitalize())
        for state, color in zip(STATES, ("tab:blue", "tab:orange")):
            wave = examples[block, state]
            axes[0, col].plot(np.arange(len(wave)) / run.settings.sample_rate, wave,
                              alpha=0.65, lw=0.5, color=color, label=state.replace("_", " "))
            g = report["groups"][block][state]
            mean, sd = np.array(g["mean_band_db"]), np.array(g["sd_band_db"])
            axes[1, col].semilogx(centers, mean, color=color)
            axes[1, col].fill_between(centers, mean - sd, mean + sd, color=color, alpha=0.22)
            group = [r for r in rows if r["block"] == block and r["state"] == state]
            axes[2, col].plot([r["trial"] for r in group], [r["ac_dbfs"] for r in group], ".",
                              color=color)
        for ax, label in zip(axes[:, col], ("Time (s)", "Frequency (Hz)", "Acquisition order")):
            ax.set_xlabel(label)
            ax.grid(alpha=0.2)
    axes[0, 0].legend()
    axes[0, 0].set_ylabel("Example waveform (FS)")
    axes[1, 0].set_ylabel("Mean PSD ± 1 SD\n(dB re 1 FS²/Hz)")
    axes[2, 0].set_ylabel("Trial AC RMS (dBFS)")
    fig.savefig(run.folder / "repeatability.png", dpi=150)


def main():
    cli = parser(__doc__)
    cli.add_argument("--trials", type=count, default=20, help="trials per state in each initial block (default: 20)")
    cli.add_argument("--restart-trials", type=count, default=5, help="placements per state after restart (default: 5)")
    args = cli.parse_args()
    run = Run("repeatability", args)
    print("Use the same finger and object throughout.")
    rows, backgrounds, examples, seen = [], {}, {}, {}
    with JackAudio(run.settings) as audio:
        for block in ("fixed", "reapplied"):
            collect(run, audio, block, args.trials, rows, backgrounds, examples, seen)
    del audio
    prompt("Restart your JACK/PipeWire audio system now. Restore the same routing and gains, "
           "keep the bench setup in place, and wait until the ports are available.")
    with JackAudio(run.settings) as audio:
        collect(run, audio, "restart", args.restart_trials, rows, backgrounds, examples, seen)
    report, reasons = summarize(rows, backgrounds)
    plot_results(run, report, rows, examples)
    return run.finish(report, reasons)


if __name__ == "__main__":
    run_cli(main)
