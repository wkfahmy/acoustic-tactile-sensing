"""Export three-class results as PDF, PNG and SVG plots."""

from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("MPLCONFIGDIR", "/tmp/franka_classifier_matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.metrics import classification_report

from .core import evaluate, latest_model, load_dataset, load_model, load_split
from .settings import LOCATION_DATA, run_options
from .three_class import LABELS


NAMES = {
    "no_contact": "No contact",
    "tip": "Tip contact",
    "middle": "Middle contact",
}
COLORS = ("#25496D", "#14837B", "#B36B24")


def session_id(relative_path):
    return Path(relative_path).stem.rsplit("_", 1)[0]


def plot_confusion(ax, matrix, labels):
    percentages = 100 * matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
    names = [NAMES[label].replace(" ", "\n", 1) for label in labels]
    ax.set_xticks(range(len(labels)), names, fontsize=11)
    ax.set_yticks(range(len(labels)), [NAMES[label] for label in labels], fontsize=11)
    ax.set_xlabel("Predicted class", labelpad=10)
    ax.set_ylabel("True class", labelpad=10)
    ax.set_title("Confusion matrix", loc="left", pad=15, fontweight="bold")
    for row in range(len(labels)):
        for column in range(len(labels)):
            ax.text(column, row, f"{matrix[row, column]}\n({percentages[row, column]:.0f}%)",
                    ha="center", va="center", fontsize=13,
                    color="white" if percentages[row, column] >= 55 else "#173451")
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_metrics(ax, metrics, labels):
    positions = np.arange(len(labels))
    width = 0.24
    for index, (key, name, color) in enumerate(zip(
            ("precision", "recall", "f1-score"), ("Precision", "Recall", "F1 score"), COLORS)):
        values = [100 * metrics[label][key] for label in labels]
        bars = ax.bar(positions + (index - 1) * width, values, width,
                      label=name, color=color, zorder=3)
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=4, fontsize=9)
    ax.set_xticks(positions, [f"{NAMES[label]}\n(n = {int(metrics[label]['support'])})"
                             for label in labels], fontsize=11)
    ax.set_ylim(0, 115)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_ylabel("Score")
    ax.set_title("Performance by class", loc="left", pad=15, fontweight="bold")
    ax.grid(axis="y", color="#E0E5EA", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#BAC5CF")
    ax.tick_params(axis="x", length=0, pad=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3,
              frameon=False, fontsize=10)


def save_figure(fig, output, stem, formats):
    for extension in formats:
        fig.savefig(output / f"{stem}.{extension}", dpi=300, facecolor="white",
                    bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main():
    root, selected_model = run_options(__doc__, LOCATION_DATA)
    labels = LABELS
    model_path = selected_model or latest_model(root)
    settings, excitation = load_dataset(root)
    model = load_model(model_path, settings, excitation, labels)
    training_hashes = set(model["training_hashes"])
    training = [r for r in load_split(root, "train", settings, labels)
                if r["sha256"] in training_hashes]
    if {r["sha256"] for r in training} != training_hashes:
        raise ValueError("Some model training recordings are missing; training counts cannot be verified.")
    # This also checks audio quality and rejects exact training/test overlap.
    evaluation, evaluation_path = evaluate(root, model_path, labels)
    truth = [r["true"] for r in evaluation["predictions"]]
    predicted = [r["predicted"] for r in evaluation["predictions"]]
    metrics = classification_report(truth, predicted, labels=labels,
                                    output_dict=True, zero_division=0)
    matrix = np.asarray(evaluation["confusion_matrix"])
    training_counts = Counter(r["label"] for r in training)
    train_sessions = sorted({session_id(r["path"]) for r in training})
    test_sessions = sorted({session_id(r["path"]) for r in evaluation["predictions"]})
    try:
        timestamp = datetime.strptime(model_path.stem, "%Y%m%dT%H%M%S_%f")
    except ValueError:
        trained_at = None
    else:
        trained_at = timestamp.replace(tzinfo=timezone.utc).astimezone(ZoneInfo("Europe/Berlin"))
    train_days = {s[:8] for s in train_sessions}
    test_days = {s[:8] for s in test_sessions}
    session_note = ("All training and test recordings are from the same day."
                    if len(train_days | test_days) == 1
                    else "Performance across unobserved days and setups has not been assessed.")
    session_word = "session" if len(test_sessions) == 1 else "sessions"
    limitation = (f"Test set: {len(test_sessions)} recording {session_word}. "
                  f"{session_note}\nSmall test set; correlated recordings may overstate generalization.")

    output = root / "reports" / f"plots_{model_path.stem}"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "precision", "recall", "f1_score", "test_samples", "training_samples"])
        for label in labels:
            item = metrics[label]
            writer.writerow([label, item["precision"], item["recall"], item["f1-score"],
                             int(item["support"]), training_counts[label]])
    export = {
        "evaluation": evaluation,
        "classification_metrics": metrics,
        "training_counts": dict(training_counts),
        "training_sessions": train_sessions,
        "test_sessions": test_sessions,
        "source_evaluation": str(evaluation_path),
        "trained_at_europe_berlin": trained_at.isoformat() if trained_at else None,
        "exact_training_test_audio_overlap": 0,
        "limitations": limitation,
    }
    (output / "evaluation_summary.json").write_text(json.dumps(export, indent=2) + "\n")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": "#182C40", "axes.labelcolor": "#182C40",
                         "xtick.color": "#34485B", "ytick.color": "#34485B",
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    accuracy = 100 * evaluation["accuracy"]
    macro_f1 = 100 * metrics["macro avg"]["f1-score"]
    correct, total = int(matrix.trace()), evaluation["test_count"]
    training_total = len(training_hashes)
    summary = (f"Accuracy  {accuracy:.1f}% ({correct}/{total})     |     "
               f"Macro F1  {macro_f1:.1f}%     |     "
               f"Training  n = {training_total}     |     Test  n = {total}")

    fig = plt.figure(figsize=(13.2, 8.6))
    fig.text(0.06, 0.95, "Acoustic contact classifier", fontsize=23, fontweight="bold")
    fig.text(0.06, 0.906, "Held-out evaluation: no contact, tip contact, middle contact", fontsize=13)
    fig.text(0.06, 0.858, summary, fontsize=12, fontweight="bold")
    model_info = model_path.name
    if trained_at:
        model_info = f"Model trained {trained_at:%d %b %Y, %H:%M} Europe/Berlin"
    fig.text(0.06, 0.823, f"{model_info}  |  "
             "Standard scaling + logistic regression", fontsize=10, color="#52677B")
    plot_confusion(fig.add_axes([0.085, 0.315, 0.32, 0.43]), matrix, labels)
    plot_metrics(fig.add_axes([0.515, 0.315, 0.43, 0.43]), metrics, labels)
    fig.text(0.085, 0.208, "Cells show count and percentage within the true class.", fontsize=9)
    errors = [f"{NAMES[labels[row]]} → {NAMES[labels[column]]}: {matrix[row, column]}"
              for row in range(len(labels)) for column in range(len(labels))
              if row != column and matrix[row, column]]
    fig.text(0.06, 0.147, "Misclassifications: " + ("; ".join(errors) if errors else "None"),
             fontsize=11, fontweight="bold")
    fig.text(0.06, 0.107, "Features: 24 log-power frequency bands (200 Hz–20 kHz) + RMS level. "
             "No exact training/test audio duplicates.", fontsize=9)
    fig.text(0.06, 0.056, limitation, fontsize=9, color="#52677B", linespacing=1.5)
    fig.text(0.06, 0.012, f"Model ID: {model_path.stem}", fontsize=8, color="#52677B")
    save_figure(fig, output, "evaluation_report", ("pdf", "png"))

    fig, ax = plt.subplots(figsize=(7.1, 6.8))
    plot_confusion(ax, matrix, labels)
    fig.suptitle(f"Held-out test accuracy: {accuracy:.1f}% ({correct}/{total})", fontsize=14)
    fig.subplots_adjust(left=0.23, right=0.96, top=0.85, bottom=0.22)
    fig.text(0.12, 0.055, "Cells: count (% of true class).\n"
             f"Training n = {training_total}; test n = {total}.\n{session_note}", fontsize=9)
    save_figure(fig, output, "confusion_matrix", ("png", "svg"))

    fig, ax = plt.subplots(figsize=(9, 6.3))
    plot_metrics(ax, metrics, labels)
    fig.suptitle(f"Three-class contact classification | Macro F1: {macro_f1:.1f}%", fontsize=14)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.84, bottom=0.29)
    fig.text(0.1, 0.035, f"Training n = {training_total}; held-out test n = {total}. "
             "Small test set; generalization requires further evaluation.", fontsize=9)
    save_figure(fig, output, "class_metrics", ("png", "svg"))

    print(summary)
    print("Misclassifications:", "; ".join(errors) if errors else "None")
    print("Exports:", output)


if __name__ == "__main__":
    main()
