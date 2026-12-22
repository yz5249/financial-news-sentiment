"""Regenerate the evaluation figures from the recorded metrics."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from models import MODEL_NAMES
from train import RESULTS


def main():
    results = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    models = results["models"]
    labels = [label.title() for label in results["labels"]]
    scale = Normalize(0, max(value for model in models.values()
                             for row in model["confusion_matrix"] for value in row))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for axis, (slug, model) in zip(axes, models.items()):
        matrix = model["confusion_matrix"]
        image = axis.imshow(matrix, cmap="Blues", norm=scale)
        for y, row in enumerate(matrix):
            for x, value in enumerate(row):
                axis.text(x, y, value, ha="center", va="center",
                          color="white" if scale(value) > 0.55 else "#162b41")
        axis.set_xticks(range(len(labels)), labels)
        axis.set_yticks(range(len(labels)), labels)
        axis.set_title(MODEL_NAMES[slug])
        axis.set_xlabel("Predicted sentiment")
    axes[0].set_ylabel("True sentiment")
    fig.colorbar(image, ax=axes, label="Sentence count", shrink=0.8)
    fig.savefig(RESULTS / "confusion_matrices.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 3.6), layout="constrained")
    for slug, color in (("lstm", "#8d4f29"), ("bert", "#176481")):
        history = models[slug]["training"]
        epochs = history["epochs"]
        axis.plot([item["epoch"] for item in epochs],
                  [item["validation_macro_f1"] for item in epochs],
                  label=MODEL_NAMES[slug], marker="o", color=color)
        best = epochs[history["best_epoch"] - 1]
        axis.scatter(best["epoch"], best["validation_macro_f1"], s=130,
                     edgecolors=color, facecolors="none", zorder=3)
    axis.set(xlabel="Epoch", ylabel="Validation macro-F1",
             ylim=(0, 1), xticks=range(1, max(len(models[m]["training"]["epochs"]) for m in ("lstm", "bert")) + 1))
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.savefig(RESULTS / "validation_curves.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
