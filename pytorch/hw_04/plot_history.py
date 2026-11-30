"""Графики обучения из runs/*/history.csv: python plot_history.py --runs-dir runs --out assets/curves.png"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out", default="assets/curves.png")
    args = parser.parse_args()

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for path in sorted(Path(args.runs_dir).glob("*/history.csv")):
        with path.open() as file:
            rows = list(csv.DictReader(file))
        epochs = [int(row["epoch"]) for row in rows]
        left.plot(epochs, [float(row["train_loss"]) for row in rows], marker="o", ms=3, label=path.parent.name)
        right.plot(epochs, [float(row["val_iou"]) for row in rows], marker="o", ms=3, label=path.parent.name)
    left.set(title="Функция потерь на train", xlabel="эпоха")
    right.set(title="Средний IoU на val", xlabel="эпоха")
    for axis in (left, right):
        axis.grid(alpha=0.3)
        axis.legend()
    figure.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=130)
    print("сохранено:", args.out)


if __name__ == "__main__":
    main()
