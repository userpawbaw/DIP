"""Plot the Phase 0 score distributions and episode lengths from two evaluator CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_5k", type=Path)
    parser.add_argument("checkpoint_10k", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fig, (score_axis, length_axis) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for label, path, color in (("5,000 steps", args.checkpoint_5k, "#a44a20"),
                               ("10,000 steps", args.checkpoint_10k, "#216382")):
        with path.open(newline="", encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream) if 10000 <= int(row["eval_seed"]) < 10020]
        if len(rows) != 20 or len({int(row["eval_seed"]) for row in rows}) != 20:
            raise ValueError("Expected one result per development seed from 10000 to 10019")
        values = sorted(float(row["lecture_score"]) for row in rows)
        score_axis.step([values[0], *values], [i / len(values) for i in range(len(values) + 1)],
                        where="post", label=label, color=color, linewidth=2)
        rows.sort(key=lambda row: int(row["eval_seed"]))
        length_axis.plot(range(20), [int(row["steps"]) for row in rows], "o", color=color, label=label)
    score_axis.set(xlabel="Lecture score", ylabel="Fraction at or below score", ylim=(0, 1.02))
    length_axis.set(xlabel="Development seed (offset from 10,000)", ylabel="Episode steps", ylim=(0, 1060))
    length_axis.axhline(1000, color="#555555", linewidth=0.9, linestyle="--")
    length_axis.set_xticks([0, 5, 10, 15, 19])
    for axis in (score_axis, length_axis):
        axis.grid(alpha=0.2)
    score_axis.legend(loc="lower right")
    fig.savefig(args.output, dpi=170)


if __name__ == "__main__":
    main()
