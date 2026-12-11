"""Compare three Phase 1 checkpoints on the same development reset states."""
import argparse
import csv
import itertools
import json
import statistics
from pathlib import Path


LABELS = ("R0", "A", "R0 + angle bonus")
DEVELOPMENT_SEEDS = range(10000, 10050)


def load_development(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["eval_seed"]) in DEVELOPMENT_SEEDS]
    rows.sort(key=lambda row: int(row["eval_seed"]))
    if [int(row["eval_seed"]) for row in rows] != list(DEVELOPMENT_SEEDS):
        raise ValueError(f"{path}: expected one row per development seed")
    if len({row["checkpoint_sha256"] for row in rows}) != 1:
        raise ValueError(f"{path}: expected a single checkpoint")
    return rows


def compare(tables):
    expected = [row["reset_sha256"] for row in tables[0]]
    if any([row["reset_sha256"] for row in rows] != expected for rows in tables[1:]):
        raise ValueError("Initial-state hashes differ across checkpoints")
    scores = [[float(row["lecture_score"]) for row in rows] for rows in tables]
    summaries = {}
    for label, rows, values in zip(LABELS, tables, scores):
        summaries[label] = {
            "completed": sum(row["completed"] == "True" for row in rows),
            "mean": statistics.mean(values), "median": statistics.median(values), "min": min(values),
            "rms_x_mean_m": statistics.mean(float(row["rms_x"]) for row in rows),
        }
    pairs = {}
    for left, right in itertools.combinations(range(len(LABELS)), 2):
        deltas = [new - old for old, new in zip(scores[left], scores[right])]
        pairs[f"{LABELS[right]} vs {LABELS[left]}"] = {
            "mean_delta": statistics.mean(deltas), "median_delta": statistics.median(deltas),
            "wins": sum(delta > 0 for delta in deltas), "ties": sum(delta == 0 for delta in deltas),
        }
    return {"development_seeds": len(expected), "scores": summaries, "paired": pairs}, scores


def plot(scores, destination, train_seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.4, 4.0), layout="constrained")
    for label, values in zip(LABELS, scores):
        ordered = sorted(values)
        ax.step([ordered[0], *ordered], [i / len(ordered) for i in range(len(ordered) + 1)],
                where="post", linewidth=2, label=label)
    ax.set(xlabel="Lecture score", ylabel="Fraction at or below score",
           title=f"100,000 training steps · training seed {train_seed}", ylim=(0, 1.02))
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left")
    fig.savefig(destination, dpi=170)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("r0", type=Path)
    parser.add_argument("a", type=Path)
    parser.add_argument("margin", type=Path)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--train-seed", type=int, default=0, help="Training seed shown in the plot title")
    args = parser.parse_args()
    result, scores = compare([load_development(path) for path in (args.r0, args.a, args.margin)])
    if args.plot:
        plot(scores, args.plot, args.train_seed)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
