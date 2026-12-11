"""Plot scalar callback responses. No simulator or training data required."""
from math import radians
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reward_A import your_reward_function as angle_reward
from reward_B import your_reward_function as predictive
from reward_baseline import your_reward_function as baseline
from reward_margin import your_reward_function as margin


def main():
    angles = [i / 10 for i in range(301)]
    rates = [i / 10 for i in range(101)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for label, reward in [("R0", baseline), ("A", angle_reward), ("B", predictive), ("R0 + bonus", margin)]:
        axes[0].plot(angles, [reward(0, radians(x), 0, 0, 0, 0, 0) for x in angles], label=label)
        axes[1].plot(rates, [reward(0, 0, 0, 0, w, w, 0) for w in rates], label=label)
        print(f"{label:12s} origin={reward(0,0,0,0,0,0,0):.4f} equal_rate_8={reward(0,0,0,0,8,8,0):.4f}")
    axes[0].set_xlabel("First angle (degrees), second angle zero")
    axes[1].set_xlabel("Both angular rates (rad/s), upright")
    for ax in axes:
        ax.set_ylabel("One-step training reward")
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.savefig(Path(__file__).resolve().parents[1] / "docs/figures/reward-sections.png", dpi=150)


if __name__ == "__main__":
    main()
