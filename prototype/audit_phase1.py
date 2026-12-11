"""Audit the nine local 100k runs and decompose lecture-score losses."""
import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_dip import Environment, XML_MEMBER, load_actor, rollout, verified_archive

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
METHODS = ("r0", "a", "margin")
LABELS = ("R0", "A", "R0 + angle bonus")
SEEDS = [*range(5), *range(10000, 10050)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


@torch.inference_mode()
def late_cart(env, actor, seed, saved_rms):
    env.reset(seed)
    positions = []
    for _ in range(1000):
        action = actor(torch.as_tensor(env.policy_state(), dtype=torch.float32)).item()
        state, terminated, truncated = env.step(action)
        positions.append(state[0])
        if terminated or truncated:
            break
    positions = np.asarray(positions)
    require(len(positions) == 1000 and not terminated, seed)
    require(abs(np.sqrt(np.mean(positions**2)) - saved_rms) < 1e-8, seed)
    late = positions[500:]
    return [late.mean()**2, late.var()]


def audit():
    torch.set_num_threads(1)
    xml = verified_archive(RUNS / "gui-smoke/DoubleInvertedPendulum.exe").extract(XML_MEMBER)
    env = Environment(xml.decode())
    expected_resets = None
    losses = []
    for seed in range(3):
        block = []
        for method in METHODS:
            run = RUNS / f"phase1-{method}-s{seed}"
            table, backups = run / "eval-100000.csv", run / "checkpoints"
            if seed == 0 and method == "r0":
                table, backups = RUNS / "phase1-r0-s0-100000.csv", RUNS / "gui-smoke-checkpoints"
            with table.open(newline="") as stream:
                rows = sorted(csv.DictReader(stream), key=lambda row: int(row["eval_seed"]))
            require([int(r["eval_seed"]) for r in rows] == SEEDS, table)
            resets = [r["reset_sha256"] for r in rows]
            if expected_resets is None:
                expected_resets = resets
            require(resets == expected_resets, f"reset mismatch in {table}")
            digest = rows[0]["checkpoint_sha256"]
            require(all(r["checkpoint_sha256"] == digest for r in rows), table)
            pt, = backups.glob(f"*{digest[:12].upper()}.pt")
            require(hashlib.sha256(pt.read_bytes()).hexdigest() == digest, pt)
            ck = torch.load(pt, weights_only=True, map_location="cpu")
            require(ck["step"] == 100000 and ck["seed"] == seed, pt)
            require(not {"optimizer", "critic", "replay"}.intersection(ck), pt)
            actor = load_actor(pt)
            sample = rollout(env, actor, 10000)
            for key, value in sample.items():
                saved = rows[5][key]
                if isinstance(value, float):
                    require(abs(float(saved) - value) < 1e-8, (pt, key))
                else:
                    require(str(value) == saved, (pt, key))
            components = []
            late = []
            for r in rows:
                n = int(r["steps"])
                require(n == 1000 and r["completed"] == "True" and r["terminated"] == "False", table)
                angle = 1000 - int(r["angle_hits"])
                cart = 0.2 * n * float(r["rms_x"]) ** 2
                effort = 0.05 * n * float(r["rms_action"]) ** 2
                score = 1000 - angle - cart - effort
                require(abs(score - float(r["lecture_score"])) < 1e-8, table)
                require(abs(score + cart / 2 - float(r["checker_default_score"])) < 1e-8, table)
                if int(r["eval_seed"]) >= 10000:
                    components.append([angle, cart, effort])
                    late.append(late_cart(env, actor, int(r["eval_seed"]), float(r["rms_x"])))
            print(seed, method, "late RMS offset / within-episode fluctuation (m)",
                  np.sqrt(np.mean(late, axis=0)).round(4), flush=True)
            block.append(components)
        losses.append(block)
    return np.array(losses)


def main():
    losses = audit()  # training seed, reward, development seed, loss term
    scores = 1000 - losses.sum(axis=-1)
    for i, label in enumerate(LABELS):
        print(label, "mean losses", losses[:, i].mean(axis=(0, 1)).round(4),
              "score p05 per parent", np.quantile(scores[:, i], .05, axis=1).round(3))
    delta = scores[:, 1] - scores[:, 0]
    rng = np.random.default_rng(20261212)
    paired = delta[rng.integers(3, size=(20000, 3, 1)), rng.integers(50, size=(20000, 1, 50))]
    print("A-R0 crossed bootstrap percentile interval",
          np.quantile(paired.mean(axis=(1, 2)), [.025, .975]).round(3))
    print("per-parent mean losses", losses.mean(axis=2).round(4))
    means = losses.mean(axis=2).reshape(9, 3)
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    x = np.arange(9)
    for i, term in enumerate(("Angle misses", "Cart cost", "Action cost")):
        ax.bar(x, means[:, i], bottom=means[:, :i].sum(axis=1), label=term)
    ax.set_xticks(x, [f"{m}\ns{s}" for s in range(3) for m in ("R0", "A", "Bonus")])
    ax.set_ylabel("Mean points lost from 1,000")
    ax.legend()
    fig.savefig(ROOT / "docs/figures/phase1-losses.png", dpi=160)


if __name__ == "__main__":
    main()
