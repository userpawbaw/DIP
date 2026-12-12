"""Verify and plot the recovered 100k block without using later milestones."""
import csv
import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
resets = None
for method in ("cart", "stall"):
    means = []
    for seed in range(3):
        folder = Path(f"runs/long200/{method}-{seed}")
        path = folder / "step-100000.pt"
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        assert checkpoint["seed"] == seed and checkpoint["step"] == 100000
        with (folder / "eval-100000.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert {r["checkpoint_sha256"] for r in rows} == {hashlib.sha256(path.read_bytes()).hexdigest()}
        assert [int(r["eval_seed"]) for r in rows] == [*range(5), *range(10000, 10050)]
        current = [r["reset_sha256"] for r in rows]
        if resets is None:
            resets = current
        assert current == resets
        dev = rows[5:]
        values = [float(r["lecture_score"]) for r in dev]
        means.append(np.mean(values))
        cost = np.mean([.2*int(r["steps"])*float(r["rms_x"])**2 for r in dev])
        print(method,seed,sum(r["completed"]=="True" for r in dev),means[-1],np.quantile(values,.05),cost)
    print(method, np.mean(means))
    ax.plot(range(3), means, "o-", label=method)
ax.set(xticks=range(3), xlabel="Training seed", ylabel="Mean lecture score at 100k")
ax.legend()
fig.savefig("docs/figures/long-recovered.png",dpi=160)
