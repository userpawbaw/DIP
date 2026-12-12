"""Report only after all ten same-worker checkpoints are available."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def read(path):
    with path.open() as f:
        return sorted((r for r in csv.DictReader(f) if int(r["eval_seed"])>=10000),
                      key=lambda r:int(r["eval_seed"]))


def main():
    resets = None
    scores = {}
    for seed in range(5):
        for name in ("baseline","cart"):
            folder = Path(f"runs/extension/{name}-{seed}")
            path = folder/"latest.pt"
            ck = torch.load(path,weights_only=True,map_location="cpu")
            assert ck["step"] == 100000 and ck["seed"] == seed
            manifest = json.loads((folder/"manifest.json").read_text())
            assert manifest["reward_sha256"] == hashlib.sha256(Path(f"prototype/reward_{name}.py").read_bytes()).hexdigest()
            rows = read(folder/"eval.csv")
            assert [int(r["eval_seed"]) for r in rows] == list(range(10000,10050))
            assert {r["checkpoint_sha256"] for r in rows} == {hashlib.sha256(path.read_bytes()).hexdigest()}
            ids = [r["reset_sha256"] for r in rows]
            if resets is None:
                resets = ids
            assert ids == resets
            values = np.array([float(r["lecture_score"]) for r in rows])
            scores[name,seed] = values
            cost = np.mean([.2*int(r["steps"])*float(r["rms_x"])**2 for r in rows])
            print(name,seed,sum(r["completed"]=="True" for r in rows),values.mean(),np.quantile(values,.05),cost)
        if seed < 3:
            gui = read(Path(f"runs/phase1-r0-s{seed}/eval-100000.csv") if seed else Path("runs/phase1-r0-s0-100000.csv"))
            assert [r["reset_sha256"] for r in gui] == resets
            print("max GUI vs worker score difference",max(abs(scores["baseline",seed]-[float(r["lecture_score"]) for r in gui])))
    delta = np.array([scores["cart",i]-scores["baseline",i] for i in range(5)])
    print("paired gains",delta.mean(axis=1),"overall",delta.mean())
    fig,ax = plt.subplots(figsize=(7,4),layout="constrained")
    ax.boxplot(delta.T,tick_labels=range(5),showmeans=True)
    ax.axhline(0,color="gray")
    ax.set(xlabel="Training seed",ylabel="Cart - R0 lecture score")
    fig.savefig("docs/figures/cart-pairs.png",dpi=160)


if __name__ == "__main__":
    main()
