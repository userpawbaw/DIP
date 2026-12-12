"""Screen fixed cart-policy milestones on ten shared development resets."""
from pathlib import Path
import numpy as np
import torch
from evaluate_dip import Environment, XML_MEMBER, load_actor, rollout, verified_archive

torch.set_num_threads(1)
xml = verified_archive(Path("runs/original/DoubleInvertedPendulum.exe")).extract(XML_MEMBER)
env = Environment(xml.decode())
for step in (50000,75000,90000,100000):
    for seed in range(3):
        actor = load_actor(Path(f"runs/extension/cart-{seed}/step-{step}.pt"))
        rows = [rollout(env, actor, i) for i in range(10000,10010)]
        print(step,seed,sum(r["completed"] for r in rows),
              round(np.mean([r["lecture_score"] for r in rows]),4),
              round(np.mean([.2*r["steps"]*r["rms_x"]**2 for r in rows]),4), flush=True)
