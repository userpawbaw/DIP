"""Build the phase 2 internal validation table and paired gain plot."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from phase2_diagnose import DIGESTS

fig, ax = plt.subplots(layout="constrained", figsize=(7, 3.8))
lines = []
for method in ("bias", "random"):
    gains = []
    for seed, sha in enumerate(DIGESTS):
        folder = Path("runs/phase2")/sha/"bias_v1"
        rec = json.loads((folder/(method+".json")).read_text())
        change = rec["changes"][rec["selected"]]
        with (folder/f"eval-20020-{float(change).hex()}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        scores = [float(r["lecture_score"]) for r in rows]
        cart = np.mean([.2*int(r["steps"])*float(r["rms_x"])**2 for r in rows])
        gains.append(rec["difference"])
        lines.append(f"|{method}|{seed}|{change:+.5f}|{rec['validation'][0]}/80|{np.mean(scores):.3f}|{gains[-1]:+.3f}|{cart:.3f}|{np.quantile(scores,.05):.3f}|")
    ax.plot(range(3),gains,"o-",label=method)
ax.set(xticks=range(3),xlabel="Parent training seed",ylabel="Paired mean score gain")
ax.axhline(0,color="gray",lw=.8)
ax.legend()
fig.savefig("docs/figures/phase2-bias.png",dpi=160)
print("\n".join(lines))
