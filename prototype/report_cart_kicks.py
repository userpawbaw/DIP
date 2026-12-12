"""Plot the split between transient and persistent position losses."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
for index, name in enumerate(("R0", "cart")):
    rows = []
    for seed in range(3):
        with Path(f"runs/kick-{name}-{seed}.csv").open() as f:
            rows.extend(csv.DictReader(f))
    assert len(rows) == 135
    base = [r for r in rows if not float(r["kick"])]
    early, late = [np.mean([float(r[k]) for r in base]) for k in ("first_cost","rest_cost")]
    print(name,early,late,np.mean([float(r["late_abs_cm"]) for r in base]))
    left.bar(index, early,color="#da8741",label="First 5 s" if index==0 else None)
    left.bar(index, late,bottom=early,color="#397a91",label="Remaining 45 s" if index==0 else None)
    rates = []
    for axis, amplitude in [(0,.5),(0,1),(2,1),(2,2)]:
        group = [r for r in rows if int(r["axis"])==axis and abs(float(r["kick"]))==amplitude]
        assert len(group)==30
        rates.append(sum(r["complete"]=="True" for r in group))
    print(name,rates)
    bars = right.bar(np.arange(4)+.36*(index-.5),rates,width=.36,label=name)
    right.bar_label(bars)
left.set(xticks=[0,1],xticklabels=["R0","cart"],ylabel="Mean position cost (points)")
left.legend()
right.set(xticks=range(4),xticklabels=["Cart\n0.5 m/s","Cart\n1 m/s","Joint 2\n1 rad/s","Joint 2\n2 rad/s"],ylim=(0,39),ylabel="Completed out of 30")
right.legend(loc="upper right",ncol=2)
fig.savefig("docs/figures/cart-kicks.png",dpi=160)
