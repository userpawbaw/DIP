"""Run an isolated research job with the verified release's training worker."""
import argparse
import hashlib
import json
import shutil
import sys
import subprocess
from pathlib import Path
from threading import Event
from types import ModuleType

import torch
from check_dip_parity import reference_modules
from evaluate_dip import XML_MEMBER, verified_archive

parser = argparse.ArgumentParser()
parser.add_argument("method", choices=["baseline", "A", "B", "B0", "cart", "stall"])
parser.add_argument("seed", type=int)
parser.add_argument("--steps", type=int, choices=[100000, 200000], default=100000)
args = parser.parse_args()
root = Path("runs/extension" if args.steps == 100000 else "runs/long200")
folder = (root / f"{args.method}-{args.seed}").resolve()
folder.mkdir(parents=True, exist_ok=False)
archive = verified_archive(Path("runs/original/DoubleInvertedPendulum.exe"))
assets = folder / "assets"
assets.mkdir()
(assets / "inverted_double_pendulum.xml").write_bytes(archive.extract(XML_MEMBER))
reference_modules(archive, folder)
packed = archive.open_embedded_archive("PYZ.pyz")
for short in ("storage", "worker"):
    name = "pendulum_app." + short
    module = ModuleType(name)
    module.__package__ = "pendulum_app"
    sys.modules[name] = module
    exec(packed.extract(name), module.__dict__)

callback = folder / "reward_function.py"
shutil.copyfile(f"prototype/reward_{args.method}.py", callback)
pt = folder / "latest.pt"
config = dict(environment="double", seed=args.seed, max_steps=args.steps,
              checkpoint_path=str(pt), reward_path=str(callback))
(folder / "manifest.json").write_text(json.dumps(dict(config=config, reward_sha256=hashlib.sha256(callback.read_bytes()).hexdigest())))

class Events:
    def put_nowait(self, data):
        print(json.dumps(data, default=str), flush=True)
        if pt.exists():
            step = data.get("step")
            if step and step % 5000 == 0:
                actual = torch.load(pt, weights_only=True)["step"]
                target = folder / f"step-{actual}.pt"
                if not target.exists():
                    shutil.copyfile(pt, target)

module.train(config, Events(), Event())
final = torch.load(pt, weights_only=True)
if final["step"] != args.steps or final["seed"] != args.seed:
    raise RuntimeError("Incomplete training")
milestones = [100000, 150000, 200000] if args.steps == 200000 else [100000]
for step in milestones:
    checkpoint = pt if step == args.steps else folder / f"step-{step}.pt"
    saved = torch.load(checkpoint, weights_only=True)
    if saved["step"] != step or saved["seed"] != args.seed:
        raise RuntimeError("Unexpected checkpoint")
    table = folder / ("eval.csv" if args.steps == 100000 else f"eval-{step}.csv")
    subprocess.run([sys.executable, "prototype/evaluate_dip.py",
                    "runs/original/DoubleInvertedPendulum.exe", str(checkpoint),
                    "--csv", str(table), "--seeds", *map(str, [*range(5), *range(10000, 10050)])],
                   check=True, stdout=subprocess.DEVNULL)
    print(f"Evaluated {step}", flush=True)
