"""Run an isolated research job with the verified release's training worker."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from threading import Event
from types import ModuleType

import torch
from check_dip_parity import reference_modules
from evaluate_dip import XML_MEMBER, verified_archive

parser = argparse.ArgumentParser()
parser.add_argument("method", choices=["baseline", "A", "B", "B0", "cart"])
parser.add_argument("seed", type=int)
args = parser.parse_args()
folder = Path(f"runs/extension/{args.method}-{args.seed}").resolve()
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
config = dict(environment="double", seed=args.seed, max_steps=100000,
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
if final["step"] != 100000 or final["seed"] != args.seed:
    raise RuntimeError("Incomplete training")
import subprocess
subprocess.run([sys.executable, "prototype/evaluate_dip.py", "runs/original/DoubleInvertedPendulum.exe",
                str(pt), "--csv", str(folder / "eval.csv"), "--seeds",
                *map(str, [*range(5), *range(10000, 10050)])], check=True)
