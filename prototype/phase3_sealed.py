"""Freeze the Phase 3 comparison and run the sealed evaluation once."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from evaluate_dip import Environment, XML_MEMBER, load_actor, rollout, verified_archive
from phase2_diagnose import DIGESTS

ROOT = Path("runs/phase2")
MANIFEST = ROOT / "sealed-manifest.json"
SEEDS = range(30000, 30200)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    models = []
    for seed, digest in enumerate(DIGESTS):
        folder = ROOT / digest
        parent, = Path("runs").rglob("*" + digest[:12].upper() + ".pt")
        assert sha(parent) == digest
        sac = json.loads((folder / "sac_v1/result.json").read_text())
        assert sac["parent"] == digest and sac["seed"] == 5100 + seed
        selected = sac["selected"]
        sac_path = folder / "sac_v1" / f"sac-{selected}.pt" if selected else parent
        ck = torch.load(sac_path, weights_only=True)
        assert (ck["step"], ck["seed"]) == ((selected, 5100 + seed) if selected else (100000, seed))
        paths = {"parent": parent, "sac": sac_path}
        for method in ("bias", "random"):
            directory = folder / "bias_v1"
            record = json.loads((directory / f"{method}.json").read_text())
            path = directory / f"{method}.pt"
            assert record["parent"] == digest and record["sha256"] == sha(path)
            paths[method] = path
        for method, path in paths.items():
            load_actor(path)
            print(seed, method, sha(path))
            models.append(dict(seed=seed, method=method, path=path.as_posix(), sha256=sha(path)))
    contract = dict(models=models, seeds=list(SEEDS), evaluator_sha256=sha(Path("prototype/evaluate_dip.py")),
                    primary="parent-weighted paired lecture score with completion constraint")
    with MANIFEST.open("x") as stream:
        json.dump(contract, stream, indent=2)


def evaluate():
    contract = json.loads(MANIFEST.read_text())
    assert contract["seeds"] == list(SEEDS)
    assert contract["evaluator_sha256"] == sha(Path("prototype/evaluate_dip.py"))
    torch.set_num_threads(1)
    xml = verified_archive(Path("runs/original/DoubleInvertedPendulum.exe")).extract(XML_MEMBER)
    env = Environment(xml.decode())
    for model in contract["models"]:
        assert sha(Path(model["path"])) == model["sha256"]
    out = ROOT / "sealed"
    out.mkdir(exist_ok=False)
    resets = {}
    for model in contract["models"]:
        actor = load_actor(Path(model["path"]))
        rows = [rollout(env, actor, s) for s in SEEDS]
        for row in rows:
            seed = row["eval_seed"]
            assert resets.setdefault(seed, row["reset_sha256"]) == row["reset_sha256"]
        with (out / f"{model['seed']}-{model['method']}.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["checkpoint_sha256", *rows[0]])
            writer.writeheader()
            writer.writerows(dict(checkpoint_sha256=model["sha256"], **r) for r in rows)
        print(model["seed"], model["method"], len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    args = parser.parse_args()
    (freeze if args.stage == "freeze" else evaluate)()
