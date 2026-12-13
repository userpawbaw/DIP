"""Verify a fixed GUI-trained actor through the release viewer's reset and action functions."""
import argparse
import csv
from threading import Event
import hashlib
import sys
import tempfile
from pathlib import Path
from types import ModuleType

import numpy as np

from check_dip_parity import reference_modules
from evaluate_dip import XML_MEMBER, verified_archive
from phase2_diagnose import DIGESTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", type=Path, help="Replay a trusted local actor checkpoint")
    parser.add_argument("--seconds", type=float, default=0)
    args = parser.parse_args()
    if args.view:
        from evaluate_dip import load_actor
        pt = args.view
        load_actor(pt)
    else:
        pt, = Path("runs/gui-smoke-checkpoints").glob("*425F646FB79A.pt")
    raw = pt.read_bytes()
    if not args.view:
        assert hashlib.sha256(raw).hexdigest() == DIGESTS[0]
    archive = verified_archive(Path("runs/original/DoubleInvertedPendulum.exe"))
    packed = archive.open_embedded_archive("PYZ.pyz")

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder/"assets").mkdir()
        (folder/"assets/inverted_double_pendulum.xml").write_bytes(archive.extract(XML_MEMBER))
        environment, learning, _ = reference_modules(archive, folder)
        for name in ("storage","worker","viewer"):
            module = ModuleType("pendulum_app."+name)
            module.__package__ = "pendulum_app"
            sys.modules[module.__name__] = module
            exec(packed.extract(module.__name__), module.__dict__)
        viewer = module
        learning.configure_cpu()
        actor, payload = learning.load_policy_bytes(raw)
        env = environment.make_environment("double",payload["seed"]+200000)
        if args.view:
            viewer.play_basic(actor, payload, env, None, Event(), {"seconds": args.seconds})
            return
        with Path("runs/phase1-r0-s0-100000.csv").open() as stream:
            saved = {int(r["eval_seed"]): r for r in csv.DictReader(stream)}
        hashes = []
        for i in range(6):
            state = viewer.reset_view_episode(env,i)
            key = hashlib.sha256(np.r_[env.data.qpos,env.data.qvel].astype("<f8").tobytes()).hexdigest()
            assert key == saved[i%5]["reset_sha256"]
            hashes.append(key)
            score = benchmark = 0.
            for step in range(1,1001):
                a = viewer.policy_action(actor,state,env)
                state, end, limit = env.step(a)
                x,p,t = state[:3]
                score += float(max(abs(p),abs(t)) < np.pi/18)-.2*x*x-.05*float(a[0])**2
                benchmark += env.benchmark_reward(end)
                if end or limit:
                    break
            assert step == 1000 and limit and not end
            assert abs(score-float(saved[i%5]["lecture_score"])) < 1e-7
            print(i, i%5, step, round(score,4), round(benchmark,4))
        assert len(set(hashes)) == 5 and hashes[5] == hashes[0]


if __name__ == "__main__":
    main()
