"""Diagnostic cart centering and paired velocity-kick trials on fixed 100k actors."""
import csv
import hashlib
from pathlib import Path

import mujoco
import numpy as np
import torch

from evaluate_dip import Environment, XML_MEMBER, load_actor, verified_archive
from phase2_diagnose import DIGESTS


@torch.inference_mode()
def run(env, actor, initial, axis, kick):
    env.reset(initial)
    states = []
    for i in range(1000):
        if i == 200 and kick:
            env.data.qvel[axis] += kick
            mujoco.mj_forward(env.model, env.data)
        action = actor(torch.tensor(env.policy_state()).float()).item()
        z, end, limit = env.step(action)
        states.append(z)
        if end or limit:
            break
    z = np.asarray(states)
    x = z[:, 0]
    complete = bool(limit and not end)
    settled = (abs(x) < .05) & (np.abs(z[:, 1:3]).max(axis=1) < np.deg2rad(2))
    outside = np.flatnonzero(~settled)
    settle = int(outside[-1]+1) if len(outside) else 0
    return dict(initial=initial,axis=axis,kick=kick,steps=len(x),complete=complete,
                centered=complete and settle <= 900,settle_step=settle if complete and settle<=900 else "",
                late_abs_cm=100*np.mean(abs(x[-500:])) if complete else "",
                first_cost=.2*np.sum(x[:100]**2),rest_cost=.2*np.sum(x[100:]**2),
                clearance=1-max(abs(x)))


def main():
    torch.set_num_threads(1)
    xml = verified_archive(Path("runs/original/DoubleInvertedPendulum.exe")).extract(XML_MEMBER)
    env = Environment(xml.decode())
    trials = [(0,0), (0,-.5),(0,.5),(0,-1.),(0,1.),(2,-1.),(2,1.),(2,-2.),(2,2.)]
    for method in ("cart","R0"):
        for seed, digest in enumerate(DIGESTS):
            if method == "R0":
                path, = Path("runs").rglob("*"+digest[:12].upper()+".pt")
            else:
                path = Path(f"runs/extension/cart-{seed}/latest.pt")
                with path.with_name("eval.csv").open() as f:
                    digest = next(csv.DictReader(f))["checkpoint_sha256"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
            actor = load_actor(path)
            rows = [run(env,actor,i,axis,kick) for i in range(40000,40005) for axis,kick in trials]
            with Path(f"runs/kick-{method}-{seed}.csv").open("w",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            print(method,seed,sum(r["complete"] for r in rows),flush=True)


if __name__ == "__main__":
    main()
