"""Freeze Phase 2 parents, record diagnostic trajectories and test the local teacher."""
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from evaluate_dip import Environment, XML_MEMBER, load_actor, verified_archive

DIGESTS = (
    "425f646fb79a69f94ffe6382ef3eb9338026fd74d998125676069bb383187d55",
    "375d8cc3182af629f6f6c1e76481d666c9ef52cfa37bb0826c6e59771b804003",
    "75bab1b76703ff7220e6e3f6abd8c69cdf9b778ca5416f2406f7cf712ee499a2",
)
SCALE = np.array([.2, .175, .175, .5, 1, 1])
SEEDS = range(20000, 20010)


def set_state(env, z):
    x, p, t, v, w, u = z
    mujoco.mj_resetData(env.model, env.data)
    env.steps = 0
    env.data.qpos[:] = x, p, t-p
    env.data.qvel[:] = v, w, u-w
    mujoco.mj_forward(env.model, env.data)


def transition(env, vector):
    set_state(env, vector[:6])
    return env.step(vector[-1])[0]


def linearize(env):
    zero = np.zeros(7)
    nominal = np.max(abs(transition(env, zero)))
    gx, _, gz = env.model.opt.gravity
    trim = zero.copy()
    trim[1:3] = np.arctan2(-gx, -gz)
    trim[-1] = -env.model.body_mass.sum()*gx/env.model.actuator_gear[0,0]
    residual = np.max(abs(transition(env, trim)-trim[:6]))
    mats = []
    for h in (1e-4, 3e-5, 1e-5):
        mats.append(np.column_stack([(transition(env, trim+d)-transition(env, trim-d))/(2*h)
                                     for d in h*np.eye(7)]))
    changes = [max(np.linalg.norm(y[:, s]-x[:, s])/np.linalg.norm(x[:, s])
                   for s in (slice(0, 6), slice(6, 7))) for x, y in zip(mats, mats[1:])]
    print("equilibrium", residual, "changes", changes)
    gate = residual <= 1e-8 and max(changes) <= .01
    a, b = mats[-1][:, :6], mats[-1][:, 6:]
    q = np.diag(SCALE**-2)
    p = q.copy()
    for _ in range(10000):
        k = np.linalg.solve(4+b.T@p@b, b.T@p@a)
        update = q+a.T@p@(a-b@k)
        if np.linalg.norm(update-p) < 1e-10:
            break
        p = (update+update.T)/2
    else:
        raise ValueError("Riccati iteration did not converge")
    rho = max(abs(np.linalg.eigvals(a-b@k)))
    assert rho < 1
    return k[0], dict(trim=trim.tolist(), nominal=float(nominal), linearization_pass=bool(gate), rho=float(rho), residual=float(residual), changes=changes,
                      A=a.tolist(), B=b.tolist(), K=k[0].tolist(), linearization_steps=44)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    env = Environment(verified_archive(Path("runs/original/DoubleInvertedPendulum.exe")).extract(XML_MEMBER).decode())
    k, teacher = linearize(env)
    reset_hashes = {}
    teacher_steps = teacher_finished = 0
    for seed in (SEEDS if teacher["linearization_pass"] else []):
        z = env.reset(seed)
        for _ in range(1000):
            z, end, limit = env.step(np.clip(teacher["trim"][-1]-k@(z-np.array(teacher["trim"][:6])), -1, 1))
            teacher_steps += 1
            if end or limit:
                teacher_finished += int(limit and not end)
                break
    teacher.update(steps=teacher_steps, completed=teacher_finished)
    for seed, digest in enumerate(DIGESTS):
        start = time.perf_counter()
        pt, = Path("runs").rglob("*"+digest[:12].upper()+".pt")
        assert hashlib.sha256(pt.read_bytes()).hexdigest() == digest
        actor = load_actor(pt)
        folder = Path("runs/phase2")/digest/"diagnostics"
        folder.mkdir(parents=True, exist_ok=True)
        summary = []
        for initial in SEEDS:
            z = env.reset(initial)
            reset = hashlib.sha256(np.r_[env.data.qpos, env.data.qvel].astype("<f8").tobytes()).hexdigest()
            assert reset_hashes.setdefault(initial, reset) == reset
            rows = []
            for i in range(1000):
                o = env.policy_state()
                h = actor.hidden_layers[0](actor.input_layer(torch.tensor(o).float()).relu()).relu()
                u = actor.mean_layer(h)
                action = u.tanh().item()
                joint = np.r_[env.data.qpos, env.data.qvel]
                state, end, limit = env.step(action)
                terms = [int(max(abs(state[1:3])) < np.pi/18), .2*state[0]**2, .05*action**2]
                rows.append(np.r_[joint,o,h.numpy(),u.item(),action,z,state,end,limit,terms])
                z = state
                if end or limit:
                    break
            trajectory = np.asarray(rows)
            np.savez_compressed(folder/f"{initial}.npz", trajectory=trajectory)
            s = trajectory[:,279:285]
            assert np.allclose(s[-1], state)
            windows = []
            for win in (slice(0,100),slice(-500,None)):
                w = s[win]
                windows.append([w[:,0].mean(),w[:,0].std(),*np.sqrt((w[:,4:]**2).mean(axis=0)),
                                np.mean(abs(trajectory[win,272])>=.95)])
            local = trajectory[::10,273:279]
            summary.append(dict(seed=initial, reset=reset, steps=len(rows), completed=bool(limit and not end),
                                windows=windows, local=int(np.sum((abs(local)<=SCALE).all(axis=1)&(abs(local@k)<=.8)))))
        def policy(z):
            set_state(env,z)
            return actor(torch.tensor(env.policy_state()).float()).item()
        jac = [(policy(d)-policy(-d))/2e-4 for d in np.eye(6)*1e-4]
        a0 = policy(np.zeros(6))
        dx = np.eye(6)[0]*.1
        sym = policy(dx)+policy(-dx)
        report = dict(parent=digest, train_seed=seed, teacher=teacher, episodes=summary, jacobian=jac,
                      origin_action=a0, symmetry_at_10cm=sym, elapsed_s=time.perf_counter()-start)
        (folder/"manifest.json").write_text(json.dumps(report,indent=2))
        print(seed, "origin", a0, "dx",jac[0],"sym",sym,"late signed x",np.mean([r["windows"][1][0] for r in summary]),
              "local",sum(r["local"] for r in summary),"complete",sum(r["completed"] for r in summary))
    print("teacher", teacher)


if __name__ == "__main__":
    main()
