"""Sequential actor-only warm starts using the release's SAC and environment."""
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from check_dip_parity import reference_modules
from evaluate_dip import Environment, XML_MEMBER, load_actor, rollout, verified_archive
from phase2_diagnose import DIGESTS
from reward_baseline import your_reward_function


def run(index, digest):
    pt, = Path("runs").rglob("*"+digest[:12].upper()+".pt")
    assert hashlib.sha256(pt.read_bytes()).hexdigest() == digest
    base = Path("runs/phase2")/digest
    folder = base/"sac_v1"
    folder.mkdir(exist_ok=False)
    archive = verified_archive(Path("runs/original/DoubleInvertedPendulum.exe"))
    xml = archive.extract(XML_MEMBER)
    (folder/"assets").mkdir()
    (folder/"assets/inverted_double_pendulum.xml").write_bytes(xml)
    environment, learning, _ = reference_modules(archive,folder)
    learning.configure_cpu()
    seed = 5100+index
    env = environment.make_environment("double",seed)
    agent = learning.SAC(seed=seed,state_dim=9,action_limit=1.)
    checkpoint = torch.load(pt,weights_only=True)
    agent.actor.load_state_dict(checkpoint["actor"])
    assert all(torch.equal(v,checkpoint["actor"][k]) for k,v in agent.actor.state_dict().items())
    assert agent.replay.size == 0 and not agent.actor_optimizer.state
    rng = np.random.default_rng(seed+3)
    evaluation = Environment(xml.decode())
    def obs(state):
        return environment.policy_observation(env,state,9)
    def evaluate(path,seeds,name):
        actor = load_actor(path)
        rows = [rollout(evaluation,actor,s) for s in seeds]
        with (folder/(name+".csv")).open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        return rows
    def summarize(rows):
        return [sum(r["completed"] for r in rows),float(np.mean([r["lecture_score"] for r in rows]))]
    select = range(20010,20020)
    baseline = evaluate(pt,select,"parent-selection")
    candidates = [(0,pt,summarize(baseline))]
    o = obs(env.reset())
    started = time.perf_counter()
    for step in range(1,50001):
        a = rng.uniform(-1,1,1) if step<=10000 else agent.action(o,explore=True)
        state, terminated, truncated = env.step(a)
        nxt = obs(state)
        reward = your_reward_function(*state,float(a[0]))
        agent.replay.push(o,a,reward,nxt,terminated)
        o = nxt
        if step>=4000 and step%50==0:
            for iteration in range(50):
                agent.update()
                if step==4000 and iteration==0:
                    assert agent.actor_optimizer.state and any(
                        not torch.equal(v,checkpoint["actor"][k]) for k,v in agent.actor.state_dict().items())
        if terminated or truncated:
            o = obs(env.reset())
        if step in (25000,50000):
            path = folder/f"sac-{step}.pt"
            torch.save(dict(checkpoint,actor=agent.actor.state_dict(),step=step,seed=seed),path)
            rows = evaluate(path,select,f"selection-{step}")
            assert [r["reset_sha256"] for r in rows]==[r["reset_sha256"] for r in baseline]
            candidates.append((step,path,summarize(rows)))
        if step%5000==0:
            print(index,step,round(time.perf_counter()-started,1),flush=True)
    eligible = [c for c in candidates if c[2][0]>=candidates[0][2][0]]
    best = max(eligible,key=lambda c:(c[2][1],-c[0]))
    rows = evaluate(best[1],range(20020,20100),"validation")
    with (base/"bias_v1"/"eval-20020-0x0.0p+0.csv").open() as f:
        ref = list(csv.DictReader(f))
    assert [r["reset_sha256"] for r in rows]==[r["reset_sha256"] for r in ref]
    result = dict(parent=digest,seed=seed,candidates=[(s,v) for s,p,v in candidates],
                  selected=best[0],validation=summarize(rows),
                  delta=float(np.mean([r["lecture_score"]-float(b["lecture_score"]) for r,b in zip(rows,ref)])))
    (folder/"result.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=="__main__":
    for index,digest in enumerate(DIGESTS):
        run(index,digest)
