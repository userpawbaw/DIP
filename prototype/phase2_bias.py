"""Phase 2 exploratory scalar head edit, with paired selection and validation."""
import copy
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from evaluate_dip import Environment, XML_MEMBER, load_actor, rollout, verified_archive
from phase2_diagnose import DIGESTS, SEEDS, set_state


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    env = Environment(verified_archive(Path("runs/original/DoubleInvertedPendulum.exe")).extract(XML_MEMBER).decode())
    for seed, digest in enumerate(DIGESTS):
        pt, = Path("runs").rglob("*"+digest[:12].upper()+".pt")
        assert hashlib.sha256(pt.read_bytes()).hexdigest() == digest
        parent = load_actor(pt)
        base = Path("runs/phase2")/digest
        folder = base/"bias_v1"
        folder.mkdir(exist_ok=True)
        teacher = json.loads((base/"diagnostics/manifest.json").read_text())["teacher"]
        trim = np.array(teacher["trim"])
        if seed == 0:
            for initial in SEEDS:
                z = env.reset(initial)
                trace = []
                for step in range(1,1001):
                    raw = trim[-1]-np.dot(teacher["K"], z-trim[:6])
                    z, end, limit = env.step(np.clip(raw,-1,1))
                    trace.append((step, raw, *z))
                    if end or limit:
                        break
                if end:
                    np.savetxt(folder/f"teacher-failure-{initial}.csv",trace,delimiter=",",
                               header="step,raw_action,x,angle1,angle2,v,w1,w2",comments="")
                    print("failure",initial,step,"first post-step miss",next((i for i,a,x,p,t,*_ in trace if max(abs(p),abs(t))>=np.pi/18),None),
                          "first clipped",next((i for i,a,*_ in trace if abs(a)>1),None),flush=True)
        set_state(env,trim[:6])
        u = np.arctanh(parent(torch.tensor(env.policy_state()).float()).item())
        delta = np.arctanh(trim[-1])-u
        random_sign = np.random.default_rng(4100+seed).choice([-1,1])
        cache = {}
        def evaluate(change, seeds):
            key = (float(change), seeds.start)
            if key in cache:
                return cache[key]
            actor = copy.deepcopy(parent)
            actor.mean_layer.bias.add_(float(change))
            start = time.perf_counter()
            rows = [rollout(env,actor,i) for i in seeds]
            with (folder/f"eval-{seeds.start}-{change.hex()}.csv").open("w",newline="") as f:
                writer = csv.DictWriter(f,fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            cache[key] = rows
            return rows
        def summary(rows):
            return sum(r["completed"] for r in rows),statistics.mean(r["lecture_score"] for r in rows)
        select = range(20010,20020)
        valid = range(20020,20100)
        baseline = evaluate(0.,select)
        reference = evaluate(0.,valid)
        for method, direction in [("bias",delta),("random",random_sign*abs(delta))]:
            options = [0., float(.25*direction),float(direction)]
            candidates = [evaluate(v,select) for v in options]
            eligible = [i for i,rs in enumerate(candidates) if summary(rs)[0]>=summary(baseline)[0]]
            best = max(eligible,key=lambda i:(summary(candidates[i])[1],-i))
            result = evaluate(options[best],valid)
            assert all(a["reset_sha256"]==b["reset_sha256"] for a,b in zip(reference,result))
            ck = torch.load(pt,weights_only=True)
            ck["actor"]["mean_layer.bias"] += options[best]
            dest = folder/(method+".pt")
            torch.save(ck,dest)
            loaded = load_actor(dest)
            for name,param in loaded.named_parameters():
                expected = parent.state_dict()[name]
                if name == "mean_layer.bias":
                    expected = expected + options[best]
                assert torch.equal(param,expected)
            diff = summary(result)[1]-summary(reference)[1]
            record = dict(parent=digest,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                          method=method, changes=options,selection=list(map(summary,candidates)),selected=best,
                          validation=summary(result),baseline=summary(reference),difference=diff)
            (folder/(method+".json")).write_text(json.dumps(record,indent=2))
            print(seed,method,best,options[best],summary(result),diff,flush=True)


if __name__ == "__main__":
    main()
