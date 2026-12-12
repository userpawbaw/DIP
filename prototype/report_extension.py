from pathlib import Path
import csv, hashlib, statistics as st
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("runs/extension")
scores = {}
resets = {}
rows = []
for folder in sorted(root.iterdir()):
    method, seed = folder.name.split("-")
    pt = folder / "latest.pt"
    model = torch.load(pt, weights_only=True, map_location="cpu")
    assert model["seed"] == int(seed) and model["step"] == 100000
    digest = hashlib.sha256(pt.read_bytes()).hexdigest()
    data = list(csv.DictReader((folder / "eval.csv").open()))
    assert sorted(int(r["eval_seed"]) for r in data) == [*range(5), *range(10000,10050)]
    for r in data:
        assert r["checkpoint_sha256"] == digest
        assert resets.setdefault(r["eval_seed"], r["reset_sha256"]) == r["reset_sha256"]
    dev = [r for r in data if int(r["eval_seed"]) >= 10000]
    def mean(f):
        return st.mean(f(r) for r in dev)
    score = mean(lambda r: float(r["lecture_score"]))
    scores[method,int(seed)] = score
    rows.append(f"|{method}|{seed}|{score:.3f}|{sum(r['completed']=='True' for r in dev)}/50|{mean(lambda r:1000-int(r['angle_hits'])):.3f}|{mean(lambda r:.2*int(r['steps'])*float(r['rms_x'])**2):.3f}|{mean(lambda r:.05*int(r['steps'])*float(r['rms_action'])**2):.3f}|")
for seed in range(3):
    path = Path(f"runs/phase1-r0-s{seed}/eval-100000.csv") if seed else Path("runs/phase1-r0-s0-100000.csv")
    dev = [r for r in csv.DictReader(path.open()) if int(r["eval_seed"]) >= 10000]
    assert all(resets[r["eval_seed"]] == r["reset_sha256"] for r in dev)
    scores["baseline", seed] = st.mean(float(r["lecture_score"]) for r in dev)
fig, ax = plt.subplots(figsize=(7,4),layout="constrained")
notes = []
for new, old, seeds in [("A","baseline",[3,4]),("B","B0",[0,1,2]),("cart","baseline",[0,1,2])]:
    delta = [scores[new,s]-scores[old,s] for s in seeds]
    label = f"{new} - {old}"
    ax.plot(seeds,delta,"o-",label=label)
    notes.append(f"- {label}, 시드 {seeds}의 평균 점수 차이 " + ", ".join(f"{v:+.3f}" for v in delta))
ax.axhline(0,color="gray")
ax.set(xlabel="Training seed",ylabel="Development score difference",xticks=range(5))
ax.legend()
fig.savefig("docs/figures/extension.png",dpi=150)
report = ["# 추가 병렬 실험 결과","", "13개 모델 각각 100k 학습. 모델 해시, 훈련 시드, 스텝, 55개 평가 초기 상태를 대조했다. 표는 공통 개발 조건 50개의 평균이다. 각도 열은 1000에서 각도 득점 횟수를 뺀 값이다.","","|보상|시드|강의 점수|완주|각도 손실|카트 손실|행동 손실|","|---|---:|---:|---:|---:|---:|---:|",*rows,"",*notes,"","![시드별 비교](figures/extension.png)","","cart의 대조군은 이전 GUI 실행이며 나머지 두 비교는 같은 worker 실행 방식이다. 봉인 세트는 사용하지 않았다. 재현은 저장소 루트에서 가상환경 Python으로 prototype/report_extension.py를 실행한다."]
Path("docs/EXTENSION_RESULTS.md").write_text("\n".join(report)+"\n",encoding="utf-8")
print("\n".join(rows+notes))
