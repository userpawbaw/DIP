"""Report paired score and cost comparisons from the frozen evaluation."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase3_sealed import MANIFEST, ROOT, SEEDS

METHODS = ("parent", "bias", "random", "sac")
LABELS = ("Parent", "Bias correction", "Random sign", "SAC")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def steps(paths):
    return sum(int(r["steps"]) for path in paths for r in read(path))


def main():
    contract = json.loads(MANIFEST.read_text())
    scores = np.empty((3, 4, len(SEEDS)))
    completed = np.zeros((3, 4), dtype=int)
    resets = None
    lines = ["# Phase 3 봉인 평가", "", "세 부모와 네 방법을 각 200개 공통 초기 상태에서 평가했다. 방법별 평균은 부모 셋에 같은 가중치를 준다. 각도 손실은 1000에서 각도 득점 횟수를 뺀 값이다. 개발 및 선택 절차는 [동결 기록](PHASE3_FREEZE.md)에 있다.", "",
             "|부모 시드|방법|평균 점수|완주|최저|하위 5%|카트 손실|각도 손실|행동 손실|", "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model in contract["models"]:
        seed, method = model["seed"], model["method"]
        j = METHODS.index(method)
        rows = read(ROOT / "sealed" / f"{seed}-{method}.csv")
        assert [int(r["eval_seed"]) for r in rows] == list(SEEDS)
        assert all(r["checkpoint_sha256"] == model["sha256"] for r in rows)
        current = [r["reset_sha256"] for r in rows]
        resets = current if resets is None else resets
        assert current == resets
        scores[seed, j] = [float(r["lecture_score"]) for r in rows]
        s = scores[seed, j]
        completed[seed, j] = sum(r["completed"] == "True" for r in rows)
        cart = np.mean([.2*int(r["steps"])*float(r["rms_x"])**2 for r in rows])
        effort = np.mean([.05*int(r["steps"])*float(r["rms_action"])**2 for r in rows])
        angle = np.mean([1000-int(r["angle_hits"]) for r in rows])
        assert abs(s.mean()-(1000-cart-effort-angle)) < 1e-8
        lines.append(f"|{seed}|{method}|{s.mean():.3f}|{completed[seed,j]}/200|{s.min():.3f}|{np.quantile(s,.05):.3f}|{cart:.3f}|{angle:.3f}|{effort:.3f}|")
    rng = np.random.default_rng(20261212)
    train = rng.integers(3,size=(20000,3,1))
    evaluation = rng.integers(len(SEEDS),size=(20000,1,len(SEEDS)))
    lines.extend(["", "## 짝지은 점수 차이", "", "구간은 훈련 부모와 초기 상태를 각각 복원추출한 탐색적 95% 백분위 구간이다. 200개 초기 상태를 사용해도 독립 훈련 부모는 세 개다.", "",
                  "|비교|시드 0|시드 1|시드 2|평균|95% 구간|", "|---|---:|---:|---:|---:|---:|"])
    fig, ax = plt.subplots(figsize=(7.1,4.1),layout="constrained")
    for i,j in ((1,0),(2,0),(3,0),(1,3),(1,2)):
        delta = scores[:,i]-scores[:,j]
        means = delta.mean(axis=1)
        lo,hi = np.quantile(delta[train,evaluation].mean(axis=(1,2)),[.025,.975])
        lines.append(f"|{METHODS[i]} − {METHODS[j]}|"+"|".join(f"{v:+.3f}" for v in means)+f"|{delta.mean():+.3f}|[{lo:+.3f}, {hi:+.3f}]|")
        if j==0:
            ax.plot(range(3),means,"o-",label=LABELS[i])
    ax.axhline(0,color="gray",linewidth=.8)
    ax.set(xlabel="Parent training seed",ylabel="Paired score change vs parent",xticks=range(3))
    ax.legend()
    fig.savefig("docs/figures/phase3-sealed.png",dpi=160)
    lines.extend(["","![봉인 평가의 부모별 점수 차이](figures/phase3-sealed.png)","","## 실제 추가 전이 수","","|부모 시드|Bias 선택|무작위 선택|SAC 후보 선택|SAC 학습|","|---:|---:|---:|---:|---:|"])
    for seed, model in enumerate(m for m in contract["models"] if m["method"]=="parent"):
        base = ROOT / model["sha256"]
        bias = base / "bias_v1"
        usage = []
        for method in ("bias","random"):
            record = json.loads((bias / f"{method}.json").read_text())
            usage.append(steps(bias/f"eval-20010-{float(v).hex()}.csv" for v in record["changes"][1:]))
        sac = steps((base/"sac_v1").glob("selection-*.csv"))
        lines.append(f"|{seed}|{usage[0]}|{usage[1]}|{sac}|50000|")
    lines.extend(["","무편집의 선택 평가와 부모 진단은 공통비다. 내부 검증 및 봉인 평가 전이는 위 후보 구축 비용에서 제외했다. 편집과 무작위 후보가 같았던 부모에서는 캐시를 공유했으며 표는 각 방법을 독립적으로 구축할 때 귀속되는 선택 전이 수다.",""])
    lines.extend([
        "## 해석",
        "",
        "- 세 방법 모두 600/600 완주했다. Bias의 개선은 시드 1·2에서 카트 비용이 줄면서 발생했다. 시드 0에서는 반대로 카트 비용과 하위 점수 손실이 늘었다. SAC는 세 부모에서 평균 점수와 하위 5% 점수를 모두 개선했다.",
        "- Bias 교정은 후보 구축에 20k 전이를 써서 +0.849점, SAC는 70k 전이로 +1.651점을 얻었다. 각각의 절차가 소비한 전이와 얻은 점수의 비교다. 똑같은 20k에서 SAC가 어느 점수를 내는지는 이 실험에서 측정하지 않았다. 벽시계 비교용 bias 측정치도 없다.",
        "- 무작위 부호가 두 부모에서 교정 방향과 일치했고, 나머지 한 부모에서는 원본이 선택됐다. 이 대조에서는 진단 기반 방향이나 LLM의 추가 기여를 입증할 수 없다. 모집단 우열 추정에는 부모와 SAC 재시작 시드의 추가 반복이 필요하다.",
        "",
        "평가 계약과 모델 SHA256은 봉인 평가 전에 커밋했다. 집계와 그래프는 보존된 CSV에 대해 가상환경에서 `prototype/report_phase3_sealed.py`를 실행해 재현한다.",
        "",
    ])
    Path("docs/PHASE3_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    print("Wrote docs/PHASE3_RESULTS.md and docs/figures/phase3-sealed.png")


if __name__ == "__main__":
    main()
