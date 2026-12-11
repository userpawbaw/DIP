# Phase 0 실행 기록 · 2026-12-11

클라우드 작업은 `bfef8a9`에서 정적 보상 단면까지 수행했다. 이어서 로컬 Windows에서 원본을 확인하고, 시드 0으로 GUI 10,000스텝 학습, 두 체크포인트 백업 및 원본 뷰어 재생, 독립 평가기 동등성 검사를 완료했다.

## 정적 보상 단면

프로젝트 루트에서 Python과 matplotlib로 아래 명령을 실행한다.

```sh
python prototype/reward_sections.py
```

각도 0–30°의 301점, 각속도 0–10 rad/s의 101점, 보상 4개를 평가했다. 다른 인자는 0이며 초기 상태 분포를 표본추출하지 않았다. 첫 실행 약 2.5초. GUI에 넣는 margin 후보는 prototype/reward_margin.py 단일 파일로 동작한다. 별도로 0, 10° 바로 아래/경계/바로 위, 0.7 rad에서 부호와 어느 링크가 기울었는지를 바꾼 30개 입력에서 R0와의 차이가 설계한 보너스와 오차 1e-14 이내였다.

|보상|정지 수직|수직, 두 각속도 +8 rad/s|
|---|---:|---:|
|R0|1.0000|1.0000|
|A|1.2000|−0.0800|
|B|1.2000|−0.0399|
|R0 + 각도 보너스|1.2000|1.2000|

![각도와 각속도에 대한 보상 단면](figures/reward-sections.png)

속도만 바꿔도 A와 B의 부호가 뒤집힌다. 이 영역을 실제로 방문하는 빈도, 같은 상태에서 제동할 때와 복구할 때의 장기 반환은 미측정이다. 정적 단면으로 후보의 생존율이나 순위를 추론할 수 없다.

## 원본과 Windows 실행

- 첨부 강의자료와 [배포 릴리스](https://github.com/userpawbaw/DIP/releases/tag/dat)의 `DIP.Balancing.zip`은 manifest SHA256과 일치했다. ZIP에는 158,569,034바이트 EXE 및 232바이트 보상 템플릿이 있다. 원본 및 작업 복제 EXE SHA256은 `c2895b26517acfddd7f28666b173ec4bf0f23ca628bea8a0d3e08e9d1521befe`, 내장 XML은 `2b4eadf03bd79a8772abd4c1a626b5755747f841801a694ea9528cc49211ba46`이다. 작업 복제본의 reward override에 `reward_margin.py`를 지정했다. 콜백 SHA256은 `8a2820f3f3e076106e63b9e34c3b97e5b50fb4e07269e8d02a67668719a3cf0c`이다.
- Windows 호스트는 Ryzen 5 3600, 12 스레드, RTX 3070 8 GiB다. 원본에 Python 3.11과 MuJoCo 3.3.7이 내장되어 있으며, 별도 평가 환경은 CPython 3.11.9 x64, MuJoCo 3.3.7, PyTorch 2.8.0+cpu, NumPy 2.4.6, PyInstaller 6.17.0으로 검증했다. 배포 파일은 CPU PyTorch 라이브러리를 포함한다. 테스트 중 두 저장 사이 간격은 약 97초(약 52스텝/s)였으며, 전체 0.9M 실험에 선형 적용하면 약 4.8시간이다. 정책 수집 전 warmup 구간이고 GUI 평가와 저장을 포함한 구간 속도이므로 P1 실측으로 갱신한다.
- 원본 임시 폴더와 sandbox `$env:TEMP`가 달라 백업 실행 시 사용자 TEMP를 명시했다. 5,000 및 10,000 파일을 저장 중 해시 일치 확인 후 로컬 보존했다. 두 파일의 안전 로드에서 SAC v3, `[256,256]`, 9→1, 유한 float32 68,866개, mean/log-std head를 확인했다. actor 외에 학습 재개에 필요한 critic, optimizer, replay는 저장되지 않는다. GUI `View`에서 Step 10,000 재생을 확인했다. GUI 캡처, 백업, 원본과 원시 평가 CSV는 로컬 `runs/`에 있다.

|저장 시점|체크포인트 SHA256|GUI 이력 평균 / 최저 / 최고|
|---:|---|---:|
|5,000|`5c7ad1719fc2fa3cf58526832a319dbaa6e85450e47f174866a2b54856d2c04d`|196.23 / 100.77 / 278.79|
|10,000|`3e78ef6e218ff97c116d4f33d29cfa51157b15eaf0bf051645aeb24d8319516c`|6349.87 / 839.65 / 9347.58|

## 환경 계약과 평가기 검증

강의자료 29쪽은 두 막대 각 0.6 m, 입력 ±1, 끝점 높이 1 m 이하 종료와 1000스텝을 명시한다. 프로그램은 이를 따르지만 제어 시간은 0.05 s(0.01 s RK4 × Python의 5 substeps)이며 29쪽의 0.02 s 및 XML의 `frame_skip=2`와 다르다. 31쪽의 카트 범위 종료는 단일 역진자 설명이다. 배포 DIP에서는 슬라이더에 ±1 m의 물리적 제약이 있고 종료는 끝점 높이로 결정된다. 32쪽은 제목에 SwingUp이라고 적으면서 두 절대각의 엄격한 ±10° 조건과 위치·행동 비용 0.2·0.05를 제시한다.

배포 DIP의 GUI 이력은 학습 콜백이나 강의 점수 대신 생존 10점에서 끝점 위치와 관절 속도 비용을 뺀 benchmark를 합산한다. 내장 checker 기본 위치 비용은 0.1이다. 독립 평가기는 동일 궤적에 강의 점수(0.2), checker 기본(0.1), GUI benchmark를 함께 기록한다. GUI benchmark에는 마지막 전이도 포함된다. 전체 좌표, reset 분포, 관측 순서 및 clipping은 [환경 계약](environment_spec.json)에 기록했다. GUI 이력의 고정 reset seed는 0–4이고 교수님 실제 두 회 평가의 seed·집계는 확인이 필요하다.

동등성 검사에서 SHA256을 검증한 EXE의 원본 환경·정책·checker 모듈을 기준으로 사용했다. 독립 평가기의 물리 상태, 두 관측, 정책 출력, checker·benchmark 점수를 두 체크포인트 각각 11개 사례에서 비교했다. 포화 입력을 포함한 고정 행동열 다섯 개, actor rollout 다섯 개, 시간 제한 경계 하나다. 물리 상태·관측·행동의 최대 절대 오차는 0이고, 점수 오차는 1.37×10⁻¹² 이하였다. 종료 및 시간 제한이 일치했다. checker의 두 각도 경계 바로 아래, 경계, 바로 위의 사례도 검증했다. 두 체크포인트의 GUI 평균·최저·최고는 표시 정밀도(소수 둘째 자리)까지 재현했다.

## 초기 상태에 따른 성능 차이

|훈련 스텝|평가 seed|완주|강의 점수 평균 / 중앙값 / 최저|평균 생존 스텝|
|---:|---|---:|---:|---:|
|5,000|GUI 0–4|0/5|12.69 / 9.94 / 2.97|22.2|
|5,000|개발 10000–10019|0/20|11.18 / 10.90 / 1.98|20.6|
|10,000|GUI 0–4|3/5|632.14 / 928.81 / 79.64|679.8|
|10,000|개발 10000–10019|5/20|311.82 / 110.05 / 58.60|338.5|

![개발 시드별 강의 점수 분포와 생존 스텝](figures/phase0-smoke.png)

10,000스텝 정책은 개발 시드 중 5개를 완주했고, 나머지 15개는 70–221스텝 사이에 종료됐다. 개발 시드의 평균 에피소드 내 카트 RMS는 0.54 m였다. 점수의 큰 격차는 평균만으로 가려질 수 있다. 이 시험은 훈련 시드 한 개와 보상 한 종류를 사용했고, 데이터 수집은 10,000스텝까지 무작위 행동이었다. 훈련 시드 강건성, 보상 간 우열, WSP 편집 효과는 후속 실험의 대상이다. 편집·봉인 seed는 사용하지 않았다.

## 재현과 단계 판정

작업 폴더에서 Python 3.11 x64 가상환경을 사용한다. 아래 PowerShell의 `$exe`, `$pt`, `$first`는 각각 해시가 일치하는 작업 복제 EXE, 10,000 및 5,000스텝 체크포인트 경로다.

```powershell
$python = './.venv/Scripts/python.exe'
& $python -m pip install 'mujoco==3.3.7' 'numpy==2.4.6' 'pyinstaller==6.17.0' matplotlib
& $python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
& ./prototype/backup_checkpoints.ps1 -TempRoot ([Environment]::GetEnvironmentVariable('TEMP','User')) -OutputDir runs/gui-smoke-checkpoints
# Run the following from another shell after checkpoints are backed up.
& $python prototype/inspect_checkpoint.py $pt
& $python prototype/check_dip_parity.py $exe $pt
$seeds = @(0..4) + @(10000..10019)
& $python prototype/evaluate_dip.py $exe $first --seeds $seeds --csv runs/eval-5k.csv
& $python prototype/evaluate_dip.py $exe $pt --seeds $seeds --csv runs/eval-10k.csv
& $python prototype/plot_smoke.py runs/eval-5k.csv runs/eval-10k.csv docs/figures/phase0-smoke.png
```

독립 연구용 Phase 0 동등성 기준을 통과했다. P1은 원본 GUI에서 R0·A·R0+각도 보너스를 같은 훈련 seed 블록과 예산으로 비교한다. 10,000스텝의 단일 모델은 시험 학습 산출물로 기록한다. 공식 제출용 모델 선정은 교수 평가 절차를 확인한 뒤 진행하고, 직접 편집 모델은 독립 연구에서만 사용한다.
