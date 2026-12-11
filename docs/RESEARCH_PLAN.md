# DIP 연구계획 v2 — Reward Engineering + Weight-Space Programming
2026-12-11 | 초기 계획. [독립 검토의 수정 사항](REVIEW.md)이 보상 후보, 선정 기준 및 편집 비교에 우선하며 [Phase 0 기록](PHASE0.md)에 실행 현황을 남긴다.
현재 실행 순서와 선정 기준은 [독립 검토](REVIEW.md)를 우선 적용한다. 아래 내용은 초기 설계와 대조하기 위해 보존한다.

## 0. 연구 질문과 성공 기준
H1: 연속 및 미래 위험 보상은 공식식 직접 학습보다 시드 변경에 강건한가? H2: 동일 SAC Actor에서 LLM이 설계한 가중치 편집은 추가 SAC 대비 적은 환경 스텝/시간으로 공식 점수 및 안정성을 개선하는가? H3: 정상 상태 제어 효율을 해치지 않고 새로운 초기 조건에서도 개선이 유지되는가? 실패 또는 반증도 결과다. 제출용은 허용된 보상함수 변경만 사용; WSP는 승인받기 전까지 독립 연구.
공식 점수 후보 S=Σ[1(|θ1|<π/18 AND |θ2|<π/18)−0.2x²−0.05a²], 1000 step 상한 1000. 실제 각도/경계/종료 및 평가 집계 확인. GUI 중간 reward, 학습 reward, 강의자료 점수는 분리. 두 평가 시드가 독립이며 동일 성공률 p라면 두 번 성공 p²; 훈련 seed 변경은 별도 문제. 정확한 배점/절차를 모르면 두 회 개별 결과와 평균/최솟값 모두 보고.

## P0. 타당성, 실행 환경, 원본 동등성
- 원본 ZIP SHA 확인, 작업 복제본, 원본 EXE/템플릿 보존. CPU/GPU/버전/GUI 옵션 기록. 템플릿 7인자와 단위 확인. 먼저 A로 10–20k step 또는 첫 저장까지 스모크 테스트. `prototype/backup_checkpoints.ps1`로 원본 체크포인트를 안정적 복사(해시 3회 비교), `inspect_checkpoint.py`로 안전 로드/shape/dtype/finite/metadata 검사. 실경로가 다르면 탐색 가정 수정. 학습 종료 전 복사 확인.
- 동역학/관측: MuJoCo XML 및 Python reset/step을 대조, 실제 dt=physics timestep×substeps, 관절 좌표/절대각 변환, qvel clipping/normalization, 관측 순서, action scalar/scale, policy deterministic/stochastic 모드와 종료/점수 로직 확인. 9차원이라는 이유로 Gymnasium 관측을 임의 가정하지 않는다.
- 독립 evaluator는 원본과 동일 XML/물리 버전/초기분포/관측/행동/종료/점수. 같은 초기 상태/행동의 1-step 및 다중 step parity, 가능한 경우 GUI rollout과 비교. 상태오차 1e-5는 제안이며 precision 차이를 기록, 동일 종료와 공식 점수 우선. 불일치 시 원인 해결 전 대규모 학습 금지. 원본 지원 로더로 재생 가능하면 검증, 없으면 별도 viewer. 공식 프로그램 덮어쓰기/재패키징을 기본 경로로 삼지 않는다.
- 산출물: runtime 계약(environment_spec.json), 체크포인트 및 manifest, replay/eval CLI, parity 로그, GUI 스크린샷. P0 gate: 실제 actor 로드와 동일환경 평가 검증 완료. 공식 시험 규칙 미확인 시 독립 연구만 진행.

## P1. 보상 설계/학습/선정
7인자: cart_pos=x, angle1, angle2, cart_linear_vel=v, angle1_vel, angle2_vel, action=a. 각도 라디안, 각속도 rad/s 및 절대각 미분 가정 검증. 실제 함수 코드는 `prototype/`에 있다.
- R0: 공식식 직접 학습, 비교 기준. R1/A: g=exp[−(θ1²+θ2²)/(2σ²)], σ=12°; r=g+0.2I−0.2x²−0.02v²−0.01(ω1²+ω2²)−0.05a². 평가식과 부합하며 작은 각도 오차에도 연속 신호 제공. Gaussian이 큰 각도에서 평탄해지는 단점과 속도 비용의 복구 억제 여부 확인.
- R2/B: σ=15°, τ=.10s, θ̂=θ+τω, x̂=x+.15v, g0/g1 현재/예측 각 Gaussian, s=g0g1. r=.6g0+.6g1−(.03+.17s)x²−(.01+.04s)a²−.05 wrap(θ2−θ1)²−.005(ω1²+ω2²)−2 max(0,|x̂|−.7)². 위험 시 복구에 필요한 이동/힘 비용 완화, 경계 예측. 실제 각속도 및 상대각 규약 확인; 1차 예측은 물리 모델이 아니며 현재 제어 입력의 미래 영향은 포함하지 않음.
- Codex 리뷰에서 normalized quadratic/Huber, 부드러운 threshold, 상단 끝점, signed angle-rate 및 LQR value shaping의 추가 후보를 검토. potential-based shaping이면 γΦ(s')−Φ(s)를 사용해야 하며 템플릿이 현재 상태만 허용하면 구현 불가할 수 있음. 보상 범위/scale 및 terminal 처리 검증. reward hacking(끝에서 정지, 큰 진동, 음수 reward 회피 조기종료)을 확인.
- 비용 적응형 실험: R0/A/B 동일 train seed {0,1,2}, 100k→500k→1M→GUI 허용 최대(이전 추정 5M) successive screening. 벽시계/학습곡선 기반으로 예산 재조정하고 동일 stage 비교; 단기 실패만으로 즉시 탈락 금지. A σ={8,12,18}°, 속도 비용 배율 {.5,1,2}; B σ={12,15,20}°, τ={.05,.10,.15}s, 경계 비용 {1,2,4}. 한 축씩 탐색 후 소수 조합, 전수 격자보다 계산량 관리. 유망 A/B 각 5 train seeds 가능할 때 반복. 단일 우수 seed 모델만 보고하지 않는다.
- 평가 세트: 개발 10000–10049(초기 20개), 편집 20000–20099, 최종 봉인 30000–30199. 제안 번호이며 실제 reset 분포 보존. 모든 후보 공통 초기 상태, deterministic 평가(공식이 stochastic이면 RNG도 고정/기록). 별도 스트레스(각도/속도 외란, 물리 파라미터 변화)는 공식 평가와 분리. 최종 봉인 세트 선택에 쓰지 않음.
- 측정: 공식 점수 평균/중앙값/하위5%/최저, 1000-step 완주율, 동시 각도 만족률(전체 horizon 및 생존구간), 초기 안정화 시간, RMS x/action/ω, saturation rate, 실패 유형, 벽시계/환경 스텝. 우선 완주율 및 하위 성능, 다음 평균점수; 과제 집계 확인 후 우선순위 재검토. 성공률 Wilson CI, paired bootstrap 점수 차이(훈련 seed 군집 의존성 고려). 결과 선택 시 과적합 방지. 생존 못한 step 보상 없음.

## P2. WSP: 진단 → 직접 편집 → 검증
W1 진단: 원본 actor 고정, 성공 및 실패 직전 1–3초 trajectory/activation/출력, 대칭 상태 pairs, 각 입력 민감도·포화·bias drift. 카트 drift, 상단 막대 불안정, 진동, 초기 복구 부족으로 분류. 원인 가설 및 반증 테스트. 가중치 scaling, bias, 방향 제거, 마지막 층 저랭크 변경부터 검토. 뉴런 하나를 물리 의미 하나로 단정 금지. 단순 무작위 perturbation control도 동일 편집 크기로 비교 가능.
W2 모델 기반: z=[x,θ1,θ2,v,ω1,ω2] (각도 규약 일치), o(z) 실제 관측, a=π(o(z)). 평형점 a0와 f(z0,a0)=z0 확인. 실제 discrete step 중앙차분 A=∂f/∂z,B=∂f/∂a; h sweep으로 수치 안정성 검사. J=∂π/∂z (autograd/중앙차분 및 ReLU 활성 경계 비교). controllability/stabilizability, DARE LQR K, Q/R 물리 단위 스케일, a*=clip(−Kz), local region. 폐루프 A+BJ의 spectral radius<1이면 해당 평형 국소 선형 안정성 근거; 포화/비선형 영역/평형 오프셋에는 충분조건 아님. 고유값/step response/초기 상태 복구영역으로 검증.
W2 direct edit: actor deterministic pre-tanh u=W h+b. h를 실제 출력 head 입력에서 수집. 목표 e=atanh(clip(a*,−1+ε,1−ε))−u. 정상상태 보존 샘플 e=0, 취약/평형 상태 보정 샘플 weighted ridge/SVD로 Δ=[ΔW,Δb] 계산 (행 샘플 H, bias column; (HᵀDH+λI)⁻¹HᵀDe). α={.1,.25,.5,1}, λ·보존 가중치 사전 범위 탐색. 입력 상태 전체에서 LQR 적용하지 말고 local validity 및 saturation 검증. 최종 layer만으로 충분치 않으면 activation 방향 및 Jacobian target 제약을 검토. SAC log_std와 mean head 구분, 평가 모드 보존. 직접 선형대수 편집과 gradient fine-tuning/distillation은 명확히 구분.
매 수정 원본 hash/새 hash, 대상 tensor/slice/shape, 수정 norm/비율, 가설, 계산량, 편집 seed, 결과 및 rollback. 정상 상태 성능, 하위 점수, 완주율, 포화, ρ 비교. 편집 시드에서만 채택/폐기. 환경/평가 점수 및 seed 변경 금지. LLM 자체는 진단·프로그램 설계, 행렬 계산은 코드 수행. 선행연구 주장은 독립 원문 검증 후 참고문헌으로 추가하고 일반적 우월성 주장 금지.

## P3. 공정한 비교와 종료
R0/R1/R2, C1 추가 SAC, C2 순수 LQR(독립 기준선), W1 직접 편집, W2 LQR-guided edit, W3 edit+SAC. 가능하면 같은 checkpoint와 동일 학습 budget; actor-only이면 full resume 대신 동일 warm start로 C1/W3를 비교하고 한계 기록. LLM 추론/수정 횟수, 환경 스텝, CPU/GPU 시간까지 보고. 최종 모델 및 계수 동결 후 신규 200 seeds 한 번만 평가; 사용자의 실제 두 번 평가 규칙은 별도. 최종 결과가 나쁘면 이전 모델로 롤백. 공식 규칙이 reward-only면 최고의 R1/R2 제출 전략으로 종료.
산출물: config, run registry CSV(run_id,reward,train_seed,eval_seed,checkpoint_sha,step,score,survival_steps,angle_fraction,rms_x,rms_action,termination,walltime), trajectory logs, checkpoint diff, eigenvalues, score ECDF/boxplots, failure maps, cost table, report와 재현 명령. 파일 구조/실험 로그는 Codex 리뷰에서 확정. 각 phase gate 통과 여부와 남은 제약을 명시. 실행한 것만 완료로 표시.
