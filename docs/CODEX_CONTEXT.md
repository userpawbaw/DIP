# Codex 인수인계 — 이중 역진자 제어 프로젝트
2026-12-11 | 지능제어 Term Project 2 | 상태: 연구 설계 완료, 실제 학습 전

## 사용자 의도 및 배경
사용자는 전기전자공학 학부생으로, 지능제어 수업의 주행 프로젝트와 별개로 교수님이 제공한 Windows DIP Balancing GUI에서 보상함수를 설계해 높은 평가 점수를 얻고자 한다. 팀원 의견상 학습 시드 또는 평가 시드 변경에 실패할 가능성을 우려하지만 아직 직접 측정한 것은 아니다. 사용자가 최근 관심을 가진 Weight-Space Programming(WSP)은 초벌 경사하강법 학습 후 LLM이 가중치 공간을 분석하고 구조적 편집을 수행하는 접근이다. 목적은 ① 보상함수 A/B를 설계·학습하여 좋은 후보 선정, ② 우수 체크포인트의 취약한 제어 특성을 가중치 직접 편집으로 개선, ③ 추가 SAC와 성능/비용 비교. 기존 계획을 그대로 집행하는 것이 아니라 Codex가 원본 자료 및 코드로 독립 재검토하고 발전 방향과 현실적 실험 우선순위를 확정한 뒤 순차 실행한다. 목표는 성능을 높이는 것이지 WSP 우월성을 입증하도록 결과를 끼워 맞추는 것이 아니다.

## 자료와 근거의 위계
- 원본 `W13_Reward_Engineering (1).pdf` pp.28–32: p.29 DIP balancing, 링크 각각 0.6m, 입력 [-1,1], 제어 주기 0.02s, 1000 step, 상단 끝점 높이 ≤1.0m 종료. p.31 단일 역진자 설명 및 카트 ±1m 제한; p.32 제목 SwingUp이나 두 막대 평가식. 문서 간 혼재를 명시하고 실제 평가 절차 확인. p.32 점수는 매 step 두 절대각 모두 ±π/18 이내면 +1, 위치 0.2x², 입력 0.05a² 감점. 두 회 평가의 집계 및 seed 종류는 사용자가 구두로 전달받았으나 미확인.
- 원본 `DIP(Balancing).zip`: DoubleInvertedPendulum.exe(158,569,034 bytes), reward_function.py(232 bytes, `reward = ??` 템플릿). 원본 유지, 작업 복제본만 수정. PDF와 ZIP은 `sources/` 또는 사용자가 PC에서 제공하는 경로에서 확보. 공개 repo에 원본 배포 권한 불확실하면 올리지 않는다.
- 이전 정적 분석에서 PyInstaller/Python 3.11, MuJoCo 3.3.7 추정, pendulum_app.environment/learning/storage/viewer/worker/checker_score, inverted_double_pendulum.xml 및 latest.pt 관련 문자열 확인을 보고했다. SAC, 9차원 관측, ReLU 256 기반 Actor, tanh 출력, 5M steps, batch 256, replay buffer 1M, 중간 평가 5k step/5 episodes는 이전 분석 후보값으로 런타임 재검증 필요. 체크포인트 키 후보: format_version, step, seed, algorithm, hidden_dims, critic_hidden_dims, state_dim, action_dim, environment, actor. Critic/optimizer/replay 저장 여부 미확정.
- XML 정적 확인 보고: RK4, timestep 0.01, custom frame_skip 2, slider range [-1,1], damping .05, gear 500, ctrlrange [-1,1]. 이전 답변에서 frame_skip=5(0.05s)도 언급되었으므로 Python 클래스가 재정의하는지 반드시 실측. 8차원 슬라이드 vs 9차원 정책 관측, 상대관절/절대각과 각속도, GUI 위치 비용 .1 추정 vs 공식 .2, reset/termination, reward 인자 및 action 실제 scalar 여부도 재검증.
- `%TEMP%/InvertedPendulum-*/latest.pt` 추정, 종료 시 삭제 가능. viewer가 정책 bytes를 읽는 정적 단서는 있으나 편집 체크포인트 로딩/GUI 재생은 미실행. Actor-only라면 완전 SAC resume 불가. 프로그램 내부를 우회하여 공식 평가 절차를 변경하지 않는다.
- 이전 계획 및 프로토타입은 참고용, 유한값/가상 체크포인트 테스트만 보고됨. Windows GUI, PowerShell, 실제 .pt, 독립 evaluator, LQR, WSP 및 성능 결과 모두 미검증. 숫자와 가설을 사실처럼 보고하지 말 것.

## Codex 첫 작업 (리뷰 먼저)
1. repo와 사용자의 원격 Windows 세션/파일 접근 확인. 원본 SHA256을 manifest와 비교하고 원본 별도 보존. CPU/GPU/RAM, Python, torch, MuJoCo, 디스크, GUI 설정 및 예상 학습량 확인. 사용자가 이미 열어 둔 다른 작업을 건드리지 않는다. 접근 불가 시 이유/필요한 최소 조치 보고.
2. PDF p.29/31/32와 템플릿, 가능하면 원본 코드·정적 분석 근거 재검토. 과제 규칙, 시드 종류(훈련 재학습 vs 평가 초기 조건), 점수 집계 및 제출 형식 확인 항목 제시. GUI 화면 캡처, runtime 사실/가설 표 작성.
3. `docs/RESEARCH_PLAN.md` 비판적 검토: reward A/B의 단위와 범위, 초기 보상 희소성, 포화/속도 비용, 상대각, 예상 복구영역, 계산량, 선택 편향, baseline 공정성, WSP 진단 가능성/한계. 필요하면 보상 후보와 실험 예산을 개선하고 `docs/REVIEW.md`에 변경 전후와 근거 기록. 사용자의 목표를 유지하되 대안(CEM/제어기 distillation 등)은 별도 비교로 명명.
4. 리뷰 결과를 사용자에게 제시한 후 Phase 0부터 순차 실행. 먼저 10–20k step 또는 첫 checkpoint까지 스모크 학습, 실제 보상 로딩 확인, 원본 백업 및 읽기 전용 검사. 원본 GUI와 동일 행동/종료/점수 검증 전 대규모 학습 금지. 승인 없는 평가 규칙 수정, 원본 EXE 교체, 공개 업로드 금지. 편집 모델 공식 사용 승인 전에는 연구용만.
5. 각 단계 이후 실행 명령, 변경 파일, 실제 시간/환경 스텝, 결과 표/그래프, 실패·제약, 다음 단계 및 git commit 기록. 실행하지 않은 실험은 명시. 연구 중 발생한 아티팩트는 비공개 로컬 폴더에 저장하고 원본/검증 데이터 분리. 사용자가 원하면 작은 단계 단위로 진행한다.

## 현재 인계 상태
완료: 계획, 후보 3종, 체크포인트 복사 및 검사 도구 작성. 미완료: 실제 Windows 작업 전체. 현재 ChatGPT 채팅은 PC를 직접 제어하지 못했으나 사용자는 Codex에서 원격 컴퓨터 세션이 보인다고 함. Codex도 실제 접근 가능 여부 확인 필요. 교수 평가용 가중치 편집 허용 여부 미확인. 우선순위는 공식 보상함수 제출용의 성능과 안정성을 확보하는 것; WSP는 별도 탐색 트랙. 최종 평가용 시드는 편집/선택에 노출하지 않는다.
