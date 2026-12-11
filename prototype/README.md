# DIP Phase 0 — Windows 시작 가이드

실제 Windows의 GUI 시험과 독립 평가기 실행 명령은 [Phase 0 기록](../docs/PHASE0.md)에 있다. 아래는 초기 인수인계 가이드다.

1. 교수님 원본 ZIP은 별도 보관하고, 작업 폴더에 압축을 푼다. 이 도구 ZIP도 별도 폴더에 푼다.
2. 원본 `reward_function.py`는 `reward = ??` 템플릿이므로 그대로 실행하지 않는다. 작업 폴더에 원본을 `reward_function_original.py`로 보존하고, 이 도구의 `reward_A.py`를 복사해 `reward_function.py`로 이름을 바꾼다. (첫 시험용으로 A를 선택했다. 실제 학습 후보 비교는 이후.)
3. 도구 폴더에서 PowerShell을 열고 `powershell -NoProfile -ExecutionPolicy Bypass -File .\backup_checkpoints.ps1` 실행. 이 옵션은 해당 프로세스에만 적용된다. 도구는 임시 폴더의 `InvertedPendulum-*\latest.pt`를 찾아 별도 복사하고 SHA256을 기록한다. 원본 파일은 변경하지 않는다. 해당 폴더명이 실제 실행과 다르면 자동 백업이 동작하지 않을 수 있다.
4. 원본 `DoubleInvertedPendulum.exe`를 작업 폴더에서 직접 실행. 학습량 설정이 가능하면 10,000~20,000 스텝, Seed 0 또는 설정 가능한 하나의 시드를 사용한다. 최소 첫 체크포인트 생성까지 기다린다. 설정 불가 시 기본값으로 시작하고 백업 생성 후 정상 중지한다. CPU/GPU와 UI 설정, 평가 화면을 캡처한다.
5. PowerShell에서 `Saved:` 확인 후 GUI의 Visualize를 눌러 원본 모델 재생. 체크포인트 복사가 확인되기 전에는 GUI를 종료하지 않는다. 백업 작업 종료는 Ctrl+C. 원본 EXE는 수정하지 않는다.
6. `checkpoints` 폴더에서 최신 `.pt`와 `manifest.csv`, GUI 화면, 학습 설정을 채팅에 전달. 너무 많은 파일은 불필요하다. 훈련이 실행 중이면 새 체크포인트로 교체될 수 있으므로 연구용 복사본을 사용한다.
7. 백업이 발견되지 않을 경우 PowerShell에서 `Get-ChildItem $env:TEMP -Directory | Where-Object Name -like '*Pendulum*'` 실행 후 폴더명을 확인하고, GUI가 실행 중인 상태에서 결과를 전달한다.

선택: 이미 Python/PyTorch가 설치된 환경에서 `python inspect_checkpoint.py checkpoints\파일명.pt` 실행. 필요하지 않으면 .pt만 전달하면 된다. 보안상 출처를 모르는 체크포인트는 불러오지 않는다.

검증 상태: 보상 함수와 Python 검사기의 로컬 스모크 테스트만 수행했다. PowerShell과 GUI는 Windows에서 아직 실행 검증하지 않았다. B의 각속도 규약은 환경 검증 후 확정할 것. 가중치 직접 편집은 교수님 승인 전에는 독립 연구용으로만 사용한다.
