# 기록의 출처와 집계 단위

실기 기록은 2026년 11월 18일부터 12월 11일까지의 개발 자료다. 같은 물체를 한 판에서 여러 번 시도할 수 있다. 대시보드 코드는 12월 12일 보관본이며 각 실험 시점과 버전이 다를 수 있다.

| 원본 묶음 | SHA-256 앞 14자리 | 이 저장소의 범위 |
|---|---|---|
| report_core_1211 | `90d634e006b252` | 실행 로그, 시험 판정, 보정값, ACT-lite 이력 |
| act_train_1211 | `eeb1c3a2addbd8` | 종이팩 시연 15건의 명령 열 |
| dofbot_dashboard 20261212-115551 | `05e5f2424f3b8f` | 제어, 인식, 웹 화면, 학습 예제 발췌 |

## 실기 시도 선별

[attempts.csv](attempts.csv)는 실행 로그에서 이벤트가 ‘시도’인 행을 순서대로 뽑은 자료다. 자동 시험 판정은 12월의 비정지 자동 기록을 시험 통계와 순서대로 대응하고 물체 이름, 기록 ID, 초 단위 시각이 같은지 확인했다. 원래 판 식별자 대신 R001 형태의 번호를 부여했다.

| 선택 조건 | 남은 시도 |
|---|---:|
| 전체 시도 | 664 |
| 모의 실행 21회 제외 | 643 |
| 정지 43회 제외 | 600 |
| 12월만 선택 | 383 |
| 개별 시험 70회 제외 | 313 |
| 지점 지정 31회 제외, 자동 분리배치만 선택 | 282 |

- `attempt`는 시도 번호, `run`은 판 번호다. 선별된 282회는 46판에 걸쳐 있으며 [Task 1 276회와 Task 2 6회](../results/task.csv)로 구성된다. Task 2는 한 판의 탐색 기록이다.
- `object`는 시스템이 기록한 물체명이다. 사람이 매긴 정답 라벨이 아니다. `cell`은 가까운 줄에서 먼 줄 순서로 각 줄을 좌·중·우로 나눈 0~8번 구역이다. [구역 계산](../src/dofbot_dashboard/app.py#L2934)을 참고한다.
- `method`는 전부 rule이다. 따라서 이 로그로 제어 정책 세 가지의 실기 성능을 비교할 수 없다.
- `motion`은 실행 로그의 완료 플래그다. `verdict`는 [판정 분류](../05_visual_failure_recovery/)에 따르며 `point`는 평가에서 제외한다. 자동 판정 연결 대상 밖의 빈 값은 판정 누락 9건과 구분한다.
- 성공 분자는 `source_empty`와 `target_seen`의 합이다. 분모에는 동작 미완료와 판정 누락도 유지한다. 95% Wilson 구간은 시도 독립성을 가정한 참고 값이다. 같은 판 안의 상관관계와 설정 변화를 반영하지 않는다.

## 그 밖의 파일

| 자료 | 단위와 역할 |
|---|---|
| [phase_times](phase_times.csv) | 단계별 초가 담긴 요약 이벤트 59건. 전체 시간을 합쳐 계산한 관측 비중 36.42% |
| [llm_calls](llm_calls.csv) | 혼합 개발 기록의 응답 소요 시간과 물체 수. 이미지와 프롬프트는 제외 |
| [calibration](calibration.json) · [placement](placement.csv) | 640×480 영상의 기준점 (u, v, x, y), 호모그래피, 위치 보정 벡터(cm) |
| [act_lite_history](act_lite_history.csv) | epoch별 학습 손실과 예측·기준선 오차 |
| [carton_commands](carton_commands.csv) | 15개 시연의 1,393개 시점. 에피소드 상대 초와 명령 각도(°) |
| [weights_manifest](weights_manifest.json) | ACT-lite 가중치 식별용 SHA-256과 크기. 실기 탑재 여부는 별도 확인 필요 |

[집계 코드](../experiments/summarize_results.py)는 위 추출 자료에서 시작한다. 원본 자료 추출, 모델 재학습, 미학습 위치별 정책 예측 및 영상 판정은 재현 범위에 포함되지 않는다.

## 자세와 실패 원인까지 재현하기

[attempt_details.csv](attempt_details.csv)는 제외 기준을 통과한 600행에 대해 시도 번호, 기록된 자세, 파지 계획, 동작 미완료 단계만 남긴다. 초기 시험에는 자세나 계획이 없는 행도 있다. [추출기](../experiments/extract_details.py)는 원본 ZIP의 전체 SHA-256을 검사한 뒤 순서·물체·날짜·동작 플래그를 대조한다. 원본을 가진 경우에만 아래와 같이 재추출할 수 있다.

```bash
python experiments/extract_details.py /path/to/report_core_1211.zip --out details-check.csv
```

보통은 포함된 두 CSV로 충분하다. [추가 집계 코드](../experiments/breakdown.py)는 번호가 빠지거나 중복되면 중단한다. 출력은 [자세별 동작](../results/pose_motion.csv), [실패 단계](../results/motion_failures.csv), [배치 방식별 결과](../results/plan_outcomes.csv), [실제 두 판의 순서](../results/two_runs.csv)다.

[reported_comparisons.csv](reported_comparisons.csv)는 보고서의 조건별 평균 오차다. 입력 구성과 시연 수에 관한 두 계열만 그림으로 시각화한다. [직접 계산과 전사값의 차이](../docs/evidence.md)를 참고한다.
