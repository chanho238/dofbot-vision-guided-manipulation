# 실기 기록으로 좁혀 간 실패 원인

[날짜별 집계](../results/development_by_day.csv)와 보고서의 개선 기록을 연결했다. 표에서 완료는 로봇 동작의 완료다. 초기와 후기의 물체 구성·설정·시험 방식이 달라 시간 순서만으로 개별 변경 효과를 추정할 수 없다.

| 2026년 | 완료 / 시도 | 주요 관찰 | 설계 대응 또는 후속 과제 |
|---|---:|---|---|
| 11월 18·23일 | 6/48 | 접근점·높이 불일치, 파지 실패 | 위치와 높이 점검, 재시도 조건 분리 |
| 11월 25일 | 12/85 | 빈손·충돌·이송 중 낙하 | 그리퍼 치수 재검토, 속도 제한과 수직 이탈 |
| 11월 30일 | 36/84 | 부드러운 물체의 파지 여부를 서보만으로 구분하기 어려움 | 그립 유지, 배치 후 시각 판정 중심으로 전환 |
| 12월 7일 | 130/143 | 후속 실패 재분류 37건 | 재질 기준 집계, 처리 순서 점검 |
| 12월 9일 | 144/147 | 후속 재분류 31건 | 유사 물체 재분류와 컵 벽 파지 위치 보완 |
| 12월 11일 | 91/93 | 후속 재분류 22건 | 종이팩 재시도와 직립 병의 정렬·놓기 분리 평가 |

## 실패를 기록하는 두 시점

전체 600회 중 [동작 미완료 181회](../results/motion_failures.csv)는 이송 중 낙하 69회, 빈손 34회, 상단 영상 기준 미파지 33회, 도달 불가 15회, 놓기 이동 실패 13회, 하강 중 충돌 10회, 중간 정렬 실패 4회, 파지 높이 도달 불가 2회, 직립 배치 이송 실패 1회다. 로그의 단계명은 원인에 대한 가설과 구분한다.

[12월 자동 분리배치 282회](../05_visual_failure_recovery/)에서 재검증으로 취소된 90건은 이미 동작을 마친 시도다. 전체 기간의 동작 미완료와 모집단이 다르므로 두 비율을 합산하지 않는다.

## 시뮬레이션과 회귀시험

[시험 폴더](../src/dofbot_dashboard/tests/)에는 73개 시험 스크립트 및 실행기·모의 응답기·정책 모듈 3개를 수록했다. [실행기](../src/dofbot_dashboard/tests/run_all.py)는 각 검사를 별도 프로세스로 호출하고 임시 작업 경로와 실행 로그를 나눈다. 일부 검사는 과거 설정을 명시적으로 재현하거나 추가 모델 의존성을 요구한다.

| 검증하려는 문제 | 보관된 시험 예시 |
|---|---|
| 중복 후보와 재질별 잔여 수 | [이름 재배정](../src/dofbot_dashboard/tests/t46_assign_names.py) · [재질 상한](../src/dofbot_dashboard/tests/t73_material_cap.py) |
| 긴 축과 손목 회전의 혼동 | [짧은 폭 방향](../src/dofbot_dashboard/tests/t39_short_side_e2e.py) · [중심 통과 폭](../src/dofbot_dashboard/tests/t62_center_short_side.py) |
| 그리퍼 응답과 파지 실패 | [서보 모형](../src/dofbot_dashboard/tests/t65_grip_matrix.py) · [종이팩 계획](../src/dofbot_dashboard/tests/t56_box_carton.py) |
| 배치 확인과 인식 보조 | [완료 판정](../src/dofbot_dashboard/tests/t59_confirm_success.py) · [가상 Claude 응답](../src/dofbot_dashboard/tests/t69_llm_assist.py) |
| 미지 물체와 기록 품질 | [Task 2 파지](../src/dofbot_dashboard/tests/t72_task2_grasp.py) · [유효 영상 누락](../src/dofbot_dashboard/tests/t16_notebook_zero.py) |

이번 정리에서는 위 장치·모의 회귀시험을 실행하지 않았다. 루트의 [오프라인 검사](../tests/test_analysis.py)는 데이터 집계만 확인한다. 모의 서보에서의 동작은 실제 마찰, 변형, 낙하를 검증하지 못한다.
