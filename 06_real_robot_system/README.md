# 06 · Raspberry Pi 5에서의 실행 구조

상단 카메라가 작업대 전체를 관측하고, 손목 카메라는 학습 정책의 근접 영상 입력으로 쓰인다. [웹 화면](../src/dofbot_dashboard/static/index.html)에서 시작한 자동 시험은 물체 선택부터 배치 후 재관측까지 이어진다.

| 경로 | 책임 |
|---|---|
| [다중 프레임 인식](../src/dofbot_dashboard/app.py#L1743) · [자세 분류](../src/dofbot_dashboard/pose_clf.py) | 검출, 형상·자세 판단, 남은 물체와 재질 조건에 따른 후보 축소 |
| [정책 선택](../src/dofbot_dashboard/app.py#L3185) · [모델 탐색](../src/dofbot_dashboard/core.py#L4087) | 허용 물체, 손목 영상, 모델 존재 여부에 따라 집기 구간의 정책 선택 |
| [학습 정책 실행](../src/dofbot_dashboard/core.py#L4098) | ONNX 추론, 행동 묶음 결합, 유효 프레임·명령 전송 상태 추적 |
| [집기와 배치](../src/dofbot_dashboard/app.py#L3971) · [재검증](../src/dofbot_dashboard/app.py#L5593) | 목표 좌표·관절각 산출, 실행 결과 판정과 다음 행동 선택 |

### Task 1과 Task 2

- **Task 1**은 알려진 물체를 대상으로 자체 인식과 제어를 사용한다. 최종 운용 방침은 외부 LLM 비활성화다. 과거 기능 확인 기록이 섞여 있으므로 과거 모든 실행에서 호출이 없었다고 가정하지 않는다.
- **Task 2**는 미지 물체를 다룬다. [외부 인식 보조](../src/dofbot_dashboard/llm_assist.py)가 선택적으로 Claude에 번호를 붙인 이미지와 질문을 전달해 재질·자세·추정 높이를 받는다. [높이 계산](../src/dofbot_dashboard/app.py#L145)은 원근 기반 단서와 추정값을 활용한다. 물체 처리 순서, 파지, 목표 위치, 관절 명령과 실패 복구는 로컬 코드가 결정한다.

보관된 구현에서는 일반 인식 경로와 [미검출 후보 보조 경로](../src/dofbot_dashboard/app.py#L6033)의 설정 검사가 다르다. Task 1에서는 전역 보조 스위치도 꺼야 한다. 응답 오류·시간 초과 시 자체 판단을 계속하는 경로가 있다. [혼합 개발 기록](../records/llm_calls.csv)의 응답 13건은 평균 10.18초, 물체 응답 28개 중 4개는 신뢰도 0.6 미만이었다. 표본이 작고 기준 정답이 충분하지 않아 인식 개선 효과는 미확정이다.

### 실행 범위

보관용 [대시보드](../src/dofbot_dashboard/)는 기본 모의 모드와 로컬 접속으로 설정했다. 별도 가상환경에서 아래 명령으로 UI를 확인하는 구성이다. 실물 장비, 카메라 보정 파일, 사용자의 네트워크 설정, 외부 모델 인증 정보는 포함하지 않는다.

```bash
python -m pip install -r src/requirements.txt
python src/dofbot_dashboard/app.py --sim
```

브라우저에서 [로컬 미리보기](http://127.0.0.1:9000/)를 연다. 이 모드는 모의 검출을 사용할 수 있어 실기 성능 검증용으로 쓸 수 없다. 하드웨어 실행은 장비별 설정과 현장 검증이 필요하다. 미리보기와 장치 연동은 이 배포본의 자동 검사 대상에서 제외했다.

[처음으로](../README.md)
