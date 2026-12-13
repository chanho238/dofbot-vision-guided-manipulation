# -*- coding: utf-8 -*-
"""DOFBOT 분리수거 대시보드 - 하드웨어 / 비전 / 역기구학 / ACT 핵심 모듈"""
import os, sys, json, time, glob, math, csv, threading, subprocess, importlib.util
from datetime import datetime
import numpy as np
import cv2

BASE = os.path.expanduser(os.environ.get('DOFBOT_DASH_DIR', '~/recycle_project/dashboard'))
os.makedirs(BASE, exist_ok=True)


def P(*a):
    return os.path.join(BASE, *a)


def load_json(path, default):
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return default


def shutil_copy(a, b):
    import shutil
    shutil.copy2(a, b)


_JSON_LOCKS = {}
_JSON_LOCKS_LOCK = threading.Lock()


def json_lock(path):
    """같은 파일 쓰기(읽기→수정→쓰기)를 한 번에 하나씩"""
    k = os.path.abspath(path)
    with _JSON_LOCKS_LOCK:
        return _JSON_LOCKS.setdefault(k, threading.RLock())


def save_json(path, obj):
    """임시 이름을 저장마다 다르게 (예전엔 모두 '경로.tmp' → 동시에 저장하면 한쪽이 FileNotFoundError) + 파일별 잠금"""
    with json_lock(path):
        tmp = f'{path}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp'
        d_ = os.path.dirname(str(path))
        if d_:
            os.makedirs(d_, exist_ok=True)        # 12-08: 처음 쓰는 폴더(예: ov_review)가 없으면 만듦
        try:
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(obj, f, indent=2, ensure_ascii=False)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass


# ----------------------------------------------------------------------------- 설정
DEFAULT_CONFIG = {
    "arm_i2c_bus": 1,
    "detect_camera": "top",
    "model_path": "~/trash_model/weights.pt",
    "model_stretch": True,
    "conf": 0.5,
    "axis_rect_classes": ["carton"],   # 손목 방향(긴 축)을 PCA 대신 최소 회전 사각형의 긴 변으로 정하는 물체 (상자 모양)
    "ignore_classes": ["gripper"],   # 인식은 하되 집기·분류 대상에서 빼는 클래스 (로봇 그리퍼)
    "paper_size_rule": {"enabled": True,      # 구겨진 종이 크기 보조 규칙: 색종이만 한 크기 + 거의 정사각형이면 종이로
                        "from": ["yogurt_cup"],   # 이 이름으로 본 것만 바꿈 (실측: 색이 다른 구겨진 종이 → 요거트컵 오인)
                        "max_conf": 0.85,         # 모델이 이보다 자신 있으면 안 바꿈 (보조 규칙)
                        "max_len_zone": 1.15,     # 긴 변 ≤ 색종이 한 변 × 1.15 (실측 구겨진 종이 0.95~1.06, 요거트컵 1.23~2.17)
                        "max_aspect": 1.25,       # 긴 변/짧은 변 (실측 구겨진 종이 1.02~1.13)
                        "max_len_cm": 4.5,        # 색종이 크기를 모를 때 쓰는 절대 기준
                        "gripper_overlap": 0.1},  # 그리퍼와 이 비율 넘게 겹치면 (가려져 작아 보임) 판단 안 함
    "one_each": {"enabled": False,            # 시험 물체 수 규칙으로 이름 바로잡기 (개수가 확실할 때만 켜기)
                 "mode": "material",          # material: 재질별 개수(per_material) / class: 이름별 1개씩
                 "per_material": {"paper": 2, "vinyl": 2, "plastic": 2},   # 과제: 종이(A4 뭉치·종이팩) 2, 비닐 2, 플라스틱(야쿠르트·요플레) 2
                 "classes": [],               # 대상 이름들 (비우면 classes 전체, unknown 제외)
                 "shape_weight": 0.05,        # 표가 없는 이름끼리 고를 때만 쓰는 모양 점수 비중
                 "shape_ref": {"paper_ball": [1.05, 1.06], "yogurt_cup": [1.55, 1.15], "yakult": [1.22, 1.37],
                               "carton": [2.0, 1.8], "snack_wrapper": [2.25, 2.0], "vinyl_bag": [2.7, 2.1]}},
                                              # 위에서 본 [긴 변 ÷ 색종이 한 변, 긴 변/짧은 변] (valid+test 라벨 실측 중앙값, 야쿠르트는 세운 병)
    "blob_pick": {"enabled": True,            # 인식 안 된 덩어리 집기 — one_each 를 켰을 때만 동작
                  "min_len_zone": 0.6, "max_len_zone": 4.0,   # 덩어리 긴 변이 색종이 한 변의 이 배수 안일 때만 (물체 크기 범위)
                  "min_len_cm": 2.0, "max_len_cm": 14.0,      # 색종이 크기를 모를 때의 범위
                  "max_aspect": 4.0,          # 너무 가늘고 긴 것(그림자·케이블)은 제외
                  "min_sim": 0.05,            # 남은 이름이 여럿일 때 모양 점수가 이보다 낮으면 (재질도 갈리면) 집지 않음
                  "max_tries": 3},            # 한 판에 덩어리 집기 최대 횟수
    "dedup_iou": 0.6,                 # 같은 자리에 이름만 다른 물체 검출 2개 → 신뢰도 높은 1개만 (0 = 끔)
    "detect_interval_s": 0.5,
    "classes": {
        "carton":        {"category": "paper",   "height": 6.0, "grasp_z": 2.5, "round": False, "grip_close": 150,
                          # 옆면으로 누운 종이팩: 위에서 본 마스크 긴/짧 비율이 min_aspect 이상 (넓은 면 ≈1.5, 옆면 ≈2.2 — 11/23 데이터)
                          # enabled=False 면 화면에 '옆면' 판정만 표시, True 면 아래 높이·집는 높이로 집기
                          "side_pose": {"enabled": False, "min_aspect": 1.85, "height": 6.0, "grasp_z": 3.0},
                          # 11-30: 상자 치수(cm)로 놓인 면 자동 판정 → 높이·집는 높이 (box_face). 값은 학습 사진(색종이 5cm 기준, 야쿠르트로 마스크 부풂 1.13 보정)
                          # 으로 추정한 것 → 자로 재서 바꾸세요. L = 가장 긴 변(세웠을 때 높이), W = 넓은 면 짧은 변, D = 두께
                          "box_dims": {"enabled": True, "L": 9.6, "W": 5.5, "D": 4.0}},
        "paper_ball":    {"category": "paper",   "height": 3.5, "grasp_z": 1.5, "round": True,  "grip_close": 175},
        "snack_wrapper": {"category": "vinyl",   "height": 1.0, "grasp_z": 0.3, "round": False, "grip_close": 176},
        "vinyl_bag":     {"category": "vinyl",   "height": 3.0, "grasp_z": 1.0, "round": True,  "grip_close": 176},
        # 야쿠르트 65ml 병: 높이 약 7.5cm · 가장 굵은 곳 지름 약 3.8cm (5·7·8개 묶음 포장 치수에서 계산 — 예전 기본값 9cm 는 과대)
        "yakult":        {"category": "plastic", "height": 7.5, "grasp_z": 4.5, "round": True,  "grip_close": 145,
                          "diameter_cm": 3.8,
                          "grip_squeeze": 14},   # 미끄러운 병 → 닿은 뒤 더 조임 (기본 8)
        "yogurt_cup":    {"category": "plastic", "height": 5.5, "grasp_z": 3.0, "round": True,  "grip_close": 150,
                          # 사각 테두리 한 변·높이·입구 쪽 몸통 지름·바닥 지름 (cm) — 우리 사진(색종이 5cm 기준)으로 잰 값
                          "cup_geom": {"flange": 6.8, "h": 5.5, "rim": 5.5, "bot": 4.9},
                          "finger_offset_cm": [0.0, 0.0]}   # [앞뒤, 좌우] 손목 보정 '뒤에' 옮김. 예: [0, 2.5] = 손가락 한쪽을 컵 가운데로
    },
    "drop_pose": {"paper": "drop_paper", "vinyl": "drop_vinyl", "plastic": "drop_plastic"},
    "home_pose": "home",
    "init_pose": "init",
    "move_to_init_on_start": False,
    "return_to_init_after_auto": False,
    "carry_pose": "",
    "gripper_open": 60,
    "grip_empty_tol": 8,
    "approach_height": 8.0,
    # 자동 분류 대상 범위: mat = 위 카메라로 찾은 검정 작업판 안 + 팔이 닿는 곳 (작업판을 못 찾으면 호 기준) /
    #                      arc = 예전처럼 호(workspace_radius) 안 / all = 팔이 닿기만 하면
    #   작업판 범위는 한 번 [작업판 자동 찾기] (또는 꼭짓점 직접 입력)로 정해 cm 로 저장 → 매 화면 다시 찾지 않음 (판은 안 움직이니까)
    "work_area": {"mode": "mat", "poly_cm": None, "margin_cm": 0.5, "erode_px": 13,
                  "seeds_cm": [[15, 0], [12, 8], [12, -8], [20, 0]]},
    "show_arc": True,               # 위 카메라 화면에 작업 반경 호 그리기 (참고용 — 자동 분류 대상과 무관할 수 있음)
    "workspace_radius": 25.0,
    "workspace_min_r": 8.0,
    "time_limit_s": 360,
    "max_retries": 2,
    "move_ms": 1000,
    "camera_height_cm": 60.0,
    # 위 카메라 높이 보정: 마스크 중심은 윗면이 아니라 윗면+옆면 덩어리의 중심 → 물체 높이 × 이 비율 높이로 보고 보정
    # (예전 = 1.0: 키 큰 물체가 카메라 아래 지점 쪽으로 과하게 당겨져, 왼쪽 물체는 더 왼쪽·오른쪽 물체는 더 오른쪽으로 옮겨야 맞았음)
    "center_h_frac": 0.6,             # 기울어진 위 카메라 시뮬레이션: 0.5 → 최대 오차 0.40cm, 0.6 → 0.19cm (1.0 = 0.99cm)
    "center_h_frac_by": {},           # 물체별 비율 (캘리브레이션 탭 [물체 중심 높이 보정] 으로 실측해 저장)
    "kin": {
        "d1": 10.5, "a2": 8.3, "a3": 8.3, "a4": 17.0,
        "sign": [1, 1, 1, 1, 1],
        "offset": [0, 0, 0, 0, 0],
        "pitch_tries": [-90, -80, -70, -60, -50, -45],
        "wrist_rot_sign": 1, "wrist_rot_offset": 0,
        "wrist_rot_scale": 1.0,    # 손목(5번) 회전 배율: 90° 돌리라 했는데 덜(더) 돌면 1보다 크게(작게)
        "yaw_scale": 1.0,          # 베이스(1번) 회전 배율: 서보 각도 = 90 + 방향각 × 이 값. 옆으로 갈수록 덜 돌면 1보다 크게
        "wrist_pitch_comp": True   # 그리퍼가 기울어 있을 때 손목 회전 보정 (직각으로 꺾이게)
    },
    "limits": [[0, 180], [0, 180], [0, 180], [0, 180], [0, 270], [0, 180]],
    "act": {"enabled_classes": [], "steps": 40, "query_every": 2, "max_delta": 4.0, "m": 0.1, "hz": 10,
            "min_z_cm": 0.0,
            # ACT 시작 높이: "fixed" = 바닥에서 start_z_cm 고정 (가장 큰 물체 기준, 시연 [위로] 와 자동 분류 ACT 전환이 같은 높이)
            #                "object" = 물체 윗면 + approach_height (예전 방식)
            "start_mode": "fixed", "start_z_cm": 16.0,
            "start_margin_cm": 2.0,     # 물체 높이 + 이 값 > start_z_cm 이면 (더 큰 처음 보는 물체) ACT 안 쓰고 규칙 집기
            "guard_max_frac": 0.5,      # 보호 장치가 이 비율보다 많은 스텝을 막으면 그 ACT 실행은 '무효' → 규칙 집기로
            "ensemble": True,           # True: 겹치는 예측을 가중 평균 (부드러움) / False: 가장 최근 예측만 (평균으로 뭉개짐 방지)
            "light_warn": 25},          # 손목 카메라 밝기가 시연 때 평균과 이만큼(0~255) 다르면 경고
    # 처음 보는 물체 (시험 2)
    "unknown_class": {"height": 4.0, "grasp_z": 1.5, "round": False, "grip_close": 150},
    "default_category": "plastic",           # 이름·규칙으로도 재질을 모를 때
    # 이름 → 재질: ① 정확한 이름(material_overrides·예비 인식 프롬프트) → ② 복합 표현 → ③ 재질 단어 → ④ 모양 단어 (같은 단계면 긴 표현 먼저)
    # 'paper bag' 은 ② 에서 종이, 'plastic box' 는 ② 에서 플라스틱 (예전엔 bag·box 가 먼저 걸려 비닐·종이로 틀림)
    "material_overrides": {},
    "material_custom": [],                   # 팀이 직접 넣은 단어 규칙 [["단어", "재질"], ...] — 가장 먼저 봄 (예전 material_rules 에서 자동으로 옮겨짐)
    "material_compound": [["paper bag", "paper"], ["paper cup", "paper"], ["paper box", "paper"], ["paper straw", "paper"],
                          ["paper plate", "paper"], ["paper tray", "paper"], ["milk carton", "paper"], ["egg carton", "paper"],
                          ["plastic bag", "vinyl"], ["plastic film", "vinyl"], ["plastic wrap", "vinyl"], ["vinyl bag", "vinyl"],
                          ["snack wrapper", "vinyl"], ["snack bag", "vinyl"], ["zip bag", "vinyl"], ["bubble wrap", "vinyl"],
                          ["plastic box", "plastic"], ["plastic cup", "plastic"], ["plastic bottle", "plastic"],
                          ["plastic container", "plastic"], ["plastic lid", "plastic"], ["plastic tray", "plastic"],
                          ["plastic spoon", "plastic"], ["plastic straw", "plastic"]],
    "material_words": [["paper", "paper"], ["cardboard", "paper"], ["carton", "paper"], ["kraft", "paper"],
                       ["newspaper", "paper"], ["tissue", "paper"], ["napkin", "paper"], ["receipt", "paper"], ["envelope", "paper"],
                       ["vinyl", "vinyl"], ["film", "vinyl"], ["wrapper", "vinyl"], ["wrap", "vinyl"], ["cellophane", "vinyl"],
                       ["plastic", "plastic"], ["pet", "plastic"], ["acrylic", "plastic"]],
    "shape_words": [["bag", "vinyl"], ["pouch", "vinyl"], ["sachet", "vinyl"], ["snack", "vinyl"],
                    ["box", "paper"], ["book", "paper"], ["ball", "paper"],
                    ["cup", "plastic"], ["bottle", "plastic"], ["container", "plastic"], ["lid", "plastic"], ["tray", "plastic"],
                    ["straw", "plastic"], ["spoon", "plastic"], ["yogurt", "plastic"], ["yakult", "plastic"]],
    "open_vocab": {"enabled": False,         # 예비 인식기 (YOLOE): 우리 모델이 못 찾거나 자신 없을 때
                   "model": "yoloe-11s-seg.pt",   # '-pf' 가 붙은 모델 = 프롬프트 없이 4585개 이름 (인터넷·텍스트 인코더 불필요)
                   "prompts": {"paper cup": "paper", "paper box": "paper", "crumpled paper": "paper", "milk carton": "paper",
                               "plastic bag": "vinyl", "snack wrapper": "vinyl", "plastic film": "vinyl",
                               "plastic bottle": "plastic", "plastic cup": "plastic", "plastic container": "plastic"},
                   "conf": 0.15, "iou": 0.3, "every_s": 1.0, "min_area_px": 300,
                   # 우리 모델 신뢰도가 main_floor 이상 conf 미만 = '애매' → 예비 인식기와 겹치면 살리고 재질은 예비 인식기 판단,
                   # 안 겹치면 버림. conf 이상(자신 있음)인데 재질이 다르면 바꾸지 않고 사진만 기록 (ov_review/)
                   "main_floor": 0.25, "review": True, "review_every_s": 5.0, "review_max": 300,
                   # 우리 모델은 못 보고 예비 인식기만 본 물체: 새 화면에서 예비 인식기를 따로 돌려 이 횟수 이상 같은 자리에 보여야 집음
                   "ov_only_need": 2},
    "gripper_max_open_cm": 6.0,
    "buzzer": {"enabled": True},
    "arrive_tol_deg": 5.0,                    # 이동 뒤 명령과 실제 각도(1~4번) 차이가 이보다 크면 '도착 못 함(걸림)' → 놓지 않음
    "min_start_left_s": 8,
    "end_margin_s": 10,                       # 재시도 예산: 끝나기 전 남겨 둘 여유 (마지막 놓기 확인·복귀)                    # 남은 시간이 이보다 적으면 새 집기를 시작하지 않음 (관측 직후·동작 직전에 확인)
    "mock_match_cm": 6.0,
    "resort": {"enabled": True, "min_conf": 0.6, "inner_frac": 0.75},   # 틀린 색종이에 놓인 물체 다시 분류
    "zone_slot_cm": 3.5,                      # 같은 구역 두 번째 물체: 이미 놓인 자리에서 이만큼 옮긴 후보 자리
    "zone_slot_clear_cm": 4.0,                # 이미 놓인 물체와 이만큼 떨어진 첫 후보에 놓기                     # 모의 시험: 시도 위치와 배치 위치가 이 안이면 같은 물체로 짝지음              # 시작·성공·실패·오류·끝을 소리로
    "use_mask": True,                         # 분할(seg) 모델이면 마스크로 중심·긴 축·짧은 폭 계산 (박스·밝기 윤곽보다 정확)
    "jitter_warn_deg": 2.0,                   # 떨림 시험: 가만히 있는데 관절값이 이만큼(°) 넘게 흔들리면 경고
    # ① 테이블 닿기 감지 집기: 얇은 물체(비닐·과자봉지)는 높이를 믿지 않고 테이블에 닿을 때까지 조금씩 내려가 집음
    "contact_grasp": {"enabled": False, "categories": ["vinyl"],   # 12-08 기본 끔 (관절 밀림 닿음 판정이 일찍 걸림)   # 이 재질 + classes 의 "flat": true 물체
                      "start_cm": 1.5,      # 이 높이부터 조금씩
                      "step_cm": 0.2, "step_ms": 220, "lag": 6,   # 관절(2~4)이 명령보다 이만큼(°) 밀리면 닿음
                      "min_z": 0.3,         # 여기까지 내려가도 안 닿으면 그냥 집기 (11-30: -1 → 0.3, 테이블을 누르지 않게)
                      "not_below_base": True,   # 11-30: 물체 기본 집는 높이(grasp_z)보다 아래로는 안 감
                      "lift_cm": 0.2,       # 닿은 뒤 이만큼 올려서 쥐기 (손가락이 바닥을 긁지 않게)
                      # 관절 2~4 가 안 읽혀 닿음을 '잴 수 없을' 때: "fallback" = 마지막 확인 높이로 올린 뒤 설정 집는 높이(grasp_z)로 보통 하강
                      #                                         "fail" = 이번 시도 실패 (쥐지 않음)
                      "unmeasured": "fallback"},
    # ② 카메라로 집기 확인
    "grasp_verify": {"mode": "off",           # 12-07: 기본 off (판정 없이 옮김 — 못 집었으면 다음 관측에서 다시)
                     # 예전 기본 lenient.       # 들어 올린 뒤 '빈손' 판정: strict = 서보가 '없음'이고 카메라가 '있음'이 아니면 실패(예전)
                     #   lenient = 서보 '없음'만으로는 실패 안 함 (말랑한 비닐은 서보로 못 잼) → 손목 카메라가 확실히 '없음'일 때만 실패,
                     #             아니면 옮기는 길에 위 카메라로 원래 자리 확인 / off = 판정 안 하고 그대로 옮김 (못 집었으면 다음 관측에서 다시)
                     "wrist": True,          # 들어 올린 뒤 손목 카메라: 손가락 사이(roi)가 '빈 그리퍼 기준 사진'과 다른가
                     "roi": [0.3, 0.45, 0.7, 1.0],   # 손목 화면 비율 (x1, y1, x2, y2) — 손가락 사이
                     "diff_thr": 18.0,       # 이보다 다르면 '쥐고 있음' (기록이 쌓이면 추천값 계산)
                     "fresh_timeout_s": 1.5,  # 확인 시작 뒤 이 시간 안에 새로 찍힌 화면이 없으면 '확인 불가' (멈춘 화면으로 판정 안 함)
                     "top": False,           # 12-07 기본 끔. 옮기는 길 중간에 위 카메라로 원래 자리를 다시 봄 → 물체가 그대로면 못 집은 것
                     "top_dist_cm": 3.0, "mid_frac": 0.45,
                     "top_frames": 3},        # 12-01: 원래 자리 확인을 새 화면 최대 3장으로 (한 장 놓침을 '들었음'으로 착각하지 않게)
    # ③ 인식 투표: 여러 장 중 need 장 이상에서 보인 물체만, 위치는 중앙값
    "vote": {"enabled": True, "frames": 4, "need": 3, "dist_cm": 2.0, "by_material": True},              # 그리퍼가 벌어지는 최대 폭 — 짧은 폭이 이보다 넓은 딱딱한 물체는 건너뜀           # ACT 안전장치: 그리퍼 끝이 이 높이 아래로 가는 명령은 막음
    "motor_enable_on_start": False,          # 켤 때 모터 활성 상태로 시작할지 (기본: 꺼진 채 시작 → 화면에서 활성화)
    "jog_step": 2.0,                          # 조이스틱 1틱당 이동 각도(°)
    "read_retries": 3,                        # 관절 측정 실패 시 재시도 횟수
    "monitor_hz": 2.0,
    "monitor_fast_hz": 15,                    # 녹화·토크 해제 중 실측 주기 (가능한 만큼, I2C 속도 한계)
    "record_hz": 0,                           # 시연 녹화 주기. 0 = 카메라 최대 속도(새 프레임마다 저장)
    "jpeg_quality": 90,                        # 평소 실측 관절값 읽는 주기 (토크 해제 중에는 record_hz)
    "input_src": "pi",                      # 12-08: 켤 때 조이스틱 입력 기본값 (off / browser / pi)
    "pi_joystick": {"device": "/dev/input/js0", "hz": 15, "deadzone": 0.15,
                    "axes": {"j1": 0, "j2": 1, "j5": 3, "j6": 2},
                    "buttons": {"j3_minus": 4, "j3_plus": 6, "j4_minus": 5, "j4_plus": 7,
                                "j5_plus": 1, "j5_minus": 3, "j6_plus": 0, "j6_minus": 2},
                    "invert": {"j1": True, "j2": False}, "deadman": None},
    # 손목 카메라 미세 보정: 기본 끔 (11-28: best.pt 가 손목 화면을 거의 인식 못 해 대부분 '못 찾음'으로 끝나고 기다림만 생김)
    "wrist_align": {"enabled": False, "iterations": 2, "tol_px": 12, "max_step_cm": 3.0,
                    "settle_s": 0.4, "calib_step_cm": 1.5, "J": None, "target_px": [320, 240]},
    "ik_correction": True,
    # 집기 동작 (밀림·충돌 줄이기)
    "descent_steps": 6,             # 접근 높이 → 집는 높이를 이만큼 나눠 수직 직선으로 내려감
    "descent_ms": 1500,             # 위 구간 내려가는 시간
    "final_slow_cm": 2.5,           # 마지막 이만큼은 더 천천히
    "final_ms": 1200,
    "carry_height_cm": 15.0,        # 들고 옮길 때 올리는 높이 (다른 물체 위를 낮게 지나가지 않게)
    "adaptive_grip": True,          # 그리퍼를 나눠 닫으며 물체에 닿는 순간 감지
    # 11-30 3차: 그리퍼는 기본으로 끝까지(servo, 손가락 틈 약 0.2cm) 닫음. 물체에 막혀 더 안 닫히면(확인 밀기까지 해도) 그 자리 + 조이기에서 멈춤
    #   → 물체별 grip_close·확실히 쥐기 최소 각도 대신. 끄면 예전 (물체별 grip_close 까지, 확실히 쥐기)
    "grip_full": {"enabled": True, "servo": 180, "wall_servo": 180,   # 12-07: 그리퍼 최대 = 180° (예전 176/179)
                  "hold_max": True,        # 12-01 3차: 막히면 끝까지(176°)로 press_s 초 눌렀다가 멈춘 각도 + hold_squeeze 로 유지
                  "press_s": 0.4, "hold_squeeze": 12,
                  "soft_servo": 180},      # 12-01 4차: 종이 뭉치·비닐·과자봉지는 179°까지 (176°는 틈 0.21cm)
    # 11-30 누운 상자: 최대 벌림 서보(5 = 5.85cm), 손가락이 윗면에 걸리면 폭 방향으로 옮겨 다시 내려가기 (C)
    "box_grasp": {"enabled": True, "open_servo": 5, "side_retry": False, "pinch": True, "side_offsets": [0.3, -0.3],
                  "engage_cm": 0.5},
    "box_center_frac": 0.6,         # 12-01: 상자 마스크 중심 높이 비율 (0.5 → 0.6, 시뮬 손가락 닫는 방향 오차 0.13 → 0.06cm)
    # 12-01 마커로 바로잡기: 그리퍼 위 ArUco 마커(보정 때 붙인 것)를 떼지 않고 두면, 빠듯한 집기 직전에 위 카메라로 손끝 실제 위치를 재서
    #   어긋난 만큼 옮김 (Fiducial Exoskeleton 논문의 '이동 → 측정 → 차이만큼 이동'). 마커가 2번 연속 안 보이면 그 판은 자동으로 끔
    "marker_servo": {"enabled": True, "plans": ["box"], "classes": [], "iters": 2, "tol_cm": 0.15, "max_cm": 3.0,
                     "settle_s": 0.4, "tries": 6, "give_up_after": 2, "above_top_cm": 1.5},
    "grip_confirm_push": 2,         # 11-30: 막힌 느낌(2번 연속 덜 닫힘) 뒤 그 자리에서 이만큼 더 밀어 보고 정말 안 닫히면 멈춤 (말랑한 물체가 조금씩 눌리면 계속 닫음)
    "grip_step": 6, "grip_step_ms": 150, "grip_contact_lag": 8, "grip_squeeze": 8, "grip_hold_lag": 4,
    "retry_open_extra": 20,         # 밀림 후 재시도 때 그리퍼를 이만큼 더 넓게
    "lying_aspect": 1.7,            # 둥근 물체 박스의 긴 변/짧은 변이 이보다 크면 '누운 자세'
    "save_failures": True,          # 실패 시도 사진 저장
    "anti_backlash_deg": 3.0,       # 베이스 서보는 항상 같은 방향(각도가 커지는 쪽)으로 도착 — 기어 틈 오차를 일정하게. 0 = 끔
    "aruco": {"id": 0, "dz_cm": 5.0, "grid": 5, "r_min": 12.0, "r_max": 23.0, "ang": 55.0,
              "heights": [3.0, 7.0], "settle_s": 1.0,    # dz_cm: 그리퍼 끝(쥐는 점)에서 마커 중심까지 거리
              # 11-30: 높이 4/9 → 3/7 + 가장 세운 기울기(0.5°) → 마커가 덜 비스듬함 (시뮬 중앙 51° → 41°), 화면 밖 점은 빼고 측정
              "steep": True, "view_margin_px": 25,
              # 12-07 마커 상자(캡): 위 + 옆 4면에 서로 다른 마커 → 팔이 어디 있든 카메라를 향한 면 하나는 보임. 꺼져 있으면 예전 마커 한 장
              "cap": {"enabled": False, "face_mm": 44, "marker_mm": 34, "ids": {"front": 2, "back": 3, "left": 4, "right": 5}},
              "min_frames": 2,          # 측정 1곳당 서로 다른 '새' 화면이 이만큼 있어야 유효 (같은 정지 화면은 1장으로 셈)
              "max_spread_cm": 1.0,     # 그 화면들 사이 마커 위치가 이보다 흩어지면 무효 (흔들림·오인식)
              "max_err_cm": 5.0,        # 오차가 이보다 큰 점은 이상치 → 보정표에 안 넣음 (보정표 적용도 5cm 까지만 씀)
              "min_points": 4,          # 유효한 점이 이보다 적으면 기존 자동 보정표를 그대로 둠
              # 12-01 마커 부착 어긋남: 마커 중심이 그리퍼 축에서 벗어난 정도 [앞(+, 로봇에서 멀어지는 쪽), 왼쪽(+)] cm.
              # '마커 어긋남 재기'로 측정 → 모든 마커 계산(격자 측정·보정표·마커로 바로잡기)에서 자동으로 뺌
              "mount_cm": [0.0, 0.0],
              "target_id": 1, "target_mm": 40, "target_cross_mm": 55,   # 테이블 표적: ID 1 마커 + 마커 오른쪽 55mm 에 십자
              "mount_z_cm": 1.0,        # 표적 위로 갈 때 손끝 높이 (표적 면 기준)
              "target_h_cm": 0.0},      # 표적 종이를 올려놓은 면의 높이 (테이블 0). 종이팩 높이(약 4cm)에 두면 실제 집는 자세와 같아져 더 정확
    "probe": {"lag": 6, "step_cm": 0.25, "start_z": 4.0, "min_z": -1.5,
              "points": [[16, 0], [12, -8], [12, 8], [20, -8], [20, 8]]},
    "drift_autofix": False,   # 12-08 기본 끔 (화면 비교로 좌표 변환을 자동으로 옮기는 것 — 물체·조명 변화를 밀림으로 잘못 볼 수 있음 → 경고만)
                      "drift_fix_min_px": 3, "drift_fix_max_px": 20,
    "time_per_object_s": 50,        # 한 물체에 이 시간 넘게 쓰면 맨 뒤로 미룸 (6분 ÷ 6개)
    "defer_min_left_s": 25,         # 미룬 물체는 남은 시간이 이보다 많을 때만 다시 시도
    "use_variants": True,           # 실패하면 다른 집기 방식(후보)으로, 잘 되는 방식을 자동 선택
    "flat_grasp_z": 0.3,            # 납작한 물체(과자봉지) 가장자리 집는 높이
    "edge_inset_cm": 1.0,           # 가장자리에서 이만큼 안쪽
    "collision_detect": True,       # 내려가다 관절이 명령보다 크게 밀리면 충돌로 보고 멈춤
    "collision_lag": 12,
    # 색종이 구역 (모델이 인식하는 구역 클래스 → 분류). 구역은 집지 않고, 인식한 위치로 내려놓음
    "zones": {"red_zone": "plastic", "green_zone": "vinyl", "blue_zone": "paper"},   # 빨강 = 플라스틱, 초록 = 비닐, 파랑 = 종이
    "drop_mode": "zone",            # zone = 인식한 구역 위치로 / pose = 저장한 drop 자세로
    "drop_height_cm": 2.0,          # 구역 위에서 물체 바닥을 이 높이까지 내린 뒤 놓기 (예전 4.0 → 2.0: 튀어 나가지 않게)
    "drop_min_tip_cm": 2.0,         # 놓을 때 그리퍼 끝은 이 높이보다 낮게 내려가지 않음
    # 자세·크기별 규칙 집기: 물체마다 치수를 넣지 않고 '카메라로 잰 폭·높이' + '로봇 상수(그리퍼 벌림 폭·손가락 길이)'로 정함
    "grasp_rules": {"enabled": True,
                    # 아래 두 값이 None 이면 Yahboom 공식 URDF(dofbot_moveit) 메시로 계산한 그리퍼 표(GRIP_TABLE)로 자동:
                    #   gripper_open 각도에서의 손가락 사이 폭 / 손가락 끝 → 손바닥 길이 (평행 링크라 열수록 짧아짐)
                    "open_width_cm": None,   # 직접 잰 값이 있으면 숫자로 (자동보다 우선)
                    "finger_len_cm": None,
                    "margin_cm": 0.6,        # 폭 여유: 물체 폭 > 벌림 폭 - 여유 면 '넓은 물체'
                    "wall_depth_cm": 1.5,    # 넓은 원형(입구가 위인 컵) 벽 잡기: 테두리에서 이만큼 아래를 잡음
                    "wall_classes": ["yogurt_cup"],   # 벽 잡기는 컵에만 (11-28: 구겨진 종이·비닐에 걸리던 것 막음)
                    "tall_cm": 6.0,          # 서 있는 둥근 물체가 이보다 키 크면 손가락 길이만큼만 내려가 위쪽을 잡음
                    "open_max": None},       # 넓은 상자를 잡을 때 그리퍼 각도 (기계적 끝보다 3~5° 덜). None = gripper_open 그대로
    "grasp_min_z_cm": 2.0,          # 집을 때 그리퍼 끝(쥐는 점) 최소 높이 — 규칙 집기 (ACT 는 act.min_z_cm)
    "grasp_min_z_skip": [],   # 11-30: 모든 물체 집는 높이 하한 2cm (예전 11-28: 과자봉지·비닐 제외 → 그리퍼가 너무 내려감)
    "zone_margin": 1.3,             # 색종이를 '찾을 때' 여유: 박스를 이만큼 키운 띠 = 가장자리(zone_edge) — 분류됨으로 치지 않음
    "qa": {"idle_min_s": 0.6, "idle_warn_pct": 10, "idle_bad_pct": 20},   # 시연 검사: 이 초 넘게 가만히 있던 구간만 '멈춤'으로 셈
    "zone_fresh_s": 10,             # 시작 직전 이 초 안에 본 색종이 위치는 '이번 판 위치'로 인정
    "zone_in_frac": 1.0,            # 물체가 색종이에 '들어갔다'(분류됨·채점)고 보는 경계: 색종이 박스의 이 비율 안 (1.0 = 박스 그대로)
    "zone_edge_retry": 1,           # 가장자리 띠에 걸친 물체를 다시 집어 안쪽으로 옮기는 최대 횟수 (같은 자리당)
    "exam_set_auto": True,          # 11-30: small 이어도 물체가 4개 이상 보이면 full(6종류 각 1자리)로 이름 정하기·개수 판단
    "exam_set": "small",            # 시험 세트: small = 종류별 1개 (3개, 기본 과제) / full = 종류별 2개 (6개, 가산점)
    "expected_objects": 6,          # 시험 물체 수 — '남은 물체 없음'이어도 색종이 안 물체가 이보다 적으면 한 번 더 관측
    "empty_recheck": {"max": 2, "conf_scale": 0.7, "diff_th": 35, "min_area_px": 400},  # 다시 관측: 인식 문턱 ×0.7, 빈 테이블 비교
    "track_cm": 5.0, "track_far_cm": 8.0,   # 이번 판 물체 번호: 관측마다 이 거리 안이면 같은 물체 (멀면 같은 이름일 때만 8cm 까지)
    "recheck_conf": 0.6,            # 이보다 신뢰도가 낮으면 손목 카메라로 종류 재확인
    "frame_max_age_s": 3.0,         # 이보다 오래된 인식 결과로는 움직이지 않음
    "cam_lock": {},                 # 카메라별 고정한 노출·색 (화면 버튼으로 저장)
    "drift_px_warn": 8,             # 위 카메라가 보정 때보다 이만큼(px) 밀리면 경고
    "grasp_learn": {"enabled": False, "min_samples": 3,   # 12-08 기본 끔 (놓고 보기 보정과 이중 보정)
                    "max_offset_cm": 4.0,
                    "learn_from_test": True, "learn_from_auto": True, "teach_max_dist_cm": 6.0},
    # ---- 시험 운영 (11-27)
    "exam_mode": False,             # 시험 모드: 규칙 탭의 '시험 권장값'을 한 번에 적용한 상태 (켜기 전 설정은 rules_backup.json)
    "rules": {                      # 규칙 탭 켜기/끄기 (설정의 다른 값과 겹치는 규칙은 그 값을 직접 씀 → app.RULES 참고)
        "arrive_check": False,      # 12-08 기본 끔 (성공은 초기 자세에서 위 카메라로 확인). 구역 도착(각도) 확인 실패 → 놓지 않고 제자리에 내려놓기 (끄면: 명령한 위치에 갔으면 그대로 놓음)
        "drop_collision": False,    # 12-08 기본 끔. 놓으러 내려가다 '충돌' 감지 → 멈추고 2.5cm 높여 다시 (끄면: 끝까지 내려가 놓음)
        "carry_drop_check": False,  # 12-07 기본 끔. 놓기 직전 '옮기다 떨어뜨림' 판정 → 열고 실패 처리 (끄면: 그대로 놓음)
        "pick_collision": False,    # 12-08 기본 끔. 집으러 내려가다 '충돌' 감지 → 실패 처리 (끄면: 끝까지 내려가 쥠)
        "wrist_rename": True,       # 신뢰도 낮으면 손목 카메라로 이름 바꾸기
        "act": True,                # ACT 정책 사용 (enabled_classes 에 있는 물체)
        "retry_modes": True,        # 실패 원인 판정 → 다음 시도에 넓게 열기·천천히·더 세게
        "dup_fix": True,            # 같은 이름 중복·빠진 종류 바로잡기 (확대 재검출·낮은 문턱 재검색)
        "recover_missing": True,    # 기대 수보다 적게 보이면 빠진 종류만 낮은 문턱으로 다시 찾기
        "zone_fresh": True          # 이번 판에 본 색종이 위치만 씀 (끄면: 마지막으로 본 위치도 씀 — 색종이를 안 옮기는 시험용)
    },
    "exam_quota": {"paper": 1, "vinyl": 1, "plastic": 1},   # (예전 custom 세트용 — 11-28 부터 안 씀: small = 재질별 1개, full = 6개)
    # 확실히 쥐기: 위 카메라로 잰 '손가락 사이에 들어갈 폭'에서 squeeze_cm 만큼 덜 벌어진 각도까지는 반드시 닫음
    #   (닿음 감지가 너무 일찍 멈춰 헐겁게 쥐는 것 방지 · 물체마다 크기가 달라도 같은 세기) — 부드러운 물체는 끝까지
    # 비닐류: 중심점(안 되면 마스크 안 가장 깊은 점)을 지나는 가장 짧은 폭 방향으로 손가락을 닫음 (11-28)
    "chord_grasp": {"enabled": True, "categories": ["vinyl"]},
    "grip_auto": {"enabled": True, "squeeze_cm": {"plastic": 1.0, "paper": 0.6, "vinyl": 1.5},
                  "full_close_classes": ["vinyl_bag", "snack_wrapper", "paper_ball"]},
    "lying_round_grasp": {"enabled": True, "below_cm": 0.8, "min_z": 1.0},   # 12-07 누운 병 손끝을 가운데보다 아래로
    "max_speed_dps": 120,            # 12-01 4차 급발진 방지 기본 켬: 관절이 90° 돌면 최소 1.5초 (0 = 제한 없음)
    "llm_assist": {"enabled": False, "backend": "claude_code", "claude_bin": "claude", "model": "", "api_model": "claude-haiku-5-5",
                   "timeout_s": 30.0, "max_calls": 2, "conf_below": 0.8, "min_conf": 0.6, "match_cm": 3.0, "wait_s": 20.0,
                   "modes": ["auto", "mock"], "extra_args": [], "max_side": 1024,
                   "task1": True, "task2": True},   # 12-02: LLM 재질 보조 (기본 꺼짐) · 12-07 task1·task2 둘 다
    "defer_after_fails": 1,          # 12-07: 1번 실패하면 바로 미룸 (예전 3) → 다른 물체 먼저, 다 해 본 뒤 다시 (포기 안 함)
    "defer_by_time": False,          # 12-02: 시간(물체당 50초·재시도 예산)으로 3번 전에 미루기 — 기본 끔
    "defer_min_left_s": 12,
    "task": "task1",                 # 12-07: task1 = 우리 조 물체 / task2 = 다른 조 물체
    "task2_grasp": {"enabled": True, "contact": False, "default_h": 12.0, "margin_cm": 3.0, "floor_cm": 1.0, "open_servo": 5,
                    "step_cm": 0.3, "step_ms": 180, "lift_cm": 0.3, "use_llm_h": True, "use_persp_h": True, "max_h": 22.0},
                                     # 12-07 task2 공용 집기: 높이 모름 → 높게 접근 → 예상 윗면 위부터 천천히 → 닿으면 멈춰 쥠
    "obj_dims": {"enabled": False, "values": {}, "when": {}},   # 12-07: 직접 잰 물체 치수 (task1 에서 켰을 때만 적용, 기본 꺼짐)
    "exam_time": {"enabled": True, "small": 180, "full": 360, "overtime": True},   # 12-02: 시험 제한 시간 — small 3분 · full 6분 (모의는 배치 수로)
    "exam_cells": {"r": [15.0, 20.0], "a": 20.0},                # 12-02: 경우의 수 지도 9칸 (거리 3 × 방향 3)
    "top_camera_only": True,        # 12-01 5차: 집기 시험·모의·실제 시험에서 손목 카메라를 전혀 안 씀 (판단은 위(보조) 카메라만)
    "exam_zone_cleared": True,      # 12-01 5차: 실제 시험은 놓은 물체를 사람이 바로 치움 → 색종이는 늘 비어 있음 (늘 가운데에 놓고, 색종이 안에서 안 보여도 확인)
    "grip_tune": {"close": {}, "squeeze": {}},   # 12-01 5차: 그리퍼 닫는 각도·조이기 — '*'(모든 물체) < 물체 < 물체.자세 (비우면 기본값)
    "ikcorr_bias": [0.0, 0.0],      # 12-01 5차: 보정표에 더해 모든 자리에 더할 이동 [앞+, 왼쪽+] cm
    "grasp_z_corr": {"enabled": True, "classes": ["yakult"], "per_side_cm": 0.7, "per_r_cm": 0.0, "r0_cm": 15.0, "max_cm": 2.0},   # 12-07 선 야쿠르트 위치별 집는 높이 보정
    "pick_never_skip": True,         # 12-08: 도달 불가·이동 실패·접촉 측정 불가·놓기 도착 미확인으로 멈추지 않고 그대로 진행 (정지·비상만 예외)
    "empty_check_hard": {"enabled": True, "classes": ["yakult", "yogurt_cup", "carton"], "gap_cm": 0.6},   # 12-08 딱딱한 물체: 끝까지 닫힘 = 빈손 → 바로 다시 관측
    "peek_deg": 90,
    # 12-09 C 가로막는 높은 물체 먼저: 낮은 물체(L)를 집을 차례에 높은 물체(H)가 바로 옆(중심 거리 near_cm)이거나
    #   로봇→L 직선 옆 path_cm 안(그리고 L 보다 로봇에 가까움)이면 H 를 먼저. H 가 이미 미뤄졌으면 규칙 풂
    "block_first": {"enabled": True, "near_cm": 5.0, "path_cm": 4.0, "min_tall_h": 3.0,
                    "tall_classes": ["yakult", "yogurt_cup", "carton"], "low_classes": ["vinyl_bag", "snack_wrapper", "paper_ball"]},
    # 12-09 D 시험 물체 수 고정: 책상 위 물체 수 ≤ 시험 개수(3·6) − 확인된 성공. 넘치면 가까운(merge_cm) 같은 재질(또는 둘 다 말랑한) 둘을
    #   한 물체로 합침 (비닐 한 장이 반반 두 물체로 보이는 경우). 자동 분류·모의 시험 판에서만
    # 12-11 누운 야쿠르트 크기·모양 규칙: 비닐·과자봉지로 인식됐는데 위에서 본 모양이 누운 야쿠르트면 야쿠르트로.
    #   실측(라벨 1734개, Roboflow 640×640 늘림을 원래 640×480 으로 되돌려 잼. 색종이 한 변 기준 길이·폭 + 볼록함·꽉 참 + 표면 결(라플라시안)):
    #   기본(box_loose + 결) 누운 야쿠르트 67/79, 비닐·과자봉지 0/634, 종이공·종이팩 0 / 엄격(box_strict + 결) 52/79, 0/634
    "yakult_shape_rule": {"enabled": True, "from": ["vinyl_bag", "snack_wrapper"], "max_conf": 0.97, "lap_max": 10.0,
                          "box_loose": {"lz": [1.3, 2.1], "wz": [0.7, 1.1], "asp": [1.4, 2.4], "sol": 0.94, "fill": 0.80},
                          "box_strict": {"lz": [1.4, 1.95], "wz": [0.8, 1.1], "asp": [1.5, 2.2], "sol": 0.95, "fill": 0.84}},
    # 12-11 헷갈리는 물체 바로잡기 (모양 + 색·결 판별식, 라벨 1734개 실측·녹화 단위 교차검증으로 문턱을 물체 쌍마다 정함)
    #   p = 두 물체만 가르는 판별식 확신도 문턱. 7종류 전체 판별식도 같은 물체를 1순위로 봐야 바꿈. 바꾸는 쪽 재질·이름 자리가 비어 있어야 함
    "lookalike": {"enabled": True, "max_conf": 0.97,
                  "pairs": {"yogurt_cup_to_vinyl_bag": {"enabled": True, "p": 0.96},
                            "vinyl_bag_to_yogurt_cup": {"enabled": True, "p": 0.98},
                            "carton_to_yakult_lie": {"enabled": True, "p": 0.80},
                            "vinyl_bag_to_paper_ball": {"enabled": True, "p": 0.70},
                            "paper_ball_to_vinyl_bag": {"enabled": True, "p": 0.95, "sol_max": 0.93},
                            "paper_ball_to_yakult_stand": {"enabled": True, "p": 0.60, "ring_min": 0.2}}},
    "count_cap": {"enabled": True, "merge_cm": 8.0, "soft_classes": ["vinyl_bag", "snack_wrapper", "paper_ball"]},
    "grip_close_ms": 250,             # 12-09: 그리퍼 닫는 시간 (길게 = 천천히). 물체별 classes.<이름>.grip_close_ms
    # 12-08 옮기는 동안 관측: 집은 물체를 들어 올린 뒤 ~ 다음 관측 전까지 위 카메라로 계속 봄 → 초기 자세에서 팔에 가려지는 물체를 '기억'
    #   초기 자세에서 후보가 없으면 2번 이상 본 기억 물체를 바로 집음(좌우 비켜서 관측 전) · 이름(재질)이 다르면 '애매' → LLM
    #   ncnn: 옮기는 동안만 NCNN 인식기 따로 사용 (메인 인식은 그대로). 폴더가 없으면 PyTorch 로
    "transit_obs": {"mode": "off", "enabled": False, "ncnn": False, "interval_pt": 1.2, "interval_ncnn": 0.5, "min_seen": 2,
                    "merge_cm": 3.0, "arm_clear_cm": 7.0, "max_age_s": 150, "conf_scale": 0.9},
    "mismatch_deg": 10,               # 12-08: 도착 뒤 잰 실제 각도가 명령과 이만큼 넘게 다르면 '실제 자세 기준 + 느리게' 이동
    "mismatch_speed_dps": 60,
    "peek_hold_s": 4.0,               # 12-08: 좌/우 각각 멈춰서 계속 인식하는 최대 시간 (투표 1회 약 1~2초 → 2~3번 관측)
    "peek_speed_dps": 60,             # 12-08: 비켜서 관측할 때 베이스 회전 속도 (90° 약 1.5초)
    "peek_occlusion": True,
    "undo_enabled": True,             # 12-08: 설정·보정값을 바꾸는 요청마다 바꾸기 전 상태 자동 저장 (되돌리기)
    "pose_alt_on_repeat": True,
    "pose_clf": {"enabled": False, "min_conf": 0.7, "min_acc": 0.85, "min_per": 5},   # 12-08 자세 분류기 (대시보드에서 찍어 학습, 정확도 확인 뒤 켬)
    "zcorr_table": {"enabled": True, "classes": ["yakult"], "points": [], "general": True, "general_z": 2.0},
    "marker_cal": {"block_apply": True},   # 12-08 마커 팔 치수 맞춤·테이블 높이(d1) 적용 막기   # 12-08 선 야쿠르트 위치별 높이 보정표 (실측 · 있으면 옆 보정 대신)                  # 12-08: 안 보이는 물체 → 베이스 ±90° 로 그리퍼 비켜 관측
    "always_close": True,            # 12-07: 무조건 그리퍼 닫기 (막힘 감지·충돌·높이 미도달로 안 닫고 끝내지 않음, 정지·비상만 예외)
    "grip_stall": {"enabled": True, "squeeze": 6, "soft_squeeze": 8, "poll_s": 0.05, "still_deg": 1.5, "still_n": 2, "extra_s": 0.4,
                   "min_move_deg": 10, "soft_plus": False, "soft_plus_squeeze": 14, "soft_still_n": 6, "soft_still_deg": 1.0},
    # 12-11: A 비닐류 강화(soft_plus)는 기본 끔 = 12-09 ebeebf01 원래 동작 (말랑한 물체 조이기 8°, 막힘 판정 딱딱한 물체와 같음,
    #   끝까지 닫기 끔일 때 180° 강제 없음). 규칙 탭 '비닐류 집기 강화 (A)'로 켜면 조이기 soft_plus_squeeze·soft_still_n/deg·180° 강제
    # 12-09 A: soft_squeeze 8 → 14 (봉지는 눌리는 물체라 더 조여도 드르륵 없음), min_move_deg: 출발 뒤 이만큼 움직이기 전엔 '막힘' 안 봄
    #   (서보가 출발 전 멈춰 있는 순간을 막힘으로 착각 방지), soft_still_n/deg: 말랑한 물체는 0.3초 동안 거의 안 움직여야 막힘  # 12-09 B안: 막히는 즉시 힘 빼기 (app.py _close_stall)
    "collision_near_cm": 2.0,        # 12-07: 내려가다 막힌 높이가 목표 집는 높이 + 이 안이면 실패 대신 그 자리에서 쥠 (0 = 끔)
    "stand_keep": {"enabled": True, "classes": ["yakult", "yogurt_cup"]},   # 12-07: 선 채로 쥔 병·컵 → 같은 기울기로 살포시 놓기
    "gentle_place": {"enabled": True, "start_cm": 2.0, "clear_cm": 0.4, "final_ms": 1500, "ms_per_cm": 120, "open_ms": 900},
    "release": {"lift_cm": 4.0,     # 놓은 뒤 그리퍼를 수직으로 이만큼 올리고 나서 다음 동작 (옆으로 쓸지 않게)
                "open_ms": 500},
    "cycle_pose": "home",           # 매 물체마다 돌아갈 자세: home(관측 자세) / init(초기 자세) — 관측은 그 자세에서
    # 팔로 구역 위치 가르치기: 그리퍼 끝을 색종이 중심 위에 맞추고 [이 위치 저장] → 놓을 때 카메라 위치보다 우선
    "zone_teach": {"enabled": True, "points": {}},      # points: {재질: {"x", "y", "servos", "ts"}}
    "pick_order": {"enabled": False, "order": []},      # 집는 순서 (이름 또는 재질). 목록에 없는 것은 뒤에 기존 순서로
    "dup_fix": {"uniq_classes": ["carton", "paper_ball", "snack_wrapper", "vinyl_bag", "yakult", "yogurt_cup"],   # 시험 물체 = 서로 다른 6종류 → 한 판에 1개씩
                "dup_low_conf": 0.05, "min_score": 0.05, "elim": True, "lock_conf": 0.85,     # 중복 다시 지정: 그 자리 낮은 문턱 재인식 신뢰도 / 근거 없고 남은 이름 1개면 그 이름
                "zoom": True, "zoom_pad": 0.6, "zoom_conf": 0.25,   # 확대 재검출: 박스를 이만큼 키워 잘라 2배로 다시 인식
                "low_conf": 0.1, "low_need_frac": 0.5},              # 빠진 종류 재검색 문턱 (그 종류만)
    # 선 야쿠르트 비스듬히 잡기: 손끝은 병 중심 위 수직선, 그리퍼 기울기는 '접근 → 쥐기 → 들기' 전 구간 관절 여유로 고름
    # 11-30: 첫 시도 = 모든 물체 기본 규칙(base) / 다시 시도해도 손가락 방향(핑크 선)·위치(흰 +)는 그대로 (높이만 바꿈)
    "grip_fixed": {"enabled": True, "base_first": True},
    # cup_inverted: 뒤집혀 선 요플레도 선 야쿠르트처럼 비스듬히 (몸통 옆-옆, 뒤집힌 컵 집는 높이·열림 그대로) — 11-30 기본 켬
    "tilt_grasp": {"enabled": True, "classes": ["yakult"], "cup_inverted": True, "palm_clear_cm": 0.4, "palm_half_cm": 2.2,
                   "pitch_min": -90, "pitch_max": -35, "z_step_cm": 0.5, "min_margin_deg": 5.0,
                   "keep_pitch": True},  # 12-01: 비스듬히 쥔 물체는 쥘 때와 같은 기울기로 색종이에 놓음 (선 병이 선 채로)
    # 누운 병을 운반 중에 세워서 놓기 (실험): 집을 때 손목을 돌려 병을 반지름 방향으로 → 그리퍼를 거의 수평으로 세워 놓음
    #   2차(11-27): 그리퍼를 비스듬히(-40~-60°) 해서 쥐고 공중에서 손목을 돌려 세움 — 병과 색종이가 로봇에서 약 22cm 이상이면 바로,
    #   병이 가깝거나 밑면이 로봇 쪽이면 중간 자리(stage_r)에 밑면이 바깥을 향하게 눕혀 놓았다가 다시 쥠. 목 방향을 마스크로 알아야 함
    # 선 / 누운 야쿠르트 가리기 (11-27 5차): 위 카메라는 비스듬해서 먼 곳의 선 병이 길쭉하게(누운 것처럼) 보임 →
    # 카메라 위치로 '선 병이면 이렇게, 누운 병이면 이렇게 보일 것'을 그려 마스크와 겹침 비교. 애매하면 집으러 가서 손목 카메라로 바로 위에서 확인
    "stand_check": {"enabled": True, "classes": ["yakult"], "margin": 0.08, "min_iou": 0.65,
                    "ring": True, "ring_min": 0.2,          # 야쿠르트 뚜껑 고리가 보이면 선 병 (11-28)
                    "touch_frac": 0.15,                       # 윤곽의 이 비율 넘게 다른 물체에 닿으면 모양 판정을 믿지 않음 (손목 확인)
                    # 손목 카메라 확인: 기본 끔 (11-28: best.pt 는 위 카메라 사진으로 학습해 손목 화면에선 야쿠르트 0/167·요플레 3/207 장만 인식 →
                    # 확인이 늘 '안 보임'으로 끝나고 2~3초만 씀). 손목 사진으로 다시 학습하면 규칙 탭에서 켜기
                    "wrist": False, "wrist_stand_max": 1.45, "wrist_lie_min": 1.65},
    "upright_place": {"enabled": True, "classes": ["yakult"], "tilt_tol": 15.0, "neck_unknown_ok": True, "bottom_clear_cm": 1.5, "neck_min_taper": 0.08, "hole_check": True,
                      "stage": True, "stage_r": 23.5},
    # 요플레 컵 자세 (11-27 6차, 원래 비율 사진으로 다시 정함): 선 컵(입구 위·뒤집힘) = 사각 테두리가 그대로 보여 사각형(꽉 참),
    # 누운 컵 = 세로로 선 사각 테두리 + 몸통 = T자. 누운 컵은 몸통을 컵 축에 수직(옆-옆)으로, 뒤집힌 컵은 위쪽 몸통을 옆-옆으로 쥠
    "lying_cup": {"enabled": True, "classes": ["yogurt_cup"],
                  "fill_lying": 0.78, "fill_stand": 0.85, "solid_max": 0.95,   # 우리 사진: 선 0.77~0.99 / 누움 0.64~0.77 (가린 것 제외)
                  "min_iou": 0.6,            # T자 모양 맞추기 겹침이 이보다 작으면 '애매' (손목 카메라로 확인)
                  "grasp_frac": 0.65,        # 쥐는 점: 입구 테두리 → 바닥 방향으로 컵 높이의 65% (몸통 약 5.1cm)
                  "grasp_dz": 0.1,           # 쥐는 높이 = 그 점의 몸통 가운데(가장 넓은 곳) + 이만큼
                  "open_servo": 10,          # 벌림 5.84cm (공식 URDF 표) — 몸통이 그리퍼 기본 벌림 5.09cm 보다 넓음
                  "inv_depth_cm": 1.6,       # 뒤집힌 컵: 맨 위(바닥)에서 이만큼 아래 몸통을 쥠
                  "wrist_fill_lying": 0.8},   # 라벨 사진 40장: 누운 컵 0.44~0.57, 선·뒤집힌 컵 0.01~0.38
    "ncnn": {"enabled": False},     # 12-08: 더 이상 안 씀 (메인 인식은 항상 PyTorch). NCNN 은 transit_obs.ncnn 으로 옮기는 동안만
    "checkerboard": [9, 6],
    "square_cm": 2.5,
    "fisheye_balance": 0.5
}


class Config:
    def __init__(self):
        self.path = P('config.json')
        self.recovered = None
        data = {}
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding='utf-8') as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError('설정 파일 형식이 dict 가 아님')
            except Exception as e:
                # 파일은 있는데 깨짐: 원본을 보존하고, 직전 정상본(.bak) → 최근 백업 순서로 복구 (예전엔 기본값으로 덮어써 팀 입력값이 사라짐)
                broken = f"{self.path}.broken-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
                try:
                    shutil_copy(self.path, broken)
                except Exception:
                    broken = None
                data, src = {}, None
                cands = [self.path + '.bak'] + sorted(glob.glob(P('snapshots', '*', 'config.json')), key=os.path.getmtime, reverse=True)
                for cand in cands:
                    try:
                        with open(cand, encoding='utf-8') as f:
                            dd = json.load(f)
                        if isinstance(dd, dict) and dd:
                            data, src = dd, cand
                            break
                    except Exception:
                        continue
                self.recovered = {'error': str(e)[:120], 'broken_copy': broken, 'from': src,
                                  'when': datetime.now().strftime('%m-%d %H:%M')}
                print(f'[설정] config.json 이 깨져 있어요 ({e}) → 원본 보존 {broken}, 복구: {src or "기본값"}')
        # 예전 기본값(빨강=종이, 파랑=플라스틱)은 착오 → 저장본이 그 값 그대로면 한 번만 바로잡음 (직접 바꾼 값은 건드리지 않음)
        if data.get('zones') == {"red_zone": "paper", "green_zone": "vinyl", "blue_zone": "plastic"} and not data.get('zones_fixed_v2'):
            data['zones'] = dict(DEFAULT_CONFIG['zones'])
            print('[설정] 구역 매핑을 빨강=플라스틱, 파랑=종이 로 바로잡았어요')
        data['zones_fixed_v2'] = True
        if not data.get('heights_v1'):            # 놓는 높이 예전 기본값(4cm)은 한 번만 새 기본값(2cm)으로
            if data.get('drop_height_cm') == 4.0:
                data['drop_height_cm'] = DEFAULT_CONFIG['drop_height_cm']
            data['heights_v1'] = True
        if not data.get('upright_v2'):           # 11-27 3차: 누운 야쿠르트 세워 놓기 기본 켬 (안 되는 경우만 눕혀 놓음)
            up_ = data.get('upright_place')
            if isinstance(up_, dict):
                up_['enabled'] = True
                if up_.get('neck_min_taper') == 0.15:
                    up_['neck_min_taper'] = 0.12
            data['upright_v2'] = True
        if not data.get('min_z_skip_v1'):        # 11-28: 과자 봉지·비닐은 집는 높이 하한(2cm)에서 뺌 (직접 넣은 이름은 그대로 둠)
            sk = data.get('grasp_min_z_skip')
            if isinstance(sk, list):
                for n_ in ('snack_wrapper', 'vinyl_bag'):
                    if n_ not in sk:
                        sk.append(n_)
            data['min_z_skip_v1'] = True
        if not data.get('dims_v2'):              # 12-07: 잰 치수를 classes 에 바로 쓰던 것(12-07 첫판) → obj_dims 로 옮기고 원래 기본값으로 되돌림
            cls_ = data.get('classes') if isinstance(data.get('classes'), dict) else {}
            od_ = data.setdefault('obj_dims', {'enabled': False, 'values': {}, 'when': {}})
            for n_, cc_ in cls_.items():
                dm_ = cc_.get('dims_measured') if isinstance(cc_, dict) else None
                if not isinstance(dm_, dict):
                    continue
                dflt_ = DEFAULT_CONFIG['classes'].get(n_, {})
                vals_ = {}
                for grp_, keys_ in (('box_dims', ('L', 'W', 'D')), ('cup_geom', ('h', 'flange', 'rim', 'bot'))):
                    if isinstance(cc_.get(grp_), dict):
                        for k_ in keys_:
                            if dm_.get(k_) and k_ in cc_[grp_]:
                                vals_[f'{grp_}.{k_}'] = cc_[grp_][k_]
                                if k_ in (dflt_.get(grp_) or {}):
                                    cc_[grp_][k_] = dflt_[grp_][k_]
                for k_ in ('height', 'diameter_cm'):
                    if dm_.get(k_) and k_ in cc_:
                        vals_[k_] = cc_[k_]
                        if k_ in dflt_:
                            cc_[k_] = dflt_[k_]
                if dm_.get('diameter_cm'):
                    cc_.pop('lying_height', None); cc_.pop('lying_grasp_z', None)
                if n_ == 'yogurt_cup' and dm_.get('h') and 'height' in dflt_:
                    cc_['height'] = dflt_['height']
                cc_.pop('dims_measured', None)
                if vals_:
                    od_.setdefault('values', {})[n_] = vals_
                    od_.setdefault('when', {})[n_] = dm_.get('_when')
            data['dims_v2'] = True
        if not data.get('box_seq_v1'):           # 12-02: 실패하면 그 자리에서 옆으로 다시 하지 않고 초기 자세로 돌아가 다시 보고 → 똑바로 ↔ 꼬집기
            bg_ = data.get('box_grasp')
            if isinstance(bg_, dict):
                bg_['side_retry'] = False
                bg_.setdefault('pinch', True)
            data['box_seq_v1'] = True
        if not data.get('driftfix_v1'):           # 12-08: 자동 밀림 보정(좌표 변환을 스스로 바꿈) 기본 끔 → 경고만, 적용은 버튼으로
            data['drift_autofix'] = False
            data['driftfix_v1'] = True
        if not data.get('lagfix_v1'):             # 12-08: '관절 밀림 = 닿음/충돌' 판정은 d1 측정과 같은 이유로 일찍 걸려 높게 잡음 → 기본 끔
            cg_ = data.get('contact_grasp')
            if isinstance(cg_, dict):
                cg_['enabled'] = False
            t2_ = data.get('task2_grasp')
            if isinstance(t2_, dict):
                t2_['contact'] = False
            ru_ = data.get('rules')
            if isinstance(ru_, dict):
                ru_['pick_collision'] = False
                ru_['drop_collision'] = False
            gl_ = data.get('grasp_learn')
            if isinstance(gl_, dict):
                gl_['enabled'] = False            # 예전 보정 기준으로 배운 집기 위치 오프셋 → 놓고 보기 보정과 겹쳐 이중 보정
            data['lagfix_v1'] = True
        if not data.get('neverskip_v1'):          # 12-08: 구역 도착 확인 끔 (놓은 뒤 초기 자세에서 위 카메라로 성공 확인)
            ru_ = data.get('rules')
            if isinstance(ru_, dict):
                ru_['arrive_check'] = False
            data['neverskip_v1'] = True
        if not data.get('noverify_v1'):           # 12-07: 그리퍼 닫기 최우선 — 빈손·떨어뜨림·위 카메라 중간 확인 끔 (못 집었으면 다음 관측에서 다시)
            gv_ = data.get('grasp_verify')
            if isinstance(gv_, dict):
                gv_['mode'] = 'off'
                gv_['top'] = False
            ru_ = data.get('rules')
            if isinstance(ru_, dict):
                ru_['carry_drop_check'] = False
            data['noverify_v1'] = True
        if not data.get('defer1_v1'):             # 12-07: 실패하면 바로 다음 물체 (예전 기본 3 일 때만 1로)
            if data.get('defer_after_fails') in (None, 3):
                data['defer_after_fails'] = 1
            data['defer1_v1'] = True
        if not data.get('grip180_v1'):            # 12-07: 그리퍼 끝까지 닫힘 = 180° (예전 기본값 176/179 일 때만 바꿈)
            gf_ = data.get('grip_full')
            if isinstance(gf_, dict):
                for k_, old_ in (('servo', 176), ('wall_servo', 179), ('soft_servo', 179)):
                    if gf_.get(k_) in (None, old_, float(old_)):
                        gf_[k_] = 180
            data['grip180_v1'] = True
        if not data.get('transit_off_v1'):        # 12-08: 옮기는 동안 관측 기본 끔 (이전 대시보드처럼 메인 인식·자세 분류기만)
            to_ = data.get('transit_obs')
            if isinstance(to_, dict):
                to_['mode'], to_['enabled'] = 'off', False
            data['transit_off_v1'] = True
        if not data.get('softgrip_v1'):           # 12-09 A: 말랑한 물체 막힌 뒤 조이기 8 → 14 (예전 기본값 그대로일 때만)
            gs_ = data.get('grip_stall')
            if isinstance(gs_, dict) and gs_.get('soft_squeeze') in (8, 8.0):
                gs_['soft_squeeze'] = 14
            data['softgrip_v1'] = True
        if not data.get('softgrip_v2'):           # 12-11: A 롤백 — v1 이 14 로 바꾼 값을 원래 8 로 (14 는 soft_plus 켤 때 soft_plus_squeeze 로)
            gs_ = data.get('grip_stall')
            if isinstance(gs_, dict) and gs_.get('soft_squeeze') in (14, 14.0):
                gs_['soft_squeeze'] = 8
            data['softgrip_v2'] = True
        if not data.get('llm_cb_v1'):             # 12-07: LLM 보조 — 우리 모델 신뢰도 0.8 미만이면 물어봄 (예전 기본 0.5 일 때만)
            la_ = data.get('llm_assist')
            if isinstance(la_, dict) and la_.get('conf_below') in (None, 0.5):
                la_['conf_below'] = 0.8
            data['llm_cb_v1'] = True
        if not data.get('speed_v2'):              # 12-07: 이동이 너무 느림 → 60°/초(기본값이던 것)만 120°/초로. 직접 바꾼 값은 그대로
            if data.get('max_speed_dps') in (None, 0, 60, 60.0):
                data['max_speed_dps'] = 120
            data['speed_v2'] = True
            data['speed_v1'] = True
        if not data.get('speed_v1'):              # 12-01 4차: 급발진 방지 — 속도 제한이 꺼져 있던(0) 설정을 60°/초로
            if not data.get('max_speed_dps'):
                data['max_speed_dps'] = 60
            data['speed_v1'] = True
        if not data.get('min_z_all_v1'):         # 11-30: 모든 물체 하한 2cm — 11-28 에 자동으로 넣은 과자봉지·비닐 제외를 되돌림
            sk = data.get('grasp_min_z_skip')
            if isinstance(sk, list):
                data['grasp_min_z_skip'] = [n_ for n_ in sk if n_ not in ('snack_wrapper', 'vinyl_bag')]
            data['min_z_all_v1'] = True
        if not data.get('aruco_v2'):             # 11-30: 격자 높이 4/9 → 3/7 (예전 기본값일 때만)
            ar_ = data.get('aruco')
            if isinstance(ar_, dict) and list(ar_.get('heights', [])) == [4.0, 9.0]:
                ar_['heights'] = [3.0, 7.0]
            data['aruco_v2'] = True
        if not data.get('box_dims_v1'):          # 11-30: 종이팩 상자 치수(놓인 면 자동 판정) — classes 는 통째로 덮어써서 기본값이 안 들어가므로 여기서 넣음
            c_ = (data.get('classes') or {}).get('carton')
            if isinstance(c_, dict) and 'box_dims' not in c_:
                c_['box_dims'] = {"enabled": True, "L": 9.6, "W": 5.5, "D": 4.0}
            data['box_dims_v1'] = True
        if not data.get('grip_soft_v1'):         # 11-30: 말랑한 물체 최대 닫힘 각도 — 예전 값은 빈 그리퍼도 손가락 사이가 1.3/1.0/0.5cm 남음
            cl0 = data.get('classes')               #   (URDF 표) → 눌린 비닐·종이공이 그 틈보다 얇으면 아예 안 쥐어짐. 예전 기본값일 때만 바꿈
            if isinstance(cl0, dict):
                for nm_, a_, b_ in (('paper_ball', 155, 175), ('vinyl_bag', 160, 176), ('snack_wrapper', 170, 176)):
                    c_ = cl0.get(nm_)
                    if isinstance(c_, dict) and c_.get('grip_close') == a_:
                        c_['grip_close'] = b_
            data['grip_soft_v1'] = True
        if not data.get('contact_floor_v1'):     # 11-30: 테이블 닿기 감지 집기가 테이블 아래(-1cm)까지 누르던 것 → 0.3cm 에서 멈춤
            cg0 = data.get('contact_grasp')
            if isinstance(cg0, dict) and float(cg0.get('min_z', -1.0)) < 0.3:
                cg0['min_z'] = 0.3
            data['contact_floor_v1'] = True
        if not data.get('wrist_align_off_v1'):   # 11-28: 손목 카메라 미세 보정 기본 끔 (손목 화면 인식이 거의 안 됨)
            wa0 = data.get('wrist_align')
            if isinstance(wa0, dict):
                wa0['enabled'] = False
            data['wrist_align_off_v1'] = True
        if not data.get('wrist_check_off_v1'):   # 11-28: 자세 애매 손목 확인 기본 끔 (손목 화면 인식이 거의 안 됨)
            sc0 = data.get('stand_check')
            if isinstance(sc0, dict):
                sc0['wrist'] = False
            data['wrist_check_off_v1'] = True
        if str(data.get('exam_set', '')).lower() == 'custom':   # 11-28: 시험 세트는 small(재질별 1개)·full(6개)만
            data['exam_set'] = 'small'
        if not data.get('cup_v3'):               # 11-27 6차: 원래 비율 사진으로 다시 정한 기준 (요플레 T자 판정, 야쿠르트 목 8%)
            up_ = data.get('upright_place')
            if isinstance(up_, dict) and up_.get('neck_min_taper') in (0.12, 0.15):
                up_['neck_min_taper'] = 0.08
            lc0 = data.get('lying_cup')
            if isinstance(lc0, dict):
                for k_ in ('min_aspect', 'min_taper', 'shift_frac'):
                    lc0.pop(k_, None)
            yc = (data.get('classes') or {}).get('yogurt_cup')
            if isinstance(yc, dict):
                yc.setdefault('cup_geom', dict(DEFAULT_CONFIG['classes']['yogurt_cup']['cup_geom']))
            data['cup_v3'] = True
        if not data.get('dims_v2'):              # 11-27: 공식 URDF 그리퍼 표·야쿠르트 실제 치수 — 예전 기본값 그대로인 것만
            gr = data.get('grasp_rules')
            if isinstance(gr, dict):
                if gr.get('open_width_cm') == 5.0:
                    gr['open_width_cm'] = None
                if gr.get('finger_len_cm') == 3.5:
                    gr['finger_len_cm'] = None
            yk = (data.get('classes') or {}).get('yakult')
            if isinstance(yk, dict) and yk.get('height') == 9.0:
                yk['height'] = 7.5
                yk.setdefault('diameter_cm', 3.8)
                if yk.get('grasp_z') == 5.0:
                    yk['grasp_z'] = 4.5
            if data.get('center_h_frac') == 0.5:
                data['center_h_frac'] = 0.6
            data['dims_v2'] = True
        dfx = data.get('dup_fix')
        if isinstance(dfx, dict) and dfx.get('uniq_classes') == ["carton", "paper_ball", "yakult", "yogurt_cup"]:
            dfx['uniq_classes'] = list(DEFAULT_CONFIG['dup_fix']['uniq_classes'])   # 11-27 2차: 서로 다른 6종류 전부
        oe = data.get('one_each')
        if isinstance(oe, dict) and (oe.get('shape_ref') or {}).get('yakult') == [1.8, 2.0]:
            oe['shape_ref']['yakult'] = list(DEFAULT_CONFIG['one_each']['shape_ref']['yakult'])   # 예전 값은 누운 병 기준 → 세운 병으로
        self.data = json.loads(json.dumps(DEFAULT_CONFIG))
        self._merge(self.data, data)
        self.save()

    def _merge(self, dst, src):
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict) and k not in ('classes', 'prompts'):
                self._merge(dst[k], v)
            else:
                dst[k] = v

    def __getitem__(self, k):
        return self.data[k]

    def get(self, k, d=None):
        return self.data.get(k, d)

    def update(self, new):
        with json_lock(self.path):           # 두 팀원이 서로 다른 항목을 동시에 바꿔도 둘 다 남음
            self._merge(self.data, new)
            self.save()

    # ---- 임시 설정 (A/B 모의 시험): 메모리에만 적용, 설정 파일에는 원래 값이 저장됨
    #      → 판 도중 재부팅해도 시험용 기본값이 실험 설정으로 바뀌지 않음
    def apply_overlay(self, over, base):
        self._ov = json.loads(json.dumps(base))
        self._merge(self.data, over)

    def clear_overlay(self):
        ov, self._ov = getattr(self, '_ov', None), None
        if ov is not None:
            self._merge(self.data, ov)
            self.save()
        return ov is not None

    def overlay_active(self):
        return getattr(self, '_ov', None) is not None

    def save(self):
        ov = getattr(self, '_ov', None)
        try:                                   # 직전 정상본 보관 (깨졌을 때 복구용)
            if os.path.exists(self.path):
                with open(self.path, encoding='utf-8') as f:
                    json.load(f)
                shutil_copy(self.path, self.path + '.bak')
        except Exception:
            pass
        if ov is None:
            save_json(self.path, self.data)
            return
        d = json.loads(json.dumps(self.data))      # 임시 설정 중 다른 값이 바뀌어도 저장은 하되, A/B 값은 원래 값으로
        self._merge(d, ov)
        save_json(self.path, d)


# ----------------------------------------------------------------------------- 시작 시 정리 (포트·카메라 점유 프로그램 종료)
def _my_family():
    """나 자신과 부모 프로세스들 (죽이면 안 됨)"""
    pids, p = set(), os.getpid()
    while p > 1:
        pids.add(p)
        try:
            p = int(open(f'/proc/{p}/stat').read().split(')')[-1].split()[1])
        except Exception:
            break
    return pids


def _pid_cmd(pid):
    try:
        return open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\x00', b' ').decode(errors='ignore').strip()[:120]
    except Exception:
        return '?'


def _socket_inodes(port):
    out = set()
    for f in ('/proc/net/tcp', '/proc/net/tcp6'):
        try:
            for line in open(f).read().splitlines()[1:]:
                parts = line.split()
                if int(parts[1].split(':')[1], 16) == port and parts[3] == '0A':   # LISTEN
                    out.add(parts[9])
        except Exception:
            pass
    return out


def _pids_holding(match):
    """match(link) 가 True 인 파일/소켓을 열고 있는 프로세스"""
    found = {}
    for d in glob.glob('/proc/[0-9]*'):
        pid = int(d.split('/')[-1])
        try:
            for fd in os.listdir(f'{d}/fd'):
                try:
                    link = os.readlink(f'{d}/fd/{fd}')
                except OSError:
                    continue
                if match(link):
                    found[pid] = link
                    break
        except (PermissionError, FileNotFoundError):
            continue
    return found


def takeover(ports=(8765,), cameras=True, log=print):
    """다른 대시보드(예: 8765)와 카메라를 잡고 있는 프로그램을 종료.
    같은 사용자 프로그램은 바로 종료, root 프로그램은 sudo -n (비밀번호 없는 sudo) 로 시도."""
    import signal
    me = _my_family()
    targets = {}
    for port in ports:
        inodes = _socket_inodes(int(port))
        if inodes:
            for pid, l in _pids_holding(lambda l: l.startswith('socket:[') and l[8:-1] in inodes).items():
                targets[pid] = f'포트 {port}'
    if cameras:
        for pid, l in _pids_holding(lambda l: l.startswith('/dev/video') or l.startswith('/dev/media')).items():
            targets.setdefault(pid, f'카메라 {l}')
    killed = []
    for pid, why in targets.items():
        if pid in me:
            continue
        cmd = _pid_cmd(pid)
        try:
            os.kill(pid, signal.SIGTERM)
        except PermissionError:
            subprocess.run(['sudo', '-n', 'kill', str(pid)], capture_output=True)
        except ProcessLookupError:
            continue
        killed.append((pid, why, cmd))
        log(f' 종료: pid {pid} ({why}) {cmd}')
    if killed:
        time.sleep(1.5)
        for pid, _, _ in killed:      # 안 꺼진 건 강제 종료
            if os.path.exists(f'/proc/{pid}'):
                try:
                    os.kill(pid, signal.SIGKILL)
                except PermissionError:
                    subprocess.run(['sudo', '-n', 'kill', '-9', str(pid)], capture_output=True)
                except ProcessLookupError:
                    pass
        time.sleep(1.0)
    # /proc 로 못 본 root 프로그램까지 (sudo 가능할 때만)
    if cameras:
        subprocess.run("sudo -n fuser -k /dev/video* /dev/media* 2>/dev/null", shell=True, capture_output=True)
    return killed


# ----------------------------------------------------------------------------- 로봇팔
def find_arm_device():
    r = subprocess.run("grep -rl --include='*.py' 'class Arm_Device' /home/pi/colcon_ws/src ~/Dofbot 2>/dev/null",
                       shell=True, capture_output=True, text=True)
    files = [f for f in r.stdout.split() if 'checkpoint' not in f and '/build/' not in f] or r.stdout.split()
    try:
        from Arm_Lib import Arm_Device  # Pi 4 이미지
        return Arm_Device, 'Arm_Lib'
    except Exception:
        pass
    for f in files:
        try:
            sys.path.insert(0, os.path.dirname(f))
            spec = importlib.util.spec_from_file_location('arm_lib_real', f)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.Arm_Device, f
        except Exception:
            continue
    raise ImportError('Arm_Device 를 찾지 못했어요')


class Arm:
    """로봇팔 래퍼
    - enabled=False(모터 정지)면 모든 이동 명령을 무시 → 조이스틱·버튼·자동 분류 모두 멈춤
    - 관절 측정은 재시도하고 통계(재시도/실패 횟수, 마지막 RAW)를 남김
    - 토크 해제(손으로 시연) 중에는 실측값을 cmd 로 계속 갱신 → 시연 녹화가 실제 자세를 기록
    """

    def __init__(self, cfg, sim=False):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.sim = sim
        self.error = ''
        self.cmd = [90.0] * 6
        self.dev = None
        self.source = 'sim'
        self.enabled = bool(cfg.get('motor_enable_on_start', False))
        self.torque = True
        self.fast_read = 0             # >0 이면 실측값을 빠르게 측정 (녹화·관절 기록 중)
        self.last_jog = 0.0            # 마지막 조이스틱 입력 시각 (자동 이동 취소 판단용)
        self.move_end = 0.0            # 12-08: 마지막 팔 이동 명령이 끝나야 하는 시각 (이 뒤에 잰 실측값 = 도착 후 실제 자세)
        self.cmd_unknown = set()       # 12-08: 켤 때 각도를 못 읽어 90° 로 가정한 관절 (실제 위치 모름 → 첫 이동은 최악 거리로 천천히)
        self.slow_note = ''
        self.slow_until = 0.0          # 12-09: 실제 자세로 천천히 맞추는 이동이 끝나는 시각 — 그 전엔 조이스틱 입력 안 받음             # 12-08: 마지막 '실제 자세 기준 천천히 이동' 안내
        self.actual = [None] * 6       # 마지막 실측 각도
        self.actual_ts = 0.0
        self.stats = {'reads': 0, 'retries': 0, 'fails': 0, 'blocked': 0}
        self.raw = {'last': [None] * 6, 'errors': []}
        if not sim:
            try:
                cls, src = find_arm_device()
                self.dev = cls(cfg['arm_i2c_bus'])
                time.sleep(0.1)
                init = [self._read_retry(i) for i in range(1, 7)]
                self.cmd = [float(a) if a is not None else 90.0 for a in init]
                self.cmd_unknown = {i for i, a in enumerate(init) if a is None}
                self.actual = init
                self.source = src
            except Exception as e:
                self.error = f'로봇팔 연결 실패 → 시뮬 모드: {e}'
                self.sim = True
        self._mon = threading.Thread(target=self._monitor, daemon=True)
        self._mon.start()

    def clamp(self, i, a):
        lo, hi = self.cfg['limits'][i]
        return float(min(hi, max(lo, a)))

    # ---- 측정
    def _read(self, sid):
        try:
            return self.dev.Arm_serial_servo_read(sid)
        except Exception as e:
            self._err(f'servo{sid} 읽기 예외: {e}')
            return None

    def _err(self, t):
        es = self.raw['errors']
        es.append(f"{time.strftime('%H:%M:%S')} {t}")
        del es[:-15]

    def _valid(self, sid, v):
        if v is None:
            return False
        lo, hi = self.cfg['limits'][sid - 1]
        return lo - 10 <= v <= hi + 10

    def _read_retry(self, sid):
        n = max(1, int(self.cfg.get('read_retries', 3)))
        for k in range(n):
            v = self._read(sid)
            self.stats['reads'] += 1
            self.raw['last'][sid - 1] = v
            if self._valid(sid, v):
                return v
            if k < n - 1:
                self.stats['retries'] += 1
                time.sleep(0.005)
        self.stats['fails'] += 1
        self._err(f'servo{sid} 측정 실패 (RAW={v})')
        return None

    def read(self, sid):
        if self.sim:
            return int(round(self.cmd[sid - 1]))
        with self.lock:
            return self._read_retry(sid)

    def beep(self, units):
        """부저 (units × 100ms). 시뮬이면 기록만"""
        self.last_beep = (time.time(), units)
        if self.sim or self.dev is None:
            return False
        try:
            with self.lock:
                self.dev.Arm_Buzzer_On(int(units))
            return True
        except Exception:
            return False

    def read_all(self):
        vals = [self.read(i) for i in range(1, 7)]
        self.actual = vals
        self.actual_ts = time.time()
        return vals

    def _monitor(self):
        """실측 관절값 주기 측정. 토크 해제 중엔 실측값을 명령값으로 반영 (손으로 움직인 자세 = 기록 대상)"""
        while True:
            fast = (not self.torque) or self.fast_read > 0
            hz = self.cfg.get('monitor_fast_hz', 15) if fast else self.cfg.get('monitor_hz', 2.0)
            t0 = time.time()
            try:
                vals = self.read_all()
                if not self.torque:
                    self.cmd = [float(v) if v is not None else self.cmd[i] for i, v in enumerate(vals)]
                for i in list(self.cmd_unknown):          # 12-08: 켤 때 못 읽은 관절을 나중에라도 읽었으면 (아직 명령 전) 그 값으로
                    if vals[i] is not None:
                        self.cmd[i] = float(vals[i])
                        self.cmd_unknown.discard(i)
            except Exception as e:
                self._err(f'monitor: {e}')
            time.sleep(max(0.02, 1.0 / max(0.2, hz) - (time.time() - t0)))

    def health(self):
        st = dict(self.stats)
        st['ok'] = st['fails'] == 0 or (st['reads'] and st['fails'] / st['reads'] < 0.02)
        return {'enabled': self.enabled, 'torque': self.torque, 'actual': self.actual,
                'actual_age': round(time.time() - self.actual_ts, 1) if self.actual_ts else None,
                'stats': st, 'raw': self.raw, 'source': self.source}

    # ---- 모터 / 토크
    def set_enabled(self, on):
        self.enabled = bool(on)
        if not on:   # 지금 있는 자리에 멈추도록 마지막 명령을 실측값으로 덮어씀
            vals = None
            if not self.sim and self.torque:
                try:
                    vals = self.read_all()     # 지금 실제 자세를 새로 측정
                    if any(v is None for v in vals):   # 12-08: 못 읽은 관절은 한 번 더 (못 읽으면 그 관절은 가던 목표 그대로)
                        time.sleep(0.02)
                        vals = [v if v is not None else self.read(i + 1) for i, v in enumerate(vals)]
                except Exception:
                    vals = None
            if vals and any(v is not None for v in vals) and not self.sim and self.torque:
                try:
                    with self.lock:
                        self.dev.Arm_serial_servo_write6(*[int(round(v if v is not None else self.cmd[i]))
                                                           for i, v in enumerate(vals)], 300)
                    self.cmd = [float(v) if v is not None else self.cmd[i] for i, v in enumerate(vals)]
                except Exception as e:
                    self._err(f'정지 명령 실패: {e}')
        return self.enabled

    def set_torque(self, on):
        """on=False: 서보 힘 풀림 → 손으로 팔을 움직여 시연(키네스테틱 티칭). 팔이 떨어지지 않게 받쳐 주세요."""
        on = bool(on)
        if self.sim:
            self.torque = on
            return True, ''
        try:
            if on:   # 지금 자세를 목표로 먼저 써 두고 힘을 줘야 튀지 않음
                vals = [self._read_retry(i) for i in range(1, 7)]
                tgt = [int(round(v if v is not None else self.cmd[i])) for i, v in enumerate(vals)]
                with self.lock:
                    self.dev.Arm_serial_servo_write6(*tgt, 500)
                    self._torque_raw(1)
                self.cmd = [float(v) for v in tgt]
            else:
                with self.lock:
                    self._torque_raw(0)
            self.torque = on
            return True, ''
        except Exception as e:
            self._err(f'토크 설정 실패: {e}')
            return False, str(e)

    def _torque_raw(self, v):
        if hasattr(self.dev, 'Arm_serial_set_torque'):
            self.dev.Arm_serial_set_torque(v)
        else:   # Arm_Lib 구버전: 레지스터 0x1A 직접
            self.dev.bus.write_byte_data(self.dev.addr, 0x1A, 0x01 if v else 0x00)

    # ---- 이동 (모터 정지·토크 해제 중엔 무시)
    def can_move(self):
        if not self.enabled or not self.torque:
            self.stats['blocked'] += 1
            return False
        return True

    def safe_ms(self, angles, ms):
        """12-08 급발진 방지: 이동 시간을 '명령했던 각도'뿐 아니라 '도착 뒤 잰 실제 각도'에서의 거리로도 계산.
        전원을 껐다 켬·손으로 밀림·충돌로 실제 자세가 명령과 다르면(10° 넘게) 그 거리 기준 + 느린 속도(60°/초).
        켤 때 못 읽은 관절은 관절 범위 끝까지를 거리로 봄. 시뮬은 그대로"""
        ms = int(ms)
        if self.sim:
            return ms
        try:
            vmax = float(self.cfg.get('max_speed_dps', 0) or 0)
            slow = float(self.cfg.get('mismatch_speed_dps', 60) or 60)
            fresh = self.actual_ts > self.move_end + 0.1 and time.time() - self.actual_ts < 3.0
            dmax, why = 0.0, []
            for i in range(5):
                t, c = float(angles[i]), float(self.cmd[i])
                d = abs(t - c)
                a = self.actual[i] if (fresh and i < 4) else None     # 손목 회전(5번) 실측은 신뢰 낮음 → 명령 기준만 (도착 확인과 같게 1~4번)
                if i in self.cmd_unknown:
                    lo, hi = self.cfg['limits'][i]
                    d = max(d, abs(t - lo), abs(t - hi))
                    why.append(f'{i + 1}번 각도 모름')
                elif a is not None:
                    if abs(float(a) - c) > float(self.cfg.get('mismatch_deg', 10)):
                        why.append(f'{i + 1}번 실제 {float(a):.0f}° / 명령 {c:.0f}°')
                    d = max(d, abs(t - float(a)))
                dmax = max(dmax, d)
            v = min(vmax, slow) if (why and vmax > 0) else (slow if why else vmax)
            if v > 0:
                ms = max(ms, int(dmax / v * 1000))
            if why:
                self.slow_note = f"{time.strftime('%H:%M:%S')} 실제 자세가 명령과 달라 천천히 이동 ({', '.join(why[:3])}, {ms / 1000:.1f}초)"
                self.slow_until = max(self.slow_until, time.time() + ms / 1000.0 + 0.2)
        except (TypeError, ValueError, IndexError):
            pass
        return ms

    def write6(self, angles, ms):
        if not self.can_move():
            return False
        angles = [self.clamp(i, a) for i, a in enumerate(angles)]
        ms = self.safe_ms(angles, ms)
        if any(abs(float(a) - float(b)) > 0.5 for a, b in zip(angles[:5], self.cmd[:5])) or self.cmd_unknown:
            self.move_end = time.time() + ms / 1000.0
        self.cmd_unknown = set()
        self.cmd = angles
        if self.sim:
            return True
        with self.lock:
            self.dev.Arm_serial_servo_write6(*[int(round(a)) for a in angles], int(ms))
        return True

    def write(self, sid, ang, ms):
        if not self.can_move():
            return False
        ang = self.clamp(sid - 1, ang)
        vmax = float(self.cfg.get('max_speed_dps', 0) or 0)       # 12-01 4차: 한 관절만 움직일 때(손목 등)도 급발진 방지
        if vmax > 0 and sid <= 5 and not self.sim:
            try:
                ms = max(int(ms), int(abs(float(ang) - float(self.cmd[sid - 1])) / vmax * 1000))
            except (TypeError, ValueError):
                pass
        if sid <= 5 and not self.sim:
            ms = self.safe_ms([ang if k == sid - 1 else self.cmd[k] for k in range(6)], ms)   # 12-08: 실제 자세 기준도
            self.move_end = time.time() + int(ms) / 1000.0
            self.cmd_unknown.discard(sid - 1)
        self.cmd[sid - 1] = ang
        if self.sim:
            return True
        with self.lock:
            self.dev.Arm_serial_servo_write(sid, int(round(ang)), int(ms))
        return True

    def jog(self, deltas, ms=200):
        if time.time() < self.slow_until:
            # 12-09 급발진 방지: 실제 자세로 천천히 맞추는 중 → 끝날 때까지 조이스틱·브라우저 패드 입력 무시
            #   (예전: 다음 입력(0.07초 뒤)이 '0.27초 안에 도착'으로 덮어써서 남은 거리를 한 번에 감)
            return 'catching_up'
        self.last_jog = time.time()
        new = [self.clamp(i, self.cmd[i] + float(d)) for i, d in enumerate(deltas)]
        if new != self.cmd:
            return self.write6(new, ms)
        return True

    def move_and_wait(self, angles, ms, stop=None, cancel_on_jog=False, settle=0.3):
        """이동 후 대기. cancel_on_jog=True 면 대기 중 조이스틱 입력이 들어오면 False (자동 이동 취소)
        settle: 이동 시간 뒤 추가로 기다리는 시간 (직선 경로 중간 지점은 짧게)"""
        t_cmd = time.time()
        # 정지·모터 꺼짐은 명령을 '보내기 전에' 확인 (예전엔 정지 뒤에도 1회 전송한 뒤 실패를 반환)
        if stop is not None and stop.is_set():
            return False
        if not self.enabled:
            return False
        vmax = float(self.cfg.get('max_speed_dps', 0) or 0)        # 급발진 방지: 관절 1~5 중 가장 많이 도는 각도 ÷ 최대 속도
        if vmax > 0 and not self.sim:
            try:
                dmax = max(abs(float(a) - float(b)) for a, b in zip(list(angles)[:5], self.cmd[:5]))
                ms = max(ms, int(dmax / vmax * 1000))
            except (TypeError, ValueError):
                pass
        try:
            ms = self.safe_ms([self.clamp(i, a) for i, a in enumerate(angles)], ms)   # 12-08: 실제 자세 기준 (기다리는 시간도 같게)
        except (TypeError, ValueError, IndexError):
            pass
        if not self.write6(angles, ms):
            return False
        t_end = time.time() + ms / 1000.0 + settle
        while time.time() < t_end:
            if stop is not None and stop.is_set():
                return False
            if cancel_on_jog and self.last_jog > t_cmd:
                return False
            if not self.enabled:
                return False
            time.sleep(0.05)
        return True


class PiJoystick(threading.Thread):
    """Pi 에 꽂은 조이스틱(USB 수신기)을 /dev/input/js* 에서 직접 읽어 조작 (pygame 불필요)
    브라우저 게임패드와 같은 축·버튼 번호 기본값. 번호가 다르면 설정 pi_joystick 에서 바꾸세요."""

    def __init__(self, cfg, arm, busy=lambda: False):
        super().__init__(daemon=True)
        self.cfg, self.arm, self.busy = cfg, arm, busy
        self.active = False
        self.axes = [0.0] * 8
        self.buttons = [0] * 16
        self.connected = False
        self.error = ''
        self.name = ''
        self._fd = None
        self._armed = [False] * 8      # 12-08 급발진 방지: 축은 한 번 '가운데(데드존 안)'로 온 뒤부터만 받음
        self._btn_ok = [False] * 16    #   (트리거처럼 -1 에 머무는 축·켤 때 눌려 있던 버튼으로 팔이 혼자 움직이지 않게)
        self.start()

    def rearm(self):
        self._armed = [False] * len(self.axes)
        self._btn_ok = [False] * len(self.buttons)

    def _open(self):
        import fcntl
        dev = self.cfg['pi_joystick'].get('device', '/dev/input/js0')
        cands = [dev] + sorted(glob.glob('/dev/input/js*'))
        for d in cands:
            if os.path.exists(d):
                fd = os.open(d, os.O_RDONLY | os.O_NONBLOCK)
                try:
                    buf = bytearray(64)
                    fcntl.ioctl(fd, 0x80006a13 + (0x10000 * len(buf)), buf)   # JSIOCGNAME
                    self.name = buf.split(b'\x00', 1)[0].decode(errors='ignore') or d
                except Exception:
                    self.name = d
                self._fd = fd
                self.connected = True
                self.error = ''
                self.rearm()
                return True
        self.connected = False
        self.error = '조이스틱 장치(/dev/input/js*) 없음 — USB 수신기를 Pi 에 꽂았는지 확인'
        return False

    def _pump(self):
        import struct
        while True:
            try:
                ev = os.read(self._fd, 8)
            except BlockingIOError:
                return
            except OSError:
                self.connected = False
                os.close(self._fd)
                self._fd = None
                return
            if len(ev) < 8:
                return
            _, val, typ, num = struct.unpack('IhBB', ev)
            typ &= ~0x80
            if typ == 2 and num < len(self.axes):
                self.axes[num] = val / 32767.0
                if abs(self.axes[num]) <= float(self.cfg['pi_joystick'].get('deadzone', 0.15)):
                    self._armed[num] = True
            elif typ == 1 and num < len(self.buttons):
                self.buttons[num] = val
                if val == 0:
                    self._btn_ok[num] = True

    def deltas(self):
        m = self.cfg['pi_joystick']
        s = float(self.cfg.get('jog_step', 2.0))
        dz = m.get('deadzone', 0.15)
        ax = lambda k: (self.axes[m['axes'][k]] if m['axes'].get(k) is not None and m['axes'][k] < len(self.axes)
                        and self._armed[m['axes'][k]] else 0.0)
        bt = lambda k: (m['buttons'].get(k) is not None and m['buttons'][k] < len(self.buttons)
                        and self.buttons[m['buttons'][k]] == 1 and self._btn_ok[m['buttons'][k]])
        inv = m.get('invert', {})
        d = [0.0] * 6
        if abs(ax('j1')) > dz:
            d[0] = (-1 if inv.get('j1') else 1) * math.copysign(s, ax('j1'))
        if abs(ax('j2')) > dz:
            d[1] = (-1 if inv.get('j2') else 1) * math.copysign(s, ax('j2'))
        if bt('j3_minus'): d[2] = -s
        elif bt('j3_plus'): d[2] = s
        if bt('j4_minus'): d[3] = -s
        elif bt('j4_plus'): d[3] = s
        if bt('j5_plus') or ax('j5') > 0.5: d[4] = s
        elif bt('j5_minus') or ax('j5') < -0.5: d[4] = -s
        gs = s * float(self.cfg.get('grip_jog_mult', 3.0))      # 12-11: 그리퍼만 더 빠르게 (시연 녹화 때 닫는 시간 단축)
        if bt('j6_plus') or ax('j6') < -0.5: d[5] = gs
        elif bt('j6_minus') or ax('j6') > 0.5: d[5] = -gs
        dm = m.get('deadman')
        if dm is not None and not (dm < len(self.buttons) and self.buttons[dm]):
            return [0.0] * 6
        return d

    def run(self):
        nxt_try = 0
        while True:
            hz = self.cfg['pi_joystick'].get('hz', 15)
            if self._fd is None:
                if time.time() > nxt_try:
                    try:
                        self._open()
                    except Exception as e:
                        self.error = f'조이스틱 열기 실패: {e}'
                    nxt_try = time.time() + 2
                time.sleep(0.2)
                continue
            self._pump()
            if self.active and self.connected and not self.busy():
                d = self.deltas()
                if any(d):
                    self.arm.jog(d, int(1000 / hz * 2))
            time.sleep(1.0 / hz)

    def status(self):
        return {'active': self.active, 'connected': self.connected, 'name': self.name, 'error': self.error,
                'unarmed': [i for i, a in enumerate(self._armed) if not a and abs(self.axes[i]) > 0.01],
                'axes': [round(a, 2) for a in self.axes], 'buttons': [i for i, b in enumerate(self.buttons) if b]}


# ----------------------------------------------------------------------------- 카메라
class Camera(threading.Thread):
    """마지막 프레임을 계속 받아두는 카메라 스레드 (USB=OpenCV, CSI=picamera2, sim=합성 영상)"""
    USED = set()      # 다른 카메라 스레드가 이미 쓰는 /dev/video 번호
    CFG = None        # app 이 설정을 넣어 줌 (노출 고정값)

    def __init__(self, kind, sim=False):
        super().__init__(daemon=True)
        self.kind = kind          # 'wrist' (USB) / 'top' (CSI 또는 두 번째 USB)
        self.sim = sim
        self.frame = None
        self.ts = 0
        self.lock = threading.Lock()
        self.error = ''
        self.running = True
        self.source = ''
        self._cap = None
        self._picam = None
        self.want_real = not sim      # 실제 카메라를 써야 하는데 못 열었으면 계속 다시 시도
        self.retries = 0
        self._next_try = 0
        self._fail_run = 0
        if not sim:
            self._try_open()
        self.sim_scene = None

    def _try_open(self):
        try:
            self._release()
            self._open()
            self.sim = False
            self.fallback = False
            self.error = ''
            self._fail_run = 0
            self._applied = False
            return True
        except Exception as e:
            self.retries += 1
            self.error = (f'{self.kind} 카메라 열기 실패 (재시도 {self.retries}회, 3초마다 자동 재연결): {e}')
            self.sim = True
            self.fallback = True      # 실물 카메라 대신 합성 화면 → ACT·투표에서 '새 실물 화면'으로 세지 않음
            self._next_try = time.time() + 3
            return False

    def reopen(self):
        """화면의 [카메라 다시 연결] 버튼 / 끊김 감지 시"""
        self.want_real = True
        self._next_try = 0
        return self._try_open()

    def _release(self):
        try:
            if self._cap is not None:
                self._cap.release()
                Camera.USED.discard(getattr(self, '_idx', None))
        except Exception:
            pass
        try:
            if self._picam is not None:
                self._picam.stop()
                self._picam.close()
        except Exception:
            pass
        self._cap = None
        self._picam = None

    def _usb_nodes(self):
        out = []
        for p in sorted(glob.glob('/sys/class/video4linux/video*/name')):
            if 'usb' in open(p).read().lower():
                out.append(int(p.split('/')[-2].replace('video', '')))
        return out

    def _open_usb(self, skip=0):
        found = 0
        for idx in self._usb_nodes():
            if idx in Camera.USED:
                found += 1
                continue
            c = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            c.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if c.read()[0]:
                if found == skip:
                    c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self._cap = c
                    self._idx = idx
                    Camera.USED.add(idx)
                    self.source = f'/dev/video{idx}'
                    return True
                found += 1
            c.release()
        return False

    def _open(self):
        if self.kind == 'wrist':
            if not self._open_usb(0):
                raise RuntimeError('USB 카메라 없음')
            return
        # top: CSI(picamera2) 먼저, 없으면 두 번째 USB 카메라
        csi_err = ''
        try:
            from picamera2 import Picamera2
            infos = Picamera2.global_camera_info()
            csi = [i for i, c in enumerate(infos) if 'usb' not in str(c.get('Id', '')).lower()]
            if csi:
                cam = Picamera2(csi[0])
                cam.configure(cam.create_preview_configuration(main={'size': (640, 480), 'format': 'RGB888'}))
                cam.start()
                time.sleep(1.0)
                self._picam = cam
                self.source = f'CSI {infos[csi[0]].get("Model", "")}'
                return
            csi_err = 'picamera2 가 CSI 카메라를 못 찾음'
        except Exception as e:
            csi_err = f'CSI 열기 오류: {e}'
        if not self._open_usb(1):
            raise RuntimeError(f'{csi_err} / 두 번째 USB 카메라도 없음')

    def _sim_frame(self):
        img = np.full((480, 640, 3), 25, np.uint8)
        cv2.rectangle(img, (120, 20), (520, 470), (40, 40, 40), -1)
        cv2.rectangle(img, (270, 400), (370, 480), (40, 160, 40), -1)   # 로봇 베이스
        scene = self.sim_scene or []
        for o in scene:
            if self.kind == 'top':
                cv2.circle(img, (int(o['u']), int(o['v'])), int(o.get('r', 22)), o.get('color', (220, 220, 220)), -1)
        if self.kind == 'wrist':
            cv2.putText(img, 'SIM wrist', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
        if getattr(self, 'sim_render', None):
            self.sim_render(img)
        return img

    def read_once(self):
        if self.sim:
            return self._sim_frame()
        if self._picam is not None:
            # 시간 제한 있는 캡처: CSI 가 멈추면(케이블 흔들림 등) 2초 뒤 오류 → 자동 재연결
            if getattr(self, '_wait_timeout_ok', True):
                try:
                    job = self._picam.capture_array(wait=False)
                    return self._picam.wait(job, timeout=2.0)
                except TypeError:          # 옛 picamera2: timeout 미지원 → 기존 방식
                    self._wait_timeout_ok = False
            return self._picam.capture_array()
        ok, f = self._cap.read()      # 버퍼 1장 → 새 프레임이 올 때까지 대기 (카메라 최대 fps)
        return f if ok else None

    # ---- 노출·화이트밸런스 고정 (카메라 스레드 안에서 적용 → 캡처와 충돌 없음)
    def request_lock(self, lock=True, values=None):
        self._ctrl_req = ('lock' if lock else 'unlock', values)
        self._ctrl_res = None
        t = time.time()
        while self._ctrl_res is None and time.time() - t < 3:
            time.sleep(0.05)
        return self._ctrl_res or {'ok': False, 'msg': '카메라 응답 없음'}

    def _apply_ctrl(self, mode, values):
        if self.sim:
            return {'ok': True, 'msg': '시뮬 카메라', 'values': {}}
        if self._picam is not None:
            if mode == 'unlock':
                self._picam.set_controls({'AeEnable': True, 'AwbEnable': True})
                return {'ok': True, 'msg': '자동 노출·색으로 되돌림', 'values': None}
            if values is None:
                md = self._picam.capture_metadata()
                values = {'ExposureTime': int(md['ExposureTime']), 'AnalogueGain': float(md['AnalogueGain']),
                          'ColourGains': [float(g) for g in md.get('ColourGains', (1.5, 1.5))]}
            try:
                self._picam.set_controls({'AeEnable': False, 'AwbEnable': False,
                                          'ExposureTime': int(values['ExposureTime']),
                                          'AnalogueGain': float(values['AnalogueGain']),
                                          'ColourGains': tuple(values['ColourGains'])})
            except Exception as e:
                return {'ok': False, 'failed': ['노출·색 고정'], 'values': None, 'msg': f'고정 실패: {e} — 고정값으로 저장 안 함'}
            return {'ok': True, 'msg': f"고정: 노출 {values['ExposureTime']}µs, 게인 {values['AnalogueGain']:.2f}",
                    'values': values}
        if self._cap is not None:
            c = self._cap
            if mode == 'unlock':
                c.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
                c.set(cv2.CAP_PROP_AUTO_WB, 1)
                return {'ok': True, 'msg': '자동 노출·색으로 되돌림', 'values': None}
            if values is None:
                values = {'exposure': c.get(cv2.CAP_PROP_EXPOSURE), 'wb': c.get(cv2.CAP_PROP_WB_TEMPERATURE)}
            # 드라이버가 거부하면 set 이 False 이거나 다시 읽은 값이 다름 → 항목별로 확인 (예전엔 전부 거부돼도 '고정' 성공)
            failed, applied = [], {}

            def try_set(prop, val, label, key=None, check=True):
                ok_ = bool(c.set(prop, val))
                if ok_ and check:
                    rb = c.get(prop)
                    ok_ = rb is not None and abs(float(rb) - float(val)) <= max(1.0, abs(float(val)) * 0.05)
                if ok_ and key:
                    applied[key] = val
                if not ok_:
                    failed.append(label)
                return ok_
            try_set(cv2.CAP_PROP_AUTO_EXPOSURE, 1, '자동 노출 끄기', check=False)
            try_set(cv2.CAP_PROP_EXPOSURE, values['exposure'], '노출값', 'exposure')
            try_set(cv2.CAP_PROP_AUTO_WB, 0, '자동 색 끄기', check=False)
            if values.get('wb'):
                try_set(cv2.CAP_PROP_WB_TEMPERATURE, values['wb'], '색온도', 'wb')
            if failed:
                return {'ok': False, 'failed': failed, 'values': applied or None,
                        'msg': f"고정 실패: {', '.join(failed)} (이 카메라 드라이버가 거부) — 고정값으로 저장 안 함"
                               + (f" · 적용된 것: {applied}" if applied else '')}
            return {'ok': True, 'msg': f"고정: 노출 {values['exposure']}, 색온도 {values.get('wb')}", 'values': values}
        return {'ok': False, 'msg': '열린 카메라 없음'}

    def run(self):
        self._ctrl_req = None
        while self.running:
            lk = Camera.CFG.get('cam_lock', {}).get(self.kind) if Camera.CFG is not None else None
            if not self.sim and not getattr(self, '_applied', False) and lk:
                try:   # 저장된 고정값을 켜질 때(다시 연결될 때) 다시 적용
                    self._apply_ctrl('lock', lk)
                except Exception as e:
                    self.error = f'노출 고정 적용 실패: {e}'
                self._applied = True
            if self._ctrl_req is not None:
                mode, vals = self._ctrl_req
                self._ctrl_req = None
                try:
                    self._ctrl_res = self._apply_ctrl(mode, vals)
                except Exception as e:
                    self._ctrl_res = {'ok': False, 'msg': f'설정 실패: {e}'}
            if self.sim and self.want_real and time.time() >= self._next_try:
                self._try_open()          # 다른 프로그램이 카메라를 놓아주면 자동으로 실제 영상으로 전환
            try:
                f = self.read_once()
            except Exception as e:
                self.error = f'캡처 오류: {e}'
                f = None
            frozen = time.time() < getattr(self, 'freeze_until', 0)
            if frozen:
                # [카메라 멈춤 시험] 새 촬영이 실패한 것처럼: 마지막 화면·번호·시각이 그대로 남음 (재연결은 안 함 = '오래된 화면' 상황만)
                f = None
            elif not self.sim:
                self._fail_run = 0 if f is not None else self._fail_run + 1
                limit = 2 if self._picam is not None else 60   # CSI: 2초×2번, USB: 60번 연속 실패
                if self._fail_run > limit:   # 프레임이 계속 안 오면(케이블 흔들림 등) 다시 연결
                    self.error = f'{self.kind} 카메라 영상 끊김 → 다시 연결 시도'
                    self._try_open()
            if f is not None:
                if f.ndim == 3 and f.shape[2] == 4:
                    f = cv2.cvtColor(f, cv2.COLOR_BGRA2BGR)
                with self.lock:
                    self.frame = f
                    now = time.time()
                    if self.ts:
                        self.fps = 0.9 * getattr(self, 'fps', 0.0) + 0.1 / max(1e-3, now - self.ts)
                    self.ts = now
                    self.frames = getattr(self, 'frames', 0) + 1
                # 한 번 끊겼다가 다시 잘 들어오면(연속 30장) 지난 캡처 오류 문구를 지움 — 예전엔 재연결 전까지 모든 탭 위에 계속 남았음
                self._ok_run = getattr(self, '_ok_run', 0) + 1
                if self.error and self._ok_run >= 30 and self.error.startswith(('캡처 오류', f'{self.kind} 카메라 영상 끊김')):
                    self.last_error = (time.strftime('%H:%M:%S'), self.error)
                    self.error = ''
            else:
                self._ok_run = 0
                self.drops = getattr(self, 'drops', 0) + 1
            time.sleep(0.002 if not self.sim else 0.06)

    def status(self):
        age = time.time() - self.ts if self.ts else None
        ok = age is not None and age < 2.0
        return {'ok': ok, 'source': self.source or ('sim' if self.sim else ''), 'sim': self.sim,
                'fps': round(getattr(self, 'fps', 0.0), 1), 'age': None if age is None else round(age, 1),
                'drops': getattr(self, 'drops', 0), 'error': self.error,
                'last_error': ' '.join(getattr(self, 'last_error', ()) or ())}

    def get(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def wait_new_frame(self, after_seq, timeout=1.5):
        """번호가 after_seq 보다 큰 '새로 찍힌' 화면이 올 때까지 기다림 → (화면, 번호, 시각) 또는 None (시간 안에 안 옴 = 멈춤·끊김)
        마지막 화면이 남아 있어도 확인 시작 뒤에 찍힌 게 아니면 증거로 쓰지 않기 위함"""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.is_fallback():
                return None
            f, seq, ts = self.get_seq()
            if f is not None and seq > after_seq:
                return f, seq, ts
            time.sleep(0.02)
        return None

    def fresh_after_now(self, timeout=1.5):
        """지금 이 순간 뒤에 찍힌 첫 화면 (멈춤 시험 '다음 확인 때' 예약이 있으면 여기서 멈춤 시작)"""
        fz = getattr(self, 'freeze_next', 0)
        if fz:
            self.freeze_next = 0
            self.freeze_until = time.time() + fz
        _f, seq0, _ts = self.get_seq()
        return self.wait_new_frame(seq0, timeout), seq0

    def is_fallback(self):
        """실물 카메라를 원했는데 연결 실패로 합성 화면을 내보내는 중인지 (처음부터 --sim 이면 False)"""
        return bool(getattr(self, 'fallback', False))

    def get_seq(self):
        """(프레임, 번호, 받은 시각) — 투표에서 같은 화면을 두 번 세지 않게"""
        with self.lock:
            return (None if self.frame is None else self.frame.copy()), getattr(self, 'frames', 0), self.ts

    def close(self):
        self.running = False
        self.want_real = False
        try:
            if self._cap is not None:
                self._cap.release()
            if self._picam is not None:
                self._picam.stop(); self._picam.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------- 카메라 보정 / 좌표 변환
class Calib:
    """렌즈 왜곡 보정(K, D) + 호모그래피(보정된 픽셀 → 테이블 cm)"""

    def __init__(self, cam, cfg):
        self.cam = cam
        self.cfg = cfg
        self.path = P(f'calib_{cam}.json')
        d = load_json(self.path, {})
        self.model = d.get('model', 'fisheye')
        self.K = np.array(d['K']) if d.get('K') else None
        self.D = np.array(d['D']) if d.get('D') else None
        self.size = tuple(d['size']) if d.get('size') else None
        self.H = np.array(d['H']) if d.get('H') else None
        self.H_space = d.get('H_space')        # H 를 만들 때의 좌표계 (렌즈 보정 켜짐/꺼짐·보정값) — 옛 파일은 처음 쓸 때 지금 것으로
        self.points = d.get('points', [])
        self.rms = d.get('rms')
        self.h_err = d.get('h_err')
        self.board_frames = []
        self._maps = None
        self._newK = None
        self.bad = ''          # 보정값이 이상해서(화면 대부분이 검게 됨) 원본을 대신 쓰는 중이면 이유

    def save(self):
        save_json(self.path, {
            'model': self.model,
            'K': None if self.K is None else self.K.tolist(),
            'D': None if self.D is None else self.D.tolist(),
            'size': self.size, 'rms': self.rms,
            'H': None if self.H is None else self.H.tolist(), 'H_space': self.H_space,
            'points': self.points, 'h_err': self.h_err})

    def space(self):
        """지금 화면 좌표계: 'raw'(렌즈 보정 없음·보정값 불량으로 원본 사용) 또는 'ud:<모델>:<보정값 지문>'"""
        if self.K is None:
            return 'raw'
        if self._maps is None and self.size:
            try:
                self._build_maps(tuple(self.size))
            except Exception:
                pass
        if self.bad:
            return 'raw'
        import hashlib
        sig = hashlib.md5(np.round(np.concatenate([np.ravel(self.K), np.ravel(self.D)]), 6).tobytes()).hexdigest()[:8]
        return f'ud:{self.model}:{sig}'

    def space_error(self):
        """H 를 만든 좌표계와 지금 좌표계가 다르면 이유 (렌즈 보정이 불량이라 원본으로 돌아간 경우 등) → 자동 이동 금지"""
        if self.H is None:
            return None
        if self.H_space is None:
            self.H_space = self.space()            # 옛 파일: 지금 좌표계로 간주 (호환)
            return None
        now = self.space()
        if now != self.H_space:
            return (f'{self.cam} 카메라 좌표계가 좌표 보정 때와 달라요 (보정 때 {self.H_space}, 지금 {now}'
                    + (f' — {self.bad}' if self.bad else '') + ') → 기준점을 다시 찍어 좌표 변환을 새로 계산하세요')
        return None

    # ---- 왜곡 보정
    @staticmethod
    def check_maps(model, K, D, size, bal):
        """보정 후 화면에서 원본 영역 안을 가리키는 픽셀 비율 (0~1). 낮으면 검은 화면이 됨"""
        w, h = size
        try:
            if model == 'fisheye':
                nK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=bal)
                mx, my = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), nK, (w, h), cv2.CV_32FC1)
            else:
                nK, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), bal, (w, h))
                mx, my = cv2.initUndistortRectifyMap(K, D, None, nK, (w, h), cv2.CV_32FC1)
            if not np.all(np.isfinite(nK)):
                return 0.0
            ok = (mx >= 0) & (mx < w) & (my >= 0) & (my < h)
            return float(ok.mean())
        except Exception:
            return 0.0

    def _build_maps(self, size):
        self._maps = None
        if self.K is None:
            return
        w, h = size
        bal = float(self.cfg['fisheye_balance'])
        if self.model == 'fisheye':
            newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(self.K, self.D, (w, h), np.eye(3), balance=bal)
            m1, m2 = cv2.fisheye.initUndistortRectifyMap(self.K, self.D, np.eye(3), newK, (w, h), cv2.CV_16SC2)
        else:
            newK, _ = cv2.getOptimalNewCameraMatrix(self.K, self.D, (w, h), bal, (w, h))
            m1, m2 = cv2.initUndistortRectifyMap(self.K, self.D, None, newK, (w, h), cv2.CV_16SC2)
        self._newK = newK
        self._maps = (m1, m2, (w, h))
        frac = self.check_maps(self.model, self.K, self.D, (w, h), bal)
        self.bad = '' if frac >= 0.6 else (f'왜곡 보정값이 이상해요 (보정 화면의 {100 - frac * 100:.0f}%가 검게 됨) → '
                                            f'원본 화면을 대신 쓰는 중. 캘리브레이션 탭에서 보정 삭제 후 다시 찍으세요')

    def undistort(self, img):
        if img is None or self.K is None:
            return img
        h, w = img.shape[:2]
        if self._maps is None or self._maps[2] != (w, h):
            self._build_maps((w, h))
        if self.bad:
            return img
        return cv2.remap(img, self._maps[0], self._maps[1], cv2.INTER_LINEAR)

    def add_board_frame(self, img):
        cols, rows = self.cfg['checkerboard']
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows),
                                                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            return False, len(self.board_frames)
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
        self.board_frames.append((corners, gray.shape[::-1]))
        return True, len(self.board_frames)

    def compute_intrinsics(self, model='fisheye'):
        if len(self.board_frames) < 8:
            raise ValueError(f'체커보드 사진이 {len(self.board_frames)}장이에요. 8장 이상(권장 15~20장) 찍어주세요.')
        cols, rows = self.cfg['checkerboard']
        sq = float(self.cfg['square_cm'])
        objp = np.zeros((1, cols * rows, 3), np.float64)
        objp[0, :, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq
        size = self.board_frames[0][1]
        if model == 'fisheye':
            obj = [objp] * len(self.board_frames)
            img = [c.reshape(1, -1, 2).astype(np.float64) for c, _ in self.board_frames]
            K = np.zeros((3, 3)); D = np.zeros((4, 1))
            flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
            try:
                rms, K, D, _, _ = cv2.fisheye.calibrate(obj, img, size, K, D, flags=flags,
                                                         criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
            except cv2.error:
                model = 'pinhole'
        if model == 'pinhole':
            obj = [objp.reshape(-1, 3).astype(np.float32)] * len(self.board_frames)
            img = [c.astype(np.float32) for c, _ in self.board_frames]
            rms, K, D, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
        bal = float(self.cfg['fisheye_balance'])
        frac = self.check_maps(model, K, D, size, bal)
        if frac < 0.6 and model == 'fisheye':      # 어안 모델이 발산했으면 일반 모델로 다시
            obj2 = [objp.reshape(-1, 3).astype(np.float32)] * len(self.board_frames)
            img2 = [c.astype(np.float32) for c, _ in self.board_frames]
            rms2, K2, D2, _, _ = cv2.calibrateCamera(obj2, img2, size, None, None)
            frac2 = self.check_maps('pinhole', K2, D2, size, bal)
            if frac2 > frac:
                model, K, D, rms, frac = 'pinhole', K2, D2, rms2, frac2
        if frac < 0.6:
            raise ValueError(f'보정 결과가 이상해서 저장하지 않았어요 (보정 화면의 {100 - frac * 100:.0f}%가 검게 됨, 오차 {rms:.2f}px). '
                             '체커보드를 화면 가장자리·모서리까지 골고루, 기울기도 다양하게 15~20장 다시 찍어 주세요. '
                             '광각 왜곡이 심하지 않으면 pinhole 모델을 고르세요.')
        self.model, self.K, self.D, self.size, self.rms = model, K, D, list(size), float(rms)
        self._maps = None
        self.H = None          # 왜곡 보정이 바뀌면 호모그래피를 다시 구해야 함
        self.points = []
        self.save()
        return {'model': model, 'rms': self.rms}

    # ---- 호모그래피
    def add_point(self, u, v, x, y):
        self.points.append([float(u), float(v), float(x), float(y)])
        self.save()

    def compute_h(self):
        if len(self.points) < 4:
            raise ValueError('기준점이 4개 이상 필요해요')
        pts = np.array(self.points, np.float64)
        H, mask = cv2.findHomography(pts[:, :2], pts[:, 2:], cv2.RANSAC if len(pts) >= 6 else 0, 1.0)
        if H is None:
            raise ValueError('호모그래피 계산 실패 (점이 한 줄에 몰려 있지 않은지 확인)')
        self.H = H
        self.H_space = self.space()
        proj = cv2.perspectiveTransform(pts[:, None, :2], H)[:, 0]
        err = np.linalg.norm(proj - pts[:, 2:], axis=1)
        self.h_err = {'mean_cm': float(err.mean()), 'max_cm': float(err.max()), 'per_point': err.round(2).tolist()}
        self.save()
        return self.h_err

    def px_to_table(self, u, v):
        if self.H is None or self.space_error():      # 다른 좌표계에서 만든 H 로는 좌표를 내지 않음 (자동 이동 금지)
            return None
        p = cv2.perspectiveTransform(np.array([[[u, v]]], np.float64), self.H)[0, 0]
        return float(p[0]), float(p[1])

    def table_to_px(self, x, y):
        if self.H is None:
            return None
        p = cv2.perspectiveTransform(np.array([[[x, y]]], np.float64), np.linalg.inv(self.H))[0, 0]
        return float(p[0]), float(p[1])

    def camera_pose(self):
        """렌즈 보정(K) + 좌표 변환(H)으로 카메라 위치를 거꾸로 계산 → (x, y, 높이 cm, 바로 아래 점의 화면 px) 또는 None.
        카메라가 조금이라도 기울어 있으면 '화면 가운데(주점)'는 카메라 바로 아래가 아님 → 높이 보정·상자 긴 변 판정이 틀어짐"""
        if self.H is None or self._newK is None:
            return None
        try:
            K = np.asarray(self._newK, np.float64)
            Ht2p = np.linalg.inv(np.asarray(self.H, np.float64))
            M = np.linalg.inv(K) @ Ht2p
            lam = 1.0 / np.linalg.norm(M[:, 0])
            if M[2, 2] * lam < 0:                  # 카메라 앞쪽(+z)에 테이블이 있게
                lam = -lam
            r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
            if abs(np.linalg.norm(r2) - 1.0) > 0.15 or abs(float(r1 @ r2)) > 0.15:
                return None                        # K 와 H 가 서로 안 맞음 (보정 품질 낮음)
            U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
            Rm = U @ Vt
            C = -Rm.T @ t
            if C[2] < 0:
                C = -C
            if not (10.0 <= C[2] <= 200.0):
                return None
            q = Ht2p @ np.array([C[0], C[1], 1.0])
            return float(C[0]), float(C[1]), float(C[2]), (float(q[0] / q[2]), float(q[1] / q[2]))
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            return None

    def nadir_px(self, img_size):
        """카메라 바로 아래 점의 화면 위치 (계산 가능하면 카메라 자세로, 아니면 화면 가운데)"""
        cp = self.camera_pose()
        if cp is not None:
            return cp[3]
        if self._newK is not None:
            return float(self._newK[0, 2]), float(self._newK[1, 2])
        return img_size[0] / 2, img_size[1] / 2

    def camera_xy(self, img_size):
        """카메라 바로 아래 테이블 점 (높이 보정에 사용). 렌즈 보정이 있으면 카메라 자세로 정확히, 없으면 주점 기준"""
        if self.H is None:
            return None
        cp = self.camera_pose()
        if cp is not None:
            return cp[0], cp[1]
        if self._newK is not None:
            cx, cy = self._newK[0, 2], self._newK[1, 2]
        else:
            cx, cy = img_size[0] / 2, img_size[1] / 2
        return self.px_to_table(cx, cy)

    def status(self):
        return {'intrinsics': self.K is not None, 'model': self.model, 'rms': self.rms, 'bad': self.bad,
                'board_frames': len(self.board_frames), 'homography': self.H is not None,
                'points': self.points, 'h_err': self.h_err,
                'cam_pose': (lambda cp: None if cp is None else [round(cp[0], 1), round(cp[1], 1), round(cp[2], 1)])(self.camera_pose())}


# ----------------------------------------------------------------------------- 검출기
def ncnn_dir(cfg):
    p = os.path.expanduser(cfg['model_path'])
    return os.path.splitext(p)[0] + '_ncnn_model'


def export_ncnn(cfg):
    """best.pt → best_ncnn_model/ (Ultralytics export). Pi 5 CPU 공식 표: YOLO26n PyTorch 299ms → NCNN 67ms"""
    from ultralytics import YOLO
    p = os.path.expanduser(cfg['model_path'])
    out = YOLO(p).export(format='ncnn', imgsz=640, half=False)
    return f'✅ NCNN 변환 완료: {out}'


class Detector:
    def __init__(self, cfg, sim=False, fmt=None):
        self.cfg = cfg
        self.sim = sim
        self.force_fmt = fmt          # 12-08: 'ncnn' = 설정과 상관없이 NCNN 폴더로만 (옮기는 동안 관측용 두 번째 인식기)
        self.model = None
        self.names = {}
        self.error = ''
        self.lock = threading.Lock()
        self.ov = OpenVocab(cfg)
        self.load()

    def load(self):
        path = os.path.expanduser(self.cfg['model_path'])
        self.model = None
        self.fmt = 'pt'
        nd = ncnn_dir(self.cfg)
        if self.force_fmt == 'ncnn':
            if not os.path.isdir(nd):
                self.error = f'NCNN 폴더 없음 ({nd}) — 설정 탭 [인식 모델 속도] 카드에서 [NCNN 변환] 먼저'
                return
            path, self.fmt = nd, 'ncnn'
        # 12-08: 메인 인식기는 설정(ncnn.enabled)과 상관없이 항상 PyTorch(best.pt). NCNN 은 옮기는 동안 관측(fmt='ncnn')에만         # Ultralytics 가 *_ncnn_model 폴더를 그대로 읽음 (입력 640×640 고정 → model_stretch 와 맞음)
        try:
            from ultralytics import YOLO
            self.model = YOLO(path, task='segment') if self.fmt == 'ncnn' else YOLO(path)
            self.names = self.model.names
            self.model.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)
            self.error = ''
        except Exception as e:
            self.error = f'모델 로드 실패({path}): {e}' + (' → 시뮬 검출 사용' if self.sim else '')
            if self.sim:
                self.names = {i: n for i, n in enumerate(self.cfg['classes'].keys())}

    def detect(self, img, conf=None, cam='?', src=None):
        """src = 이 결과를 만든 화면 ('카메라:프레임번호'). 예비 인식기를 켜면 우리 모델을 main_floor 까지 낮춰 돌리고
        conf 미만은 '애매(uncertain)'로 표시 → 예비 인식기와 겹칠 때만 살림"""
        hi = (self.cfg['conf'] if conf is None else conf) * float(getattr(self, 'conf_scale', 1.0) or 1.0)
        ov_on = self.cfg['open_vocab'].get('enabled')
        lo = min(hi, self.cfg['open_vocab'].get('main_floor', 0.25)) if ov_on else hi
        with self.lock:
            dets = self._detect(img, lo)
        for d in dets:
            d['src'] = src
            if d.get('conf', 1) < hi:
                d['uncertain'] = True
        if ov_on:
            try:
                dets = self.ov.merge(img, dets, cam, src, hi)
            except Exception as e:
                self.ov.error = f'예비 인식 오류: {e}'
                dets = [d for d in dets if not d.get('uncertain')]
        out = self._merge_boxes(self._dedup_cross(self._drop_ignored(dets)))
        # 화면 표시용: 이 카메라에서 마지막으로 본 '무시한 검출'(그리퍼) — 집기 대상에는 안 들어감
        if not hasattr(self, 'ignored_by_cam'):
            self.ignored_by_cam = {}
        self.ignored_by_cam[cam] = (time.time(), [d for d in getattr(self, 'last_ignored', []) if not d.get('uncertain')])
        return out

    def _merge_boxes(self, dets):
        """12-11 상자 합치기: 인쇄가 두 부분으로 나뉜 종이팩(다른 조)을 carton + snack_wrapper 두 물체로 보는 문제.
        맞닿은(touch_px 안) 두 검출 중 하나가 names(기본 carton)이고, 둘을 합친 모양이 꽉 찬 직사각형
        (합친 넓이 ÷ 볼록 껍질 ≥ sol, ÷ 최소 사각형 ≥ fill)이며 크기가 색종이 한 변의 max_len_zone 배 이하면 한 물체(carton)로 합침.
        따로 놓인 두 물체가 맞닿아 꽉 찬 직사각형이 되는 경우는 드묾"""
        bm = self.cfg.get('box_merge') or {}
        if not bm.get('enabled', True):
            return dets
        names = set(bm.get('names') or ['carton'])
        zones = set(self.cfg.get('zones', {}))
        zs = []
        for d in dets:
            if d.get('name') in zones and d.get('poly'):
                r_ = cv2.minAreaRect(np.asarray(d['poly'], np.float32).reshape(-1, 2))
                zs.append((r_[1][0] + r_[1][1]) / 2.0)
        zpx = float(np.median(zs)) if zs else None
        tp = float(bm.get('touch_px', 8))
        changed = True
        while changed:
            changed = False
            cand = [d for d in dets if d.get('poly') and d.get('name') not in zones]
            best = None
            for i in range(len(cand)):
                for j in range(i + 1, len(cand)):
                    a, b = cand[i], cand[j]
                    if a.get('name') not in names and b.get('name') not in names:
                        continue
                    Pa = np.asarray(a['poly'], np.float32).reshape(-1, 2)
                    Pb = np.asarray(b['poly'], np.float32).reshape(-1, 2)
                    if len(Pa) < 3 or len(Pb) < 3:
                        continue
                    ba, bb = a.get('box') or [*Pa.min(0), *Pa.max(0)], b.get('box') or [*Pb.min(0), *Pb.max(0)]
                    if ba[0] - tp > bb[2] or bb[0] - tp > ba[2] or ba[1] - tp > bb[3] or bb[1] - tp > ba[3]:
                        continue
                    sa, sb = Pa[::max(1, len(Pa) // 60)], Pb[::max(1, len(Pb) // 60)]
                    dmin = float(np.min(np.linalg.norm(sa[:, None, :] - sb[None, :, :], axis=2)))
                    if dmin > tp:
                        continue
                    U = np.vstack([Pa, Pb])
                    A = float(cv2.contourArea(Pa)) + float(cv2.contourArea(Pb))
                    hull = cv2.convexHull(U)
                    rr = cv2.minAreaRect(U)
                    sol = A / max(1e-6, float(cv2.contourArea(hull)))
                    fill = A / max(1e-6, rr[1][0] * rr[1][1])
                    L = max(rr[1])
                    if sol < float(bm.get('sol', 0.9)) or fill < float(bm.get('fill', 0.82)):
                        continue
                    if zpx and L > float(bm.get('max_len_zone', 3.2)) * zpx:
                        continue
                    if best is None or fill > best[0]:
                        best = (fill, a, b, hull, sol)
            if best:
                fill, a, b, hull, sol = best
                keep = a if a.get('name') in names else b
                other = b if keep is a else a
                keep['poly'] = hull.reshape(-1, 2).astype(float).tolist()
                ba, bb = keep.get('box'), other.get('box')
                if ba and bb:
                    keep['box'] = [min(ba[0], bb[0]), min(ba[1], bb[1]), max(ba[2], bb[2]), max(ba[3], bb[3])]
                keep['conf'] = max(float(keep.get('conf', 0)), float(other.get('conf', 0)))
                keep['merged_from'] = [keep.get('name'), other.get('name'), round(sol, 2), round(fill, 2)]
                keep.setdefault('alt', []).append({'name': other.get('name'), 'conf': round(float(other.get('conf', 0)), 2)})
                dets = [d for d in dets if d is not other]
                self.merge_count = getattr(self, 'merge_count', 0) + 1
                changed = True
        return dets

    def _dedup_cross(self, dets):
        """한 화면에서 같은 물체를 두 이름으로 본 경우 (예: 세운 야쿠르트 = yakult 0.7 + vinyl_bag 0.55)
        → 신뢰도 높은 쪽만 남기고 진 이름은 alt 로 기록. 아는 물체끼리만, 색종이는 제외.
        겹침 = 박스 IoU ≥ dedup_iou 그리고 (마스크가 있으면) 마스크 IoU ≥ 0.5
        실측(test 30장): 같은 물체 두 이름 = 박스 0.88~0.90 / 마스크 0.97~0.98, 붙어 있는 다른 물체 = 박스 ≤ 0.34 / 마스크 ≤ 0.06"""
        thr = float(self.cfg.get('dedup_iou', 0.6) or 0)
        if thr <= 0 or len(dets) < 2:
            return dets
        known = set(self.cfg.get('classes', {}))
        idx = [i for i, d in enumerate(dets) if d.get('name') in known and d.get('box')]
        idx.sort(key=lambda i: -float(dets[i].get('conf', 0)))
        drop = set()
        for a_, i in enumerate(idx):
            if i in drop:
                continue
            bi = dets[i]['box']
            for j in idx[a_ + 1:]:
                if j in drop or dets[j]['name'] == dets[i]['name']:
                    continue
                bj = dets[j]['box']
                iw = max(0.0, min(bi[2], bj[2]) - max(bi[0], bj[0]))
                ih = max(0.0, min(bi[3], bj[3]) - max(bi[1], bj[1]))
                inter = iw * ih
                ai = max(1.0, (bi[2] - bi[0]) * (bi[3] - bi[1]))
                aj = max(1.0, (bj[2] - bj[0]) * (bj[3] - bj[1]))
                if inter / (ai + aj - inter) >= thr and _poly_iou(dets[i].get('poly'), dets[j].get('poly'), bi, bj) >= 0.5:
                    drop.add(j)
                    dets[i].setdefault('alt', []).append({'name': dets[j]['name'], 'conf': round(float(dets[j].get('conf', 0)), 2)})
        if drop:
            self.dedup_count = getattr(self, 'dedup_count', 0) + len(drop)
        return [d for k, d in enumerate(dets) if k not in drop]

    def _drop_ignored(self, dets):
        """집으면 안 되는 클래스(기본: 로봇 그리퍼) 제거. 그 박스와 절반 넘게 겹치는 '모르는 이름' 검출(예비 인식기가 팔을 물체로 본 것)도 제거.
        아는 물체(classes)·색종이(zones)는 겹쳐도 남김 (그리퍼에 물린 물체)"""
        ign = set(self.cfg.get('ignore_classes', ['gripper']) or [])
        if not ign:
            self.last_ignored_boxes = []
            self.last_ignored = []
            return dets
        # 12-11: '그리퍼'로 본 검출이 실제 그리퍼 자리(팔 관절로 계산한 손끝의 화면 위치)에서 멀면 = 그리퍼가 아님
        #   (학습 안 한 검은 비닐을 검은 그리퍼로 봄) → 버리지 않고 비닐 후보(black_bag)로 남김. LLM 재질 보조가 켜져 있으면 다시 물어봄
        hint = getattr(self, 'gripper_hint', None)
        far_px = float(self.cfg.get('gripper_far_px', 90))
        if hint is not None and ign:
            try:
                gp = hint()
            except Exception:
                gp = None
            gd = [d for d in dets if d.get('name') in ign and d.get('box')]
            if gp is not None and len(gd) >= 2:
                # 안전: 손끝 자리에 가장 가까운 '그리퍼' 검출 하나는 항상 진짜 그리퍼로 둠 (계산이 어긋나도 자기 그리퍼를 집으러 가지 않게)
                dist = lambda d: math.hypot((d['box'][0] + d['box'][2]) / 2 - gp[0], (d['box'][1] + d['box'][3]) / 2 - gp[1])
                real = min(gd, key=dist)
                for d in gd:
                    b = d['box']
                    if d is not real and dist(d) > far_px:
                        d['from_gripper'] = round(float(d.get('conf', 0)), 2)
                        d['name'] = str(self.cfg.get('gripper_far_name', 'black_bag'))
                        d['conf'] = min(float(d.get('conf', 0)), 0.6)      # 자신 없는 물체로 (LLM 이 재질 다시 판단)
        self.last_ignored = [{'name': d['name'], 'box': d['box'], 'conf': float(d.get('conf', 0)), 'uncertain': d.get('uncertain', False)}
                             for d in dets if d.get('name') in ign and d.get('box')]
        boxes = [d['box'] for d in self.last_ignored]
        self.last_ignored_boxes = boxes          # 그리퍼 위치 (크기 규칙: 그리퍼에 가려진 물체는 크기로 판단하지 않음)
        known = set(self.cfg.get('classes', {})) | set(self.cfg.get('zones', {}))
        out = []
        for d in dets:
            if d.get('name') in ign:
                continue
            b = d.get('box')
            if boxes and b and d.get('name') not in known:
                area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
                hit = False
                for g in boxes:
                    iw = max(0.0, min(b[2], g[2]) - max(b[0], g[0]))
                    ih = max(0.0, min(b[3], g[3]) - max(b[1], g[1]))
                    if iw * ih / area > 0.5:
                        hit = True
                        break
                if hit:
                    continue
            out.append(d)
        return out

    def _detect(self, img, conf=None):
        conf = self.cfg['conf'] if conf is None else conf
        if self.model is None:
            return self._sim_detect(img) if self.sim else []
        h, w = img.shape[:2]
        stretch = self.cfg['model_stretch']
        inp = cv2.resize(img, (640, 640)) if stretch else img
        r = self.model.predict(inp, conf=conf, imgsz=640, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        sc = np.array([w / 640, h / 640]) if stretch else np.array([1.0, 1.0])
        if stretch:
            xyxy = xyxy * np.array([w / 640, h / 640, w / 640, h / 640])
        polys = masks_xy(r, sc)
        out = []
        for i, (c, p, b) in enumerate(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), xyxy)):
            d = {'name': self.names[int(c)], 'conf': float(p), 'box': b.tolist()}
            if polys and i < len(polys) and len(polys[i]) >= 3:
                d['poly'] = polys[i]
            out.append(d)
        return out

    def _sim_detect(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        names = list(self.cfg['classes'].keys())
        out = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w * h < 100:
                continue
            idx = int(img[y + h // 2, x + w // 2, 1]) % len(names)
            out.append({'name': names[idx], 'conf': 0.9, 'box': [x, y, x + w, y + h]})
        return out


def _poly_iou(pa, pb, ba, bb):
    """두 마스크 윤곽의 IoU (둘 중 하나라도 윤곽이 없으면 1.0 → 박스 기준만 씀)"""
    if not pa or not pb or len(pa) < 3 or len(pb) < 3:
        return 1.0
    x0, y0 = min(ba[0], bb[0]), min(ba[1], bb[1])
    x1, y1 = max(ba[2], bb[2]), max(ba[3], bb[3])
    sc = 200.0 / max(1.0, x1 - x0, y1 - y0)
    w, h = int((x1 - x0) * sc) + 2, int((y1 - y0) * sc) + 2
    ma, mb = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    cv2.fillPoly(ma, [np.int32((np.float32(pa) - [x0, y0]) * sc)], 1)
    cv2.fillPoly(mb, [np.int32((np.float32(pb) - [x0, y0]) * sc)], 1)
    u = int(np.logical_or(ma, mb).sum())
    return float(np.logical_and(ma, mb).sum()) / u if u else 0.0


def masks_xy(r, scale):
    """ultralytics 결과의 분할 마스크 윤곽점 (원본 화면 px). 분할 모델이 아니면 []"""
    try:
        if getattr(r, 'masks', None) is None:
            return []
        return [(np.asarray(p, float) * scale).round(1).tolist() for p in r.masks.xy]
    except Exception:
        return []


def rect_long_angle(poly, nadir_px=None, h_ratio=0.0):
    """마스크 윤곽의 최소 넓이 회전 사각형(minAreaRect)에서 '긴 변' 방향 (이미지, 도, 0~180).
    상자 모양(종이팩)은 모서리 방향이 곧 집는 방향이라 PCA 보다 정확 (11/23 사진: 중앙 오차 0.5° vs 3.6°)
    nadir_px·h_ratio(= 높이/(카메라높이-높이)): 키 있는 상자는 위 카메라에서 옆면이 보여 '카메라 바로 아래 → 물체' 방향으로
    더 길어 보임 → 그만큼 빼고 어느 변이 긴지 정함 (정사각형에 가까운 상자에서 긴 변·짧은 변이 뒤바뀌는 것 방지)"""
    pts = np.asarray(poly, np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    rr = cv2.minAreaRect(pts)
    bp = cv2.boxPoints(rr)
    e1, e2 = bp[1] - bp[0], bp[2] - bp[1]
    l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
    if nadir_px is not None and h_ratio > 0 and l1 > 1e-6 and l2 > 1e-6:
        c = np.array(rr[0], np.float64)
        d = c - np.asarray(nadir_px, np.float64)
        dn = float(np.hypot(*d))
        if dn > 1e-6:
            sft = dn * h_ratio / (1.0 + h_ratio / 2.0)    # 옆면 때문에 늘어난 길이 (윗면이 바깥쪽으로 밀린 만큼, 중심은 그 절반 지점)
            rh = d / dn
            l1 -= sft * abs(float(rh @ (e1 / l1)))
            l2 -= sft * abs(float(rh @ (e2 / l2)))
    e = e1 if l1 >= l2 else e2
    if np.hypot(*e) < 1e-6:
        return None
    return math.degrees(math.atan2(float(e[1]), float(e[0]))) % 180.0


def neck_axis(poly, frac=0.2, img=None, hole_dark=0.12):
    """누운 병의 목 방향: 가장 긴 축(병 축)을 따라 폭 그래프를 만들고 양 끝 frac(15%) 구간의 '평균' 폭을 비교 → 좁은 끝 = 목.
    (11-27 4차: 예전엔 구간 안 '최대' 폭이라 어깨 넓은 부분이 섞여 목이 잘 안 잡혔음 → 실제 사진 57장: 맞음 25 → 47)
    img(BGR)를 주면 '입구 구멍' 확인: 병 입구가 카메라 쪽을 보면 구멍(어두운 안쪽)과 테두리가 보여 목 쪽이 오히려 넓어 보임 →
    한쪽 끝에만 어두운 부분이 뚜렷한데 폭으로 고른 목이 반대쪽이면 hole_veto=True (믿지 않음 → 눕혀 놓기)
    반환 {'angle': 화면 각도(목 쪽), 'taper': (넓은 끝-좁은 끝)/넓은 끝, 'hole_veto', 'dark': [목 반대 끝, 목 끝]} 또는 None"""
    q0 = np.asarray(poly, np.float64).reshape(-1, 2)
    if len(q0) < 3:
        return None
    seg = np.vstack([q0, q0[:1]])
    d = []
    for a_, b_ in zip(seg[:-1], seg[1:]):
        n = max(1, int(np.linalg.norm(b_ - a_) / 1.0))
        for t in range(n):
            d.append(a_ + (b_ - a_) * t / n)
    q = np.array(d)
    c = q.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((q - c).T))
    e = v[:, 1]
    nrm = np.array([-e[1], e[0]])
    t = (q - c) @ e
    u = (q - c) @ nrm
    lo, hi = t.min(), t.max()
    L = hi - lo
    if L < 4:
        return None
    nb = 40
    tn = (t - lo) / L
    W = np.full(nb, np.nan)
    for i in range(nb):
        m = (tn >= i / nb) & (tn < (i + 1) / nb)
        if m.sum() >= 2:
            W[i] = u[m].max() - u[m].min()
    k = max(1, int(round(frac * nb)))
    if np.all(np.isnan(W[:k])) or np.all(np.isnan(W[nb - k:])):
        return None
    wa, wb = float(np.nanmean(W[:k])), float(np.nanmean(W[nb - k:]))
    sgn = 1.0 if wb < wa else -1.0
    out = {'angle': math.degrees(math.atan2(sgn * e[1], sgn * e[0])), 'taper': round(float(abs(wa - wb) / max(wa, wb, 1e-6)), 3),
           'hole_veto': False}
    if img is not None:
        try:
            g_ = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            mk = np.zeros(g_.shape[:2], np.uint8)
            cv2.fillPoly(mk, [q0.astype(np.int32)], 1)
            mk = cv2.erode(mk, np.ones((3, 3), np.uint8), iterations=max(1, int(L * 0.06)))
            ys, xs = np.nonzero(mk)
            if len(xs) >= 20:
                tp_ = (np.stack([xs, ys], 1) - c) @ e
                tpn = (tp_ - lo) / L
                val = g_[ys, xs].astype(np.float64)
                med = np.median(val)
                da = float(np.mean(val[tpn < 0.35] < med - 25)) if np.any(tpn < 0.35) else 0.0
                db = float(np.mean(val[tpn > 0.65] < med - 25)) if np.any(tpn > 0.65) else 0.0
                neck_b = sgn > 0                       # 목 = +e 쪽 (B 끝)
                dn, do = (db, da) if neck_b else (da, db)
                out['dark'] = [round(do, 2), round(dn, 2)]
                if do >= hole_dark and do >= 2 * dn:     # 목이 아니라고 고른 끝에만 구멍이 뚜렷 → 반대일 수 있음
                    out['hole_veto'] = True
        except Exception:
            pass
    return out


def _circle_pts(c, r, n=20):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def _proj(pt_xy, z, cam):
    """높이 z 의 점이 위 카메라에서 테이블(z=0) 위 어디에 겹쳐 보이나 (테이블 좌표 cm)"""
    k = cam[2] / max(1e-3, cam[2] - z)
    return np.array([cam[0] + (pt_xy[0] - cam[0]) * k, cam[1] + (pt_xy[1] - cam[1]) * k]), k


def _iou_cm(poly_a, hull_b, res=0.1):
    pts = np.vstack([poly_a, hull_b])
    lo = pts.min(0) - 0.5
    sz = np.ceil((pts.max(0) + 0.5 - lo) / res).astype(int)
    if sz[0] * sz[1] > 250000:
        return 0.0
    ma = np.zeros((sz[1], sz[0]), np.uint8)
    mb = np.zeros_like(ma)
    cv2.fillPoly(ma, [np.round((poly_a - lo) / res).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round((hull_b - lo) / res).astype(np.int32)], 1)
    inter = np.logical_and(ma, mb).sum()
    uni = np.logical_or(ma, mb).sum()
    return float(inter) / max(1, uni)


def stand_hull(base_xy, cam, h, R):
    b, kb = _proj(base_xy, 0.0, cam)
    t, kt = _proj(base_xy, h, cam)
    pts = np.vstack([_circle_pts(b, R * kb), _circle_pts(t, R * kt)])
    return pts[cv2.convexHull(pts.astype(np.float32), returnPoints=False).reshape(-1)]


def lie_hull(center_xy, axis_deg, cam, L, R):
    e = np.array([math.cos(math.radians(axis_deg)), math.sin(math.radians(axis_deg))])
    pts = []
    for s_ in (-1, 1):
        for z_ in (0.15 * R, R, 1.85 * R):              # 병 단면(원)의 아래·가운데·위 → 위 카메라에 보이는 윤곽
            hw = R if z_ == R else R * 0.53
            c_, k_ = _proj(np.asarray(center_xy) + s_ * e * (L / 2 - 0.3), z_, cam)
            n_ = np.array([-e[1], e[0]])
            for w_ in (-hw, hw):
                pts.append(c_ + n_ * w_ * k_)
            pts.append(c_ + s_ * e * 0.3 * k_)
    pts = np.array(pts)
    return pts[cv2.convexHull(pts.astype(np.float32), returnPoints=False).reshape(-1)]


def pose_fit(poly_cm, cam, h=7.5, R=1.9, L=None, margin=0.08, min_iou=0.65):
    """원근으로 선 병 / 누운 병 가리기. poly_cm = 위 카메라 마스크를 테이블 좌표(cm)로 옮긴 것, cam = (x, y, 높이) 카메라 위치.
    선 병: 밑면 원과 윗면 원이 카메라 바로 아래 점에서 바깥쪽(방사 방향)으로 어긋나 보임 → 그 모양과 겹침(IoU)
    누운 병: 길이 L, 지름 2R 원통을 그 높이에서 본 모양과 겹침. 둘 차이가 margin 보다 작으면 'ambiguous' (손목 카메라로 확인)
    반환 {'verdict': 'standing'|'lying'|'ambiguous', 'iou_stand', 'iou_lie', 'radial_deg', 'base_xy'}"""
    P = np.asarray(poly_cm, np.float64).reshape(-1, 2)
    if len(P) < 3 or cam is None:
        return None
    L = float(L or h)
    c = P.mean(0)
    cxy = np.array(cam[:2], float)
    rv = c - cxy
    dist = float(np.linalg.norm(rv))
    u = rv / max(dist, 1e-6)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    e = v[:, 1]
    radial = math.degrees(math.acos(min(1.0, abs(float(e @ u))))) if dist > 1e-3 else 0.0
    # 선 병: 밑면 중심을 방사선 위·옆으로 찾아 가장 잘 맞는 곳
    n_ = np.array([-u[1], u[0]])
    best_s = (0.0, None)
    for s_ in np.arange(max(0.0, dist - 6.0), dist + 1.01, 0.25):
        for lat in (-0.5, 0.0, 0.5):
            b = cxy + u * s_ + n_ * lat
            iou = _iou_cm(P, stand_hull(b, cam, h, R))
            if iou > best_s[0]:
                best_s = (iou, b)
    # 누운 병: 높이 R 에서 본 중심 → 실제 중심, 축 = 마스크 긴 축 근처
    ang0 = math.degrees(math.atan2(e[1], e[0]))
    best_l = 0.0
    for da in (-10, -5, 0, 5, 10):
        for sh in (-1.0, -0.5, 0.0, 0.5, 1.0):
            k_ = cam[2] / max(1e-3, cam[2] - R)
            cc_ = cxy + (c - cxy) / k_ + e * sh
            best_l = max(best_l, _iou_cm(P, lie_hull(cc_, ang0 + da, cam, L, R)))
    d_ = best_s[0] - best_l
    verdict = 'standing' if d_ > margin and best_s[0] >= min_iou else 'lying' if d_ < -margin and best_l >= min_iou else 'ambiguous'
    return {'verdict': verdict, 'iou_stand': round(float(best_s[0]), 3), 'iou_lie': round(float(best_l), 3), 'radial_deg': round(radial, 1),
            'base_xy': None if best_s[1] is None else [round(float(best_s[1][0]), 2), round(float(best_s[1][1]), 2)]}


def _raster_union(polys, lo, sz, res):
    m = np.zeros((sz[1], sz[0]), np.uint8)
    for q in polys:
        cv2.fillPoly(m, [np.round((np.asarray(q) - lo) / res).astype(np.int32)], 1)
    return m


def _hull(pts):
    pts = np.asarray(pts, np.float64)
    return pts[cv2.convexHull(pts.astype(np.float32), returnPoints=False).reshape(-1)]


def cup_shapes(kind, cxy, ang_deg, cam, g):
    """요플레 컵이 위 카메라(테이블 위 cm)에 보이는 모양 (볼록 다각형 목록 — 합집합이 윤곽).
    kind: upright(입구 위) / inverted(뒤집힘) / lying(누움: cxy = 입구 테두리 중심, ang = 입구→바닥 방향)
    g: flange(사각 테두리 한 변), h(높이), rim(입구 쪽 몸통 지름), bot(바닥 지름)"""
    F, H, Dr, Db = g['flange'], g['h'], g['rim'], g['bot']
    a = math.radians(ang_deg)
    e = np.array([math.cos(a), math.sin(a)])
    n = np.array([-e[1], e[0]])
    cxy = np.asarray(cxy, np.float64)
    P = lambda xy, z: _proj(xy, z, cam)[0]
    circ = lambda c, r, z: [P(c + r * np.array([math.cos(t), math.sin(t)]), z) for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    if kind in ('upright', 'inverted'):
        zf, zb = (H, 0.0) if kind == 'upright' else (0.0, H)
        sq = [P(cxy + (sx * e + sy * n) * F / 2, zf) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
        body = circ(cxy, Db / 2, zb) + circ(cxy, Dr / 2, zf)
        return [_hull(sq + body)]
    # 누움: 사각 테두리는 세로로 서서 한 변이 테이블에 닿음, 몸통은 입구(높이 F/2) → 바닥(높이 Db/2)
    fl = [P(cxy + n * s_ * F / 2, z_) for s_ in (-1, 1) for z_ in (0.0, F)]
    zr, zb = F / 2, Db / 2
    body = []
    for c_, r_, z_ in ((cxy, Dr / 2, zr), (cxy + e * H, Db / 2, zb)):
        for t in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            body.append(P(c_ + n * r_ * math.cos(t), z_ + r_ * math.sin(t)))
    return [_hull(fl), _hull(body)]


def cup_fit(poly_cm, cam, g, margin=0.05, min_iou=0.6, kinds=('upright', 'inverted', 'lying')):
    """요플레 컵 자세: 서 있음(입구 위/뒤집힘) = 사각형에 가까움, 누움 = T자 (사각 테두리 + 몸통).
    세 모양을 카메라 원근까지 그려 마스크와 겹침(IoU) 비교. 누움이면 입구→바닥 방향과 입구 테두리 중심도 돌려줌.
    반환 {'verdict': 'standing'|'lying'|'ambiguous', 'kind': 'upright'|'inverted'|'lying', 'iou': {...},
          'axis_deg', 'rim_xy', 'fill'} 또는 None"""
    Pm = np.asarray(poly_cm, np.float64).reshape(-1, 2)
    if len(Pm) < 3 or cam is None:
        return None
    res = 0.1
    c = Pm.mean(0)
    span = float(np.ptp(Pm, axis=0).max())
    lo = c - (span / 2 + 5.0)
    sz = np.array([int((span + 10.0) / res)] * 2)
    if sz[0] * sz[1] > 400000:
        return None
    mk = _raster_union([Pm], lo, sz, res).astype(bool)
    area = mk.sum()
    rect = cv2.minAreaRect(Pm.astype(np.float32))
    fill = float(cv2.contourArea(Pm.astype(np.float32))) / max(1e-6, rect[1][0] * rect[1][1])

    def iou(shapes):
        m = _raster_union(shapes, lo, sz, res).astype(bool)
        return float(np.logical_and(m, mk).sum()) / max(1, np.logical_or(m, mk).sum())
    cxy = np.array(cam[:2], float)
    best = {}
    # 서 있음: 사각 테두리 방향 = 최소 사각형 방향 근처
    best = {'upright': (0.0, 0.0, None), 'inverted': (0.0, 0.0, None)}
    for kind, zc in (('upright', g['h'] * 0.7), ('inverted', g['h'] * 0.3)):
        if kind not in kinds:
            continue
        k_ = cam[2] / max(1e-3, cam[2] - zc)
        c0 = cxy + (c - cxy) / k_
        bb = (0.0, 0.0, c0)
        for a in range(0, 90, 15):                    # 사각형은 90° 마다 같음
            for dx in (-1.5, -0.75, 0.0, 0.75, 1.5):
                for dy in (-1.5, -0.75, 0.0, 0.75, 1.5):
                    q = c0 + np.array([dx, dy])
                    v = iou(cup_shapes(kind, q, a, cam, g))
                    if v > bb[0]:
                        bb = (v, a, q)
        v0, a0, q0 = bb
        for da in (-5, 0, 5):
            for dx in (-0.35, 0.0, 0.35):
                for dy in (-0.35, 0.0, 0.35):
                    q = q0 + np.array([dx, dy])
                    v = iou(cup_shapes(kind, q, a0 + da, cam, g))
                    if v > bb[0]:
                        bb = (v, a0 + da, q)
        best[kind] = bb
    # 누움: 방향 15° 간격 → 좋은 것 근처 5° 간격, 위치는 축 방향·옆으로 조금씩
    k_ = cam[2] / max(1e-3, cam[2] - g['flange'] / 2)
    c0 = cxy + (c - cxy) / k_

    def lie_at(ang, sh, lat):
        a = math.radians(ang)
        e = np.array([math.cos(a), math.sin(a)])
        n = np.array([-e[1], e[0]])
        rim = c0 - e * (0.42 * g['h'] + sh) + n * lat
        return iou(cup_shapes('lying', rim, ang, cam, g)), rim
    coarse = sorted(((lie_at(a, 0.0, 0.0)[0], a) for a in range(0, 360, 15)), reverse=True)[:3] if 'lying' in kinds else []
    bl = (0.0, None, None)
    for _, a0 in coarse:
        for a in (a0 - 10, a0 - 5, a0, a0 + 5, a0 + 10):
            for sh in (-1.0, -0.5, 0.0, 0.5, 1.0):
                for lat in (-0.5, 0.0, 0.5):
                    v, rim = lie_at(a, sh, lat)
                    if v > bl[0]:
                        bl = (v, a, rim)
    flipped = False
    if bl[1] is not None:
        # 방향 확인: 입구 쪽 끝(사각 테두리, 약 6.8cm)은 바닥 쪽 끝(약 4.9cm)보다 넓어야 함 → 반대면 180° 돌려 다시 맞춤
        a = math.radians(bl[1])
        e = np.array([math.cos(a), math.sin(a)])
        nn = np.array([-e[1], e[0]])
        seg = np.vstack([Pm, Pm[:1]])
        dd = []
        for p_, q_ in zip(seg[:-1], seg[1:]):
            m_ = max(1, int(np.linalg.norm(q_ - p_) / 0.1))
            for t_ in range(m_):
                dd.append(p_ + (q_ - p_) * t_ / m_)
        dd = np.array(dd)
        tt, uu = (dd - c) @ e, (dd - c) @ nn
        L_ = tt.max() - tt.min()
        A_, B_ = uu[tt <= tt.min() + 0.15 * L_], uu[tt >= tt.max() - 0.15 * L_]
        if len(A_) > 1 and len(B_) > 1 and np.ptp(B_) > 1.05 * np.ptp(A_):
            flipped = True
            bl2 = (0.0, None, None)
            for a in (bl[1] + 180 + d for d in (-10, -5, 0, 5, 10)):
                for sh in (-1.0, -0.5, 0.0, 0.5, 1.0):
                    for lat in (-0.5, 0.0, 0.5):
                        v, rim = lie_at(a, sh, lat)
                        if v > bl2[0]:
                            bl2 = (v, a, rim)
            bl = bl2
    st_kind = 'upright' if best['upright'][0] >= best['inverted'][0] else 'inverted'
    st = best[st_kind][0]
    d_ = st - bl[0]
    verdict = ('standing' if d_ > margin and st >= min_iou else 'lying' if d_ < -margin and bl[0] >= min_iou else 'ambiguous')
    out = {'verdict': verdict, 'kind': st_kind if verdict == 'standing' else 'lying' if verdict == 'lying' else None,
           'iou': {'upright': round(best['upright'][0], 3), 'inverted': round(best['inverted'][0], 3), 'lying': round(bl[0], 3)},
           'fill': round(fill, 3), 'flipped': flipped}
    if best[st_kind][2] is not None:                   # 선 컵의 실제 축 위치 (원근 보정된 테이블 좌표) — 집으러 가는 곳
        out['stand_xy'] = [round(float(best[st_kind][2][0]), 2), round(float(best[st_kind][2][1]), 2)]
    if bl[1] is not None:
        out['axis_deg'] = round(float((bl[1] + 180) % 360 - 180), 1)
        out['rim_xy'] = [round(float(bl[2][0]), 2), round(float(bl[2][1]), 2)]
    return out


def cap_ring(img, poly, min_ratio=0.6, max_res=0.06, inside=0.85):
    """위에서 본 야쿠르트 안쪽에 '뚜껑(입구) 고리' 타원이 보이나: 0~1 (고리 둘레가 이어진 비율). 0 = 없음.
    선 병(입구가 위)은 입구 테두리가 둥근 고리로 보이고, 누운 병은 몸통 주름만 보여 고리가 안 됨.
    우리 사진(원래 비율, 손으로 정답 표시 57장): 선 병 21장 중 19장 0.21 이상, 누운 병 36장 모두 0.
    뒤집혀 선 병(바닥이 위)은 고리가 없으니 '없음'이 누움을 뜻하지는 않음"""
    P = np.asarray(poly, np.float32).reshape(-1, 2)
    if len(P) < 5 or img is None:
        return 0.0
    x, y, w, h = cv2.boundingRect(P.astype(np.int32))
    pad = 4
    x0, y0 = max(0, x - pad), max(0, y - pad)
    crop = img[y0:y + h + pad, x0:x + w + pad]
    if crop.size == 0:
        return 0.0
    Q = P - [x0, y0]
    mk = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mk, [Q.astype(np.int32)], 1)
    short = min(cv2.minAreaRect(P)[1])
    if short < 6:
        return 0.0
    er = cv2.erode(mk, np.ones((3, 3), np.uint8), iterations=max(1, int(short * 0.04)))
    mkd = cv2.dilate(mk, np.ones((3, 3), np.uint8), iterations=2)
    g = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop, (3, 3), 0)
    ed = cv2.Canny(g, 30, 80) * (er > 0)
    cs, _ = cv2.findContours(ed, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    best = 0.0
    for c in cs:
        if len(c) < 12:
            continue
        (cx, cy), (a, b), ang = cv2.fitEllipse(c)
        if min(a, b) <= 0:
            continue
        ratio, size = min(a, b) / max(a, b), max(a, b) / short
        if ratio < min_ratio or not (0.25 <= size <= 1.0):
            continue
        t = np.arctan2(c[:, 0, 1] - cy, c[:, 0, 0] - cx)
        cov = len(np.unique(((t + math.pi) / (2 * math.pi) * 24).astype(int))) / 24
        th = math.radians(ang)
        dx, dy = c[:, 0, 0] - cx, c[:, 0, 1] - cy
        xr, yr = dx * math.cos(th) + dy * math.sin(th), -dx * math.sin(th) + dy * math.cos(th)
        if np.mean(np.abs(np.sqrt((xr / (a / 2)) ** 2 + (yr / (b / 2)) ** 2) - 1)) > max_res:
            continue
        pts = cv2.ellipse2Poly((int(cx), int(cy)), (max(1, int(a / 2)), max(1, int(b / 2))), int(ang), 0, 360, 15)
        if np.mean([0 <= q[1] < mk.shape[0] and 0 <= q[0] < mk.shape[1] and mkd[q[1], q[0]] > 0 for q in pts]) < inside:
            continue
        best = max(best, cov)
    return float(best)


def _chords(mk, cu, cv_, step_deg=5):
    """마스크 안 점 (cu, cv_) 을 지나는 방향별 현 길이 (px). 반환 (각도들, 길이들)"""
    angs = np.arange(0, 180, step_deg)
    T = np.arange(0.5, float(max(mk.shape)) + 1, 0.5)
    e = np.stack([np.cos(np.radians(angs)), np.sin(np.radians(angs))], 1)
    L = np.zeros(len(angs))
    for sgn in (1, -1):
        X = cu + sgn * e[:, 0:1] * T[None, :]
        Y = cv_ + sgn * e[:, 1:2] * T[None, :]
        ok = (X >= 0) & (X < mk.shape[1]) & (Y >= 0) & (Y < mk.shape[0])
        inside = np.zeros_like(ok)
        inside[ok] = mk[Y[ok].astype(int), X[ok].astype(int)] > 0
        first_out = np.argmax(~inside, axis=1)                     # 처음 마스크를 벗어나는 곳
        L += T[np.maximum(first_out - 1, 0)] * (first_out > 0)
    return angs, L


def _band_angle(angs, L, band=1.03):
    """12-01: 가장 짧은 폭 방향 = '가장 짧은 폭의 3% 안에 드는 방향들'의 가운데 (180° 주기 평균).
    직사각형은 짧은 변 근처에서 길이가 거의 안 변해서(8°에 1%) 가장 짧은 한 방향만 고르면 원근으로 생긴 육각형 윤곽·픽셀 때문에
    5~9° 틀어짐 → 그 평평한 구간의 가운데가 짧은 변에 수직인 방향 (시뮬: 비닐봉지 최대 8.7° → 1°대)"""
    Lmin = float(np.min(L))
    m = L <= Lmin * band
    th = np.radians(angs[m]) * 2.0
    a = math.degrees(math.atan2(np.sin(th).sum(), np.cos(th).sum())) / 2.0
    return float(a % 180.0)


def min_chord(poly, step_deg=5, centre=None, keep_frac=0.4, persp=None):
    """마스크 안 한 점을 지나는 가장 짧은 폭(현): 손가락을 이 방향으로 닫으면 가장 좁은 곳을 쥠.
    점 = 마스크 면적 중심. 중심이 마스크 밖이거나 가장자리에 너무 가까우면(꺾인·휜 모양) 마스크 안쪽 점들 중
    '그 점의 가장 짧은 폭 + 중심에서 거리 × 0.3' 이 가장 작은 점 (꺾인 모서리 대신 팔 부분의 중심 쪽).
    반환 {'pt': (u, v), 'ang': 닫는 방향(화면 각도), 'len': px, 'moved': 중심에서 옮겼나} 또는 None"""
    P = np.asarray(poly, np.float32).reshape(-1, 2)
    if len(P) < 3:
        return None
    x, y, w, h = cv2.boundingRect(P.astype(np.int32))
    pad = 3
    x0, y0 = x - pad, y - pad
    mk = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    cv2.fillPoly(mk, [(P - [x0, y0]).astype(np.int32)], 1)
    dt = cv2.distanceTransform(mk, cv2.DIST_L2, 5)
    m = cv2.moments(P)
    if centre is None:
        centre = (m['m10'] / m['m00'], m['m01'] / m['m00']) if abs(m['m00']) > 1e-3 else tuple(P.mean(0))
    cu, cv_ = centre[0] - x0, centre[1] - y0
    inside = 0 <= int(cv_) < mk.shape[0] and 0 <= int(cu) < mk.shape[1] and dt[int(cv_), int(cu)] >= keep_frac * dt.max()
    if inside:
        angs, L = _chords(mk, cu, cv_, 2)
        Lb = L
        if persp is not None:
            # 12-01 3차: 원근 보정 — 위 카메라는 물체 윗면을 바닥보다 바깥(카메라 바로 밑에서 먼 쪽)으로 persp 만큼 밀어 보여서
            # 윤곽 = 바닥 모양 + 그 밀림 선분 (육각형). 방향 u 의 폭은 |persp·u| 만큼 늘어남 → 빼고 가장 짧은 방향을 고름
            e_ = np.stack([np.cos(np.radians(angs)), np.sin(np.radians(angs))], 1)
            Lb = np.maximum(L - np.abs(e_ @ np.asarray(persp, float)), 1.0)
        a_band = _band_angle(angs, Lb)
        hull_ = cv2.convexHull(P)
        ha_ = abs(cv2.contourArea(hull_))
        if ha_ > 1 and abs(cv2.contourArea(P)) / ha_ >= 0.85:
            # 12-01 3차: 볼록한 모양(꽉 찬 봉지)은 '중심을 지나는 현' 대신 윤곽 전체의 폭(캘리퍼스)으로 가장 좁은 방향.
            #   현은 중심 위치·픽셀에 따라 출렁여 평평한 구간이 비뚤어짐 → 폭 함수는 매끈해서 가운데가 정확
            #   (시뮬: 비닐봉지 최대 2.8° → 0.5°, 과자봉지 2.7° → 0.5°). 꺾이거나 휜 모양(꽉 차지 않음)은 예전처럼 현
            Hp = hull_.reshape(-1, 2).astype(float)
            wa = np.arange(0, 180, 1.0)
            nn = np.stack([np.cos(np.radians(wa)), np.sin(np.radians(wa))], 1)
            pr = Hp @ nn.T
            a_band = _band_angle(wa, pr.max(0) - pr.min(0))
        k = int(np.argmin(L))
        return {'pt': (float(cu + x0), float(cv_ + y0)), 'ang': a_band, 'len': float(L[k]), 'moved': False}
    ys, xs = np.nonzero(dt >= 0.6 * dt.max())
    stride = max(1, len(xs) // 60)
    best = None
    for px, py in zip(xs[::stride], ys[::stride]):
        angs, L = _chords(mk, float(px), float(py), step_deg)
        k = int(np.argmin(L))
        sc = L[k] + 0.3 * math.hypot(px - cu, py - cv_)
        if best is None or sc < best[0]:
            best = (sc, float(px), float(py), float(angs[k]), float(L[k]))
    _, px, py, a, l_ = best
    return {'pt': (px + x0, py + y0), 'ang': a, 'len': l_, 'moved': True}


def cup_axis(poly):
    """누운 컵(사다리꼴로 보임)의 축: 두 주축 중 '그 축을 따라 폭이 가장 많이 변하는' 축 = 컵 축 (입구 ↔ 바닥).
    짧은 변/긴 변과 무관 (누운 요플레는 입구 지름 6.5cm 가 컵 높이 5.5cm 보다 길어 긴 변이 컵 축이 아님).
    반환 {'angle': 화면 각도°(축 방향, 좁은 쪽을 향함), 'taper': (넓은 끝 폭 - 좁은 끝 폭)/넓은 끝 폭,
          'len_px': 축 방향 길이, 'w_wide', 'w_narrow'} 또는 None"""
    pts = np.asarray(poly, np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return None
    # 꼭짓점만 쓰면 긴 변에 점이 적어 치우침 → 다각형 둘레를 고르게 다시 찍음
    seg = np.vstack([pts, pts[:1]])
    dense = []
    for a_, b_ in zip(seg[:-1], seg[1:]):
        n = max(1, int(np.linalg.norm(b_ - a_) / 2.0))
        for t in range(n):
            dense.append(a_ + (b_ - a_) * t / n)
    q = np.array(dense)
    c = q.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((q - c).T))
    best = None
    for k in range(2):
        e = v[:, k]
        nrm = np.array([-e[1], e[0]])
        t = (q - c) @ e
        u = (q - c) @ nrm
        lo, hi = t.min(), t.max()
        L = hi - lo
        if L < 4:
            continue
        a_end = u[t <= lo + 0.25 * L]
        b_end = u[t >= hi - 0.25 * L]
        if len(a_end) < 2 or len(b_end) < 2:
            continue
        wa, wb = a_end.max() - a_end.min(), b_end.max() - b_end.min()
        tp = abs(wa - wb) / max(wa, wb, 1e-6)
        sign = 1.0 if wb < wa else -1.0                 # +e 쪽(hi)이 좁으면 +1
        ang = math.degrees(math.atan2(sign * e[1], sign * e[0]))
        cand = {'angle': ang, 'taper': round(float(tp), 3), 'len_px': float(L),
                'w_wide': float(max(wa, wb)), 'w_narrow': float(min(wa, wb))}
        if best is None or cand['taper'] > best['taper']:
            best = cand
    return best


def mask_geometry(poly):
    """마스크 윤곽 → (중심 u, v, 긴 축 각도(이미지, 도), 짧은 폭 px, 긴 길이 px)
    중심 = 면적 중심(모멘트), 긴 축 = 주성분(PCA), 폭·길이 = 그 축들로 투영한 범위.
    박스는 기울어진 물체에서 폭을 크게 보고, 밝기 윤곽은 어두운 물체·처음 보는 바닥에서 틀리기 쉬움"""
    pts = np.asarray(poly, np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    m = cv2.moments(pts)
    if abs(m['m00']) < 1e-3:
        cx, cy = pts.mean(0)
    else:
        cx, cy = m['m10'] / m['m00'], m['m01'] / m['m00']
    # 윤곽선 위 점을 고르게 다시 뽑아 PCA (점 간격이 들쭉날쭉해도 치우치지 않게)
    seg = np.vstack([pts, pts[:1]])
    dl = np.hypot(*np.diff(seg, axis=0).T)
    L = float(dl.sum())
    if L < 1:
        return None
    t = np.linspace(0, L, 200, endpoint=False)
    cum = np.concatenate([[0], np.cumsum(dl)])
    xs = np.interp(t, cum, seg[:, 0])
    ys = np.interp(t, cum, seg[:, 1])
    P_ = np.stack([xs - cx, ys - cy], 1)
    w_, v_ = np.linalg.eigh(np.cov(P_.T))
    major = v_[:, int(np.argmax(w_))]
    minor = np.array([-major[1], major[0]])
    rel = pts - np.array([cx, cy])
    length = float(np.ptp(rel @ major))
    width = float(np.ptp(rel @ minor))
    ang = math.degrees(math.atan2(major[1], major[0])) % 180.0
    return float(cx), float(cy), ang, width, length


def wilson(k, n, z=1.96):
    """성공 k/n 의 95% Wilson 신뢰구간 (시험 횟수가 적어도 맞는 구간) → (낮음, 높음) %"""
    if n <= 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1)


def system_health():
    """Pi 전원·온도: vcgencmd get_throttled 비트 해석 + CPU 온도 + (Pi 5) 5V 입력 전압"""
    out = {}
    try:
        s = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True, text=True, timeout=2).stdout
        v = int(s.strip().split('=')[1], 16)
        bits = {0: '지금 저전압', 1: 'CPU 속도 제한 중', 2: '지금 성능 제한(스로틀) 중', 3: '온도 한계 도달',
                16: '부팅 후 저전압 있었음', 17: '부팅 후 속도 제한 있었음', 18: '부팅 후 스로틀 있었음', 19: '부팅 후 온도 한계 있었음'}
        out['throttled'] = hex(v)
        out['flags'] = [t for b, t in bits.items() if v >> b & 1]
        out['now_bad'] = bool(v & 0xF)
        out['past_bad'] = bool(v & 0xF0000)
    except Exception as e:
        out['throttled'] = None
        out['err'] = 'vcgencmd 없음 (Pi 가 아니거나 권한 문제)'
    try:
        out['temp_c'] = round(int(open('/sys/class/thermal/thermal_zone0/temp').read()) / 1000, 1)
    except Exception:
        out['temp_c'] = None
    try:
        s = subprocess.run(['vcgencmd', 'pmic_read_adc', 'EXT5V_V'], capture_output=True, text=True, timeout=2).stdout
        out['ext5v'] = float(s.split('=')[-1].strip().rstrip('V'))
    except Exception:
        out['ext5v'] = None
    return out


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


OLD_MATERIAL_RULES = [
    ["paper cup", "paper"], ["plastic bag", "vinyl"], ["vinyl", "vinyl"], ["wrapper", "vinyl"], ["snack", "vinyl"],
    ["bag", "vinyl"], ["film", "vinyl"], ["pouch", "vinyl"], ["wrap", "vinyl"],
    ["paper", "paper"], ["carton", "paper"], ["cardboard", "paper"], ["box", "paper"], ["newspaper", "paper"],
    ["tissue", "paper"], ["napkin", "paper"], ["receipt", "paper"], ["envelope", "paper"], ["book", "paper"],
    ["bottle", "plastic"], ["cup", "plastic"], ["container", "plastic"], ["lid", "plastic"], ["yogurt", "plastic"],
    ["yakult", "plastic"], ["straw", "plastic"], ["spoon", "plastic"], ["plastic", "plastic"], ["tray", "plastic"]]


def migrate_material_rules(cfg):
    """예전 설정의 material_rules 중 팀이 직접 넣은 것(기본값에 없던 것)을 material_custom 으로 옮김. 옮긴 목록 반환"""
    old = cfg.data.get('material_rules')
    if not isinstance(old, list):
        return []
    base = {(k.lower(), v) for k, v in OLD_MATERIAL_RULES}
    custom = [list(r) for r in old if isinstance(r, (list, tuple)) and len(r) == 2 and (str(r[0]).lower(), r[1]) not in base]
    have = {(k.lower(), v) for k, v in cfg.data.get('material_custom', [])}
    moved = [r for r in custom if (r[0].lower(), r[1]) not in have]
    cfg.data['material_custom'] = list(cfg.data.get('material_custom', [])) + moved
    cfg.data['material_rules_old'] = old          # 원본은 보관
    cfg.data.pop('material_rules', None)
    cfg.save()
    return moved


def material_of(name, cfg):
    """이름 → 재질 (없으면 None). ① 정확한 이름 → ② 복합 표현 → ③ 재질 단어 → ④ 모양 단어, 같은 단계는 긴 표현 먼저.
    단어는 단어 경계로만 맞춤 ('pet' 이 'carpet' 에 걸리지 않게)"""
    import re
    n = ' '.join(str(name).lower().replace('_', ' ').replace('-', ' ').split())
    exact = {**{k.lower(): v for k, v in cfg['open_vocab'].get('prompts', {}).items()},
             **{k.lower(): v for k, v in cfg.get('material_overrides', {}).items()}}
    if n in exact:
        return exact[n]
    for key in ('material_custom', 'material_compound', 'material_words', 'shape_words'):
        for kw, cat in sorted(cfg.get(key, []), key=lambda r: -len(r[0])):
            if re.search(r'(?<![a-z])' + re.escape(kw.lower()) + r'(?![a-z])', n) or (key in ('material_compound', 'material_custom') and kw.lower() in n):
                return cat
    return None


class OpenVocab:
    """예비 인식기 (YOLOE). 학습 안 한 물체(시험 2)도 '플라스틱 컵' 같은 말로 찾음.
    - 우리 모델이 '애매'(main_floor ≤ 신뢰도 < conf)하고 겹치면 → 살리고 재질은 YOLOE 판단 (안 겹치면 버림)
    - 우리 모델이 못 찾은 물체 → 새 물체로 추가 (이름 = 프롬프트, 재질 = 프롬프트 표)
    처음 한 번은 인터넷이 필요할 수 있음 (가중치·텍스트 인코더 다운로드) → 프롬프트 임베딩을 models/ov_prompts.npz 로 저장해 다음부터는 오프라인"""

    def __init__(self, cfg):
        self.cfg = cfg
        self.model = None
        self.names = {}
        self.error = ''
        self.key = None
        self.last = {}           # 카메라별 {cam: (시각, 결과, 프레임 src)} — 다른 카메라 박스가 섞이지 않게
        self.ms = 0.0
        self.lock = threading.Lock()
        self.review_t = 0.0
        self.force = set()       # 이 카메라는 다음 한 번 캐시 없이 새로 실행 (투표에서 독립 확인용)
        self.counts = {'material_diff': 0, 'uncertain_kept': 0, 'uncertain_dropped': 0, 'ov_only': 0}

    def load(self, models_dir=None, offline=False):
        """models_dir: 가중치·문장 임베딩을 찾을 폴더 (기본 models/) / offline=True: 다운로드·임베딩 새로 만들기 없이 (리허설용)"""
        oc = self.cfg['open_vocab']
        md = models_dir or P('models')
        key = (oc['model'], tuple(sorted(oc.get('prompts', {}))), md)
        if self.key == key and self.model is not None:
            return True
        self.model, self.key, self.error = None, key, ''
        try:
            path = oc['model']
            local = os.path.join(md, os.path.basename(path))
            if os.path.exists(local):
                path = local
            elif offline:
                raise FileNotFoundError(f'{os.path.basename(path)} 가중치가 {md} 에 없음 (백업에 안 들어감)')
            if path.endswith('.onnx'):
                from ultralytics import YOLO
                m = YOLO(path)
            else:
                from ultralytics import YOLOE
                m = YOLOE(path)
                if '-pf' not in os.path.basename(path):
                    prompts = list(oc.get('prompts', {}))
                    emb = os.path.join(md, 'ov_prompts.npz')
                    meta = load_json(os.path.join(md, 'ov_prompts.json'), {})
                    if os.path.exists(emb) and meta.get('prompts') == prompts and meta.get('model') == os.path.basename(path):
                        m.load_prompt_embeddings(emb)
                    elif offline:
                        raise FileNotFoundError('문장 임베딩(ov_prompts.npz)이 없거나 문장 목록이 달라요 → 오프라인에서는 못 만듦')
                    else:
                        m.set_classes(prompts)
                        os.makedirs(md, exist_ok=True)
                        try:
                            m.save_prompt_embeddings(emb)
                            save_json(os.path.join(md, 'ov_prompts.json'), {'prompts': prompts, 'model': os.path.basename(path)})
                            self.emb_error = None
                        except Exception as e_:
                            self.emb_error = str(e_)[:120]   # 예전엔 무시 → 온라인에서만 되고 오프라인 복구 불가인 걸 몰랐음
            self.names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
            self.model = m
            return True
        except Exception as e:
            self.error = f"예비 인식기 로드 실패({oc['model']}): {e}"
            return False

    def detect(self, img, cam='?', src=None):
        oc = self.cfg['open_vocab']
        t, cached, _ = self.last.get(cam, (0.0, [], None))
        if cam in self.force:
            self.force.discard(cam)
        elif time.time() - t < oc.get('every_s', 1.0):
            return cached
        with self.lock:
            if not self.load():
                return []
            t0 = time.time()
            r = self.model.predict(img, conf=oc.get('conf', 0.15), imgsz=640, verbose=False)[0]
            self.ms = (time.time() - t0) * 1000
        out = []
        polys = masks_xy(r, np.array([1.0, 1.0]))
        for i, (c, p, b) in enumerate(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.cpu().numpy().tolist())):
            name = str(self.names[int(c)])
            mat = material_of(name, self.cfg)
            if mat is None:                     # 프롬프트 없는 모델: 재질을 모르는 이름(사람·책상 등)은 버림
                continue
            if (b[2] - b[0]) * (b[3] - b[1]) < oc.get('min_area_px', 300):
                continue
            d = {'name': name, 'conf': float(p), 'box': b, 'material': mat, 'ov': True, 'src': src}
            if polys and i < len(polys) and len(polys[i]) >= 3:
                d['poly'] = polys[i]
            out.append(d)
        self.last[cam] = (time.time(), out, src)
        return out

    def merge(self, img, dets, cam='?', src=None, conf_hi=None):
        """우리 모델(dets, 'uncertain' 표시 포함) + 예비 인식기 결과 합치기
        - 애매(uncertain) + 예비 인식기와 겹침 → 살림, 재질 = 예비 인식기 / 안 겹침 → 버림
        - 자신 있음 + 재질이 다름 → 바꾸지 않고 기록 (사진은 ov_review/) / 우리 모델이 못 찾은 것 → 새 물체로 추가"""
        oc = self.cfg['open_vocab']
        ov = self.detect(img, cam, src)
        out = [dict(d) for d in dets]
        used = set()
        for o in ov:
            best, bi = 0.0, None
            for i, d in enumerate(out):
                v = box_iou(o['box'], d['box'])
                if v > best:
                    best, bi = v, i
            if best >= oc.get('iou', 0.3):
                d = out[bi]
                used.add(bi)
                main_mat = material_of(d['name'], self.cfg) if d['name'] not in self.cfg.get('classes', {}) \
                    else self.cfg['classes'][d['name']]['category']
                if d.get('uncertain'):
                    d['material'] = o['material']
                    d['ov_name'], d['ov_conf'] = o['name'], round(o['conf'], 2)
                    d['uncertain_kept'] = True
                    self.counts['uncertain_kept'] += 1
                    self.review(img, cam, 'uncertain_kept', d, o, main_mat)
                elif main_mat and main_mat != o['material']:
                    d['ov_disagree'] = {'name': o['name'], 'material': o['material'], 'conf': round(o['conf'], 2)}
                    self.counts['material_diff'] += 1
                    self.review(img, cam, 'material_diff', d, o, main_mat)
            else:
                out.append(dict(o))
                self.counts['ov_only'] += 1
                self.review(img, cam, 'ov_only', None, o, None)
        keep = []
        for i, d in enumerate(out):
            if d.get('uncertain') and i not in used:
                self.counts['uncertain_dropped'] += 1
                continue
            keep.append(d)
        return keep

    def review(self, img, cam, kind, d, o, main_mat):
        """두 모델이 다르게 본 장면을 사진과 함께 기록 (임계값을 실제 사진으로 정하려고). 5초에 1장, 최대 300장"""
        oc = self.cfg['open_vocab']
        if not oc.get('review', True) or time.time() - self.review_t < oc.get('review_every_s', 5.0):
            return
        root = P('ov_review')
        os.makedirs(root, exist_ok=True)
        if len([f for f in os.listdir(root) if f.endswith('.jpg')]) >= oc.get('review_max', 300):
            return
        self.review_t = time.time()
        name = datetime.now().strftime('%m%d_%H%M%S_') + kind + '.jpg'
        im = img.copy()
        if d is not None:
            b = [int(v) for v in d['box']]
            cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (255, 160, 0), 2)
            cv2.putText(im, f"ours {d['name']} {d.get('conf', 0):.2f}", (b[0], max(12, b[1] - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1)
        b = [int(v) for v in o['box']]
        cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (255, 0, 255), 1)
        cv2.putText(im, f"YOLOE {o['name']} {o['conf']:.2f}", (b[0], b[3] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
        cv2.imwrite(os.path.join(root, name), im)
        rec = {'file': name, 'kind': kind, 'cam': cam, 'when': datetime.now().strftime('%m-%d %H:%M:%S'),
               'ours': None if d is None else {'name': d['name'], 'conf': round(d.get('conf', 0), 2), 'material': main_mat},
               'yoloe': {'name': o['name'], 'conf': round(o['conf'], 2), 'material': o['material']}, 'label': None}
        with open(os.path.join(root, 'review.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')


def refine_object(img, box, pad=6):
    """검은 매트 위 물체 윤곽 → 중심(px), 긴 축 각도(이미지 기준, 도), 짧은 폭(px)"""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    fallback = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 0.0 if (box[2] - box[0]) >= (box[3] - box[1]) else 90.0,
                min(box[2] - box[0], box[3] - box[1]))
    if x2 - x1 < 5 or y2 - y1 < 5:
        return fallback
    crop = cv2.GaussianBlur(cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, th = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return fallback
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.15 * (x2 - x1) * (y2 - y1):
        return fallback
    (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
    if rw < rh:                       # 긴 축 방향으로 각도 정리
        ang += 90
        rw, rh = rh, rw
    return cx + x1, cy + y1, float(ang % 180), float(rh)


# ----------------------------------------------------------------------------- 역기구학
def _norm180(a):
    return (a + 180.0) % 360.0 - 180.0


def ik(x, y, z, kin, pitch=-90.0, limits=None):
    """테이블 좌표(cm, 로봇 베이스 기준: x 정면, y 왼쪽, z 위) → 서보 1~4 각도. 실패 시 None"""
    d1, a2, a3, a4 = kin['d1'], kin['a2'], kin['a3'], kin['a4']
    s, off = kin['sign'], kin['offset']
    yaw = math.degrees(math.atan2(y, x))
    r = math.hypot(x, y)
    zp = z - d1
    ph = math.radians(pitch)
    rw = r - a4 * math.cos(ph)
    zw = zp - a4 * math.sin(ph)
    D = (rw * rw + zw * zw - a2 * a2 - a3 * a3) / (2 * a2 * a3)
    if abs(D) > 1:
        return None
    best = None
    for elbow in (-1, 1):                         # -1: 팔꿈치 위쪽 우선
        t3 = math.atan2(elbow * math.sqrt(1 - D * D), D)
        t2 = math.atan2(zw, rw) - math.atan2(a3 * math.sin(t3), a2 + a3 * math.cos(t3))
        t4 = ph - t2 - t3
        deltas = [yaw * float(kin.get('yaw_scale', 1.0)), math.degrees(t2) - 90.0, math.degrees(t3), _norm180(math.degrees(t4))]
        servos = [90.0 + s[i] * deltas[i] + off[i] for i in range(4)]
        if limits is not None and any(not (limits[i][0] <= servos[i] <= limits[i][1]) for i in range(4)):
            continue
        best = servos
        break
    return best


EXTRA_PITCH = [-40, -35, -30, -25, -20, -100, -110]   # 기본 각도로 안 닿으면 그리퍼를 더 눕히거나 안쪽으로 세워 시도


def ik_auto(x, y, z, kin, limits):
    tries = list(kin.get('pitch_tries', [-90]))
    tries += [p for p in EXTRA_PITCH if p not in tries]
    for p in tries:
        r = ik(x, y, z, kin, p, limits)
        if r is not None:
            return r, p
    # 기본 각도들 사이에만 해가 있는 곳 (예: -55°): 2.5° 간격으로 더 찾음 — 세운 각도(-90°)에 가까운 것부터
    for p in sorted(_FINE_PITCH, key=lambda q: abs(q + 90)):
        if p in tries:
            continue
        r = ik(x, y, z, kin, p, limits)
        if r is not None:
            return r, p
    return None, None


_FINE_PITCH = [p / 2 for p in range(-220, -30, 5)]


PITCH_GRID = [p / 2 for p in range(-220, -30, 5)]     # -110° ~ -17.5°, 2.5° 간격


def ik_near(x, y, z, kin, limits, want):
    """원하는 기울기(want)에 가장 가까운, 실제로 되는 기울기로 IK → (servos, pitch) / 없으면 (None, None)"""
    for p in sorted(PITCH_GRID, key=lambda p: abs(p - want)):
        sv = ik(x, y, z, kin, p, limits)
        if sv is not None:
            return sv, p
    return None, None


def common_pitch(x, y, zs, kin, limits):
    """여러 높이(zs)에서 모두 쓸 수 있는 그리퍼 기울기 하나 (수직으로 곧게 내려가기 위해). 없으면 None"""
    tries = list(kin.get('pitch_tries', [-90]))
    tries += [p for p in EXTRA_PITCH if p not in tries]
    for p in tries:
        if all(ik(x, y, z, kin, p, limits) is not None for z in zs):
            return p
    return None


# ----------------------------------------------------------------------------- 그리퍼 치수 (Yahboom 공식 URDF)
# github.com/rivascf/dofbotws_vm (Yahboom DOFBOT VM 공식 패키지) dofbot_moveit/urdf/dofbot.urdf + meshes/*.STL 로 계산.
# 서보 6번 각도 s → 그리퍼 관절 q = (s - 180) / 116 rad (Yahboom 00_dofbot_move.py 의 역변환), q ∈ [-1.54, 0]
# 평행 링크(4절 링크)라 열수록 손끝이 뒤로(손바닥 쪽으로) 들어감 → 손가락 길이가 열림 각도에 따라 바뀜
# (서보각, 손가락 안쪽 사이 폭 cm, 손끝 → 손바닥 면 길이 cm). 최대 폭 5.86cm = 공식 사양 '잡는 물체 지름 최대 6cm'와 일치
GRIP_TABLE = [(0, 5.86, 2.98), (10, 5.84, 3.20), (20, 5.78, 3.46), (30, 5.67, 3.71), (40, 5.52, 3.96),
              (50, 5.32, 4.20), (60, 5.09, 4.43), (70, 4.82, 4.65), (80, 4.51, 4.85), (90, 4.16, 5.05),
              (100, 3.78, 5.22), (110, 3.38, 5.38), (120, 2.95, 5.53), (130, 2.49, 5.65), (140, 2.02, 5.75),
              (150, 1.53, 5.83), (160, 1.03, 5.90), (170, 0.52, 5.93), (180, 0.0, 5.95)]


def grip_geom(servo):
    """서보 6번 각도 → (손가락 사이 폭 cm, 손가락 길이 cm) — 공식 URDF 표 보간"""
    s = max(0.0, min(180.0, float(servo)))
    for (a, w1, l1), (b, w2, l2) in zip(GRIP_TABLE, GRIP_TABLE[1:]):
        if a <= s <= b:
            t = (s - a) / (b - a)
            return w1 + (w2 - w1) * t, l1 + (l2 - l1) * t
    return GRIP_TABLE[-1][1], GRIP_TABLE[-1][2]


def grip_servo_for_width(width_cm):
    """손가락 사이 폭이 width_cm 가 되는 서보 각도 (넓을수록 작은 각도). 범위 밖이면 끝값"""
    w = float(width_cm)
    if w >= GRIP_TABLE[0][1]:
        return 0.0
    for (a, w1, _), (b, w2, _) in zip(GRIP_TABLE, GRIP_TABLE[1:]):
        if w2 <= w <= w1:
            return a + (b - a) * (w1 - w) / max(1e-6, w1 - w2)
    return 180.0


def open_width_cm(cfg, servo=None):
    """그리퍼를 연 폭: grasp_rules.open_width_cm(직접 잰 값) → 없으면 URDF 표 (gripper_open 각도)"""
    v = (cfg.get('grasp_rules') or {}).get('open_width_cm')
    if v is not None and servo is None:
        return float(v)
    return grip_geom(cfg.get('gripper_open', 60) if servo is None else servo)[0]


def finger_len_cm(cfg, servo=None):
    """손끝 → 손바닥 길이: grasp_rules.finger_len_cm(직접 잰 값) → 없으면 URDF 표 (그 열림 각도)"""
    v = (cfg.get('grasp_rules') or {}).get('finger_len_cm')
    if v is not None and servo is None:
        return float(v)
    return grip_geom(cfg.get('gripper_open', 60) if servo is None else servo)[1]


def box_face(dims, aspect):
    """상자(종이팩)가 어느 면으로 놓였나 — 위에서 본 긴/짧 비율을 세 면의 비율과 비교 (크기 비율이라 원근·거리에 덜 민감).
    standing = 세움(윗면 W×D, 높이 L) / wide = 넓은 면이 위(L×W, 높이 D) / narrow = 좁은 옆면이 위(L×D, 높이 W).
    반환 (면, 높이, 위에서 본 짧은 변 = 손가락이 가로지를 폭)"""
    L, W, D = float(dims['L']), float(dims['W']), float(dims['D'])
    faces = {'standing': (W / D, L, D), 'wide': (L / W, D, W), 'narrow': (L / D, W, D)}
    a = max(1.0, float(aspect or 1.0))
    f = min(faces, key=lambda k: abs(math.log(a / faces[k][0])))
    return f, faces[f][1], faces[f][2]


def persp_height(tbl_pts, cam_xy, Hc, min_near=3.0):
    """12-07 task2: 위 카메라 원근으로 '선 물체' 높이 대략 추정 (치수 모를 때).
    카메라 바로 아래(nadir)에서 바깥쪽으로 갈수록 윗면이 더 바깥에 보임 → 윤곽이 카메라 반대쪽으로 늘어남.
    가정: 바닥 모양이 둥글거나 정사각형(앞뒤 폭 = 좌우 폭). 가까운 끝 a, 먼 끝 b(카메라에서 거리), 좌우 폭 Wt(=윗면 폭 w·k)
      b = (a + w)·k, Wt = w·k → k = (b − Wt)/a → 높이 h = Hc·(1 − 1/k)
    a 가 min_near(cm) 보다 작으면(카메라 바로 아래) 정보가 없어 None. 반환 (높이 cm, a) 또는 None"""
    import cv2 as _cv2
    P = np.asarray(tbl_pts, float).reshape(-1, 2)
    if len(P) < 4 or cam_xy is None or not Hc:
        return None
    cam = np.asarray(cam_xy, float)
    cen = P.mean(axis=0)
    rv = cen - cam
    if np.linalg.norm(rv) < 1e-6:
        return None
    r = rv / np.linalg.norm(rv)
    t = np.array([-r[1], r[0]])
    pr, pt = (P - cam) @ r, (P - cam) @ t
    a, b, wt = float(pr.min()), float(pr.max()), float(pt.max() - pt.min())
    if a < min_near:
        return None
    import cv2 as _cv2
    (_, _), (rw_, rh_), ra_ = _cv2.minAreaRect(P.astype(np.float32))
    asp_ = max(rw_, rh_) / max(1e-6, min(rw_, rh_))
    ax_ = math.radians(ra_ if rw_ >= rh_ else ra_ + 90.0)
    rad_off = abs(((math.degrees(math.atan2(r[1], r[0])) - math.degrees(ax_)) + 90) % 180 - 90)
    if asp_ > 1.15 and rad_off > 20:
        return None          # 길쭉한 방향이 카메라 바깥쪽(반지름)이 아님 = 원근이 아니라 원래 길쭉한 물체 → 낮게 볼 위험이라 안 씀
    k = (b - wt) / a
    if k <= 1.0:
        return (0.0, round(a, 2))
    h = Hc * (1.0 - 1.0 / k)
    return (round(min(h, 40.0), 1), round(a, 2))


def box_face_dims(dims, face):
    """면 이름 → (면, 높이, 위에서 본 짧은 변)"""
    L, W, D = float(dims['L']), float(dims['W']), float(dims['D'])
    return face, {'standing': L, 'wide': D, 'narrow': W}[face], {'standing': D, 'wide': W, 'narrow': D}[face]


def box_face_fit(tbl_pts, cam_xy, Hc, dims):
    """12-02 상자가 놓인 면을 '모양 맞추기'로: 위 카메라 원근(옆면이 보여 윤곽이 길어짐)을 그대로 계산해
    세 면(세움·넓은 면 위·좁은 면 위) 각각의 상자를 같은 방향·중심에 놓고 테이블 위로 투영한 윤곽과 실제 윤곽(테이블 좌표)의 겹침(IoU)을 비교.
    가로세로 비율만 쓰면 먼 곳·비스듬한 상자에서 넓은 면 위 ↔ 세움, 좁은 면 위 ↔ 넓은 면 위를 헷갈림 (시뮬 288개 중 62개).
    반환 {'face', 'iou': {면: 값}, 'center': [x, y](바닥 중심)} 또는 None"""
    import cv2 as _cv2
    P = np.asarray(tbl_pts, np.float32).reshape(-1, 2)
    if len(P) < 4 or cam_xy is None or not Hc:
        return None
    obs = _cv2.convexHull(P).reshape(-1, 2).astype(np.float32)
    (rcx, rcy), (rw, rh), ra = _cv2.minAreaRect(obs)
    ax = math.radians(ra if rw >= rh else ra + 90.0)      # 윤곽의 긴 방향
    cam = np.asarray(cam_xy, float)

    def cen(hh):
        m_ = _cv2.moments(hh)
        return np.array([m_['m10'] / m_['m00'], m_['m01'] / m_['m00']]) if m_['m00'] else hh.mean(axis=0)
    oc = cen(obs)
    a_obs = abs(_cv2.contourArea(obs))
    L, W, D = float(dims['L']), float(dims['W']), float(dims['D'])
    faces = {'standing': (W, D, L), 'wide': (L, W, D), 'narrow': (L, D, W)}

    def hull_of(cx, cy, fl, fw, h, ax):
        u = np.array([math.cos(ax), math.sin(ax)]); n = np.array([-math.sin(ax), math.cos(ax)])
        pts = []
        for su in (-fl / 2, fl / 2):
            for sn in (-fw / 2, fw / 2):
                q = np.array([cx, cy]) + su * u + sn * n
                for z in (0.0, h):
                    pts.append(cam + (q - cam) * Hc / (Hc - z))
        return _cv2.convexHull(np.asarray(pts, np.float32)).reshape(-1, 2).astype(np.float32)
    out, best = {}, None
    ax0 = ax
    for f, (fl, fw, h) in faces.items():
        if h >= Hc - 1:
            continue
        fb = None
        for dax in (-9, -6, -3, 0, 3, 6, 9):                 # 원근 때문에 윤곽의 긴 방향이 몇 도 틀어져 보일 수 있음
            ax_ = ax0 + math.radians(dax)
            c_ = oc.astype(float).copy()
            for _ in range(3):                               # 투영 윤곽의 가운데가 실제 윤곽 가운데와 같도록 바닥 중심을 옮김
                hp = hull_of(c_[0], c_[1], fl, fw, h, ax_)
                c_ = c_ - (cen(hp) - oc)
            hp = hull_of(c_[0], c_[1], fl, fw, h, ax_)
            inter, _ = _cv2.intersectConvexConvex(obs, hp)
            a_p = abs(_cv2.contourArea(hp))
            iou = float(inter) / max(1e-6, a_obs + a_p - float(inter))
            if fb is None or iou > fb[0]:
                fb = (iou, c_)
        out[f] = round(fb[0], 3)
        if best is None or fb[0] > best[1]:
            best = (f, fb[0], [float(fb[1][0]), float(fb[1][1])])
    if best is None:
        return None
    return {'face': best[0], 'iou': out, 'center': [round(best[2][0], 2), round(best[2][1], 2)]}


def steepest_descent_pitch(x, y, z_top, z_bot, kin, limits, step=0.5):
    """수직 하강 경로 전체가 풀리는 가장 가파른(−90°에 가까운) 마지막 기울기 — 0.5° 단위 (ik_auto 의 10° 단위보다 촘촘)"""
    p = -90.0
    while p <= -30.0:
        if ik(x, y, z_bot, kin, p, limits) is not None:
            path = descent_pitches(x, y, z_top, z_bot, p, kin, limits)
            if path and abs(path[-1][1] - p) < 1e-6:
                return p
        p += step
    return None


def steepest_pitch(x, y, z, kin, limits, step=0.5):
    """그 점에 닿는 가장 가파른(−90°에 가까운) 기울기와 서보 — 0.5° 단위. (서보, 기울기) 또는 (None, None)"""
    p = -90.0
    while p <= -20.0:
        sv = ik(x, y, z, kin, p, limits)
        if sv is not None:
            return sv, p
        p += step
    return None, None


def finger_tilt_deg(yaw, pitch, close_dir):
    """손가락 두 개를 잇는 선이 수평에서 기운 각도 (5축 팔: 기울어진 그리퍼는 로봇 기준 좌우로 닫을 때만 수평)"""
    rel = math.radians(close_dir - yaw - 90.0)
    return math.degrees(math.asin(min(1.0, abs(math.sin(rel)) * math.cos(math.radians(abs(pitch))))))


def joint_margin(servos, limits):
    """서보 1~4 가 범위 끝에서 얼마나 떨어져 있나 (가장 가까운 끝까지 °)"""
    return min(min(sv - limits[i][0], limits[i][1] - sv) for i, sv in enumerate(servos[:4]))


def _palm_hits(r_tip, z_tip, pitch, L, half, r_obj, R, h, clear):
    """옆에서 본 평면(반지름 r, 높이 z): 손바닥 면(손끝에서 접근 방향 반대로 L, 접근 방향에 수직인 길이 2·half 선분)이
    병(반지름 방향 [r_obj-R, r_obj+R], 높이 [0, h] + 여유 clear)과 겹치나"""
    p = math.radians(pitch)
    d = (math.cos(p), math.sin(p))                  # 접근 방향 (아래로 기울어진 바깥쪽)
    c = (r_tip - L * d[0], z_tip - L * d[1])        # 손바닥 중심
    n = (-d[1], d[0])
    x0, x1, z1 = r_obj - R - clear, r_obj + R + clear, h + clear
    for k in range(-10, 11):
        t = half * k / 10.0
        pr, pz = c[0] + n[0] * t, c[1] + n[1] * t
        if x0 <= pr <= x1 and pz <= z1:
            return True
    return False


def descent_pitches(x, y, z_top, z_bot, p_end, kin, limits, step=0.5):
    """수직 하강(손끝 x, y 고정) 동안의 기울기: 위에서는 p_end 에 가장 가까운 되는 기울기 → 아래로 갈수록 p_end 로 (AutoSorter.line 과 같은 방식).
    반환 [(z, pitch, servos)] (위 → 아래) 또는 None (중간에 IK 실패)"""
    sv, p0 = ik_near(x, y, z_top, kin, limits, p_end)
    if sv is None:
        return None
    out = [(z_top, p0, sv)]
    n = max(1, int(math.ceil((z_top - z_bot) / step)))
    prev = p0
    for k in range(1, n + 1):
        z = z_top + (z_bot - z_top) * k / n
        sv, prev = ik_near(x, y, z, kin, limits, prev + (p_end - prev) / (n - k + 1))
        if sv is None:
            return None
        out.append((z, prev, sv))
    return out


def tilt_plan(x, y, cfg, height, diameter, z_pref, z_app, open_servo, kin, limits, z_floor=0.0, place_check=None):
    """place_check(pitch, grasp_z) → bool (12-01): 놓을 색종이에서도 같은 기울기로 내려갈 수 있는 기울기만.
    그런 기울기가 없으면 조건 없이 다시 고름 (놓을 때 기울기가 조금 바뀜)"""
    if place_check is not None:
        r_ = _tilt_plan(x, y, cfg, height, diameter, z_pref, z_app, open_servo, kin, limits, z_floor, place_check)
        if r_:
            r_['place_ok'] = True
            return r_
    r_ = _tilt_plan(x, y, cfg, height, diameter, z_pref, z_app, open_servo, kin, limits, z_floor, None)
    if r_ and place_check is not None:
        r_['place_ok'] = False
    return r_


def _tilt_plan(x, y, cfg, height, diameter, z_pref, z_app, open_servo, kin, limits, z_floor=0.0, place_check=None):
    """선 병(야쿠르트) 비스듬히 잡기 계획: 손끝은 병 중심 위 수직선(x, y 고정)으로 내려가고 그리퍼 기울기만 서서히 바뀜.
    마지막(집는 높이) 기울기 후보마다 '접근 높이 → 집는 높이' 전 구간을 미리 풀어 보고,
    ① 모든 지점에서 IK 가 풀리고 ② 손바닥(손끝에서 손가락 길이만큼 뒤, 접근 방향에 수직인 면)이 병 꼭대기·옆에 닿지 않는 것 중
    ③ 관절 여유(범위 끝까지 °)가 가장 큰 기울기. 집는 높이는 z_pref(몸통)에서 0.5cm 씩 위로 (병 꼭대기 - 1cm 까지).
    반환 {'pitch', 'grasp_z', 'margin', ...} 또는 None"""
    tg = cfg.get('tilt_grasp') or {}
    gr = cfg.get('grasp_rules') or {}
    L = float(gr['finger_len_cm']) if gr.get('finger_len_cm') is not None else finger_len_cm(cfg, open_servo)
    R = float(diameter) / 2.0
    r = math.hypot(x, y)
    half, clear = float(tg.get('palm_half_cm', 2.2)), float(tg.get('palm_clear_cm', 0.4))
    pmin, pmax = float(tg.get('pitch_min', -90)), float(tg.get('pitch_max', -35))
    step = float(tg.get('z_step_cm', 0.5))
    best = None
    zs, z = [], max(float(z_pref), float(z_floor))
    while z <= float(height) - 1.0 + 1e-6:
        zs.append(round(z, 2))
        z += step
    if not zs:
        zs = [round(max(float(z_pref), float(z_floor)), 2)]
    for zg in zs:
        cands = []
        p = pmin
        while p <= pmax + 1e-6:
            if ik(x, y, zg, kin, p, limits) is not None:
                path = descent_pitches(x, y, max(float(z_app), zg + 1.0), zg, p, kin, limits)
                if path and abs(path[-1][1] - p) < 1e-6:
                    hit = any(_palm_hits(r, z_, p_, L, half, r, R, float(height), clear) for z_, p_, _ in path)
                    if not hit and (place_check is None or place_check(p, zg)):
                        cands.append((min(joint_margin(sv, limits) for _, _, sv in path), p))
            p += 2.5
        if cands:
            m, p = max(cands)
            plan = {'pitch': round(p, 1), 'grasp_z': zg, 'margin': round(m, 1), 'finger_len': round(L, 2), 'n_ok': len(cands)}
            if m >= float(tg.get('min_margin_deg', 5.0)):
                return plan                             # 몸통에 가장 가까운 높이 중 관절 여유가 충분한 첫 높이
            if best is None or plan['margin'] > best['margin']:
                best = plan
    return best                                         # 여유가 충분한 높이가 없으면 여유가 가장 큰 것


# ----------------------------------------------------------------------------- 누운 병 → 공중에서 세워 놓기 (2차: 그리퍼를 비스듬히 + 손목 회전)
# 5축 팔: 그리퍼 접근 방향 a 는 항상 베이스를 지나는 세로 평면 안(기울기 p), 손목은 a 축으로만 돈다.
# 병 축 e 는 손가락이 닫히는 방향 c 에 수직 (지름을 쥠). 집을 때 그리퍼를 비스듬히(p_g ≈ -35~-50) 해서
# 병 밑면 쪽 끝과 a 사이 각 α 를 작게 만들면, 손목을 돌려(손가락 접선 방향) 놓을 때 기울기 p_f = α - 90 에서 병이 똑바로 선다.
# (예전 결론 '27cm 이상만'은 위에서 수직으로 쥔 경우(α = 90 → p_f = 0)만 따진 것 — 비스듬히 쥐면 23cm 호 안에서도 가능)
def _approach(yaw_deg, pitch_deg):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    return np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])


def _rotate(v, axis, ang_deg):
    k = axis / np.linalg.norm(axis)
    t = math.radians(ang_deg)
    return v * math.cos(t) + np.cross(k, v) * math.sin(t) + k * np.dot(k, v) * (1 - math.cos(t))


def grip_frame(yaw_deg, pitch_deg, wrist_servo, kin):
    """그리퍼 방향 (a 접근, c 손가락 닫힘, n = a×c). 손목 서보 s → 회전각 θ = (s - 90 - offset) / (sign·scale):
    wrist_angle 과 같은 약속 (θ = 0 이면 손가락이 접선 방향으로 닫힘, θ>0 = 위에서 볼 때 반시계)"""
    a = _approach(yaw_deg, pitch_deg)
    t = np.array([-math.sin(math.radians(yaw_deg)), math.cos(math.radians(yaw_deg)), 0.0])
    th = (float(wrist_servo) - 90.0 - kin.get('wrist_rot_offset', 0)) / (kin.get('wrist_rot_sign', 1) * float(kin.get('wrist_rot_scale', 1.0)))
    c = _rotate(t, -a, th)
    return a, c, np.cross(a, c)


def upright2_plan(bx, by, base_deg, zx, zy, cfg, kin, limits, L=7.5, R=1.9, z_floor=2.0, tilt_tol=8.0):
    """누운 병 (중심 bx,by · 밑면 쪽 끝 방향 base_deg) 을 집어 공중에서 세우고 색종이 (zx,zy) 에 똑바로 내려놓는 계획.
    반환 dict(p_g, s_g, gx, gy, z_g, p_f, s_f, z_f, z_air, tilt, margin) 또는 None"""
    up = cfg.get('upright_place') or {}
    clear = float(up.get('bottom_clear_cm', 1.5))
    lim5 = limits[4]
    e = np.array([math.cos(math.radians(base_deg)), math.sin(math.radians(base_deg)), 0.0])
    Lf = finger_len_cm(cfg, 100)                     # 쥔 상태 손가락 길이 (URDF 표, 지름 3.8cm 근처)
    best = None
    yaw_z = math.degrees(math.atan2(zy, zx))
    rz = math.hypot(zx, zy)
    # 놓는 자세 손 좌표계는 (p_f, 손목) 에만 달림 → 미리 한 번만 계산 (예전: 쥐는 후보마다 다시 계산해 중간 자리 탐색이 3~4초)
    fin = []
    for pf10 in range(-300, -905, -25):
        p_f = pf10 / 10.0
        for th in (0.0, 180.0, -180.0):
            s_f = 90.0 + kin.get('wrist_rot_sign', 1) * float(kin.get('wrist_rot_scale', 1.0)) * th + kin.get('wrist_rot_offset', 0)
            if lim5[0] <= s_f <= lim5[1]:
                fin.append((p_f, s_f) + tuple(grip_frame(yaw_z, p_f, s_f, kin)))
    _ikc = {}

    def _ik_f(z_, p_):
        k_ = (round(z_, 2), p_)
        if k_ not in _ikc:
            _ikc[k_] = ik(zx, zy, z_, kin, p_, limits)
        return _ikc[k_]
    for g in (0.0, 0.75, 1.5):                      # 병 중심에서 목 쪽으로 g cm 옮겨 쥠 (밑면이 더 많이 매달림 → 손끝을 높게)
        gx, gy = bx - e[0] * g, by - e[1] * g
        yaw_g = math.degrees(math.atan2(gy, gx))
        z_g = max(R, z_floor)
        hang = L / 2 + g
        for pg10 in range(-300, -905, -25):
            p_g = pg10 / 10.0
            sv_g = ik(gx, gy, z_g, kin, p_g, limits)
            if sv_g is None or ik(gx, gy, z_g + 3.0, kin, p_g, limits) is None:
                continue
            a_g = _approach(yaw_g, p_g)
            cg = np.cross(a_g, e)
            if np.linalg.norm(cg) < 0.3:
                continue
            # 손가락이 병 지름 방향(c ⟂ e)으로 닫히는 손목 서보: θ 와 θ+180 (손가락은 대칭) — 서보 범위 안의 것만
            t_ = np.array([-math.sin(math.radians(yaw_g)), math.cos(math.radians(yaw_g)), 0.0])
            tgt = cg / np.linalg.norm(cg)
            th0 = math.degrees(math.atan2(float(np.dot(np.cross(t_, tgt), -a_g)), float(np.dot(t_, tgt))))
            sg_list = []
            for th in (th0 + k_ * 180.0 for k_ in (-2, -1, 0, 1, 2)):
                sv5 = 90.0 + kin.get('wrist_rot_sign', 1) * float(kin.get('wrist_rot_scale', 1.0)) * th + kin.get('wrist_rot_offset', 0)
                if lim5[0] <= sv5 <= lim5[1]:
                    sg_list.append(round(sv5, 1))
            for s_g in sg_list:
                a_, c_, n_ = grip_frame(yaw_g, p_g, s_g, kin)
                if z_g - 0.7 * abs(n_[2]) < 0.3:        # 손가락 아래 모서리(폭 1.4cm)가 테이블에 닿음
                    continue
                ea, en = float(np.dot(e, a_)), float(np.dot(e, n_))
                # 병이 서려면 놓을 때 손가락이 접선 방향(θ = 0, ±180)으로 닫혀야 함 → 손목 후보 3개 (fin 에 미리 계산)
                for p_f, s_f, af, cf, nf in fin:
                    ef = ea * af + en * nf
                    if -ef[2] < math.cos(math.radians(tilt_tol)):
                        continue
                    z_f = clear + hang * (-ef[2])
                    z_air = z_f + 6.0                    # 공중 이동 높이 (기울기는 자유 — 내려가기 시작점 z_f+3 부터 p_f 로 고정)
                    svs = [_ik_f(z_, p_f) for z_ in (z_f, z_f + 3.0)]
                    if any(v is None for v in svs) or ik_auto(zx, zy, z_air, kin, limits)[0] is None:
                        continue
                    top = z_f - hang * (-ef[2]) + L
                    if _palm_hits(rz, z_f, p_f, Lf, 2.2, rz, R, top, 0.3):
                        continue
                    m = min(joint_margin(sv_g, limits), *(joint_margin(v, limits) for v in svs),
                            s_g - lim5[0], lim5[1] - s_g, s_f - lim5[0], lim5[1] - s_f)
                    tilt = math.degrees(math.acos(min(1.0, -ef[2])))
                    sc = m - 2.0 * tilt
                    if best is None or sc > best['score']:
                        best = {'p_g': p_g, 's_g': s_g, 'gx': round(float(gx), 2), 'gy': round(float(gy), 2), 'z_g': round(z_g, 2),
                                'p_f': p_f, 's_f': round(s_f, 1), 'z_f': round(float(z_f), 2), 'z_air': round(float(z_air), 2),
                                'tilt': round(tilt, 1), 'margin': round(m, 1), 'g': g, 'score': sc}
    return best


def upright_feasible(x, y, cfg, kin, limits, hang_cm, max_tilt=20.0):
    """누운 병을 세워서 놓을 수 있나: 놓는 자리 (x, y) 에서 그리퍼 기울기 ≥ -max_tilt (거의 수평) 로
    손끝 높이 = 병이 손끝 아래로 매달린 길이 + 바닥 여유 에 닿는지. 반환 (pitch, z) 또는 (None, None)"""
    z = float(hang_cm) + float((cfg.get('upright_place') or {}).get('bottom_clear_cm', 1.0))
    for p in sorted([q / 2 for q in range(int(-2 * max_tilt), 21, 5)], key=abs):
        if ik(x, y, z, kin, p, limits) is not None and ik(x, y, z + 3.0, kin, p, limits) is not None:
            return p, z
    return None, None


def reach_z(x, y, z_want, z_min, kin, limits):
    """z_want 에서 안 닿으면 z_min 까지 1cm 씩 낮춰서 닿는 높이 (없으면 None)"""
    z = z_want
    while z >= z_min - 1e-6:
        if ik_auto(x, y, z, kin, limits)[0] is not None:
            return z
        z -= 1.0
    return None


def fk(servos, kin):
    d1, a2, a3, a4 = kin['d1'], kin['a2'], kin['a3'], kin['a4']
    s, off = kin['sign'], kin['offset']
    dl = [(servos[i] - 90.0 - off[i]) / s[i] for i in range(4)]
    yaw = math.radians(dl[0] / float(kin.get('yaw_scale', 1.0) or 1.0))
    t2 = math.radians(dl[1] + 90.0)
    t3 = math.radians(dl[2])
    t4 = math.radians(dl[3])
    r = a2 * math.cos(t2) + a3 * math.cos(t2 + t3) + a4 * math.cos(t2 + t3 + t4)
    z = d1 + a2 * math.sin(t2) + a3 * math.sin(t2 + t3) + a4 * math.sin(t2 + t3 + t4)
    return r * math.cos(yaw), r * math.sin(yaw), z, math.degrees(t2 + t3 + t4)


IKCORR_FILE = P('ik_corr.json')


def ikcorr_points():
    return load_json(IKCORR_FILE, [])


def ikcorr_apply(x, y):
    """목표 (x,y) → 오차를 빼서 보낼 (x,y). 보정점들의 거리 역제곱 가중 평균 오차 사용
    (오차 5cm 넘는 이상한 보정점은 무시)"""
    bx, by = _ikbias()
    if bx or by:
        x2, y2, ex_, ey_ = _ikcorr_raw(x, y)
        return x2 + bx, y2 + by, ex_ - bx, ey_ - by
    return _ikcorr_raw(x, y)


CFG_REF = None          # 12-01 5차: app 이 설정 객체를 넣어 둠 (보정표 전체 이동 ikcorr_bias 를 읽으려고)


def _ikbias():
    try:
        b = (CFG_REF.get('ikcorr_bias') if CFG_REF is not None else None) or [0.0, 0.0]
        return float(b[0]), float(b[1])
    except (TypeError, ValueError, IndexError, AttributeError):
        return 0.0, 0.0


def _ikcorr_raw(x, y):
    pts = [p for p in ikcorr_points() if math.hypot(p['ex'], p['ey']) <= 5.0]
    if not pts:
        return x, y, 0.0, 0.0
    ws, ex, ey = 0.0, 0.0, 0.0
    for p in pts:
        d2 = (p['x'] - x) ** 2 + (p['y'] - y) ** 2
        if d2 < 1e-6:
            return x - p['ex'], y - p['ey'], p['ex'], p['ey']
        w = 1.0 / d2
        ws += w
        ex += w * p['ex']
        ey += w * p['ey']
    ex, ey = ex / ws, ey / ws
    return x - ex, y - ey, ex, ey


def wrist_angle(yaw_deg, obj_axis_deg, kin, round_obj, pitch=None):
    """짧은 폭을 가로질러 잡도록 손목 회전(5번) 각도.
    pitch(집는 높이에서 그리퍼 기울기, -90 = 수직)를 주면 기울기 보정: 그리퍼가 기울어 있으면 손목을 θ 돌려도
    테이블 위에서 보이는 손가락 방향은 φ = atan(tanθ·|sin pitch|) 만큼만 돌아가요 → 원하는 φ 가 되도록 θ 를 더 크게"""
    if round_obj or obj_axis_deg is None:
        return 90.0 + kin.get('wrist_rot_offset', 0)
    rel = _norm180(obj_axis_deg - yaw_deg)
    if rel > 90:
        rel -= 180
    if rel < -90:
        rel += 180
    if pitch is not None and kin.get('wrist_pitch_comp', True):
        sp = max(0.2, abs(math.sin(math.radians(float(pitch)))))
        r_ = math.radians(rel)
        rel = math.degrees(math.atan2(math.sin(r_), math.cos(r_) * sp))
    return 90.0 + kin.get('wrist_rot_sign', 1) * float(kin.get('wrist_rot_scale', 1.0)) * rel + kin.get('wrist_rot_offset', 0)


# ----------------------------------------------------------------------------- 집기 후보 (실패하면 다른 방식으로, 잘 되는 방식을 자동 선택)
VARIANT_FILE = P('grasp_variants.json')
# 후보 정의: wrist_add(손목 추가 회전°), along/perp(물체 기준 cm, 'edge±' = 짧은 끝 근처), dz(집는 높이 cm), press(누르기 cm), knot(손목 카메라로 주름 많은 곳)
VARIANTS = {
    'base':    {'label': '기본'},
    'rot90':   {'label': '손목 90° 돌림', 'wrist_add': 90},
    'along+':  {'label': '긴 축 +1cm', 'along': 1.0},
    'along-':  {'label': '긴 축 -1cm', 'along': -1.0},
    'low':     {'label': '0.5cm 더 낮게', 'dz': -0.5},
    'press':   {'label': '눌러 쥐기', 'press': 0.8},
    'knot':    {'label': '주름·매듭 쪽', 'knot': True, 'press': 0.5},
    'edge+':   {'label': '한쪽 끝 가장자리', 'along': 'edge+', 'dz': -9},
    'edge-':   {'label': '반대쪽 끝 가장자리', 'along': 'edge-', 'dz': -9},
}
KIND_VARIANTS = {          # 물체 종류별 후보 (앞에 있을수록 처음에 우선)
    'round': ['base', 'low', 'rot90'],
    'long':  ['base', 'rot90', 'along+', 'along-'],
    'soft':  ['press', 'knot', 'rot90', 'base'],
    'flat':  ['edge+', 'edge-', 'press', 'rot90'],
}


def object_kind(name, cc):
    k = cc.get('kind')
    if k in KIND_VARIANTS:
        return k
    n = name.lower()
    if 'snack' in n or 'wrapper' in n:
        return 'flat'
    if 'vinyl' in n or 'bag' in n or 'paper_ball' in n or 'ball' in n:
        return 'soft'
    return 'round' if cc.get('round', True) else 'long'


def variant_stats():
    return load_json(VARIANT_FILE, {})


def variant_update(cls, vid, ok):
    d = variant_stats()
    a = d.setdefault(cls, {}).setdefault(vid, [0, 0])
    a[0 if ok else 1] += 1
    save_json(VARIANT_FILE, d)


def choose_variant(cls, cc, exclude=(), rng=None):
    """Thompson sampling: 후보마다 Beta(성공+1, 실패+1) 에서 뽑아 가장 큰 후보. 처음 순서 후보에 약한 가산점"""
    import random
    rng = rng or random
    cand = [v for v in cc.get('variants') or KIND_VARIANTS[object_kind(cls, cc)] if v in VARIANTS and v not in exclude]
    if not cand:
        return None
    st = variant_stats().get(cls, {})
    best, bv = None, -1
    for i, v in enumerate(cand):
        s, f = st.get(v, [0, 0])
        val = rng.betavariate(s + 1 + (1.0 if i == 0 else 0), f + 1) + (0.05 if i == 0 else 0)
        if val > bv:
            best, bv = v, val
    return best


# ----------------------------------------------------------------------------- ArUco 마커 (자동 위치 보정)
def aruco_detect(img, marker_id=0):
    """마커 중심(px)·한 변 길이(px)·네 꼭짓점. 없으면 None"""
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    def _tuned():
        # 11-30: 작고 비스듬한 마커용 (시뮬: 35px·72° 6/20 → 16/20, 28px·68° 4/20 → 9/20)
        p = cv2.aruco.DetectorParameters()
        for k_, v_ in (('adaptiveThreshWinSizeMin', 3), ('adaptiveThreshWinSizeMax', 53), ('adaptiveThreshWinSizeStep', 4),
                       ('minMarkerPerimeterRate', 0.01), ('polygonalApproxAccuracyRate', 0.06),
                       ('perspectiveRemovePixelPerCell', 8), ('perspectiveRemoveIgnoredMarginPerCell', 0.2),
                       ('errorCorrectionRate', 0.8), ('minCornerDistanceRate', 0.02), ('minDistanceToBorder', 1)):
            try:
                setattr(p, k_, v_)
            except Exception:
                pass
        return p
    tries = [(gray, None), (gray, 'tuned')]
    try:
        tries.append((cv2.createCLAHE(2.0, (8, 8)).apply(gray), 'tuned'))      # 어둡거나 반사된 마커
    except Exception:
        pass
    for g, mode in tries:
        if hasattr(cv2.aruco, 'ArucoDetector'):
            params = _tuned() if mode else cv2.aruco.DetectorParameters()
            corners, ids, _ = cv2.aruco.ArucoDetector(dic, params).detectMarkers(g)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(g, dic)
        if ids is None:
            continue
        for c, i in zip(corners, ids.flatten()):
            if int(i) == int(marker_id):
                p = c.reshape(4, 2)
                side = float(np.mean([np.linalg.norm(p[k] - p[(k + 1) % 4]) for k in range(4)]))
                return {'u': float(p[:, 0].mean()), 'v': float(p[:, 1].mean()), 'side_px': side, 'corners': p.tolist(),
                        'mode': mode or 'default'}
    return None


def aruco_detect_all(img, ids=None):
    """12-07 화면의 ArUco 마커를 모두 (ids 가 주어지면 그 번호만). [{id, u, v, side_px, corners, mode}]
    기본 → 작은·비스듬한 마커용 → 어둡거나 반사(CLAHE) 순서로 찾아 번호마다 처음 찾은 것"""
    if img is None:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    def _tuned():
        p = cv2.aruco.DetectorParameters()
        for k_, v_ in (('adaptiveThreshWinSizeMin', 3), ('adaptiveThreshWinSizeMax', 53), ('adaptiveThreshWinSizeStep', 4),
                       ('minMarkerPerimeterRate', 0.01), ('polygonalApproxAccuracyRate', 0.06),
                       ('perspectiveRemovePixelPerCell', 8), ('perspectiveRemoveIgnoredMarginPerCell', 0.2),
                       ('errorCorrectionRate', 0.8), ('minCornerDistanceRate', 0.02), ('minDistanceToBorder', 1)):
            try:
                setattr(p, k_, v_)
            except Exception:
                pass
        return p
    tries = [(gray, None), (gray, 'tuned')]
    try:
        tries.append((cv2.createCLAHE(2.0, (8, 8)).apply(gray), 'tuned'))
    except Exception:
        pass
    out = {}
    want = None if ids is None else {int(i) for i in ids}
    for g, mode in tries:
        if hasattr(cv2.aruco, 'ArucoDetector'):
            params = _tuned() if mode else cv2.aruco.DetectorParameters()
            corners, idl, _ = cv2.aruco.ArucoDetector(dic, params).detectMarkers(g)
        else:
            corners, idl, _ = cv2.aruco.detectMarkers(g, dic)
        if idl is None:
            continue
        for cc_, i in zip(corners, idl.flatten()):
            i = int(i)
            if (want is not None and i not in want) or i in out:
                continue
            p = cc_.reshape(4, 2)
            side = float(np.mean([np.linalg.norm(p[k] - p[(k + 1) % 4]) for k in range(4)]))
            out[i] = {'id': i, 'u': float(p[:, 0].mean()), 'v': float(p[:, 1].mean()), 'side_px': side, 'corners': p.tolist(),
                      'mode': mode or 'default'}
        if want is not None and want <= set(out):
            break
    return list(out.values())


CAP_FACES = ('top', 'front', 'back', 'left', 'right')


def cap_ids(ac):
    """마커 상자(캡) 면 → 번호. top = aruco.id, 옆면 4개 = aruco.cap.ids"""
    cp = ac.get('cap') or {}
    ids = {'top': int(ac.get('id', 0))}
    for f, v in (cp.get('ids') or {}).items():
        if f in CAP_FACES:
            ids[f] = int(v)
    return ids


def face_frame(servos, kin, dz, off, face, cap_cm):
    """12-07 마커 상자(그리퍼 위 정육면체 캡) 한 면의 중심(3D)·바깥 방향(법선)·면 위 두 축.
    top 면 중심 = 지금까지의 마커 위치 (손끝에서 손목 쪽으로 dz, 부착 어긋남 off). 상자 중심 = top 에서 손끝 쪽으로 cap/2.
    front = 그리퍼 '앞'(n, 로봇에서 먼 쪽), back = 반대, left/right = s(왼쪽)/반대"""
    x, y, z, p = fk(servos, kin)
    yaw = math.atan2(y, x) if (x or y) else 0.0
    d, n, s = (np.array(v_) for v_ in marker_axes(yaw, p))
    a, b = (float(off[0]), float(off[1])) if off else (0.0, 0.0)
    top = np.array([x, y, z]) - dz * d + a * n + b * s
    h = cap_cm / 2.0
    nrm = {'top': -d, 'front': n, 'back': -n, 'left': s, 'right': -s}[face]
    ctr = top if face == 'top' else (top + h * d) + h * nrm
    e1 = n if face in ('top', 'left', 'right') else s
    e2 = np.cross(e1, nrm)          # 그림 좌표(오른쪽 e1, 아래 e2)가 바깥에서 볼 때 뒤집히지 않게 (e1 × e2 = −법선)
    return ctr, nrm, e1, e2


def cap_point(servos, kin, dz, off, face, cap_cm):
    return tuple(float(v) for v in face_frame(servos, kin, dz, off, face, cap_cm)[0])


def render_cap(img, to_px, cam_xy, Hc, servos, kin, dz, off, ac):
    """시뮬·검증용: 위 카메라 화면에 마커 상자(꺼져 있으면 마커 한 장)를 원근 그대로 그림. to_px(x, y) = 테이블 → 화면 px.
    카메라를 향한 면만, 먼 면부터"""
    cp = ac.get('cap') or {}
    on = bool(cp.get('enabled'))
    face_cm = float(cp.get('face_mm', 44)) / 10.0 if on else float(ac.get('flat_face_mm', 50)) / 10.0
    mk_cm = float(cp.get('marker_mm', 34)) / 10.0 if on else float(ac.get('flat_marker_mm', 40)) / 10.0
    ids = cap_ids(ac) if on else {'top': int(ac.get('id', 0))}
    camP = np.array([cam_xy[0], cam_xy[1], Hc])
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    todo = []
    for f in ids:
        ctr, nrm, e1, e2 = face_frame(servos, kin, dz, off, f, face_cm)
        if float(nrm @ (camP - ctr)) <= 0:
            continue
        todo.append((float(np.linalg.norm(camP - ctr)), f, ctr, e1, e2))
    todo.sort(key=lambda t: -t[0])
    H_, W_ = img.shape[:2]

    def P2(pt):
        if pt[2] >= Hc - 0.5:
            return None
        g = np.asarray(cam_xy, float) + (pt[:2] - np.asarray(cam_xy, float)) * Hc / (Hc - pt[2])
        return to_px(float(g[0]), float(g[1]))
    S = 120
    for _, f, ctr, e1, e2 in todo:
        for half, kind in ((face_cm / 2, 'white'), (mk_cm / 2, 'marker')):
            q2 = [P2(ctr + sa * half * e1 + sb * half * e2) for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            if any(q is None for q in q2):
                break
            q2 = np.float32(q2)
            if kind == 'white':
                cv2.fillConvexPoly(img, np.round(q2).astype(np.int32), (235, 235, 235))
            else:
                m = cv2.aruco.generateImageMarker(dic, ids[f], S)
                M = cv2.getPerspectiveTransform(np.float32([[0, 0], [S, 0], [S, S], [0, S]]), q2)
                w = cv2.warpPerspective(m, M, (W_, H_), flags=cv2.INTER_AREA, borderValue=255)
                mask = cv2.warpPerspective(np.full((S, S), 255, np.uint8), M, (W_, H_))
                img[mask > 128] = cv2.cvtColor(w, cv2.COLOR_GRAY2BGR)[mask > 128]
    return img


def make_cap_sheet(path, ids, face_mm=44, marker_mm=34, dpi=300):
    """12-07 마커 상자(캡) 전개도 (A4, 실제 크기): 가운데 TOP, 위 FRONT · 아래 BACK · 왼쪽 LEFT · 오른쪽 RIGHT + 풀칠 날개.
    접으면 밑면 없는 상자 → 그리퍼 등(손목 쪽 평평한 곳)에 TOP 이 위, FRONT 가 그리퍼 앞(로봇에서 먼 쪽)으로 오게 붙임"""
    from PIL import Image, ImageDraw
    W, H = int(210 / 25.4 * dpi), int(297 / 25.4 * dpi)
    mm = lambda v: int(round(v / 25.4 * dpi))
    page = Image.new('RGB', (W, H), 'white')
    dr = ImageDraw.Draw(page)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    F, M = mm(face_mm), mm(marker_mm)
    cx, cy = W // 2, mm(105)
    pos = {'top': (0, 0), 'front': (0, -1), 'back': (0, 1), 'left': (-1, 0), 'right': (1, 0)}
    for f, (gx, gy) in pos.items():
        x0, y0 = cx + gx * F - F // 2, cy + gy * F - F // 2
        dr.rectangle([x0, y0, x0 + F, y0 + F], outline=(150, 150, 150), width=2)
        mk = cv2.aruco.generateImageMarker(dic, int(ids[f]), M)
        page.paste(Image.fromarray(mk).convert('RGB'), (x0 + (F - M) // 2, y0 + (F - M) // 2))
        lab = f"{f.upper()} ID {ids[f]}"
        dr.text((x0 + mm(1.2), y0 + mm(0.6)), lab, fill=(110, 110, 110))
    tab = mm(9)
    for f in ('front', 'back'):
        gx, gy = pos[f]
        x0, y0 = cx + gx * F - F // 2, cy + gy * F - F // 2
        dr.polygon([(x0 - tab, y0 + mm(3)), (x0, y0), (x0, y0 + F), (x0 - tab, y0 + F - mm(3))], outline=(150, 150, 150))
        dr.polygon([(x0 + F, y0), (x0 + F + tab, y0 + mm(3)), (x0 + F + tab, y0 + F - mm(3)), (x0 + F, y0 + F)], outline=(150, 150, 150))
        dr.text((x0 - tab + mm(1), y0 + F // 2), 'glue', fill=(150, 150, 150))
        dr.text((x0 + F + mm(1), y0 + F // 2), 'glue', fill=(150, 150, 150))
    y = cy + F + F // 2 + mm(16)
    dr.text((mm(15), y), f'MARKER CAP  face {face_mm} mm / marker {marker_mm} mm  -  print at 100% (actual size). Check the 50 mm bar:', fill='black')
    dr.rectangle([mm(15), y + mm(6), mm(65), y + mm(8)], fill='black')
    dr.text((mm(67), y + mm(5)), '50 mm', fill='black')
    lines = ['1) Cut along the outer grey lines (keep the white border around every marker). Thick paper or card is best.',
             '2) Fold FRONT, BACK, LEFT, RIGHT down along the edges of TOP, glue the tabs inside -> box with open bottom.',
             '3) Every face must be flat: glue card inside if it bends. Matte paper (no shine).',
             '4) Mount on the flat back of the gripper (wrist side): TOP up when the gripper points down,',
             '   FRONT toward the gripper tip side (away from the robot base), box centered on the gripper axis.',
             '5) Measure dz = gripper tip (grasp point) -> TOP face center, along the gripper (cm).',
             '6) Dashboard > Calibration: turn marker cap ON, enter face size and dz, then "mount offset" and the grid.']
    for k_, ln in enumerate(lines):
        dr.text((mm(15), y + mm(14) + k_ * mm(5)), ln, fill='black')
    page.save(path, 'PDF', resolution=dpi)
    return path


def marker_axes(yaw, pitch_deg):
    """그리퍼 축 d, 마커 판 위의 '앞' 방향 n (팔이 이루는 세로면 안, 축에 수직, 아래를 볼 때 로봇에서 멀어지는 쪽), '왼쪽' s"""
    pr = math.radians(pitch_deg)
    d = (math.cos(pr) * math.cos(yaw), math.cos(pr) * math.sin(yaw), math.sin(pr))
    n = (-math.sin(pr) * math.cos(yaw), -math.sin(pr) * math.sin(yaw), math.cos(pr))
    s = (-math.sin(yaw), math.cos(yaw), 0.0)
    return d, n, s


def marker_point(servos, kin, dz, off=None):
    """그리퍼 위 마커의 예상 위치 (그리퍼 끝에서 손목 쪽으로 dz cm).
    off = [앞, 왼쪽] cm: 마커 중심이 그리퍼 축에서 벗어난 정도 (12-01 '마커 어긋남 재기'로 측정). 없으면 축 위로 가정"""
    x, y, z, p = fk(servos, kin)
    yaw = math.atan2(y, x) if (x or y) else 0.0
    d, n, s = marker_axes(yaw, p)
    a, b = (float(off[0]), float(off[1])) if off else (0.0, 0.0)
    return tuple(c - dz * d[i] + a * n[i] + b * s[i] for i, c in enumerate((x, y, z)))


def mount_solve(tip_xy, marker_xy, servos, kin, dz):
    """손끝이 실제로 tip_xy 에 있을 때 잰 마커 위치 marker_xy → 마커 어긋남 [앞, 왼쪽] cm.
    팔 오차는 안 섞임 (손끝 실제 위치를 표적으로 직접 맞췄으니까). 기울기 오차는 '앞' 값에 같이 들어가는데,
    마커로 바로잡기도 같은 기울기 근처에서 쓰니 오히려 그만큼 같이 맞춰짐"""
    x, y, z, p = fk(servos, kin)
    yaw = math.atan2(y, x) if (x or y) else 0.0
    d, n, s = marker_axes(yaw, p)
    bx, by = tip_xy[0] - dz * d[0], tip_xy[1] - dz * d[1]           # 축 위에 붙였다면 마커가 보였을 위치
    rx, ry = marker_xy[0] - bx, marker_xy[1] - by
    nh = math.hypot(n[0], n[1])
    a = (rx * n[0] + ry * n[1]) / (nh * nh) if nh > 1e-3 else 0.0
    b = rx * s[0] + ry * s[1]
    return a, b, p


FIT_PARAMS = ['a2', 'a3', 'a4', 'off1', 'off2', 'off3', 'off4']


def _kin_with(kin, names, vals):
    k = json.loads(json.dumps(kin))
    for n, v in zip(names, vals):
        if n.startswith('off'):
            k['offset'][int(n[3]) - 1] = float(v)
        else:
            k[n] = float(v)
    return k


def fit_kinematics(samples, kin, dz, names=FIT_PARAMS, iters=60, reg=0.02, off=None):
    """측정한 마커 위치(테이블 x, y)에 맞도록 팔 치수·offset 을 최소제곱으로 다시 맞춤 (Levenberg-Marquardt).
    위 카메라는 높이를 못 재므로 x, y 만 맞추고, d1 은 테이블 높이 측정으로 따로 맞춤.
    reg: 처음 값에서 너무 멀어지지 않게 하는 약한 제약 (측정이 적을 때 엉뚱한 값 방지)"""
    x0 = np.array([kin['offset'][int(n[3]) - 1] if n.startswith('off') else kin[n] for n in names], float)
    scale = np.array([1.0 if n.startswith('off') else 0.5 for n in names])

    def res(x):
        k = _kin_with(kin, names, x)
        r = []
        for sp in samples:
            mx, my, _ = marker_point(sp['servos'], k, dz, off)
            r += [mx - sp['mx'], my - sp['my']]
        return np.array(r + list(reg * (x - x0) / scale))

    def rms(x):
        r = res(x)[:2 * len(samples)]
        return float(np.sqrt(np.mean(r.reshape(-1, 2) ** 2) * 2))

    x, lam = x0.copy(), 1e-2
    r = res(x)
    for _ in range(iters):
        J = np.zeros((len(r), len(x)))
        for j in range(len(x)):
            e = np.zeros(len(x)); e[j] = 1e-4 * max(1.0, abs(x[j]))
            J[:, j] = (res(x + e) - r) / e[j]
        A = J.T @ J
        g = J.T @ r
        step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
        xn = x + step
        xn = np.clip(xn, x0 - np.where(scale == 1.0, 10.0, 3.0), x0 + np.where(scale == 1.0, 10.0, 3.0))
        rn = res(xn)
        if rn @ rn < r @ r:
            x, r, lam = xn, rn, lam * 0.4
            if np.linalg.norm(step) < 1e-5:
                break
        else:
            lam *= 4
    return {'before_rms': round(rms(x0), 2), 'after_rms': round(rms(x), 2),
            'params': {n: round(float(v), 2) for n, v in zip(names, x)},
            'start': {n: round(float(v), 2) for n, v in zip(names, x0)},
            'kin': _kin_with(kin, names, x)}


def make_marker_sheet(path, marker_id=0, sizes_mm=(50, 40, 30), dpi=300):
    """A4 한 장에 같은 마커를 크기별로 (가장자리 흰 여백 포함, 잘라서 그리퍼 위에 붙이기)"""
    # 크기는 계산에 안 씀 (중심만 씀). 클수록 먼 곳에서 기울어져도 잘 보임: 시뮬 21px(30mm)=55°까지, 28px(40mm)=60°, 35px(50mm)=65°+
    from PIL import Image, ImageDraw
    W, H = int(210 / 25.4 * dpi), int(297 / 25.4 * dpi)
    page = Image.new('RGB', (W, H), 'white')
    dr = ImageDraw.Draw(page)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    y = int(25 / 25.4 * dpi)
    for mm in sizes_mm:
        px = int(mm / 25.4 * dpi)
        img = cv2.aruco.generateImageMarker(dic, marker_id, px)
        pad = int(4 / 25.4 * dpi)
        x = (W - px) // 2
        dr.rectangle([x - pad, y - pad, x + px + pad, y + px + pad], outline=(160, 160, 160), width=2)
        page.paste(Image.fromarray(img).convert('RGB'), (x, y))
        dr.text((x + px + pad + 20, y + px // 2), f'ID {marker_id}  {mm} mm', fill='black')
        y += px + pad * 2 + int(18 / 25.4 * dpi)
    page.save(path, 'PDF', resolution=dpi)
    return path


def make_target_sheet(path, marker_id=1, size_mm=40, cross_mm=55, dpi=300):
    """마커 어긋남 재기용 테이블 표적 (A4, 실제 크기): 왼쪽에 ArUco(ID 1), 그 중심에서 오른쪽 cross_mm 에 십자.
    위 카메라가 마커로 십자 위치를 계산하고, 사람은 손끝을 십자 가운데에 맞춤 (마커 위에 그리퍼가 와도 십자는 안 가림)"""
    from PIL import Image, ImageDraw
    W, H = int(210 / 25.4 * dpi), int(297 / 25.4 * dpi)
    mm = lambda v: int(round(v / 25.4 * dpi))
    page = Image.new('RGB', (W, H), 'white')
    dr = ImageDraw.Draw(page)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    px = mm(size_mm)
    cx, cy = mm(55), mm(80)                                  # 마커 중심
    img = cv2.aruco.generateImageMarker(dic, marker_id, px)
    page.paste(Image.fromarray(img).convert('RGB'), (cx - px // 2, cy - px // 2))
    tx = cx + mm(cross_mm)                                   # 십자 중심 (마커 오른쪽, 같은 높이)
    L, w = mm(18), max(2, mm(0.35))
    dr.line([tx - L, cy, tx + L, cy], fill='black', width=w)
    dr.line([tx, cy - L, tx, cy + L], fill='black', width=w)
    for r_ in (mm(2), mm(5)):
        dr.ellipse([tx - r_, cy - r_, tx + r_, cy + r_], outline=(200, 0, 0), width=w)
    # PDF 글자는 영어 (라즈베리파이 기본 글꼴에 한글이 없을 수 있음)
    dr.text((cx - px // 2, cy + px // 2 + mm(4)), f'TARGET  ID {marker_id}  {size_mm} mm  - marker and cross must stay on ONE flat piece', fill='black')
    dr.text((tx - L, cy + L + mm(4)), f'fingertip here ({cross_mm} mm right of marker center)', fill='black')
    dr.text((mm(15), mm(130)), f'Print at 100% (actual size). Check with a ruler: marker side = {size_mm} mm', fill='black')
    page.save(path, 'PDF', resolution=dpi)
    return path


# ----------------------------------------------------------------------------- 카메라 밀림 검사
def image_shift(ref, cur):
    """기준 사진 대비 지금 화면이 몇 px 밀리고 몇 도 돌았는지 (ORB 특징점 + RANSAC, 물체가 바뀌어도 배경 기준)"""
    try:
        orb = cv2.ORB_create(1500)
        k1, d1 = orb.detectAndCompute(ref, None)
        k2, d2 = orb.detectAndCompute(cur, None)
        if d1 is None or d2 is None or len(k1) < 30 or len(k2) < 30:
            return {'px': None, 'msg': '특징점 부족 (화면이 너무 단순하거나 어두움)'}
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
        if len(m) < 20:
            return {'px': None, 'msg': '기준 사진과 비슷한 곳을 못 찾음 (카메라가 크게 움직였을 수 있음)'}
        p1 = np.float32([k1[x.queryIdx].pt for x in m])
        p2 = np.float32([k2[x.trainIdx].pt for x in m])
        M, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if M is None:
            return {'px': None, 'msg': '이동량 계산 실패'}
        h, w = ref.shape[:2]
        c = np.array([w / 2, h / 2, 1.0])
        moved = M @ c - c[:2]
        rot = math.degrees(math.atan2(M[1, 0], M[0, 0]))
        px = float(np.hypot(*moved))
        return {'px': round(px, 1), 'rot': round(rot, 2), 'inliers': int(inl.sum()) if inl is not None else 0,
                'msg': '', 'M': M.tolist()}
    except Exception as e:
        return {'px': None, 'msg': f'검사 오류: {e}'}


# ----------------------------------------------------------------------------- 집는 위치 학습 (성공한 집기에서)
GRASP_FILE = P('grasp_offsets.json')


def object_frame(x, y, axis_table, round_obj):
    """물체 기준 좌표축 (단위벡터 2개)
    - 길쭉한 물체: along = 긴 축 (로봇에서 멀어지는 쪽으로 방향 통일), perp = along 을 왼쪽으로 90°
    - 둥근 물체/축 없음: along = 로봇→물체 방향(앞뒤), perp = 왼쪽(좌우)"""
    rad = math.atan2(y, x)
    if round_obj or axis_table is None:
        a = rad
        kind = 'radial'
    else:
        a = math.radians(axis_table)
        if math.cos(a - rad) < 0:      # 180° 모호성 제거: 로봇에서 멀어지는 방향으로
            a += math.pi
        kind = 'axis'
    ua = (math.cos(a), math.sin(a))
    up = (-math.sin(a), math.cos(a))
    return ua, up, kind


def finger_shift(cfg, cls, x, y, axis_table, round_obj, lying=False):
    """손목 카메라 미세 보정(물체 중심 맞춤) '뒤에' 더하는 이동 (cm, 로봇 좌표).
    classes.<이름>.finger_offset_cm = [앞뒤(로봇→물체 방향), 좌우(왼쪽 +)].
    예: 그리퍼보다 넓은 컵 → 손가락 한쪽이 컵 가운데(안쪽)로, 다른 쪽이 벽 바깥으로 가게 해서 벽을 집음.
    (grasp_offset 은 보정 '전'에 더해져서 보정이 다시 물체 중심으로 끌어당겨요)"""
    fo = (cfg['classes'].get(cls) or {}).get('finger_offset_cm') or [0.0, 0.0]
    try:
        a, p = float(fo[0]), float(fo[1])
    except (TypeError, ValueError, IndexError):
        return 0.0, 0.0
    if (not a and not p) or lying:      # 누운 물체는 모양이 달라서 적용 안 함 (서 있을 때만)
        return 0.0, 0.0
    mx = float(cfg.get('finger_offset_max_cm', 6.0))
    a, p = max(-mx, min(mx, a)), max(-mx, min(mx, p))
    ua, up, _ = object_frame(x, y, axis_table, round_obj)
    return a * ua[0] + p * up[0], a * ua[1] + p * up[1]


def grasp_data():
    return load_json(GRASP_FILE, {})


def grasp_add(cls, x0, y0, xg, yg, axis_table, round_obj, source, ok=True, note=''):
    """집기 성공 위치(xg,yg) - 검출 위치(x0,y0) 를 물체 기준(along, perp)으로 저장"""
    ua, up, kind = object_frame(x0, y0, axis_table, round_obj)
    dx, dy = xg - x0, yg - y0
    s = {'along': round(dx * ua[0] + dy * ua[1], 2), 'perp': round(dx * up[0] + dy * up[1], 2),
         'dx': round(dx, 2), 'dy': round(dy, 2), 'x0': round(x0, 1), 'y0': round(y0, 1),
         'frame': kind, 'source': source, 'ok': bool(ok), 'note': note,
         'when': datetime.now().strftime('%m-%d %H:%M:%S')}
    d = grasp_data()
    d.setdefault(cls, []).append(s)
    d[cls] = d[cls][-60:]
    save_json(GRASP_FILE, d)
    return s


def grasp_summary(cfg):
    """물체별 학습 오프셋 = 성공 샘플의 중앙값 (튀는 값에 강함)"""
    gl = cfg.get('grasp_learn', {})
    out = {}
    for cls, ss in grasp_data().items():
        ok = [s for s in ss if s.get('ok')]
        n = len(ok)
        if n:
            al = np.array([s['along'] for s in ok]); pe = np.array([s['perp'] for s in ok])
            med = (float(np.median(al)), float(np.median(pe)))
            std = (float(al.std()), float(pe.std()))
        else:
            med, std = (0.0, 0.0), (0.0, 0.0)
        rule = cfg['classes'].get(cls, {}).get('grasp_offset', [0.0, 0.0])
        active = gl.get('enabled', True) and n >= gl.get('min_samples', 3)
        out[cls] = {'n': n, 'n_fail': len(ss) - n, 'along': round(med[0], 2), 'perp': round(med[1], 2),
                    'std': [round(std[0], 2), round(std[1], 2)], 'rule': rule, 'active': active,
                    'samples': ss[-15:]}
    for cls, c in cfg['classes'].items():
        if cls not in out and any(c.get('grasp_offset', [0, 0])):
            out[cls] = {'n': 0, 'n_fail': 0, 'along': 0, 'perp': 0, 'std': [0, 0],
                        'rule': c['grasp_offset'], 'active': False, 'samples': []}
    return out


def grasp_target(cfg, cls, x0, y0, axis_table, round_obj):
    """검출 위치 → 실제로 집으러 갈 위치 (규칙 오프셋 + 학습 오프셋)"""
    sm = grasp_summary(cfg).get(cls)
    rule = cfg['classes'].get(cls, {}).get('grasp_offset', [0.0, 0.0])
    la, lp = (sm['along'], sm['perp']) if sm and sm['active'] else (0.0, 0.0)
    mx = cfg.get('grasp_learn', {}).get('max_offset_cm', 4.0)
    a = max(-mx, min(mx, rule[0] + la))
    p = max(-mx, min(mx, rule[1] + lp))
    ua, up, kind = object_frame(x0, y0, axis_table, round_obj)
    x = x0 + a * ua[0] + p * up[0]
    y = y0 + a * ua[1] + p * up[1]
    return x, y, {'along': round(a, 2), 'perp': round(p, 2), 'learned': bool(sm and sm['active']),
                  'frame': kind}


# ----------------------------------------------------------------------------- ACT (집기 구간)
class ActPolicy:
    """B2 노트북에서 만든 policy.onnx + policy_meta.json 실행 (temporal ensemble)"""

    def __init__(self, onnx_path, meta_path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        m = load_json(meta_path, None)
        if m is None:
            raise FileNotFoundError(meta_path)
        self.K, self.H, self.W, self.hz = m['K'], m['H'], m['W'], m['hz']
        self.cams = m.get('cams', ['wrist'])
        self.mean = np.array(m['mean'], np.float32)
        self.std = np.array(m['std'], np.float32)

    def infer(self, frame, cmd):
        img = cv2.resize(frame, (self.W, self.H), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        st = ((np.array(cmd, np.float32) - self.mean) / self.std)[None]
        return self.sess.run(None, {'image': img, 'state': st})[0][0] * self.std + self.mean


def find_act_policy(cls_name):
    for name in (f'act_{cls_name}', 'act_default'):
        o, m = P('models', name + '.onnx'), P('models', name + '_meta.json')
        if os.path.exists(o) and os.path.exists(m):
            return o, m
    return None


ACT_STATS = {}


def run_act(policy, get_frame, arm, act_cfg, stop, log=print, guard=None):
    """ACT 실행. 반환: True = 실제로 보고(추론) 움직임(전송) / False = 정지 / 'invalid' = 영상·추론·전송이 없어 실행했다고 볼 수 없음.
    ACT_STATS: 유효 영상 수, 추론 횟수·오류, 팔 명령 전송 성공·실패, 실제 Hz, 추론 시간, 늦은 스텝 수.
    (예전엔 손목 영상이 한 장도 없어도 스텝 수만 채우면 '정상'으로 끝났음)"""
    K = policy.K
    chunks = []
    cmd = np.array(arm.cmd, np.float32)
    hz = act_cfg.get('hz', policy.hz)
    period = 1.0 / hz
    ens = act_cfg.get('ensemble', True)
    infer_ms, late, steps = [], 0, 0
    n = {'frames_asked': 0, 'frames_valid': 0, 'frames_stale': 0, 'infer': 0, 'infer_err': 0, 'sent': 0, 'send_fail': 0,
         'guard_block': 0, 'acted': 0}
    guard_max = float(act_cfg.get('guard_max_frac', 0.5))
    max_fail = int(act_cfg.get('max_infer_fail', 3))            # 추론이 연속 이만큼 실패하면 중단 → 무효
    min_ok_frac = float(act_cfg.get('min_infer_frac', 0.5))     # 새 화면 중 추론 성공 비율이 이보다 낮으면 무효
    max_age = int(act_cfg.get('pred_max_age', 2 * int(act_cfg['query_every'])))   # 마지막 성공 추론 뒤 이 스텝이 지나면 예측 폐기
    consec_fail, last_ok_t, held = 0, None, 0
    max_send_fail = int(act_cfg.get('max_send_fail', 3))        # 서보 전송이 연속 이만큼 거절되면 중단 → 무효
    min_send_frac = float(act_cfg.get('min_send_frac', 0.5))    # 전송 시도 중 성공 비율이 이보다 낮으면 무효
    consec_send_fail = 0
    seen_keys = set()
    last_err = None
    t_begin = nxt = time.time()
    ACT_STATS.clear()
    ACT_STATS.update(running=True, target_hz=hz, ensemble=ens)
    stopped = False
    try:
        for t in range(int(act_cfg['steps'])):
            if stop.is_set():
                stopped = True
                return False
            if t % int(act_cfg['query_every']) == 0:
                n['frames_asked'] += 1
                got = get_frame()
                # get_frame 이 (화면, 키) 를 주면 키(프레임 번호·픽셀 서명)가 처음 보는 것일 때만 '새 화면'으로 셈
                # → 손목 카메라가 멈춰 같은 사진만 나오면 추론하지 않고, 끝에 무효 판정
                f, key = (got if isinstance(got, tuple) else (got, None))
                if f is not None and key is not None and key in seen_keys:
                    n['frames_stale'] += 1
                    f = None
                if f is not None and getattr(f, 'ndim', 0) == 3 and f.size > 0:
                    if key is not None:
                        seen_keys.add(key)
                    n['frames_valid'] += 1
                    t0_ = time.time()
                    try:
                        p_ = np.asarray(policy.infer(f, cmd), np.float32)
                        if p_.ndim != 2 or p_.shape[1] != 6 or not np.all(np.isfinite(p_)):
                            raise ValueError(f'추론 출력 이상 {p_.shape}')
                        chunks.append((t, p_))
                        n['infer'] += 1
                        consec_fail, last_ok_t = 0, t
                    except Exception as ex:
                        n['infer_err'] += 1
                        consec_fail += 1
                        last_err = str(ex)
                        if consec_fail >= max_fail:     # 계속 실패 → 옛 예측으로 버티지 않고 중단 (규칙 집기로)
                            n['infer_abort'] = True
                            break
                    infer_ms.append((time.time() - t0_) * 1000)
                    chunks = [(t0, p) for t0, p in chunks if t - t0 < K]
            if last_ok_t is not None and t - last_ok_t > max_age:
                chunks = []                         # 새 추론이 끊긴 지 오래 → 오래된 예측 폐기 (팔은 그 자리 유지)
            acts = [p[t - t0] for t0, p in chunks if 0 <= t - t0 < len(p)]
            if not acts:
                held += 1
            if acts:
                if ens:
                    w_ = np.exp(-act_cfg['m'] * np.arange(len(acts)))
                    target = (np.array(acts) * w_[:, None]).sum(0) / w_.sum()
                else:
                    target = np.array(acts[-1])          # 가장 최근 예측만
                new = cmd + np.clip(target - cmd, -act_cfg['max_delta'], act_cfg['max_delta'])
                n['acted'] += 1
                ok_g = True
                if guard is not None:
                    try:
                        ok_g = bool(guard(new.tolist()))
                    except Exception:
                        ok_g = False             # 보호 검사 자체가 실패하면 '막음' (예전엔 통과)
                if not ok_g:
                    new[:5] = cmd[:5]            # 위험한 팔 이동은 손목(5번)까지 막고 그리퍼만 따름
                    n['guard_block'] += 1
                if stop.is_set():
                    # 추론·보호 검사 도중 정지·건너뛰기가 들어옴 → 보내기 직전에 한 번 더 확인 (신호 뒤 전송 0회)
                    stopped = True
                    return False
                try:
                    sent_ok = arm.write6(new.tolist(), int(period * 1500)) is not False
                except Exception as ex:          # I2C 오류 등
                    sent_ok, last_err = False, str(ex)
                if sent_ok:
                    n['sent'] += 1
                    cmd = new
                    consec_send_fail = 0
                else:
                    n['send_fail'] += 1
                    consec_send_fail += 1
                    if consec_send_fail >= max_send_fail:   # 계속 거절 → 팔이 ACT 대로 안 움직임, 정상으로 치지 않음
                        n['send_abort'] = True
                        break
            steps += 1
            nxt += period
            if time.time() > nxt + period * 0.5:
                late += 1
            time.sleep(max(0, nxt - time.time()))
        fresh_need = max(2, int(0.5 * n['frames_asked'] + 0.5)) if n['frames_asked'] >= 2 else 1
        ok_ = (n['infer'] > 0 and n['sent'] > 0 and n['frames_valid'] >= fresh_need
               and n['guard_block'] <= guard_max * max(1, n['acted'])
               and not n.get('infer_abort') and n['infer'] >= min_ok_frac * max(1, n['frames_valid'])
               and not n.get('send_abort') and n['sent'] >= min_send_frac * max(1, n['sent'] + n['send_fail']))
        return True if ok_ else 'invalid'
    finally:
        el = max(1e-3, time.time() - t_begin)
        real = steps / el
        fresh_need = max(2, int(0.5 * n['frames_asked'] + 0.5)) if n['frames_asked'] >= 2 else 1
        guard_bad = n['acted'] > 0 and n['guard_block'] > guard_max * n['acted']
        infer_bad = bool(n.get('infer_abort')) or n['infer'] < min_ok_frac * max(1, n['frames_valid'])
        send_bad = bool(n.get('send_abort')) or n['sent'] < min_send_frac * max(1, n['sent'] + n['send_fail'])
        valid = (n['infer'] > 0 and n['sent'] > 0 and n['frames_valid'] >= fresh_need and not guard_bad and not infer_bad
                 and not send_bad)
        why = None
        if not valid and not stopped:
            why = ('손목 영상이 한 장도 없음' if n['frames_valid'] == 0 and n['frames_stale'] == 0 else
                   f"손목 화면이 멈춤 (새 화면 {n['frames_valid']}장 / 요청 {n['frames_asked']}번, 같은 화면 {n['frames_stale']}번)"
                   if n['frames_valid'] < fresh_need else
                   f'추론 실패 {n["infer_err"]}번 ({last_err})' if n['infer'] == 0 else
                   f'추론 연속 {max_fail}번 실패로 중단 (성공 {n["infer"]}번 · {last_err})' if n.get('infer_abort') else
                   f'추론 성공 {n["infer"]}/{n["frames_valid"]}번뿐 ({last_err})' if infer_bad else
                   '팔 명령 전송 0번 (모터 정지?)' if n['sent'] == 0 else
                   f"팔 명령 전송 연속 {max_send_fail}번 거절로 중단 (성공 {n['sent']}번 · {last_err})" if n.get('send_abort') else
                   f"팔 명령 전송 성공 {n['sent']}/{n['sent'] + n['send_fail']}번뿐 (I2C·모터 확인)" if send_bad else
                   f"보호 장치가 {n['guard_block']}/{n['acted']} 스텝을 막음 (테이블 아래·작업 범위 밖 명령이 대부분)")
        ACT_STATS.update(running=False, steps=steps, real_hz=round(real, 1), late=late, **n, valid=valid, why=why, held=held,
                         infer_ms=round(float(np.mean(infer_ms)), 1) if infer_ms else None,
                         infer_max_ms=round(float(np.max(infer_ms)), 1) if infer_ms else None,
                         hz_ok=real >= 0.8 * hz, ok=valid and real >= 0.8 * hz, when=time.strftime('%H:%M:%S'))


def episode_qa(ep_dir, cfg):
    """시연 하나 자동 검사 (LeRobot 실사용 후기에서 실패 원인이 된 것들)
    - 멈춰 있는 프레임 비율 (많으면 '가만히 있기'를 배움, 목표 <10%, 앞뒤 대기 각 1초 이하)
    - 그리퍼를 끝까지 닫았는지 (안 닫은 시연이 섞이면 '다가가기만 하고 안 집음')
    - 관절 튐 (한 프레임에 20° 이상 = 기록 오류)
    - 관절 측정 실패·프레임 끊김, 시작 물체 위치 기록 여부"""
    path = os.path.join(ep_dir, 'joints.csv')
    meta = load_json(os.path.join(ep_dir, 'meta.json'), {})
    res = {'issues': [], 'level': 'ok'}
    if not os.path.exists(path):
        res.update(level='bad', issues=['joints.csv 없음'])
        return res
    rows = list(csv.DictReader(open(path)))
    if len(rows) < 10:
        res.update(level='bad', issues=[f'프레임이 너무 적음 ({len(rows)})'])
        return res
    t = np.array([float(r['t']) for r in rows])
    cmd = np.array([[float(r[f'cmd{i}']) for i in range(1, 7)] for r in rows])
    reads_bad = sum(any(r.get(f'read{i}', '') == '' for i in range(1, 7)) for r in rows) / len(rows)
    dt = np.diff(t)
    med = float(np.median(dt)) if len(dt) else 0.05
    fps = 1.0 / med if med > 0 else 0
    # 0.3초 전과 비교해 팔(1~5)·그리퍼 모두 거의 안 움직이면 '멈춤'
    lag = max(1, int(round(0.3 / max(med, 1e-3))))
    mv = np.zeros(len(rows))
    mv[lag:] = np.abs(cmd[lag:] - cmd[:-lag]).max(1)
    mv[:lag] = mv[lag] if len(rows) > lag else 0
    idle = mv < 0.8
    idle_pct = float(idle.mean() * 100)
    lead = 0
    while lead < len(idle) and idle[lead]:
        lead += 1
    tail = 0
    while tail < len(idle) and idle[-1 - tail]:
        tail += 1
    lead_s, tail_s = lead * med, tail * med
    # 학습 노트북은 앞뒤 대기를 잘라내므로, '멈춤' 판정은 움직인 구간(앞뒤 대기 제외)만으로 계산
    mid = idle[lead:len(idle) - tail]
    idle_all_pct = idle_pct
    # 동작 전환(내려가기→그리퍼, 그리퍼→들기)에서 생기는 짧은 멈춤(< idle_min_s)은 세지 않음.
    # 학습은 1초 묶음(K=10)으로 하므로 짧은 끊김은 거의 영향 없고, 문제는 '가만히 있기'를 배우는 긴 멈춤
    qa_c = cfg.get('qa', {}) if isinstance(cfg.get('qa'), dict) else {}
    min_run = max(1, int(round(float(qa_c.get('idle_min_s', 0.6)) / max(med, 1e-3))))
    long_idle, longest, run = 0, 0, 0
    for v in list(mid) + [False]:
        if v:
            run += 1
        else:
            if run >= min_run:
                long_idle += run
            longest = max(longest, run)
            run = 0
    if not len(mid):                    # 시연 전체가 멈춤 → 가장 긴 멈춤 = 전체 길이
        longest = len(idle)
    # 멈춤 판정은 0.3초 전과 비교하므로, 실제로 멈춘 시간 = 잡힌 길이 + 0.3초 (표시·문턱을 실제 시간 기준으로)
    longest_s = (longest + lag) * med if longest else 0.0
    min_run = max(1, min_run - lag)
    long_idle = 0
    run = 0
    for v in list(mid) + [False]:
        if v:
            run += 1
        else:
            if run >= min_run:
                long_idle += run
            run = 0
    idle_pct = float(long_idle / len(mid) * 100) if len(mid) else idle_all_pct
    idle_warn_pct = float(qa_c.get('idle_warn_pct', 10))
    idle_bad_pct = float(qa_c.get('idle_bad_pct', 20))
    g = cmd[:, 5]
    g_open = float(cfg.get('gripper_open', 60))
    obj = meta.get('object')
    gclose = float((cfg['classes'].get(obj) or cfg.get('unknown_class', {})).get('grip_close', 150))
    need = g_open + 0.5 * (gclose - g_open)
    closed = float(g.max()) >= need and float(g.max() - g[0]) >= 20
    jumps = int((np.abs(np.diff(cmd, axis=0)) > 20).any(1).sum())
    gaps = int((dt > 3 * med).sum()) if len(dt) else 0
    res.update(frames=len(rows), sec=round(float(t[-1] - t[0]), 1), fps=round(fps, 1), idle_pct=round(idle_pct, 1),
               idle_all_pct=round(idle_all_pct, 1), longest_idle_s=round(longest_s, 1), lead_idle_s=round(lead_s, 1), tail_idle_s=round(tail_s, 1), grip_max=round(float(g.max()), 1),
               grip_need=round(need, 1), closed=bool(closed), jumps=jumps, gaps=gaps,
               read_fail_pct=round(reads_bad * 100, 1), has_start=bool(meta.get('start_obj')))
    bad, warn = [], []
    checked = meta.get('success_checked')
    if not closed and meta.get('task', 'grasp') == 'grasp' and not (checked and meta.get('success') is True):
        # '닫힘 각도'는 '실제로 잡음'과 달라요: 물체에 닿아 일찍 멈춘 좋은 시연일 수 있음 → 사람이 화면으로 확인
        if float(g.max()) >= need:
            warn.append(f'그리퍼가 처음부터 닫혀 있었음 (시작 {g[0]:.0f}°) — 열고 시작했는지 화면으로 확인하세요')
        else:
            warn.append(f'그리퍼가 덜 닫힘 (최대 {g.max():.0f}°, 기준 {need:.0f}°) — 닫힘·들어올림 화면으로 성공 확인하세요')
    if meta.get('success') is True and not checked and meta.get('task', 'grasp') == 'grasp':
        warn.append('성공 확인 안 함 (닫힘·들어올림 화면 보고 표시)')
    if jumps:
        bad.append(f'관절 튐 {jumps}번 (한 프레임 20°↑)')
    _im = f'긴 멈춤 {idle_pct:.0f}% (중간에 {(min_run + lag) * med:.1f}초↑ 가만히 있던 구간, 가장 긴 {longest_s:.1f}초, 목표 <{idle_warn_pct:.0f}%)'
    if idle_pct > idle_bad_pct:
        bad.append(_im)
    elif idle_pct > idle_warn_pct:
        warn.append(_im)
    if lead_s > 1.0:
        warn.append(f'시작 대기 {lead_s:.1f}초 (움직이기 직전에 녹화 시작)')
    if tail_s > 1.0:
        warn.append(f'끝 대기 {tail_s:.1f}초 (잡자마자 녹화 끝)')
    if gaps:
        warn.append(f'프레임 끊김 {gaps}번')
    n_rows = max(1, int(meta.get('frames') or 0))
    if meta.get('dup_rows'):
        pct = 100 * meta['dup_rows'] / n_rows
        (bad if pct > 20 else warn).append(f"같은 손목 사진이 여러 줄 {meta['dup_rows']}줄 ({pct:.0f}%) — 학습에서 빠짐 (카메라 멈춤·녹화 Hz 가 카메라보다 빠름)")
    if meta.get('stale_joint_rows'):
        warn.append(f"관절값이 오래된 줄 {meta['stale_joint_rows']}줄 (센서 멈춤) — 학습에서 빠짐")
    if meta.get('saving'):
        warn.append('아직 저장 중 (사진·영상 마무리)')
    if meta.get('write_pending'):
        bad.append(f"사진 {meta['write_pending']}장이 저장 완료 전 (디스크 느림) — 다시 녹화 권장")
    if reads_bad > 0.05:
        warn.append(f'관절 측정 실패 {reads_bad * 100:.0f}%')
    if not meta.get('start_obj'):
        warn.append('시작 물체 위치 기록 없음 (분포 지도에서 빠짐)')
    if meta.get('success') is False:
        warn.append('실패로 표시된 시연 (학습에서 빼기)')
    try:
        integ = episode_integrity(ep_dir)
        res['integrity'] = {k: v for k, v in integ.items() if k != 'issues'}
        (bad if integ.get('bad') else warn).extend(integ['issues'])
    except Exception as e:
        warn.append(f'정합성 검사 오류 {e}')
    res['issues'] = bad + warn
    res['level'] = 'bad' if bad else 'warn' if warn else 'ok'
    return res


# ----------------------------------------------------------------------------- 시연 기록 (B2 학습 노트북과 같은 형식)
class ImageWriter:
    """JPEG 저장을 별도 스레드로 → 녹화 루프가 디스크 쓰기 때문에 느려지지 않음"""

    def __init__(self, workers=3, quality=90):
        import queue
        self.q = queue.Queue(maxsize=600)
        self.quality = quality
        self.dropped = 0
        self.written = 0
        self.failed = []
        self._pending = 0                # 넣었지만 아직 디스크 쓰기가 안 끝난 사진 수 (꺼내 가서 쓰는 중인 것 포함)
        self._plock = threading.Lock()
        for _ in range(workers):
            threading.Thread(target=self._work, daemon=True).start()

    def put(self, path, img):
        with self._plock:
            try:
                self.q.put_nowait((path, img))
            except Exception:
                self.dropped += 1
                return False
            self._pending += 1
        return True

    def _work(self):
        while True:
            path, img = self.q.get()
            try:
                ok = cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            except Exception:
                ok = False
            if ok:
                self.written += 1
            else:                        # cv2.imwrite 는 실패해도 예외 없이 False → 확인해서 기록
                self.dropped += 1
                self.failed.append(path)
            with self._plock:
                self._pending -= 1       # 디스크 쓰기(또는 실패 기록)가 끝난 뒤에만 줄임
            self.q.task_done()

    def pending(self):
        return self._pending

    def flush(self, timeout=15):
        """큐가 빈 것만이 아니라 꺼내 간 마지막 사진의 쓰기까지 끝나야 반환 (예전엔 쓰는 중에도 반환 → 폴더 이름 바꾸기와 겹침)
        반환: True = 모두 끝남 / False = 시간 초과 (아직 쓰는 중)"""
        t = time.time()
        while self._pending > 0 and time.time() - t < timeout:
            time.sleep(0.02)
        return self._pending == 0


WRITER = ImageWriter()


def set_jpeg_quality(q):
    WRITER.quality = int(q)


class VideoSink:
    """카메라 한 대 영상을 파일 하나로 (MJPG .avi: 프레임마다 JPEG 그대로 = 화질 손실 없음·프레임 정확,
    mp4v .mp4: 더 작지만 압축 손실). 줄(row) 하나 = 영상 프레임 하나 → 같은 번호 = 같은 순간"""

    def __init__(self, path, codec='MJPG', fps=30.0):
        import queue
        self.path, self.codec, self.fps = path, codec, fps
        self.q = queue.Queue(maxsize=900)
        self.vw, self.size, self.n, self.dropped = None, None, 0, 0
        self.queued = 0          # 줄에 적는 영상 프레임 번호 = 큐에 넣은 순서 (영상 안 순서와 같음)
        self.write_fail = 0
        self.th = threading.Thread(target=self._work, daemon=True)
        self.th.start()

    def put(self, img):
        """넣은 프레임의 영상 안 번호 (못 넣으면 None) → joints.csv 의 vid_<cam> 열"""
        try:
            self.q.put_nowait(img)
            k = self.queued
            self.queued += 1
            return k
        except Exception:
            self.dropped += 1
            return None

    def _work(self):
        while True:
            img = self.q.get()
            if img is None:
                break
            if self.vw is None:
                h, w = img.shape[:2]
                self.size = (w, h)
                self.vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*self.codec), self.fps, self.size)
                if self.codec == 'MJPG':
                    self.vw.set(cv2.VIDEOWRITER_PROP_QUALITY, 92)
            if (img.shape[1], img.shape[0]) != self.size:
                img = cv2.resize(img, self.size)
            if self.vw.isOpened():
                self.vw.write(img)
                self.n += 1
            else:
                self.write_fail += 1
        if self.vw is not None:
            self.vw.release()

    def close(self, timeout=30):
        self.q.put(None)
        self.th.join(timeout=timeout)
        try:
            save_json(os.path.splitext(self.path)[0] + '_video.json',
                      {'queued': self.queued, 'written': self.n, 'dropped': self.dropped, 'write_fail': self.write_fail})
        except Exception:
            pass


def video_ext(codec):
    return '.avi' if codec == 'MJPG' else '.mp4'


def video_to_frames(root, cam, out_sub=None, quality=92):
    """<root>/<cam>.avi|.mp4 → <root>/<out_sub>/000000.jpg (영상 프레임 번호 = joints.csv idx)"""
    src = next((os.path.join(root, cam + e) for e in ('.avi', '.mp4') if os.path.exists(os.path.join(root, cam + e))), None)
    if src is None:
        return 0
    out = os.path.join(root, out_sub or cam)
    os.makedirs(out, exist_ok=True)
    # joints.csv 에 vid_<cam> 이 있으면 영상 번호 → 줄 idx 로 이름 붙임 (빠진 프레임이 있어도 같은 번호 = 같은 순간)
    vmap = {}
    jp = os.path.join(root, 'joints.csv')
    if os.path.exists(jp):
        for r in csv.DictReader(open(jp)):
            v = r.get(f'vid_{cam}')
            if v not in (None, '', '-1') and r.get(f'img_{cam}') == '1':
                vmap.setdefault(int(v), int(r['idx']))
    cap = cv2.VideoCapture(src)
    n, written, kept, failed = 0, 0, 0, 0
    expected = set(vmap.values()) if vmap else None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        name = vmap.get(n, None if vmap else n)
        if name is not None:
            p = os.path.join(out, f'{name:06d}.jpg')
            if os.path.exists(p) and os.path.getsize(p) > 0:
                kept += 1                      # 지난번에 이미 쓴 것 → 다시 시도할 때 빠진 것만 채움
            else:
                try:
                    okw = cv2.imwrite(p, f, [cv2.IMWRITE_JPEG_QUALITY, quality])
                except Exception:
                    okw = False
                if okw:
                    written += 1
                else:
                    failed += 1                # 예전엔 실패해도 '읽은 장수'를 반환 → 저장 공간 부족을 몰랐음
        n += 1
    cap.release()
    exp_n = len(expected) if expected is not None else n
    have = written + kept
    st = {'decoded': n, 'expected': exp_n, 'written': written, 'kept': kept, 'failed': failed,
          'complete': failed == 0 and have >= exp_n and n > 0, 'when': datetime.now().isoformat()}
    save_json(os.path.join(out, '.extract.json'), st)
    return have if st['complete'] else -have if have else 0


def frames_complete(root, sub, cam='wrist'):
    """프레임 폴더를 믿고 써도 되는지: 영상이 없으면(사진으로 녹화) 폴더만 있으면 됨, 영상에서 뽑았으면 추출 완료 표시가 있어야"""
    d = os.path.join(root, sub)
    if not os.path.isdir(d):
        return False
    vid = any(os.path.exists(os.path.join(root, cam + e)) for e in ('.avi', '.mp4'))
    if not vid:
        return True
    return bool(load_json(os.path.join(d, '.extract.json'), {}).get('complete'))


def episode_integrity(ep_dir):
    """줄(관절)과 화면이 서로 맞는지: 영상 실제 디코딩 프레임 수 vs 적힌 번호 / 사진 파일 존재 / joint_ok=0 비율"""
    out = {'issues': [], 'bad': False}
    dp = os.path.join(ep_dir, 'data.csv')
    if not os.path.exists(dp):
        out['issues'].append('data.csv 없음')
        out['bad'] = True
        return out
    rows = list(csv.DictReader(open(dp)))
    out['rows'] = len(rows)
    jbad = sum(r.get('joint_ok', '1') == '0' for r in rows)
    out['joint_bad'] = jbad
    if rows and jbad / len(rows) > 0.05:
        out['issues'].append(f'관절값 측정 실패 줄 {jbad}개 ({100 * jbad / len(rows):.0f}%) — 학습에서 빠져요 (손으로 움직인 시연이면 I2C 확인)')
    vid = next((os.path.join(ep_dir, 'wrist' + e) for e in ('.avi', '.mp4') if os.path.exists(os.path.join(ep_dir, 'wrist' + e))), None)
    if vid and not os.path.isdir(os.path.join(ep_dir, 'frames')):
        cap = cv2.VideoCapture(vid)
        dec = 0
        while cap.grab():
            dec += 1
        cap.release()
        out['decoded'] = dec
        has_vid = any(r.get('vid') not in (None, '') for r in rows)
        if has_vid:
            mx = max([int(r['vid']) for r in rows if r.get('vid') not in (None, '', '-1')] or [-1])
            out['vid_max'] = mx
            if dec < mx + 1:
                out['issues'].append(f'영상 프레임 {dec}장 < 적힌 번호 {mx + 1} — 뒤쪽 줄은 학습에서 빠져요')
        elif dec != len(rows):
            out['issues'].append(f'옛 형식 영상: 디코딩 {dec}장 ≠ 줄 {len(rows)}개 → 관절과 화면이 어긋났을 수 있어 학습에서 빼요 (다시 녹화 권장)')
            out['bad'] = True
    else:
        fr = os.path.join(ep_dir, 'frames')
        miss = sum(1 for r in rows if r.get('img_ok') == '1' and not os.path.exists(os.path.join(fr, f"{int(r['idx']):06d}.jpg")))
        out['missing'] = miss
        if miss:
            out['issues'].append(f'사진 없는 줄 {miss}개 (img_ok=1 인데 파일 없음) — 학습에서 빠져요')
    return out


def _wait_new(cam, last_ts, timeout=0.5):
    """카메라에 새 프레임이 들어올 때까지 대기 → (frame, ts) / 없으면 (None, last_ts)"""
    t = time.time()
    while time.time() - t < timeout:
        if cam.ts and cam.ts != last_ts:
            f_, seq_, ts_ = cam.get_seq()          # 화면·번호·시각을 한 번에 (따로 읽으면 다른 프레임 시각이 짝지어질 수 있음)
            cam._last_seq = seq_
            return f_, ts_
        time.sleep(0.003)
    return None, last_ts


def frame_rows_loop(owner, root, cams, arm, hz, save_cams, max_sec, extra_cols=lambda: [], fmt='jpg', codec='MJPG', transform=None):
    """영상처럼 연속 녹화 → 프레임 단위로 저장
    - hz=0: 기준 카메라(손목 우선)의 새 프레임마다 1줄 (카메라 최대 속도, 보통 20~30fps)
    - hz>0: 그 주기로 1줄
    - 각 줄: 관절 명령값 + 마지막 실측값 + 카메라별 프레임 저장 여부/카메라 시각
    - fmt='jpg'  : <root>/<cam>/000000.jpg (카메라별 폴더 분리, 같은 번호 = 같은 순간)
    - fmt='video': <root>/<cam>.avi (영상 프레임 번호 = 줄 번호, 나중에 video_to_frames 로 쪼갬)"""
    sinks = {}
    for c in save_cams:
        if fmt == 'video':
            sinks[c] = VideoSink(os.path.join(root, c + video_ext(codec)), codec, hz if hz and hz > 0 else 25.0)
        else:
            os.makedirs(os.path.join(root, c), exist_ok=True)
    lastimg = {}
    ref = 'wrist' if 'wrist' in save_cams else (save_cams[0] if save_cams else None)
    head = ['idx', 't', 'cmd1', 'cmd2', 'cmd3', 'cmd4', 'cmd5', 'cmd6',
            'read1', 'read2', 'read3', 'read4', 'read5', 'read6', 'read_age']
    for c in save_cams:
        head += [f'img_{c}', f'ts_{c}', f'seq_{c}'] + ([f'vid_{c}'] if fmt == 'video' else [])
    head += [h for h, _ in extra_cols()]
    f = open(os.path.join(root, 'joints.csv'), 'w', newline='')
    wr = csv.writer(f)
    wr.writerow(head)
    last = {c: 0 for c in save_cams}
    seqs = {c: None for c in save_cams}
    nxt = time.time()
    try:
        while owner.running and time.time() - owner.t0 < max_sec:
            if hz and hz > 0:
                nxt += 1.0 / hz
                time.sleep(max(0, nxt - time.time()))
                imgs = {}
                for c in save_cams:                 # 화면·번호·촬영 시각을 같이 (고정 Hz 에서 같은 사진이 여러 줄이면 seq 로 알 수 있음)
                    imgs[c], seqs[c], last[c] = cams[c].get_seq()
            else:
                imgs = {}
                if ref:
                    imgs[ref], last[ref] = _wait_new(cams[ref], last[ref])
                    if imgs[ref] is None:
                        continue
                    seqs[ref] = getattr(cams[ref], '_last_seq', None)
                else:
                    time.sleep(0.05)
                for c in save_cams:
                    if c != ref:
                        imgs[c], seqs[c], last[c] = cams[c].get_seq()
            t = time.time() - owner.t0
            n = owner.n
            act = arm.actual
            row = [n, f'{t:.3f}', *[round(a, 1) for a in arm.cmd],
                   *[('' if v is None else v) for v in act],
                   round(time.time() - arm.actual_ts, 2) if arm.actual_ts else '']
            for c in save_cams:
                img = imgs.get(c)
                if img is not None and transform is not None:
                    try:
                        img = transform(c, img)          # 예: 렌즈 왜곡 펴기 (인식과 같은 화면으로 저장)
                    except Exception:
                        pass
                vid = -1
                if fmt == 'video':
                    # 줄마다 이 줄의 영상 프레임 번호(vid_<cam>)를 적음 → 중간에 한 장이 빠져도 줄↔영상 짝이 안 어긋남
                    if img is not None:
                        lastimg[c] = img
                        k = sinks[c].put(img)
                        ok = k is not None
                        vid = -1 if k is None else k
                    else:
                        ok = False
                        src = lastimg.get(c)
                        k = sinks[c].put(src if src is not None else np.zeros((480, 640, 3), np.uint8))
                        vid = -1 if k is None else k       # 채움용 (img_ok=0 이라 학습에서 빠짐)
                else:
                    ok = img is not None and WRITER.put(os.path.join(root, c, f'{n:06d}.jpg'), img)
                row += [int(bool(ok)), f'{last[c] - owner.t0:.3f}' if last[c] else '', '' if seqs.get(c) is None else seqs[c]] \
                    + ([vid] if fmt == 'video' else [])
            row += [v for _, v in extra_cols()]
            wr.writerow(row)
            owner.n += 1
            if owner.n % 30 == 0:
                f.flush()
    finally:
        f.close()
        for sk in sinks.values():
            sk.close()


class Recorder:
    """ACT 시연 녹화 — 영상처럼 연속 녹화, 저장은 프레임 단위
    episodes/ep_*/
      frames/000000.jpg   손목 카메라 (B2 학습 입력, 기존 형식 호환)
      top/000000.jpg      위 카메라 (따로 저장, 같은 번호 = 같은 순간)
      data.csv            B2 형식 (j=a=관절 명령값) + phase, act_src
      joints.csv          프레임별 관절 명령값 + 실측값 + 카메라 시각
      meta.json"""
    PHASES = ['', '접근', '정렬', '잡기', '들어올리기', '운반', '내려놓기']

    def __init__(self):
        self.running = False
        self.thread = None
        self.ep_dir = None
        self.n = 0
        self.meta = {}
        self.phase = ''
        self.phase_log = []
        self.t0 = 0

    def set_phase(self, ph):
        if ph not in self.PHASES:
            return f'알 수 없는 행동: {ph}'
        self.phase = ph
        if self.running:
            self.phase_log.append([self.n, round(time.time() - self.t0, 2), ph])
        return f'현재 행동: {ph or "미지정"}'

    def saving(self):
        """녹화는 끝났지만 사진·영상·CSV 정리가 아직 진행 중"""
        return (not self.running) and bool(getattr(self, 'thread', None)) and self.thread.is_alive()

    def start(self, cams, arm, obj, hz, task='grasp', dest=None, save_top=True, extra=None, fmt='jpg', codec='MJPG'):
        if self.running:
            return '이미 기록 중'
        if self.saving():
            # 직전 시연 정리가 안 끝났는데 새로 시작하면 그 CSV·meta 가 새 폴더에 쓰일 수 있었음 → 저장이 끝날 때까지 거절
            return '이전 시연을 아직 저장 중이에요 — 몇 초 뒤 다시 누르세요'
        name = datetime.now().strftime('ep_%Y%m%d_%H%M%S')
        self.ep_dir = P(getattr(self, 'root', 'episodes'), name)      # 12-11 X: 집기 시도 기록은 ik_episodes/
        os.makedirs(self.ep_dir)
        self.fmt, self.codec = fmt, codec
        self.meta = {'episode': name, 'object': obj, 'task': task, 'dest': dest,
                     'hz': hz or 'max', 'cams': ['wrist'] + (['top'] if save_top else []),
                     'format': 'video' if fmt == 'video' else 'jpg', 'codec': codec if fmt == 'video' else None,
                     'torque_off': not arm.torque, 'started': datetime.now().isoformat(), 'success': None,
                     **(extra or {})}
        self.n = 0
        self.phase = ''
        self.phase_log = []
        self.running = True
        self.t0 = time.time()
        save_json(os.path.join(self.ep_dir, 'meta.json'), self.meta)
        self.thread = threading.Thread(target=self._loop, args=(cams, arm, hz, save_top), daemon=True)
        self.thread.start()
        return f'기록 시작: {name} ({"카메라 최대 속도" if not hz else str(hz) + "Hz"})'

    def _loop(self, cams, arm, hz, save_top):
        rows = []
        ep, meta = self.ep_dir, self.meta      # 이 녹화의 폴더·메타 (저장 중에 다음 녹화가 시작돼도 섞이지 않게)
        save = ['wrist'] + (['top'] if save_top else [])

        def extra():
            return [('phase', self.phase), ('act_src', 'cmd' if arm.torque else 'read')]
        arm.fast_read += 1
        try:
            frame_rows_loop(self, ep, cams, arm, hz, save, 180, extra, fmt=self.fmt, codec=self.codec)
        finally:
            arm.fast_read -= 1
        flushed = WRITER.flush(60)              # 마지막 사진 쓰기까지 끝나야 폴더 이름 바꾸기·검사 시작
        if not flushed:
            meta['write_pending'] = WRITER.pending()
        # 손목 폴더 = frames/ (B2 노트북이 읽는 이름), data.csv 를 B2 형식으로 생성
        try:
            if self.fmt != 'video' and flushed:
                os.rename(os.path.join(ep, 'wrist'), os.path.join(ep, 'frames'))
        except Exception:
            pass
        try:
            with open(os.path.join(ep, 'joints.csv')) as fi, \
                    open(os.path.join(ep, 'data.csv'), 'w', newline='') as fo:
                rd = csv.DictReader(fi)
                wr = csv.writer(fo)
                wr.writerow(['idx', 't', 'j1', 'j2', 'j3', 'j4', 'j5', 'j6', 'a1', 'a2', 'a3', 'a4', 'a5', 'a6',
                             'joint_ok', 'img_ok', 'phase', 'act_src', 'vid', 'dup', 'read_age'])
                missing, dups, stale = 0, 0, 0
                prev_seq = None
                max_age = float(meta.get('read_age_max_s', 0.5))
                for r in rd:
                    cmd = [r[f'cmd{i}'] for i in range(1, 7)]
                    jok = int(r['act_src'] == 'cmd' or all(r[f'read{i}'] != '' for i in range(1, 7)))
                    ra = r.get('read_age', '')
                    if jok and r['act_src'] != 'cmd' and ra not in ('', None) and float(ra) > max_age:
                        jok, stale = 0, stale + 1             # 손 시연: 관절값이 오래된 것(센서 멈춤) → 학습에서 뺌
                    iok = r['img_wrist']
                    sq = r.get('seq_wrist', '')
                    dup = int(sq not in ('', None) and sq == prev_seq)   # 앞 줄과 같은 손목 사진 (카메라 멈춤·고정 Hz 중복)
                    if sq not in ('', None):
                        prev_seq = sq
                    if dup:
                        dups += 1
                    if self.fmt != 'video' and iok == '1' and \
                            not os.path.exists(os.path.join(ep, 'frames', f"{int(r['idx']):06d}.jpg")):
                        iok, missing = '0', missing + 1            # 저장 실패한 사진 → 이 줄은 학습에서 빠짐
                    wr.writerow([r['idx'], r['t'], *cmd, *cmd, jok, iok, r['phase'], r['act_src'], r.get('vid_wrist', ''), dup, ra])
                meta['frames_missing'] = missing
                meta['dup_rows'] = dups
                meta['stale_joint_rows'] = stale
        except Exception as e:
            meta['convert_error'] = str(e)
        self.running = False
        meta['frames'] = self.n
        save_json(os.path.join(ep, 'meta.json'), meta)

    def stop(self, success):
        if self.ep_dir is None:
            return '기록한 에피소드가 없어요'
        sec = round(time.time() - self.t0, 1)
        self.running = False
        ep, meta, th = self.ep_dir, self.meta, self.thread
        upd = dict(success=bool(success), frames=self.n, phases=list(self.phase_log), seconds=sec,
                   fps=round(self.n / max(sec, 0.1), 1))

        def finish():
            meta.update(upd)
            meta['saved'] = True
            meta.pop('saving', None)
            save_json(os.path.join(ep, 'meta.json'), meta)
        if th:
            th.join(timeout=float(getattr(self, 'stop_wait_s', 60)))
        if th and th.is_alive():
            # 대용량 영상 마무리가 오래 걸림 → '저장'이라고 거짓 보고하지 않고 저장 중으로 표시, 끝나면 meta 에 결과 기록
            meta['saving'] = True
            save_json(os.path.join(ep, 'meta.json'), meta)

            def wait_then():
                th.join()
                finish()
            threading.Thread(target=wait_then, daemon=True).start()
            return f'저장 중: {os.path.basename(ep)} (사진·영상 마무리 중 — 끝나면 목록에 표시, 그동안 새 녹화는 막힘)'
        finish()
        return f'저장: {os.path.basename(ep)} ({self.n}프레임, {upd["fps"]}fps, 성공={bool(success)})'

    def discard(self):
        """녹화 중인 에피소드를 저장하지 않고 버림"""
        if not self.running or not self.ep_dir:
            return '녹화 중이 아니에요'
        self.running = False
        if self.thread:
            self.thread.join(timeout=float(getattr(self, 'stop_wait_s', 60)))
            if self.thread.is_alive():
                return '아직 저장 중이라 지금은 못 버려요 — 몇 초 뒤 다시'
        import shutil
        shutil.rmtree(self.ep_dir, ignore_errors=True)
        name = os.path.basename(self.ep_dir)
        self.ep_dir = None
        return f'버림: {name}'


class JointLogger:
    """관절값 주기 기록 (시연과 별개). 간격·실측 각도·카메라 사진 선택 가능"""

    def __init__(self, root):
        self.root = root
        self.running = False
        self.thread = None
        self.dir = None
        self.n = 0
        self.t0 = 0
        self.opts = {}
        self.pending = []      # 다음 프레임 줄에 남길 이벤트 (성공/실패 표시)
        self.events = []

    def mark(self, ev, note=''):
        """녹화를 멈추지 않고 이 순간에 성공/실패 표시 (한 기록에 여러 번 시도할 때)"""
        if not self.running:
            return '기록 중이 아니에요'
        self.pending.append(ev)
        self.events.append({'frame': self.n, 't': round(time.time() - self.t0, 2), 'event': ev, 'note': note})
        nf = sum(e['event'] == '실패' for e in self.events)
        ns = sum(e['event'] == '성공' for e in self.events)
        return f'{ev} 표시 (프레임 {self.n}) · 지금까지 성공 {ns} / 실패 {nf}'

    def _extra(self):
        ev = '+'.join(self.pending)
        self.pending = []
        return [('event', ev)]

    def start(self, arm, cams, hz=10, save_cams=(), read_actual=False, label='', fmt='jpg', codec='MJPG', transform=None, undistort=False):
        if self.running:
            return '이미 기록 중'
        name = datetime.now().strftime('log_%Y%m%d_%H%M%S') + (f'_{label}' if label else '')
        self.dir = os.path.join(self.root, name)
        for c in save_cams:
            os.makedirs(os.path.join(self.dir, c), exist_ok=True)
        os.makedirs(self.dir, exist_ok=True)
        self.fmt, self.codec = fmt, codec
        self.opts = {'hz': hz or 'max', 'cams': list(save_cams), 'read_actual': bool(read_actual), 'label': label,
                     'format': fmt, 'codec': codec if fmt == 'video' else None, 'undistort': bool(undistort),
                     'started': datetime.now().isoformat()}
        self.transform = transform
        save_json(os.path.join(self.dir, 'meta.json'), self.opts)
        self.n = 0
        self.pending, self.events = [], []
        self.t0 = time.time()
        self.running = True
        self.thread = threading.Thread(target=self._loop, args=(arm, cams, hz, list(save_cams), read_actual), daemon=True)
        self.thread.start()
        return f'영상·관절값 기록 시작: {name} ({"카메라 최대 속도" if not hz else str(hz) + "Hz"})'

    def _loop(self, arm, cams, hz, save_cams, read_actual):
        arm.fast_read += 1 if read_actual else 0
        try:
            frame_rows_loop(self, self.dir, cams, arm, hz, save_cams, 1800, self._extra, fmt=self.fmt, codec=self.codec,
                            transform=getattr(self, 'transform', None))
        finally:
            arm.fast_read -= 1 if read_actual else 0
        WRITER.flush(60)
        self.running = False

    def stop(self, result=None):
        """result: True=성공 종료, False=실패 종료, None=결과 없이 정지"""
        if not self.running:
            return '기록 중이 아니에요'
        sec = round(time.time() - self.t0, 1)
        if result is not None:
            self.events.append({'frame': self.n, 't': sec, 'event': '성공 종료' if result else '실패 종료', 'note': ''})
            self.pending.append('성공 종료' if result else '실패 종료')
            time.sleep(0.15)   # 마지막 프레임 줄에 표시가 들어가도록
        self.running = False
        if self.thread:
            self.thread.join(timeout=20)
        self.opts.update(rows=self.n, seconds=sec, fps=round(self.n / max(sec, 0.1), 1),
                         success=result, events=self.events,
                         n_success=sum(e['event'] == '성공' for e in self.events),
                         n_fail=sum(e['event'] == '실패' for e in self.events))
        save_json(os.path.join(self.dir, 'meta.json'), self.opts)
        res = {True: '성공', False: '실패', None: '결과 없음'}[result]
        return f'영상·관절값 기록 저장 ({res}): {os.path.basename(self.dir)} ({self.n}프레임, {sec}초, {self.opts["fps"]}fps)'

    def status(self):
        return {'running': self.running, 'n': self.n, 'name': os.path.basename(self.dir) if self.dir else None,
                'elapsed': round(time.time() - self.t0, 1) if self.running else None,
                'n_success': sum(e['event'] == '성공' for e in self.events),
                'n_fail': sum(e['event'] == '실패' for e in self.events)}

    def list(self):
        out = []
        for d in sorted(glob.glob(os.path.join(self.root, 'log_*')))[-15:]:
            m = load_json(os.path.join(d, 'meta.json'), {})
            out.append({'name': os.path.basename(d), 'rows': m.get('rows'), 'hz': m.get('hz'),
                        'cams': m.get('cams'), 'read_actual': m.get('read_actual'), 'seconds': m.get('seconds'),
                        'fps': m.get('fps'), 'success': m.get('success'), 'format': m.get('format', 'jpg'),
                        'n_success': m.get('n_success'), 'n_fail': m.get('n_fail')})
        return out


def list_episodes():
    out = []
    for d in sorted(glob.glob(P('episodes', 'ep_*'))):
        m = load_json(os.path.join(d, 'meta.json'), {})
        out.append({'name': os.path.basename(d), 'object': m.get('object'), 'success': m.get('success'),
                    'frames': m.get('frames'), 'task': m.get('task'), 'dest': m.get('dest'),
                    'torque_off': m.get('torque_off'), 'seconds': m.get('seconds'),
                    'format': m.get('format', 'jpg'), 'start_obj': m.get('start_obj'),
                    'extracted': os.path.isdir(os.path.join(d, 'frames'))})
    return out


# ----------------------------------------------------------------------------- YOLO 학습용 데이터셋 내보내기 (Roboflow 업로드용)
def dhash(img, size=8):
    """사진 지문(64비트). 거의 같은 사진은 해밍 거리가 작아요 (연속 촬영 중복 제거용)"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def hamming(a, b):
    return bin(a ^ b).count('1')


def split_groups(groups, ratios=(0.7, 0.2, 0.1), seed=0):
    """묶음(녹화 한 번·사진 묶음) 단위로 train/valid/test 나누기 → 연속 사진이 학습·검증에 섞이지 않게.
    groups: {이름: 사진 수}. 큰 묶음부터 '목표 대비 가장 모자란 쪽'에 넣음. 반환: {이름: 'train'|'valid'|'test'}"""
    import random as _r
    names = sorted(groups)
    _r.Random(seed).shuffle(names)
    names.sort(key=lambda n: -groups[n])
    if len(names) < 2:
        return {n: 'train' for n in names}
    total = float(sum(groups.values())) or 1.0
    target = {'train': ratios[0] * total, 'valid': ratios[1] * total, 'test': ratios[2] * total}
    got = {k: 0.0 for k in target}
    out = {}
    for n in names:
        k = max(target, key=lambda x: (target[x] - got[x]) / max(target[x], 1e-9))
        out[n] = k
        got[k] += groups[n]
    if 'valid' not in out.values():          # 검증 묶음이 없으면 train 중 가장 작은 묶음 하나를 valid 로
        n = min((x for x in names if out[x] == 'train'), key=lambda x: groups[x])
        out[n] = 'valid'
    return out


def yolo_seg_lines(dets, w, h, name_to_idx):
    """검출 → YOLO 분할 라벨 줄 (class x1 y1 x2 y2 ... 정규화). 마스크가 없으면 박스 네 꼭짓점"""
    lines = []
    for d in dets:
        k = name_to_idx.get(d.get('name'))
        if k is None:
            continue
        pts = d.get('poly')
        if not pts or len(pts) < 3:
            x1, y1, x2, y2 = d['box']
            pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        if len(pts) > 60:                    # 너무 촘촘한 윤곽은 줄여서 (Roboflow 편집 편하게)
            step = len(pts) / 60.0
            pts = [pts[int(i * step)] for i in range(60)]
        xy = []
        for x, y in pts:
            xy += [min(1.0, max(0.0, x / w)), min(1.0, max(0.0, y / h))]
        lines.append(str(k) + ' ' + ' '.join(f'{v:.5f}' for v in xy))
    return lines


def build_yolo_dataset(items, out_dir, names, predict=None, dedupe_bits=6, ratios=(0.7, 0.2, 0.1), seed=0,
                       progress=None, stop=None):
    """items: [(묶음 이름, 사진 경로)], names: {번호: 이름} (모델 순서 그대로)
    - 묶음 안에서 거의 같은 사진(지문 해밍 거리 ≤ dedupe_bits) 제거
    - 묶음 단위로 train/valid/test 분할 (Roboflow 가 폴더 구조로 분할을 알아봄)
    - predict(img) → 검출 목록 이면 사전 라벨(labels/*.txt), 아니면 사진만
    반환: 요약 dict"""
    import shutil as _sh
    groups = {}
    for g, p in items:
        groups.setdefault(g, []).append(p)
    kept, dup, bad = {}, 0, 0
    for i, (g, paths) in enumerate(sorted(groups.items())):
        hs = []
        for p in sorted(paths):
            if stop is not None and stop():
                return {'ok': False, 'msg': '중단됨'}
            img = cv2.imread(p)
            if img is None:
                bad += 1
                continue
            h_ = dhash(img)
            if any(hamming(h_, x) <= dedupe_bits for x in hs[-200:]):
                dup += 1
                continue
            hs.append(h_)
            kept.setdefault(g, []).append(p)
        if progress:
            progress(f'중복 제거 {i + 1}/{len(groups)} 묶음')
    split = split_groups({g: len(v) for g, v in kept.items()}, ratios, seed)
    if os.path.isdir(out_dir):
        _sh.rmtree(out_dir)
    for sp in ('train', 'valid', 'test'):
        os.makedirs(os.path.join(out_dir, sp, 'images'), exist_ok=True)
        if predict:
            os.makedirs(os.path.join(out_dir, sp, 'labels'), exist_ok=True)
    name_to_idx = {v: int(k) for k, v in names.items()}
    counts = {'train': 0, 'valid': 0, 'test': 0}
    inst = {}
    n_total = sum(len(v) for v in kept.values())
    n_done, n_nolabel = 0, 0
    for g, paths in sorted(kept.items()):
        sp = split[g]
        safe_g = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in g)
        for p in paths:
            if stop is not None and stop():
                return {'ok': False, 'msg': '중단됨'}
            base = f'{safe_g}__{os.path.splitext(os.path.basename(p))[0]}'
            dst = os.path.join(out_dir, sp, 'images', base + '.jpg')
            _sh.copyfile(p, dst)
            counts[sp] += 1
            if predict:
                img = cv2.imread(p)
                try:
                    dets = predict(img) or []
                except Exception:
                    dets = []
                lines = yolo_seg_lines(dets, img.shape[1], img.shape[0], name_to_idx)
                if lines:          # 검출이 없으면 라벨 파일을 만들지 않음 → Roboflow 에서 '라벨 안 됨'으로 들어가 직접 확인
                    with open(os.path.join(out_dir, sp, 'labels', base + '.txt'), 'w') as f:
                        f.write('\n'.join(lines) + '\n')
                    for ln in lines:
                        nm = names.get(int(ln.split()[0]), '?')
                        inst[nm] = inst.get(nm, 0) + 1
                else:
                    n_nolabel += 1
            n_done += 1
            if progress and n_done % 10 == 0:
                progress(f'{"사전 라벨 " if predict else ""}{n_done}/{n_total}장')
    order = [names[k] for k in sorted(names, key=int)]
    with open(os.path.join(out_dir, 'data.yaml'), 'w') as f:
        f.write('train: train/images\nval: valid/images\ntest: test/images\n\n')
        f.write(f'nc: {len(order)}\n')
        f.write('names: [' + ', '.join(f"'{n}'" for n in order) + ']\n')
    summary = {'ok': True, 'groups': len(kept), 'images': n_total, 'duplicates_removed': dup, 'unreadable': bad,
               'split_images': counts, 'split_groups': {k: sum(1 for v in split.values() if v == k) for k in counts},
               'prelabel': bool(predict), 'prelabel_instances': inst, 'no_prediction_images': n_nolabel,
               'names': order}
    save_json(os.path.join(out_dir, 'export_summary.json'), summary)
    return summary



# ----------------------------------------------------------------------------- 12-11 헷갈리는 물체 바로잡기 (모양 + 색·결)
# 학습: training dataset 라벨 1734개 (Roboflow 640×640 늘림을 640×480 으로 되돌림), 로지스틱 회귀 (7종류 전체 + 물체 쌍별)
LOOKALIKE_MODEL = json.loads(r'''{"feats":["sol","fill","lz","wz","asp","S","Sp90","V","Vsd","edge","lap","dark"],"log":["lz","wz","asp","lap","Vsd","S","Sp90"],"classes":["carton","paper_ball","snack_wrapper","vinyl_bag","yakult_lie","yakult_stand","yogurt_cup"],"mc":{"mean":[0.89605,0.71238,0.56311,0.13997,0.42315,3.90207,4.32978,211.54827,3.32891,0.16808,2.71534,0.03864],"scale":[0.12502,0.15702,0.38144,0.30995,0.3077,0.64924,0.63404,31.62207,0.44664,0.07666,0.43806,0.09415],"coef":[[-0.46045,1.31209,0.56734,0.03413,0.66893,0.20852,3.07042,1.8246,0.26289,0.9324,1.21444,-0.15037],[1.2044,-0.42582,-1.52538,-0.39101,-1.49706,-2.40491,-1.48967,2.56934,0.83621,1.79256,-0.31249,2.22421],[-0.37095,-0.66302,0.17953,-0.3527,0.57785,2.29982,1.6079,-1.42625,0.444,0.00913,-0.14025,0.7947],[-0.30451,-1.31726,0.64414,0.09997,0.69781,0.01306,-1.41713,-1.057,0.27107,0.02983,-0.53735,-2.09644],[-1.38529,1.64773,0.51603,-0.13433,0.77502,2.60656,-0.4814,1.77502,-1.16661,-2.25603,-0.4486,0.24503],[1.73681,-0.88002,-0.45988,-0.39718,-0.17,0.14722,-1.31996,-2.19447,-0.69467,0.403,-1.53599,0.36878],[-0.42,0.3263,0.07821,1.14113,-1.05254,-2.87027,0.02984,-1.49124,0.04712,-0.91089,1.76025,-1.38592]],"b":[1.15406,-1.86811,-1.24428,1.6611,-2.39499,1.24915,1.44308]},"pairs":{"yogurt_cup>vinyl_bag":{"mean":[0.85028,0.66447,0.74726,0.3386,0.40866,3.49018,3.95636,220.86453,3.27732,0.13244,2.50785,0.00436],"scale":[0.12102,0.13939,0.37719,0.3099,0.3218,0.33394,0.33273,13.18716,0.28965,0.05936,0.40336,0.01682],"coef":[-0.70379,-0.67441,0.59356,-1.17082,1.82325,1.85236,-1.34834,-0.20667,0.32894,0.37639,-2.10912,-0.582],"b":0.4473},"vinyl_bag>yogurt_cup":{"mean":[0.85028,0.66447,0.74726,0.3386,0.40866,3.49018,3.95636,220.86453,3.27732,0.13244,2.50785,0.00436],"scale":[0.12102,0.13939,0.37719,0.3099,0.3218,0.33394,0.33273,13.18716,0.28965,0.05936,0.40336,0.01682],"coef":[0.70379,0.67441,-0.59356,1.17082,-1.82325,-1.85236,1.34834,0.20667,-0.32894,-0.37639,2.10912,0.582],"b":-0.4473},"carton>yakult_lie":{"mean":[0.98221,0.86584,0.56724,0.01887,0.54837,4.14912,4.63298,225.53136,3.22647,0.1849,2.81388,0.00344],"scale":[0.03964,0.08277,0.25629,0.27137,0.26008,0.31463,0.38648,12.99008,0.40533,0.0931,0.42847,0.01376],"coef":[-0.127,-0.08112,-0.28093,-0.25156,-0.01436,-0.1428,-0.87412,-0.1914,-1.11306,-1.85014,-2.52172,-0.0504],"b":-4.63875},"vinyl_bag>paper_ball":{"mean":[0.86613,0.66923,0.57726,0.1696,0.40766,3.51704,3.92635,223.92121,3.22085,0.15296,2.60104,0.00343],"scale":[0.13587,0.13536,0.5146,0.30123,0.33482,0.37404,0.31935,14.82313,0.29854,0.06963,0.39149,0.01671],"coef":[0.56948,0.41146,-1.12844,-0.21904,-1.53729,-1.44726,0.67323,1.60376,0.3919,1.28778,0.68649,0.94556],"b":-1.08187},"paper_ball>vinyl_bag":{"mean":[0.86613,0.66923,0.57726,0.1696,0.40766,3.51704,3.92635,223.92121,3.22085,0.15296,2.60104,0.00343],"scale":[0.13587,0.13536,0.5146,0.30123,0.33482,0.37404,0.31935,14.82313,0.29854,0.06963,0.39149,0.01671],"coef":[-0.56948,-0.41146,1.12844,0.21904,1.53729,1.44726,-0.67323,-1.60376,-0.3919,-1.28778,-0.68649,-0.94556],"b":1.08187},"paper_ball>yakult_stand":{"mean":[0.98716,0.7842,0.15336,-0.02355,0.17692,3.5782,3.92895,226.67504,3.03933,0.17223,2.70133,0.00392],"scale":[0.03895,0.05103,0.20396,0.19145,0.20333,0.3953,0.29854,14.20514,0.308,0.07449,0.39786,0.02375],"coef":[0.62342,0.63985,0.39007,-0.4187,0.78551,1.3409,0.09441,-2.90023,-1.26134,-1.12613,-1.60773,-0.40015],"b":-1.17961}}}''')


def lookalike_feats(img, poly, zpx):
    """위 카메라 화면(BGR)·마스크(px)·색종이 한 변(px) → 판별식 특징 (실측 때와 같은 계산). 못 재면 None"""
    P = np.asarray(poly, np.float32).reshape(-1, 2)
    if img is None or len(P) < 5 or not zpx:
        return None
    H, W = img.shape[:2]
    mk = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mk, [P.astype(np.int32).reshape(-1, 1, 2)], 1)
    m = cv2.erode(mk, np.ones((5, 5), np.uint8)) > 0
    if m.sum() < 30:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ed = cv2.Canny(g, 60, 160)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    A = float(cv2.contourArea(P))
    rr = cv2.minAreaRect(P)
    mm = P.mean(0)
    w_, v_ = np.linalg.eigh(np.cov((P - mm).T))
    maj = v_[:, 1]
    mi = np.array([-maj[1], maj[0]])
    L = float(np.ptp((P - mm) @ maj))
    Wd = float(np.ptp((P - mm) @ mi))
    sv, vv = hsv[..., 1][m], hsv[..., 2][m]
    return {'sol': A / max(1e-6, float(cv2.contourArea(cv2.convexHull(P)))), 'fill': A / max(1e-6, rr[1][0] * rr[1][1]),
            'lz': L / zpx, 'wz': Wd / zpx, 'asp': L / max(1.0, Wd), 'S': float(sv.mean()), 'Sp90': float(np.percentile(sv, 90)),
            'V': float(vv.mean()), 'Vsd': float(vv.std()), 'edge': float(ed[m].mean() / 255.0), 'lap': float(np.abs(lap[m]).mean()),
            'dark': float((vv < 90).mean())}


def lookalike_probs(f):
    """특징 → ({종류: 확률} 7종류 전체, {'a>b': b 일 확률} 물체 쌍별)"""
    M = LOOKALIKE_MODEL
    x = np.array([math.log(max(f[k], 1e-3)) if k in M['log'] else f[k] for k in M['feats']], float)
    mc = M['mc']
    z = (x - np.array(mc['mean'])) / np.array(mc['scale'])
    lo = np.array(mc['coef']) @ z + np.array(mc['b'])
    e = np.exp(lo - lo.max())
    pm = dict(zip(M['classes'], (e / e.sum()).tolist()))
    pp = {}
    for k, q in M['pairs'].items():
        z2 = (x - np.array(q['mean'])) / np.array(q['scale'])
        pp[k] = float(1.0 / (1.0 + math.exp(-(float(np.dot(q['coef'], z2)) + q['b']))))
    return pm, pp
