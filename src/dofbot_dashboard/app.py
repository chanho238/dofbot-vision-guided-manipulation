# -*- coding: utf-8 -*-
"""DOFBOT 분리수거 대시보드 서버
연구용 사본. 기본값은 로컬 모의 환경. 실기 운용 기록과 분리.
"""
import os, sys, time, math, json, threading, argparse, zipfile, io, glob, shutil, csv, functools
from datetime import datetime
import numpy as np
import cv2
from flask import Flask, Response, jsonify, request, send_file, send_from_directory, g as flask_g

import core
from core import P, load_json, save_json
import llm_assist as LA
import pose_clf as PC

ap = argparse.ArgumentParser()
ap.add_argument('--sim', action='store_true', help='로봇·카메라 없이 시뮬레이션')
ap.add_argument('--port', type=int, default=9000)
ap.add_argument('--kill-ports', default='8765', help='시작할 때 종료할 다른 대시보드 포트 (쉼표 구분, 빈 값이면 안 함)')
ap.add_argument('--no-takeover', action='store_true', help='다른 프로그램(포트·카메라)을 종료하지 않음')
ap.add_argument('--hardware', action='store_true', help='명시적으로 실기 모드 선택')
args = ap.parse_args()
if args.sim and args.hardware:
    ap.error('Choose one mode')
args.sim = not args.hardware
args.no_takeover = True
if args.sim:
    import tempfile
    _simulation_dir = tempfile.TemporaryDirectory(prefix='dofbot-preview-')
    core.BASE = _simulation_dir.name

if not args.sim and not args.no_takeover:
    _ports = [int(p) for p in args.kill_ports.split(',') if p.strip()] + [args.port]
    print(f'시작 전 정리: 포트 {_ports} 와 카메라를 쓰는 프로그램 종료')
    _k = core.takeover(_ports, cameras=True)
    print(f' → {len(_k)}개 종료' if _k else ' → 종료할 프로그램 없음')

cfg = core.Config()
arm = core.Arm(cfg, sim=args.sim)
core.Camera.CFG = cfg
core.CFG_REF = cfg                  # 12-01 5차: 보정표 전체 이동(ikcorr_bias)
cams = {'wrist': core.Camera('wrist', sim=args.sim), 'top': core.Camera('top', sim=args.sim)}
for c in cams.values():
    c.start()
calib = {k: core.Calib(k, cfg) for k in cams}
detector = core.Detector(cfg, sim=args.sim)   # 시뮬 모드에서만, 모델이 없으면 가짜 검출로 대체
POSES = P('poses.json')
LOG_FILE = P('runs.jsonl')
DATA_DIR = os.path.expanduser('~/recycle_project/data/photos')

if args.sim:   # 시뮬 장면: 위 카메라에 물체 몇 개
    cams['top'].sim_scene = [
        {'u': 250, 'v': 220, 'r': 22, 'color': (230, 230, 200)},
        {'u': 390, 'v': 260, 'r': 18, 'color': (225, 226, 225)},
        {'u': 320, 'v': 150, 'r': 20, 'color': (231, 228, 228)}]


def poses():
    return load_json(POSES, {})


SIM_TRUE = {'a4': -0.8, 'off1': 2.0, 'off2': -1.0}     # 시뮬: '실제 팔'은 입력한 치수와 이만큼 다름 (자동 보정 시험용)


_SIM_TRUE_KIN = {}


def sim_true_kin():
    """시뮬 '실제 팔' 치수 (처음 쓸 때의 설정값 + SIM_TRUE 차이로 고정, 설정을 바꿔도 안 바뀜)"""
    if not _SIM_TRUE_KIN:
        k = json.loads(json.dumps(cfg['kin']))
        k['a4'] += SIM_TRUE['a4']
        k['offset'][0] += SIM_TRUE['off1']
        k['offset'][1] += SIM_TRUE['off2']
        _SIM_TRUE_KIN.update(k)
    return _SIM_TRUE_KIN


def _sim_top_marker(img):
    """시뮬: 위 카메라에 그리퍼 위 ArUco 마커를 '실제 팔' 위치에 그림"""
    if calib['top'].H is None or not cfg.get('sim_marker', True):
        return
    k = sim_true_kin()
    if cap_on():                                         # 12-07 마커 상자: 원근 그대로 보이는 면들을 그림
        cxy_ = calib['top'].camera_xy((img.shape[1], img.shape[0]))
        if cxy_ is not None:
            core.render_cap(img, lambda x_, y_: calib['top'].table_to_px(x_, y_), cxy_, cam_height(),
                            [float(v) for v in arm.cmd[:4]], k, float(cfg['aruco'].get('dz_cm', 5.0)), SIM_TRUE.get('mount'), cfg['aruco'])
        return
    mx, my, mz = core.marker_point([float(v) for v in arm.cmd[:4]], k, float(cfg['aruco'].get('dz_cm', 5.0)), SIM_TRUE.get('mount'))   # 시뮬 '실제' 부착 어긋남
    cxy = calib['top'].camera_xy((img.shape[1], img.shape[0]))
    Hc = cam_height()
    if cxy is None or mz >= Hc:
        return
    fx, fy = cxy[0] + (mx - cxy[0]) * Hc / (Hc - mz), cxy[1] + (my - cxy[1]) * Hc / (Hc - mz)   # 높이 h 점이 보이는 바닥 위치
    p = calib['top'].table_to_px(fx, fy)
    if p is None:
        return
    s = 34
    m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cfg['aruco'].get('id', 0), s)
    u, v = int(p[0] - s / 2), int(p[1] - s / 2)
    if 6 <= u and u + s + 6 < img.shape[1] and 6 <= v and v + s + 6 < img.shape[0]:
        img[v - 6:v + s + 6, u - 6:u + s + 6] = 255
        img[v:v + s, u:u + s] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)


def _sim_wrist_render(img):
    """시뮬: 손목 카메라에 팔 끝 기준 물체 위치를 그림 (1cm = 12px)"""
    sc = cams['top'].sim_scene or []
    if calib['top'].H is None:
        return
    tx, ty, tz, _ = core.fk(arm.cmd[:4], cfg['kin'])
    yaw = math.atan2(ty, tx)
    for o in sc:
        ox, oy = calib['top'].px_to_table(o['u'], o['v'])
        dx, dy = ox - tx, oy - ty
        dr = dx * math.cos(yaw) + dy * math.sin(yaw)
        dt = -dx * math.sin(yaw) + dy * math.cos(yaw)
        u, v = 320 - 12 * dt, 240 - 12 * dr
        if 0 <= u < 640 and 0 <= v < 480:
            cv2.circle(img, (int(u), int(v)), 30, o.get('color', (220, 220, 220)), -1)


if args.sim:
    cams['wrist'].sim_render = _sim_wrist_render
    cams['top'].sim_render = _sim_top_marker


def category_of(name):
    """이름 → 재질. 학습한 6개는 설정 classes, 처음 보는 이름은 재질 규칙(core.material_of: 정확한 이름 → 복합 표현 → 재질 단어 → 모양 단어)"""
    z = cfg.get('zones', {}).get(name)
    if z:
        return z
    c = cfg['classes'].get(name)
    if c:
        return c['category']
    return core.material_of(name, cfg) or cfg.get('default_category', 'plastic')


def task2_on():
    """12-07 task2(다른 조 물체) 공용 집기를 쓰는가"""
    return str(cfg.get('task', 'task1')) == 'task2' and bool((cfg.get('task2_grasp') or {}).get('enabled', True))


def task2_height(o, safe=False):
    """task2 물체 높이 추정 → {'h_llm', 'h_persp', 'h_top'(접근·천천히 시작에 쓸 높이), 'src'}.
    여러 추정 중 '큰 값'(안전 쪽). 아무것도 없거나 safe(지난번 충돌)면 기본 높이(default_h)도 함께 고려"""
    tg = cfg.get('task2_grasp') or {}
    hl = (o.get('llm') or {}).get('height_cm') if tg.get('use_llm_h', True) else None
    hp = o.get('h_persp') if tg.get('use_persp_h', True) else None
    ests = [float(v) for v in (hl, hp) if v is not None]
    dflt = float(tg.get('default_h', 12.0))
    if not ests:
        h, src = dflt, '기본값 (추정 없음)'
    else:
        h = max(ests)
        src = ' · '.join(s for s, v in (('LLM', hl), ('원근', hp)) if v is not None)
        if safe:
            h, src = max(h, dflt), src + ' → 지난번 충돌이라 기본값 이상'
    h = min(h, float(tg.get('max_h', 22.0)))
    return {'h_llm': hl, 'h_persp': hp, 'h_top': round(h, 1), 'src': src}


def dims_active():
    """12-07 직접 잰 치수 적용: 규칙 탭 '물체 치수' 켜짐 + 과제가 task1(우리 조 물체)일 때만"""
    od = cfg.get('obj_dims') or {}
    return bool(od.get('enabled', False)) and str(cfg.get('task', 'task1')) == 'task1'


_DIMS_FORCE = {'on': False}             # 화면 미리보기: 꺼져 있어도 잰 값으로 계산해 보여 줄 때


def dims_overlay(name, c):
    """잰 값(obj_dims.values[name])을 기본 설정 위에 덮은 복사본. 야쿠르트 지름 → 누운 높이 = 지름 · 집는 높이 = 반지름, 컵 높이 → 선 컵 높이"""
    vals = ((cfg.get('obj_dims') or {}).get('values') or {}).get(name)
    if not vals:
        return c
    c = json.loads(json.dumps(c))
    for k, v in vals.items():
        d = c
        parts = k.split('.')
        for p_ in parts[:-1]:
            d = d.setdefault(p_, {})
        d[parts[-1]] = v
    if 'diameter_cm' in vals:
        c['lying_height'] = float(vals['diameter_cm'])
        c['lying_grasp_z'] = round(float(vals['diameter_cm']) / 2.0, 2)
    if 'cup_geom.h' in vals:
        c['height'] = float(vals['cup_geom.h'])
    c['dims_applied'] = True
    return c


def class_cfg(name, default=None):
    """물체별 높이·집는 높이 (처음 보는 물체는 unknown_class). 12-07: task1 + 물체 치수 켜짐이면 직접 잰 값을 덮어 씀"""
    c = cfg['classes'].get(name)
    if c:
        return dims_overlay(name, c) if (_DIMS_FORCE['on'] or dims_active()) else c
    return dict(default or cfg.get('unknown_class') or {'height': 4, 'grasp_z': 1.5, 'round': False, 'grip_close': 150})


def is_known(name):
    return name in cfg['classes']


LLM = LA.Assist()


def llm_run_id():
    """지금 LLM 답을 붙일 판 번호 (실제 시험·모의 시험이 돌고 있을 때만)"""
    au = globals().get('auto')
    return getattr(au, 'run_id', None) if au is not None and getattr(au, 'running', False) else None


def set_pose(o, lying, by):
    """12-08 자세 정하기 (자세 애매 → LLM 답 또는 두 번째 시도의 반대 자세): 선/누움에 맞춘 높이·집는 높이
    12-11: 요플레 누움은 컵 축(옆-옆)·쥐는 점까지 적용 (예전엔 높이만 바꿔 마스크 긴 축 = 테두리 방향 기준 → 뚜껑-바닥으로 잡힐 수 있음)"""
    is_cup_ = o.get('name') in ((cfg.get('lying_cup') or {}).get('classes') or ['yogurt_cup'])
    if lying and is_cup_ and ensure_cup_lie(o):
        apply_cup_lie(o)
    elif lying:
        cc0_ = class_cfg(o['name'])
        asp_ = max(float(cfg.get('lying_aspect', 1.7)) + 0.05,
                   float(cc0_.get('height', 4.0)) / max(1.0, float(cc0_.get('diameter_cm', 4.0) or 4.0)))
        _, pc = pose_of(o['name'], asp_)
        o.update(lying=True, eff_height=pc['height'], eff_grasp_z=pc['grasp_z'])
    else:
        o['lying'] = False
        for k in ('pose_applied', 'eff_height', 'eff_grasp_z'):
            o.pop(k, None)
        if is_cup_ and o.get('lying_cup'):
            # 12-11: 누운 컵으로 잡았다가 반대(선 컵)로 바꿀 때 누운 컵 쥐는 점 옮김·폭이 남지 않게
            for k in ('lying_cup', 'grasp_shift', 'grip_w', 'pose_name'):
                o.pop(k, None)
    o['pose_unsure'] = False
    o['pose_fix'] = 'lying' if lying else 'standing'
    o['pose_by'] = by


def llm_apply(objs):
    try:
        n = LLM.apply(objs, cfg, is_known, llm_run_id())
    except Exception:
        return 0
    if n:
        try:                                      # 12-11: LLM 이 재질을 바꿨으면 재질 자리 다시 확인 (이미 다 성공한 재질로는 못 감)
            if auto.running and not auto.single:
                material_cap(objs, vision)
        except Exception:
            pass
    try:                                          # 12-08: 자세 애매 → LLM 이 말한 자세 (확신도 ≥ min_conf)
        mc_ = float((cfg.get('llm_assist') or {}).get('min_conf', 0.6))
        for o in objs:
            l_ = o.get('llm') or {}
            ps_ = l_.get('pose')
            if float(l_.get('confidence', 0)) < mc_ or o.get('name') not in (cfg.get('pose_alt_classes') or ['yakult', 'yogurt_cup']):
                continue
            if o.get('pose_unsure') and ps_ in ('standing', 'upright', 'upside_down', 'lying'):
                set_pose(o, ps_ == 'lying', 'llm')
            if o.get('cup') is not None and not o.get('lying') and ps_ in ('upright', 'upside_down') and (o.get('kind_unsure') or o['cup'].get('kind') is None):
                o['cup']['kind'] = 'upright' if ps_ == 'upright' else 'inverted'     # 12-08: 선 컵 입구 위/뒤집힘을 LLM 으로
                o['kind_unsure'] = False
                o['kind_by'] = 'llm'
    except Exception:
        pass
    return n


def llm_log_write(r, items, run=None, mode=None):
    e = {'ts': time.time(), 'when': datetime.now().strftime('%m-%d %H:%M:%S'), 'run': run, 'mode': mode,
         'backend': r.get('backend'), 'ok': r.get('ok'), 'kind': r.get('kind'), 'error': r.get('error'), 'sec': r.get('sec'),
         'image': r.get('image'), 'items': [{k: it.get(k) for k in ('id', 'x', 'y', 'guess', 'truth', 'model_cat')} for it in items],
         'answers': {str(k): v for k, v in (r.get('answers') or {}).items()}, 'info': r.get('info')}
    with open(P('llm_log.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(e, ensure_ascii=False) + '\n')
    return e


def is_zone_name(name):
    return name in cfg.get('zones', {})


def pose_of(name, aspect, face=None):
    """물체 자세(서 있음/누움)와 그에 맞는 높이·집는 높이. 좌표 계산(원근 보정)과 접근 높이에 같은 값을 써요.
    색종이는 높이 0. 둥근 물체(야쿠르트·요플레)가 위에서 길쭉하게(aspect) 보이면 누운 것"""
    if is_zone_name(name):
        return False, {'height': 0.0, 'grasp_z': 0.0, 'round': False}
    cc = dict(class_cfg(name))
    lying = False
    # classes.<이름>.pose: "standing" = 항상 서 있음(누운 판정 안 함) / "lying" = 항상 누움 / 없거나 "auto" = 위 카메라 가로세로 비로 판정
    # (위 카메라에서 멀리 있는 세운 병은 옆면이 보여 길쭉해 보이므로, 세운 것만 다룰 땐 "standing" 으로 고정)
    force = str(cc.get('pose', 'auto')).lower()
    if force == 'standing':
        return False, cc
    bd = cc.get('box_dims')
    if isinstance(bd, dict) and bd.get('enabled', True) and not cc.get('round', True) and (aspect or face):
        # 상자 치수로 놓인 면 판정 (11-30): 세움 / 넓은 면 위 / 좁은 옆면 위 → 높이·집는 높이
        face, hh, gw = core.box_face_dims(bd, face) if face in ('standing', 'wide', 'narrow') else core.box_face(bd, aspect)
        cc['pose_name'] = {'standing': None, 'wide': 'box_wide', 'narrow': 'side'}[face]
        cc['box_face'] = face
        cc['box_grip_w'] = gw
        cc['pose_applied'] = True
        cc['height'] = hh
        if face == 'standing':
            cc['grasp_z'] = round(max(float(cc.get('grasp_z', 2.5)), hh - 2.5), 2)   # 손바닥이 윗면에 안 닿게 (손가락 약 3cm)
        else:
            cc['grasp_z'] = round(hh / 2.0, 2)       # 누운 상자: 높이 절반 → 기울어도 두 손가락이 옆면에
        return False, cc
    # 상자 모양(둥글지 않은) 물체: 옆면으로 누웠는지 (classes.<이름>.side_pose) — 마스크 긴/짧 비율로 판정
    sp = cc.get('side_pose')
    if isinstance(sp, dict) and not cc.get('round', True) and aspect:
        try:
            is_side = float(aspect) >= float(sp.get('min_aspect', 1.85))
        except (TypeError, ValueError):
            is_side = False
        if is_side:
            cc['pose_name'] = 'side'
            if sp.get('enabled', False):
                cc['pose_applied'] = True
                cc['height'] = float(sp.get('height', cc['height']))
                cc['grasp_z'] = float(sp.get('grasp_z', cc['grasp_z']))
        return False, cc
    if force == 'lying' and cc.get('round', True) and cc['height'] > 4:
        aspect = max(float(aspect or 0), cc['height'] / max(1.0, cc.get('diameter_cm', 4.0)))
    if aspect and cc.get('round', True) and (force == 'lying' or aspect > cfg.get('lying_aspect', 1.7)) and cc['height'] > 4:
        lying = True
        cc['height'] = cc.get('lying_height', round(cc['height'] / aspect, 1))
        cc['grasp_z'] = cc.get('lying_grasp_z', round(min(cc['grasp_z'], cc['height'] * 0.5), 1))
        lg = cfg.get('lying_round_grasp') or {}
        if lg.get('enabled', True):
            # 12-07 누운 병: 손가락 '끝'을 병 한가운데(반지름 높이)에 두면 손가락 면이 가운데보다 위를 쥠 → 위에서 잡힘·미끄러짐.
            #   손끝을 가운데보다 below_cm 아래로 → 손가락 면이 병의 가장 넓은 곳(가운데)을 감쌈. 테이블에서 min_z 위까지만
            cc['grasp_z'] = round(max(float(lg.get('min_z', 1.0)), cc['grasp_z'] - float(lg.get('below_cm', 0.8))), 2)
            cc['lying_low'] = True
        cc['round'] = False
    return lying, cc


def stand_fit(poly_px, cal, img, name):
    """위 카메라 마스크(px) → 테이블 cm 로 옮겨 core.pose_fit (선/누움). 카메라 위치는 렌즈 보정+기준점으로 계산, 없으면 화면 가운데 + 설정 높이"""
    try:
        P = np.asarray(poly_px, np.float64).reshape(-1, 2)
        if len(P) > 80:
            P = P[np.linspace(0, len(P) - 1, 80).astype(int)]
        pts = [cal.px_to_table(float(u), float(v)) for u, v in P]
        if any(q is None for q in pts):
            return None
        cp = cal.camera_pose()
        if cp is not None:
            cam = (cp[0], cp[1], cp[2])
        else:
            cxy = cal.camera_xy((img.shape[1], img.shape[0])) if img is not None else None
            if cxy is None:
                return None
            cam = (cxy[0], cxy[1], cam_height())
        cc0 = class_cfg(name)
        sc_ = cfg.get('stand_check') or {}
        r = core.pose_fit([[q[0], q[1]] for q in pts], cam, h=float(cc0.get('height', 7.5)), R=float(cc0.get('diameter_cm', 3.8)) / 2,
                          margin=float(sc_.get('margin', 0.08)), min_iou=float(sc_.get('min_iou', 0.65)))
        if r:
            r['cam_from'] = 'pose' if cp is not None else 'center'
        return r
    except Exception:
        return None


CUP_CACHE = {}


def grip_close_ms(cc=None):
    """12-09 그리퍼 닫는 시간(ms): 물체별 classes.<이름>.grip_close_ms > 공통 grip_close_ms (기본 250 = 예전 그대로).
    길게 = 천천히 닫음 (선 병·컵을 덜 밂, 대신 그만큼 느림)"""
    v = (cc or {}).get('grip_close_ms')
    if v in (None, ''):
        v = cfg.get('grip_close_ms', 250)
    try:
        return int(max(100, min(3000, float(v))))
    except (TypeError, ValueError):
        return 250


def cup_geom(name):
    g = dict(class_cfg(name).get('cup_geom') or {})
    return {'flange': float(g.get('flange', 6.8)), 'h': float(g.get('h', class_cfg(name).get('height', 5.5))),
            'rim': float(g.get('rim', 5.5)), 'bot': float(g.get('bot', 4.9))}


def lying_cup_pc(name):
    """누운 컵의 높이(맨 위 = 사각 테두리 위 변)와 쥐는 높이(몸통 가운데 = 가장 넓은 곳)"""
    lc_ = cfg.get('lying_cup') or {}
    g = cup_geom(name)
    f = float(lc_.get('grasp_frac', 0.65))
    z_axis = g['flange'] / 2 + (g['bot'] / 2 - g['flange'] / 2) * f     # 입구 쪽은 테두리 때문에 높고 바닥 쪽은 낮음
    cc = dict(class_cfg(name))
    cc.update(height=g['flange'], grasp_z=round(z_axis + float(lc_.get('grasp_dz', 0.1)), 2), round=False)
    return cc


def proj_px(cal, x, y, z, img_wh=(640, 480)):
    """테이블 좌표 (x, y) 의 높이 z 점이 위 카메라 화면 어디에 보이나 (px). 높은 점은 카메라 바로 아래에서 바깥쪽으로 보임"""
    cp_ = cal.camera_pose()
    cam_ = (cp_[0], cp_[1], cp_[2]) if cp_ is not None else None
    if cam_ is None:
        cxy_ = cal.camera_xy(img_wh)
        cam_ = None if cxy_ is None else (cxy_[0], cxy_[1], cam_height())
    if cam_ is not None and z and cam_[2] > float(z) + 1:
        k_ = cam_[2] / (cam_[2] - float(z))
        x, y = cam_[0] + (x - cam_[0]) * k_, cam_[1] + (y - cam_[1]) * k_
    return cal.table_to_px(x, y)


def mark_touching(objs, shape):
    """물체끼리 붙거나 겹치면 마스크 모양이 잘려 자세(선/누움, 컵 T자, 목 방향) 판정을 믿을 수 없음 →
    윤곽의 touch_frac 넘게 다른 물체 마스크에 닿으면 '자세 애매'(집으러 가서 손목 카메라로 확인), 세워 놓기 안 함.
    (관측 자세에선 그리퍼가 위 카메라를 가리지 않으니 가림은 물체끼리 겹침뿐)"""
    sc_ = cfg.get('stand_check') or {}
    lim = float(sc_.get('touch_frac', 0.15))
    items = [o for o in objs if o.get('poly') and len(o['poly']) >= 3 and not o.get('is_zone')]
    if len(items) < 2:
        return
    H, W = shape
    ms = []
    for o in items:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.asarray(o['poly'], np.int32).reshape(-1, 1, 2)], 1)
        ms.append(m)
    tot = np.sum(ms, axis=0)
    k = np.ones((7, 7), np.uint8)
    for o, m in zip(items, ms):
        others = cv2.dilate(((tot - m) > 0).astype(np.uint8), k)
        P = np.asarray(o['poly'], np.float32).reshape(-1, 2)
        pi = np.clip(P.astype(int), [0, 0], [W - 1, H - 1])
        fr = float(others[pi[:, 1], pi[:, 0]].mean())
        if fr <= 0.02:
            continue
        o['touch'] = round(fr, 2)
        if fr > lim and (o['name'] in (sc_.get('classes') or []) or o.get('cup')) and o.get('stand_by') != 'ring':
            o['pose_unsure'] = True
            if o.get('neck'):
                o['neck'] = dict(o['neck'], ok=False, touching=True)
                o.pop('neck_table', None)


def apply_cup_lie(o):
    """누운 컵 집기 값 넣기 (인식 단계 또는 손목 카메라 확인 뒤)"""
    cl = o.get('cup_lie') or {}
    lc_ = cfg.get('lying_cup') or {}
    pc = lying_cup_pc(o['name'])
    o.update(lying=True, pose_name='lying', eff_height=pc['height'], eff_grasp_z=pc['grasp_z'], axis_table=cl.get('axis_deg'),
             grasp_shift=cl.get('shift'), grip_open=float(lc_.get('open_servo', 10)), grip_w=cl.get('body_cm'),
             lying_cup={'axis_deg': cl.get('axis_deg'), 'grasp_frac': cl.get('grasp_frac'), 'body_cm': cl.get('body_cm')})
    return o


def pose_geom(pts, cam_xy, name):
    """12-08 ①원근: 테이블 좌표 마스크의 길쭉한 방향이 카메라 바깥(반지름) 방향과 얼마나 어긋났나, 길이가 '선 병' 예상과 '누운 병' 예상 중 어디에 가까운가"""
    P = np.asarray([q for q in pts if q is not None], float)
    if len(P) < 6 or cam_xy is None:
        return None
    c = P.mean(0)
    v = c - np.asarray(cam_xy[:2], float)
    r = float(np.linalg.norm(v))
    w_, V_ = np.linalg.eigh(np.cov((P - c).T))
    ax = V_[:, 1]
    sv, tv = (P - c) @ ax, (P - c) @ np.array([-ax[1], ax[0]])
    L, W = float(sv.max() - sv.min()), float(tv.max() - tv.min())
    off = None if r < 1.0 else math.degrees(math.acos(min(1.0, abs(float(ax @ (v / r))))))
    cc = class_cfg(name)
    h, D = float(cc.get('height', 7.5)), float(cc.get('diameter_cm', 3.8))
    H = cam_height()
    return {'L': round(L, 2), 'W': round(W, 2), 'asp': round(L / max(0.1, W), 2), 'off': None if off is None else round(off, 1),
            'r': round(r, 1), 'pred_stand': round(D + h * r / max(1.0, H - h), 2), 'pred_lie': round(h, 2)}


def cup_pose(poly_px, cal, img, name):
    """요플레 컵: 'lying'(누움, T자) / 'standing'(서 있음, 사각형) / 'unsure'.
    1) 모양: 넓이 ÷ 감싸는 최소 사각형 넓이(fill), 넓이 ÷ 볼록 껍질 넓이(solidity)
       우리 사진: 선 컵 fill 0.77~0.99·solidity 0.92~1.0, 누운 컵 fill 0.64~0.77·solidity 0.87~0.94 (가려진 것 제외)
    2) 누움이면 카메라 원근까지 그린 'T자 모양'을 돌려 가며 맞춰 입구→바닥 방향을 찾음 (겹침 min_iou 미만이면 unsure)
    3) 서 있으면 입구 위/뒤집힘: 모양 맞추기 + 가운데 밝기 (입구 = 안쪽 그늘로 어두움, 바닥 = 밝음) 둘이 같을 때만"""
    lc_ = cfg.get('lying_cup') or {}
    P = np.asarray(poly_px, np.float32).reshape(-1, 2)
    if len(P) < 5:
        return None
    A = float(cv2.contourArea(P))
    rect = cv2.minAreaRect(P)
    fill = A / max(1e-6, rect[1][0] * rect[1][1])
    sol = A / max(1e-6, float(cv2.contourArea(cv2.convexHull(P))))
    key = (name, int(rect[0][0] / 3), int(rect[0][1] / 3), int(A / 40))
    if key in CUP_CACHE:
        return CUP_CACHE[key]
    # 12-08: fill 은 '확실한 구간'에서만 (우리 사진: 누운 컵 0.64~0.77, 선 컵 0.77~0.99 → 경계가 붙어 있음)
    #   fill ≥ fill_sure_stand(0.82) → 선 컵 · ≤ fill_sure_lie(0.74) → 누운 컵 · 그 사이는 원근 모양 맞추기 점수로
    if fill <= float(lc_.get('fill_sure_lie', 0.74)):
        pose = 'lying'
    elif fill >= float(lc_.get('fill_sure_stand', 0.82)):
        pose = 'standing'
    else:
        pose = 'unsure'
    out = {'pose': pose, 'fill': round(fill, 3), 'solidity': round(sol, 3), 'pose_by': 'fill' if pose != 'unsure' else None}
    try:
        Q = P[np.linspace(0, len(P) - 1, min(len(P), 80)).astype(int)]
        pts = [cal.px_to_table(float(u), float(v)) for u, v in Q]
        cp = cal.camera_pose()
        if cp is not None:
            cam = (cp[0], cp[1], cp[2])
        else:
            cxy = cal.camera_xy((img.shape[1], img.shape[0])) if img is not None else None
            cam = None if cxy is None else (cxy[0], cxy[1], cam_height())
        g = cup_geom(name)
        if cam is not None and not any(q is None for q in pts):
            kinds = ('lying',) if pose == 'lying' else ('upright', 'inverted') if pose == 'standing' else ('upright', 'inverted', 'lying')
            r = core.cup_fit([[q[0], q[1]] for q in pts], cam, g, kinds=kinds)
            if r and pose == 'unsure':
                # 경계 구간: 누운 컵 모양 vs 선 컵(입구 위·뒤집힘 중 나은 것) 모양 겹침 차이가 iou_margin(0.05) 이상이면 그쪽
                il_ = float(r['iou'].get('lying', 0) or 0)
                is_ = max(float(r['iou'].get('upright', 0) or 0), float(r['iou'].get('inverted', 0) or 0))
                mg_ = float(lc_.get('iou_margin', 0.05))
                out['iou_gap'] = round(il_ - is_, 3)
                if il_ - is_ >= mg_ and il_ >= float(lc_.get('min_iou', 0.6)):
                    pose = out['pose'] = 'lying'
                    out['pose_by'] = 'shape'
                elif is_ - il_ >= mg_:
                    pose = out['pose'] = 'standing'
                    out['pose_by'] = 'shape'
            if r:
                out['iou'] = r['iou']
                if pose in ('lying', 'unsure') and r.get('axis_deg') is not None:
                    if r['iou']['lying'] < float(lc_.get('min_iou', 0.6)):
                        out['pose'] = 'unsure'
                        out['why'] = 'T자 모양과 덜 맞음 (가려짐?)'
                    f = float(lc_.get('grasp_frac', 0.65))
                    a = math.radians(r['axis_deg'])
                    e = np.array([math.cos(a), math.sin(a)])
                    gp = np.array(r['rim_xy']) + e * f * g['h']
                    out.update(axis_deg=r['axis_deg'], rim_xy=r['rim_xy'], grasp_xy=[round(float(gp[0]), 2), round(float(gp[1]), 2)],
                               grasp_frac=f, body_cm=round(g['rim'] + (g['bot'] - g['rim']) * f, 2))
                if pose == 'standing':
                    d_ = r['iou']['upright'] - r['iou']['inverted']
                    br = None
                    if img is not None:
                        gry = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                        mk = np.zeros(gry.shape[:2], np.uint8)
                        cv2.fillPoly(mk, [P.astype(np.int32)], 1)
                        inner = np.zeros_like(mk)
                        cv2.circle(inner, (int(rect[0][0]), int(rect[0][1])), max(2, int(min(rect[1]) * 0.22)), 1, -1)
                        ring = mk & (1 - cv2.dilate(inner, np.ones((9, 9), np.uint8)))
                        if inner.any() and ring.any():
                            br = float(gry[inner > 0].mean()) / max(1.0, float(gry[ring > 0].mean()))
                    out['bright'] = None if br is None else round(br, 2)
                    if r.get('stand_xy'):
                        out['stand_xy'] = r['stand_xy']
                    # 12-08: 원근 시차(모양 맞추기 차이 d_)가 뚜렷하면 밝기와 관계없이 결정, 보통이면 밝기가 반대만 아니면, 작으면 밝기로
                    ds_, dm_ = float(lc_.get('kind_strong', 0.05)), float(lc_.get('kind_min', 0.015))
                    up_ = (d_ >= ds_) or (d_ >= dm_ and (br is None or br < 1.05)) or (abs(d_) < dm_ and br is not None and br < 0.9)
                    inv_ = (d_ <= -ds_) or (d_ <= -dm_ and (br is None or br > 0.97)) or (abs(d_) < dm_ and br is not None and br > 1.12)
                    out['kind'] = 'upright' if up_ else 'inverted' if inv_ else None
    except Exception as e:
        out['err'] = str(e)[:80]
    if out['pose'] == 'lying' and out.get('axis_deg') is None:
        out['pose'] = 'unsure'
    if len(CUP_CACHE) > 300:
        CUP_CACHE.clear()
    CUP_CACHE[key] = out
    return out


def cup_lie_fit(poly_px, cal, shape_wh, name):
    """12-11: 누운 컵 T자 모양 맞추기만 따로 (분류기·LLM·두 번째 시도 반대 자세가 '누움'으로 정했는데
    cup_pose 가 선 컵 모양만 맞춰서 컵 축이 없을 때). 반환 {'axis_deg','rim_xy','grasp_xy','grasp_frac','body_cm','iou'} 또는 None"""
    try:
        P = np.asarray(poly_px, np.float32).reshape(-1, 2)
        if len(P) < 5 or cal is None or getattr(cal, 'H', None) is None:
            return None
        key = ('lie', name, int(P[:, 0].mean() / 3), int(P[:, 1].mean() / 3), int(float(cv2.contourArea(P)) / 40))
        if key in CUP_CACHE:
            return CUP_CACHE[key]
        Q = P[np.linspace(0, len(P) - 1, min(len(P), 80)).astype(int)]
        pts = [cal.px_to_table(float(u), float(v)) for u, v in Q]
        if any(q is None for q in pts):
            return None
        cp = cal.camera_pose()
        if cp is not None:
            cam = (cp[0], cp[1], cp[2])
        else:
            cxy = cal.camera_xy(tuple(shape_wh)) if shape_wh else None
            cam = None if cxy is None else (cxy[0], cxy[1], cam_height())
        if cam is None:
            return None
        g = cup_geom(name)
        r = core.cup_fit([[q[0], q[1]] for q in pts], cam, g, kinds=('lying',))
        if not r or r.get('axis_deg') is None:
            return None
        f = float((cfg.get('lying_cup') or {}).get('grasp_frac', 0.65))
        a = math.radians(r['axis_deg'])
        gp = np.array(r['rim_xy']) + np.array([math.cos(a), math.sin(a)]) * f * g['h']
        out = {'axis_deg': r['axis_deg'], 'rim_xy': r['rim_xy'], 'grasp_xy': [round(float(gp[0]), 2), round(float(gp[1]), 2)],
               'grasp_frac': f, 'body_cm': round(g['rim'] + (g['bot'] - g['rim']) * f, 2), 'iou': r['iou'].get('lying')}
        if len(CUP_CACHE) > 300:
            CUP_CACHE.clear()
        CUP_CACHE[key] = out
        return out
    except Exception:
        return None


def ensure_cup_lie(o):
    """12-11: 누운 컵으로 정해진 요플레에 컵 축(옆-옆으로 잡는 방향)·쥐는 점이 있게. 없으면 지금 화면 마스크로 T자 맞추기.
    끝내 못 구하면 False (그때는 마스크 긴 축 기준 — 테두리 방향이 길게 잡히면 뚜껑-바닥으로 잡힐 수 있음)"""
    if o.get('cup_lie') and o['cup_lie'].get('axis_deg') is not None:
        return True
    if o.get('poly') is None or o.get('x') is None:
        return False
    lf = cup_lie_fit(o['poly'], calib.get('top'), o.get('img_wh'), o['name'])
    if not lf:
        return False
    o['cup_lie'] = {'axis_deg': lf['axis_deg'], 'shift': [round(lf['grasp_xy'][0] - float(o['x']), 2), round(lf['grasp_xy'][1] - float(o['y']), 2)],
                    'body_cm': lf['body_cm'], 'grasp_frac': lf['grasp_frac'], 'iou': lf.get('iou'), 'late': True}
    return True


ZONE_BGR = {'red_zone': (0, 0, 255), 'green_zone': (0, 200, 0), 'blue_zone': (255, 80, 0)}


class _CatColor:
    """분류 → 그림 색 = 그 분류를 받는 색종이 색 (설정 zones 를 따라감)"""
    def get(self, cat, default=None):
        for zn, c in (cfg.get('zones', {}) or {}).items():
            if c == cat and zn in ZONE_BGR:
                return ZONE_BGR[zn]
        return default


CAT_COLOR = _CatColor()
START_LOCK = threading.RLock()         # 시작 버튼 두 번 누름 → 두 요청이 동시에 '실행 중 아님'을 보고 둘 다 시작하는 것 방지
ACT_TEST = {'running': False}


class AnyEvent:
    """여러 Event 중 하나라도 켜지면 켜진 것으로 (ACT 에 정지 + 건너뛰기를 함께 전달)"""
    def __init__(self, *evs):
        self.evs = evs

    def is_set(self):
        return any(e.is_set() for e in self.evs)

    def set(self):
        for e in self.evs:
            e.set()


MANUAL = {'what': None, 'tid': None}      # 팔을 몇 초 이상 움직이는 보조 버튼(기준 사진·떨림 시험·물체 위로 이동 등) 실행 중


def busy_reason(except_=()):
    """지금 팔을 쓰는 작업이 있으면 그 이유 (시작 버튼·팔을 움직이는 모든 버튼이 상태를 바꾸기 전에 이것부터 확인)"""
    if 'manual' not in except_ and MANUAL['what'] and MANUAL['tid'] != threading.get_ident():
        return f"{MANUAL['what']} 중이에요"
    if 'auto' not in except_ and auto.running:
        return '자동 분류/모의 시험/집기 시험이 실행 중이에요'
    if 'autocal' not in except_ and autocal.running:
        return '자동 위치 보정이 실행 중이에요'
    if 'autocal' not in except_ and getattr(placecal, 'running', False):
        return '놓고 보기 보정이 실행 중이에요'
    if 'act' not in except_ and ACT_TEST['running']:
        return 'ACT 시험이 실행 중이에요'
    if 'rec' not in except_ and (recorder.running or REC_OPT.get('pending')):
        return '시연 녹화 중이에요'
    return None
def save_image(path, img, params=None):
    """사진 저장 + 확인: cv2.imwrite 는 실패해도 예외 없이 False → 임시 파일에 쓰고 다시 읽혀야 교체 (예전엔 실패해도 '저장 완료')"""
    if img is None:
        return False
    ext = os.path.splitext(path)[1] or '.png'
    tmp = path + '.tmp' + ext
    try:
        ok = cv2.imwrite(tmp, img, params or [])
        if not ok or not os.path.exists(tmp) or os.path.getsize(tmp) == 0 or cv2.imread(tmp) is None:
            raise IOError('write failed')
        os.replace(tmp, path)
        return True
    except Exception:
        try:
            os.remove(tmp)
        except Exception:
            pass
        return False


CAT_KO = {'paper': '종이', 'vinyl': '비닐', 'plastic': '플라스틱'}


# ============================================================================= 비전 워커
ZONES = load_json(P('zones_seen.json'), {})      # 분류 → 마지막으로 인식한 구역 위치


def _cm_per_px(cal, cx, cy, ang):
    """화면 (cx, cy) 근처에서 1px = 몇 cm (물체 축 방향으로 20px 떨어진 두 점을 테이블 좌표로)"""
    a = math.radians(ang or 0.0)
    p1 = cal.px_to_table(cx, cy)
    p2 = cal.px_to_table(cx + 20 * math.cos(a), cy + 20 * math.sin(a))
    if not p1 or not p2:
        return None
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / 20.0


def zone_side_cm(dets, cal):
    """이번 화면의 색종이 한 변 길이(cm) 중앙값. 없으면 마지막으로 본 값(ZONES), 그것도 없으면 None"""
    sides = []
    for d in dets:
        if not is_zone_name(d.get('name', '')) or not d.get('poly'):
            continue
        mg = core.mask_geometry(d['poly'])
        if not mg:
            continue
        cx, cy, ang, short_px, long_px = mg
        k = _cm_per_px(cal, cx, cy, ang)
        if k:
            sides.append((long_px + short_px) / 2 * k)
    if not sides:
        sides = [(z.get('len_cm') + z.get('wid_cm')) / 2 for z in ZONES.values() if z.get('len_cm') and z.get('wid_cm')]
    return float(np.median(sides)) if sides else None


def paper_size_rule(o, d, mg, cal, zone_cm, grip_boxes):
    """구겨진 종이 크기 보조 규칙. 위에서 본 크기가 색종이만 하고 거의 정사각형이면, 요거트컵 등으로 본 것을 paper_ball 로.
    모델이 아주 자신 있거나, 마스크가 없거나, 그리퍼에 가려 있으면 손대지 않음. 바꾸면 o 를 고치고 True"""
    rc = cfg.get('paper_size_rule', {}) or {}
    if not rc.get('enabled', True) or not mg or d.get('name') not in (rc.get('from') or []):
        return False
    if float(d.get('conf', 0)) >= float(rc.get('max_conf', 0.85)):
        return False
    b = d.get('box')
    if b and grip_boxes:
        area = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        for g in grip_boxes:
            iw = max(0.0, min(b[2], g[2]) - max(b[0], g[0]))
            ih = max(0.0, min(b[3], g[3]) - max(b[1], g[1]))
            if iw * ih / area > float(rc.get('gripper_overlap', 0.1)):
                return False
    cx, cy, ang, short_px, long_px = mg
    asp = long_px / max(1.0, short_px)
    if asp > float(rc.get('max_aspect', 1.25)):
        return False
    k = _cm_per_px(cal, cx, cy, ang)
    if not k:
        return False
    len_cm = long_px * k
    if zone_cm:
        ok = len_cm / zone_cm <= float(rc.get('max_len_zone', 1.15))
    else:
        ok = len_cm <= float(rc.get('max_len_cm', 4.5))
    if not ok:
        return False
    o['size_rule'] = {'from': d['name'], 'conf': round(float(d.get('conf', 0)), 2), 'len_cm': round(len_cm, 1),
                      'zone_cm': None if zone_cm is None else round(zone_cm, 1), 'aspect': round(asp, 2)}
    o['name'] = 'paper_ball'
    o['category'] = category_of('paper_ball')
    return True


def shape_sim(len_cm, aspect, zone_cm, cls):
    """위에서 본 모양이 그 이름의 대표 모양(one_each.shape_ref: [긴 변 ÷ 색종이 한 변, 긴/짧])과 얼마나 비슷한지 (1 = 같음)"""
    r = ((cfg.get('one_each', {}) or {}).get('shape_ref', {}) or {}).get(cls)
    if not r or not len_cm or not zone_cm:
        return 0.0
    lz = len_cm / zone_cm
    asp = max(float(aspect or 1.0), 1.0)
    d2 = math.log(lz / r[0]) ** 2 + math.log(asp / max(r[1], 1.0)) ** 2
    return math.exp(-d2 / 0.18)


def material_cap(objs, vis, zone_cm=None):
    """12-07 재질 자리 확정 (small·full 모두, 실제 시험·모의 시험 판에서 특히):
    재질별 남은 개수 = 시험 개수(small 각 1 / full 각 2) − 색종이 안 물체 − 이번 판에 성공 확인된 물체(안 보여도).
    남은 개수보다 그 재질로 본 물체가 많으면 신뢰도 낮은 것부터 '아직 자리가 남은 재질'로 바꿈 (소거법).
    예) small 에서 비닐 성공 → 비닐 0개 남음 → 비닐로 보이는 야쿠르트는 플라스틱/종이 중 표가 더 큰 쪽으로.
        full 에서 비닐 1개 성공 → 비닐 1개 남음. LLM 재질 답보다 나중에 적용 (다 찬 재질은 LLM 이 말해도 안 씀)"""
    if not rule('dup_fix') or not (cfg.get('mat_cap') or {}).get('enabled', True):
        return []
    items = [o for o in objs if not o.get('is_zone') and 'x' in o]
    if not items:
        return []
    quota = one_each_quota()
    used = {m: 0 for m in quota}
    seen_in = []
    for o in items:
        if o.get('in_zone'):
            m = o['in_zone']                      # 12-09 B: 색종이 안 물체는 '그 색종이 재질' 자리 (이름이 달라 보여도)
            seen_in.append(m)
            if m in used:
                used[m] += 1
    pcats_ = list(getattr(vis, 'run_placed_cats', None) or [])
    for i_, nm in enumerate(list(getattr(vis, 'run_placed', None) or [])):
        m = pcats_[i_] if i_ < len(pcats_) and pcats_[i_] else category_of(nm)
        if m in seen_in:                          # 12-09 B: 놓은 물체와 색종이 안 물체는 재질로 맞춤 (이름이 달라도 같은 물체)
            seen_in.remove(m)
            continue
        if m in used:
            used[m] += 1
    left = {m: max(0, int(quota[m]) - used[m]) for m in quota}
    by = {m: [] for m in quota}
    for o in items:
        if o.get('in_zone'):
            continue
        m = o.get('category') or category_of(o['name'])
        if m in by:
            by[m].append(o)
    over = []
    for m, lst in by.items():
        lst.sort(key=lambda o: -float(o.get('conf', 0)))
        over += [(o, m) for o in lst[left[m]:]]
    short = {m: left[m] - len(by[m]) for m in quota if left[m] > len(by[m])}
    if not over or not short:
        return []
    classes = list(cfg['classes'])
    changed = []
    lock_c = float((cfg.get('dup_fix') or {}).get('lock_conf', 0.85))
    for o, m in sorted(over, key=lambda t: float(t[0].get('conf', 0))):
        cand = [k for k, v in short.items() if v > 0]
        if not cand:
            break
        sc = _vote_scores(o)
        if o.get('box') and getattr(vis, '_low_cache', None):
            b = o['box']
            for d in vis._low_cache[1] or []:
                db = d.get('box')
                if not db:
                    continue
                iw = max(0.0, min(b[2], db[2]) - max(b[0], db[0]))
                ih = max(0.0, min(b[3], db[3]) - max(b[1], db[1]))
                u_ = (b[2] - b[0]) * (b[3] - b[1]) + (db[2] - db[0]) * (db[3] - db[1]) - iw * ih
                if u_ > 0 and iw * ih / u_ >= 0.3:
                    for nm2, cf in [(d['name'], float(d.get('conf', 0)))] + [(a['name'], float(a.get('conf', 0))) for a in d.get('alt') or []]:
                        sc[nm2] = max(sc.get(nm2, 0.0), cf)

        def ms(k):
            return max([sc.get(c, 0.0) for c in classes if category_of(c) == k] or [0.0])
        k = max(cand, key=lambda k: (ms(k), short[k]))
        short[k] -= 1
        info = {'by': f'{m} 자리 다 참 (남은 {left[m]}개) → {k} (소거법)', 'score': round(ms(k), 2)}
        if o['name'] in classes:
            names = [c for c in classes if category_of(c) == k]
            new = max(names, key=lambda c: (sc.get(c, 0.0), shape_sim(o.get('len_cm'), o.get('aspect'), zone_cm, c)))
            vis._relabel(o, new, info)
        else:                                         # 처음 보는 이름: 이름은 두고 재질만
            o['dup_fix'] = {'from': o['name'], 'to': o['name'], **info}
            o['category'] = k
        if o.get('llm'):
            o['llm']['capped'] = True
        o['mat_cap'] = {'from': m, 'to': k}
        changed.append({'name': o['name'], 'from': m, 'to': k, 'x': o.get('x'), 'y': o.get('y')})
    return changed


def blob_guess(b, missing, zone_cm):
    """인식 안 된 덩어리 b 의 이름 추정. 크기가 물체 범위 밖이면 (None, 이유).
    남은 이름이 1개면 그것, 종이 크기 규칙에 맞으면 paper_ball, 아니면 모양이 가장 가까운 남은 이름"""
    bc = cfg.get('blob_pick', {}) or {}
    if not missing:
        return None, '남은 이름 없음'
    L, asp = b.get('len_cm'), float(b.get('aspect') or 1.0)
    if not L:
        return None, '크기 모름 (캘리브레이션 필요)'
    if asp > float(bc.get('max_aspect', 4.0)):
        return None, f'너무 가늘고 김 (긴/짧 {asp:.1f})'
    if zone_cm:
        lz = L / zone_cm
        if not (float(bc.get('min_len_zone', 0.6)) <= lz <= float(bc.get('max_len_zone', 4.0))):
            return None, f'물체 크기 범위 밖 (색종이 × {lz:.2f})'
    elif not (float(bc.get('min_len_cm', 2.0)) <= L <= float(bc.get('max_len_cm', 14.0))):
        return None, f'물체 크기 범위 밖 ({L:.1f}cm)'
    if len(missing) == 1:
        return missing[0], '남은 이름 1개'
    pr = cfg.get('paper_size_rule', {}) or {}
    if 'paper_ball' in missing and asp <= float(pr.get('max_aspect', 1.25)) and (
            (zone_cm and L / zone_cm <= float(pr.get('max_len_zone', 1.15))) or (not zone_cm and L <= float(pr.get('max_len_cm', 4.5)))):
        return 'paper_ball', '종이 크기 규칙'
    sims = sorted(((shape_sim(L, asp, zone_cm, c), c) for c in missing), reverse=True)
    if sims[0][0] >= float(bc.get('min_sim', 0.05)):
        return sims[0][1], f'모양 {sims[0][0]:.2f}'
    cats = {category_of(c) for c in missing}
    if len(cats) == 1:                       # 모양은 애매해도 남은 이름이 모두 같은 재질이면 구역은 확실
        return missing[0], '남은 이름 재질 같음'
    return None, '모양이 애매하고 남은 재질이 갈림'


def _vote_scores(o):
    """물체가 투표에서 이름별로 받은 점수: name_votes (없으면 conf×표수) + 같은 화면 중복 검출의 진 이름(alt)"""
    sc = dict(o.get('name_votes') or {})
    if not sc:
        k = 1
        try:
            k = int(str(o.get('votes', '1/1')).split('/')[0])
        except ValueError:
            pass
        sc = {o['name']: float(o.get('conf', 0)) * k}
    for a in o.get('alt') or []:
        sc[a['name']] = sc.get(a['name'], 0) + float(a.get('conf', 0))
    return sc


# ============================================================================= 규칙 탭 (켜기/끄기 · 시험 권장값)
# path = 설정 경로 ('a.b'), kind = bool/num/select, exam = 시험 모드 값 (None = 바꾸지 않음), why = 한 줄 설명
RULES = [
    # 인식
    ('인식', 'conf', '인식 신뢰도 문턱', 'num', None, '이보다 낮은 검출은 버림 (기본 0.5)'),
    ('인식', 'vote.enabled', '여러 장 투표', 'bool', True, '새 화면 4장 중 3장 이상 같은 자리에 보인 물체만'),
    ('인식', 'dedup_iou', '같은 자리 두 이름 정리', 'num', None, '한 물체를 두 이름으로 본 경우 신뢰도 높은 쪽만 (0 = 끔)'),
    ('인식', 'paper_size_rule.enabled', '구겨진 종이 크기 규칙', 'bool', True, '색종이만 하고 정사각형에 가까우면 paper_ball'),
    ('인식', 'one_each.enabled', '재질별 개수 규칙', 'bool', True, '시험 세트 수(small: 재질별 1개)를 넘는 재질의 가장 의심스러운 물체를 모자란 재질로'),
    ('인식', 'rules.dup_fix', '이름 다시 정하기 (중복·재질 개수·소거법)', 'bool', True, '시험 물체(서로 다른 종류)가 같은 이름으로 2개 이상이면 신뢰도 가장 높은 것만 그 이름, 나머지는 안 나온 이름 중 그 자리 신뢰도가 가장 높은 이름으로 (근거 없고 남은 이름 1개면 그 이름)'),
    ('인식', 'rules.recover_missing', '빠진 종류 다시 찾기', 'bool', True, '기대 수보다 적게 보이면 빠진 종류만 낮은 문턱(0.1)으로 + 확대 재검출'),
    ('인식', 'empty_recheck.max', '후보 없음 → 다시 관측 횟수', 'num', 2, '색종이 안 확인 수가 시험 수보다 적으면 문턱 ×0.7 로 다시'),
    ('인식', 'blob_pick.enabled', '인식 안 된 덩어리 집기', 'bool', True, '빈 테이블 사진과 다른 덩어리를 남은 이름으로 추정 (재질별 개수 규칙이 켜졌을 때)'),
    ('시험', 'task', '과제: task1 우리 조 / task2 다른 조', 'select:task1,task2', None, 'task1 = 우리 조 물체 (직접 잰 치수를 켜면 사용) / task2 = 다른 조 물체 (잰 치수 안 씀). 실시간·자동 탭 실제 시험 카드에서도 고를 수 있음'),
    ('집기', 'task2_grasp.enabled', 'task2 공용 집기 (높이 모름 → 닿으면 멈춤)', 'bool', True, 'task2(다른 조)에서는 우리 물체 전용 높이·집기 대신: LLM·원근으로 높이 대략 추정 → 높게 접근 → 예상 윗면 3cm 위부터 조금씩 내려가 손이 닿으면 멈춰 쥠 (안 닿으면 바닥 1cm). 최대로 벌림'),
    ('집기', 'task2_grasp.default_h', 'task2: 높이 추정이 없을 때 가정할 높이 (cm)', 'num', 12, '추정이 없거나 지난번 충돌했을 때 이 높이 위부터 더듬음 (높을수록 안전하지만 느림)'),
    ('집기', 'grip_jog_mult', '게임패드 그리퍼 속도 배수 (×)', 'num', 3, '12-11: 게임패드로 그리퍼(J6)를 여닫을 때 이동 step 의 몇 배로 움직일지. 팔 관절 속도는 그대로. 시연 녹화 때 닫는 시간 단축'),
    ('집기', 'task2_grasp.close', 'task2 쥐는 힘: 닫는 최대 각도 (°)', 'num', 178, '12-11: 다른 조 물체는 이 각도까지 닫다가 막히면 그 자리 + 조이기. 예전엔 처음 보는 물체 기본 150°(손가락 틈 1.6cm)라 얇은 봉지는 덜 쥠'),
    ('집기', 'task2_grasp.squeeze', 'task2 쥐는 힘: 막힌 뒤 조이기 (°)', 'num', 12, '12-11: 클수록 세게. 컵·병이 미끄러지면 올리기 (실패할 때마다 조금씩 더 조이는 기능은 그대로)'),
    ('인식', 'llm_assist.task1', 'LLM 재질 보조: task1(우리 조)에서 사용', 'bool', None, '위 LLM 재질 보조가 켜져 있을 때 task1 에서 씀'),
    ('인식', 'llm_assist.task2', 'LLM 재질 보조: task2(다른 조)에서 사용', 'bool', None, '위 LLM 재질 보조가 켜져 있을 때 task2 에서 씀 (처음 보는 물체가 많아 효과가 큼)'),
    ('인식', 'llm_assist.enabled', 'LLM 재질 보조 (외부 Claude)', 'bool', False, '처음 보는 물체·신뢰도 낮은 물체의 재질만 Claude 에게 물어봄 (위치·집기·순서는 우리 코드). 판마다 최대 2번, 답이 없거나 깨지면 원래 방식으로 계속. 시험 준비 탭에서 방식·벤치마크'),
    ('인식', 'open_vocab.enabled', '예비 인식기 (YOLOE)', 'bool', None, '우리 모델이 자신 없을 때 보조 (Pi 에서 느림)'),
    ('인식', 'rules.wrist_rename', '손목 카메라로 이름 바꾸기', 'bool', False, '신뢰도 낮으면 물체 바로 위에서 다시 보고 이름 바꿈 (가까워서 오히려 틀리기도 함)'),
    # 위치
    ('위치', 'center_h_frac', '물체 중심 높이 비율', 'num', None, '위 카메라 원근 보정: 물체 높이 × 이 비율 높이로 봄 (시뮬레이션 최적 0.6)'),
    ('위치', 'wrist_align.enabled', '손목 카메라 미세 보정', 'bool', False, '기본 끔: 지금 모델(위 카메라 사진으로 학습)은 손목 화면에서 거의 인식 못 해 기다림만 생김. 손목 사진으로 다시 학습하면 켜기'),
    ('위치', 'ik_correction', '오차 보정표', 'bool', None, '자동 위치 보정으로 잰 팔 오차를 빼서 이동'),
    ('위치', 'grasp_learn.enabled', '집기 위치 학습', 'bool', None, '성공한 집기 위치 오프셋을 물체별로 기억'),
    # 집기
    ('집기', 'grasp_rules.enabled', '자세·크기별 집기 계획', 'bool', True, '넓은 컵 벽 잡기 / 키 큰 병 위쪽 / 넓은 상자 최대 열기'),
    ('집기', 'tilt_grasp.enabled', '선 야쿠르트 비스듬히 잡기', 'bool', True, '경로 전체 관절 여유로 기울기 선택, 손바닥이 병 위에 안 닿게 (일반 규칙보다 먼저)'),
    ('집기', 'grip_fixed.base_first', '첫 시도는 모든 물체 기본 규칙', 'bool', True, '비닐·과자봉지도 첫 시도에 더 눌러 쥐기 안 함 (집는 높이 = 물체 설정 grasp_z)'),
    ('집기', 'grip_fixed.enabled', '손가락 방향·위치 = 화면 핑크 선·흰 +', 'bool', True, '다시 시도해도 손목 90° 돌리기·옆으로 옮기기 안 함 (높이만 바꿔 다시)'),
    ('집기', 'box_grasp.enabled', '누운 종이팩: 가장 가파른 기울기 + 높이 절반 + 빠듯하면 최대 벌림', 'bool', True, '종이팩 치수(classes.carton.box_dims)로 놓인 면을 판정해 높이를 정하고, 0.5° 단위로 가장 세운 기울기로 내려가 손가락 선 기울기를 줄임'),
    ('집기', 'marker_servo.enabled', '마커로 바로잡기 (누운 종이팩 집기 직전)', 'bool', True, '그리퍼 위 ArUco 마커를 떼지 않고 두면: 종이팩 위(접근 높이)에서 위 카메라로 실제 손끝 위치를 재서 어긋난 만큼 옮긴 뒤 내려감 (최대 2번, 약 1~2초). 마커가 2번 연속 안 보이면 그 판은 자동으로 끔'),
    ('집기', 'box_grasp.prefer_low', '누운 종이팩: 바닥 쪽으로 최대한 내려가 잡기', 'bool', True, '12-11: 손가락 여유가 최고와 거의 같은(low_tol_cm 0.15cm 이내) 높이 중 가장 낮은 높이로 (손가락 끝이 테이블 0.3cm 위, 손바닥이 윗면에 안 닿는 범위 안). 끄면 예전처럼 여유 최대 + 높이 절반 근처'),
    ('집기', 'box_grasp.low_first', '누운 종이팩(넓은 면 위): 1번째 = 바닥 잡기 (손목을 먼 쪽으로 기울여 가까운 손가락을 바닥까지)', 'bool', True, '12-11: 손목(4번 서보)을 로봇 기준 먼 쪽으로 기울여 가까운 손가락 끝이 바닥 0.2~0.7cm, 먼 손가락은 먼 옆면 또는 윗면 먼 모서리 → 대각선으로 쥠. 손가락이 로봇 앞뒤로 닫히는 방향(종이팩 긴 변이 로봇을 가로지름)일 때만 계산됨. 실패하면 다음 시도는 예전 똑바로 ↔ 꼬집기'),
    ('집기', 'box_grasp.j4_deg', '누운 종이팩(넓은 면 위): 물체 위에서 4번 서보만 먼 쪽으로 돌리는 각도 (°)', 'num', 5, '12-11 Y: [위로]·집기 시험·실제 시험 모두. 물체 위에 멈춘 뒤 4번만 이 각도 돌린 채 내려가 잡고, 들어 올린 뒤 원래대로. Pi 조이스틱 4번 2~3번 누른 만큼(step 2° 기준 4~6°). 0 = 끔'),
    ('집기', 'box_grasp.j4_ik', '누운 종이팩: 집기 시험·실제 시험(IK)에서도 4번 서보 돌리기', 'bool', True, '12-11 Y: 끄면 [위로]·ACT 시작에만 적용. 켜져 있으면 IK 기울기로 하던 바닥 잡기(U)는 그 종이팩에서 안 씀 (기울기 겹침 방지)'),
    ('집기', 'box_grasp.j4_task2', '누운 종이팩: task2(다른 조 물체)에서도 4번·높이 보정', 'bool', True, '12-11 Z: 다른 조 물체가 종이팩·넓은 면 위로 인식되면 task1 과 같은 방식 (첫 시도 = 기록 최고 조합, 실패하면 증거로 보정)'),
    ('집기', 'box_grasp.j4_step', '누운 종이팩: 다시 시도 때 4번을 더/덜 돌리는 양 (°)', 'num', 2, '12-11 Z: 실패 뒤 물체가 로봇에서 멀어졌으면(짧았음) +, 끌려왔으면(길었음) −. Pi 조이스틱 4번 한 번 누른 만큼'),
    ('집기', 'box_grasp.j4_dz_step', '누운 종이팩: 놓쳤을 때 집는 높이를 낮추는 양 (cm)', 'num', 0.5, '12-11 Z: 제자리 + 끝까지 내려가 닫았는데 빈손·들다 떨어뜨림이면 4번은 그대로 두고 이만큼 더 낮게'),
    ('집기', 'box_grasp.j4_min', '누운 종이팩: 4번 최소 각도 (°, − = 가까운 쪽)', 'num', -4, '12-11 Z'),
    ('집기', 'box_grasp.j4_max', '누운 종이팩: 4번 최대 각도 (°)', 'num', 14, '12-11 Z'),
    ('집기', 'box_grasp.pinch', '누운 종이팩: 실패하면 기울여 꼬집기 (똑바로 ↔ 꼬집기 번갈아)', 'bool', True, '1번째 = 똑바로 (두 손가락이 양 옆면 바깥으로 쏙). 실패하면 초기 자세로 돌아가 다시 본 위치로 2번째 = 그리퍼를 기울여 먼 쪽 손가락은 윗면 먼 모서리, 가까운 쪽 손가락은 가까운 옆면 → 꼬집듯 쥠. 그 뒤로 번갈아. 끄면 계속 똑바로'),
    ('집기', 'box_grasp.side_retry', '누운 종이팩: 윗면에 걸리면 그 자리에서 옆으로 ±0.3cm 다시 (12-02 기본 끔 — 실패하면 초기 자세로 돌아가 다시 봄)', 'bool', False, '내려가다 손가락이 상자 윗면에 걸리면(충돌) 올라가서 상자 폭 방향으로 +0.3 → -0.3cm 옮겨 다시 내려감 (한 번에 약 15초). 시뮬: 폭 5.2cm·위치 오차 0.3cm 에서 62% → 92%'),
    ('집기', 'grip_full.enabled', '그리퍼 기본 = 끝까지 닫기 (막히면 그 자리에서 멈춤)', 'bool', True, '끝까지 닫다가 물체에 막혀 더 안 닫히면(2번 더 밀어 봐도) 그 각도 + 조이기에서 멈춤. 끄면 예전 (물체별 최대 각도·확실히 쥐기 최소 각도)'),
    ('카메라', 'top_camera_only', '보조(위) 카메라만 사용 — 손목 카메라 안 씀', 'bool', True, '집기 시험·모의·실제 시험에서 손목 카메라를 전혀 쓰지 않음: 들었는지·도착했는지·자세·종류 판단은 위 카메라와 서보 각도만. 끄면 예전 손목 카메라 기능(쥠 확인·색종이 색·정렬·재확인)'),
    ('시험', 'exam_zone_cleared', '놓은 물체는 사람이 치움 (색종이 늘 비어 있음)', 'bool', True, '실제 시험처럼 색종이에 놓으면 바로 치우는 상황: 늘 색종이 가운데에 놓고, 색종이 안에서 안 보여도 "색종이 위에서 놓음 + 원래 자리 빔"이면 완료로 셈. 자동·모의 시험에 적용'),
    ('집기', 'tilt_grasp.keep_pitch', '비스듬히 쥔 물체는 같은 기울기로 놓기', 'bool', True, '선 야쿠르트·요플레를 비스듬히 쥐었으면 색종이에 놓을 때도 같은 그리퍼 기울기로 내려감 → 병이 기울지 않고 선 채로 놓임. 끄면 예전(놓는 자리에서 기울기가 바뀜)'),
    ('집기', 'grip_full.hold_max', '최대로 눌렀다가 멈춘 자리에서 쥐기', 'bool', True, '막히면 끝까지 닫힘(180°)으로 0.4초 최대 힘으로 눌러 다져 넣고, 실제로 멈춘 각도 + 12°(야쿠르트 14°)로 유지 → 서보가 계속 최대 힘으로 버티지 않음(과부하 방지). 끄면 막힌 각도 + 조이기(8°)'),
    ('집기', 'grasp_rules.wall_use_geom', '요플레 벽 잡기: 실제 컵 치수로 옮기기', 'bool', True, '12-09: 벽 잡기 때 컵 중심에서 벽까지 옮길 거리를 위 카메라 폭 대신 실제 컵 치수(cup_geom.flange/2 = 3.4cm)로. 좌우 끝에서 카메라 폭이 넓게 재져 중앙 쪽으로 치우치던 문제. task1만, task2는 예전 그대로'),
    ('확인', 'test_video.enabled', '시험 화면 녹화 (위·손목 카메라 mp4 2개)', 'bool', True, '12-09: 자동 분류·모의 시험·집기 시험 동안 위·손목 카메라를 녹화해 ~/recycle_project/dashboard/test_videos/ 에 시각 표시 mp4 2개로 저장. 최근 5회만 남김(용량). Pi 부하가 걱정되면 끄기'),
    ('확인', 'test_video.keep', '녹화 보관 개수 (최근 시험 수)', 'num', 5, '12-09: 이보다 오래된 시험 영상은 자동 삭제 (한 회 = mp4 2개)'),
    ('확인', 'ik_record.enabled', '집기 시도마다 ACT 시연 형식으로 자동 기록 (ik_episodes/)', 'bool', True, '12-11 X: 집기 시험·자동 분류의 시도마다 손목·위 사진 + joints.csv·data.csv·meta.json(시도 결과 포함)을 저장. 목록·다운로드는 /ik_episodes 페이지'),
    ('집기', 'grip_stall.enabled', '막히는 즉시 힘 빼기 (그리퍼 B안)', 'bool', True, '12-09: 한 번에 부드럽게 닫으면서 0.05초마다 각도를 읽고, 더 안 움직이면(물체에 막힘) 바로 막힌 각도 + 조이기로 바꿈. 막힌 채 최대 힘으로 미는 소리(따닥따닥·드르륵)와 서보 과부하를 줄임. 말랑한 물체도 적용. 끄면 예전 방식(무조건 닫기 / 단계별 닫기)'),
    ('집기', 'retry_squeeze.enabled', '실패할 때마다 조금씩 더 꽉 쥐기', 'bool', True, '12-09: 이번 판에서 그 물체를 실패할 때마다(집기 실패·집은 뒤 확인 실패) 조이기를 1°씩 더, 최대 +4°. 판이 바뀌면 처음부터'),
    ('집기', 'retry_squeeze.step_deg', '실패 1번당 더 조일 각도 (°)', 'num', 1, '12-09: 서보는 1° 단위라 0.5 는 두 번에 한 번만 바뀜'),
    ('집기', 'retry_squeeze.max_deg', '실패로 더 조이는 최대 각도 (°)', 'num', 4, '12-09: 너무 세면 소리·떨림 (야쿠르트 선 자세는 12°에서 떨림)'),
    ('집기', 'grip_stall.squeeze', '막힌 뒤 조이기 — 딱딱한 물체 (°)', 'num', 6, '12-09: 막힌 각도보다 이만큼 더 닫힌 명령으로 유지. 크면 꽉 쥐지만 들고 가는 동안 소리·발열. 물체별 값은 그리퍼 닫기 조절 표가 우선'),
    ('집기', 'grip_stall.soft_squeeze', '막힌 뒤 조이기 — 종이 뭉치·비닐·과자봉지 (°)', 'num', 8, '12-09: 말랑한 물체용 조이기. 떨어뜨리면 올리기 (아래 비닐류 집기 강화를 켜면 이 값 대신 강화 조이기 사용)'),
    ('집기', 'grip_stall.soft_plus', '비닐류 집기 강화 (A)', 'bool', False, '12-11: 기본 끔 = 12-09 원래 동작. 켜면 비닐봉지·과자봉지·종이공을 ① 끝까지 닫기 설정과 상관없이 180°까지 닫고(물체별 닫는 각도가 표에 있으면 그 값) ② 0.3초 동안 거의 안 움직여야 막힘으로 보고 ③ 막힌 뒤 아래 강화 조이기 각도로 쥠. 봉지가 손가락 사이로 빠질 때만 켜기'),
    ('집기', 'grip_stall.soft_plus_squeeze', '비닐류 집기 강화 — 막힌 뒤 조이기 (°)', 'num', 14, '12-11: 비닐류 집기 강화(A)를 켰을 때만 쓰임'),
    ('집기', 'grip_stall.min_move_deg', '닫기 출발 직후 막힘 판단 안 함 (°)', 'num', 10, '12-09: 그리퍼가 이만큼 움직이기 전(또는 닫는 시간이 다 지나기 전)엔 막힘으로 안 봄. 서보가 출발 전 잠깐 멈춰 있는 순간을 막힘으로 착각해 안 닫히는 문제 방지. 모든 물체. 0 이면 끔(예전 동작)'),
    ('집기', 'tilt_grasp.cup_inverted', '요플레 비스듬히 잡기 (입구 위 선 컵만 빼고: 뒤집힘·누움·자세 애매)', 'bool', True, '선 야쿠르트와 같은 방식: 쥐는 점 위로 내려가 몸통을 옆-옆으로, 손바닥이 컵에 안 닿는 기울기. 끄면 예전 (뒤집힘 = 몸통 수직, 누움 = 옆-옆 수직, 애매 = 위에서 수직)'),
    ('인식', 'stand_check.enabled', '선/누운 야쿠르트 원근으로 가리기', 'bool', True, '먼 곳의 선 병은 비스듬히 보여 길쭉함 → 카메라 위치로 선 모양·누운 모양과 겹침 비교'),
    ('인식', 'stand_check.wrist', '자세가 애매하면 손목 카메라로 확인', 'bool', False, '기본 끔: 지금 모델(위 카메라 사진으로 학습)은 손목 화면에서 거의 인식 못 해 2~3초만 씀. 손목 사진으로 다시 학습하면 켜기'),
    ('집기', 'lying_cup.enabled', '요플레 자세 구분 · 누운 컵 몸통 옆-옆 잡기', 'bool', True, '사각형(선 컵) / T자(누운 컵). 누운 컵은 몸통을 컵 축에 수직으로, 뒤집힌 컵은 위쪽 몸통을 옆-옆으로'),
    ('집기', 'grasp_min_z_cm', '집는 높이 하한 (cm)', 'num', None, '그리퍼 끝이 이보다 낮게 안 내려감'),
    ('집기', 'contact_grasp.enabled', '테이블 닿기 감지 집기', 'bool', None, '12-08 기본 끔 (관절 밀림 닿음 판정이 일찍 걸려 높게 잡음). 비닐: 테이블에 닿을 때까지 조금씩 내려감'),
    ('집기', 'adaptive_grip', '닿는 순간 감지 쥐기', 'bool', None, '나눠 닫으며 막히면 조금 더 조이고 멈춤'),
    ('집기', 'use_variants', '실패 후 다른 집기 방식', 'bool', False, '가장자리·더 깊이 등 다른 후보 (예상 못 한 위치로 가기도 함)'),
    ('집기', 'rules.retry_modes', '실패 원인별 재시도 방식', 'bool', None, '밀림 → 넓게·천천히, 빗나감 → 보정 한 번 더, 떨어뜨림 → 더 세게'),
    ('집기', 'rules.pick_collision', '집으러 내려가다 충돌 → 실패', 'bool', False, '관절이 밀리면 멈추고 실패 처리 (끄면 끝까지 내려가 쥠)'),
    ('집기', 'grasp_z_corr.per_side_cm', '선 야쿠르트 옆으로 갈수록 낮게 (10cm당 cm)', 'num', 0.7, '12-07: 왼쪽·오른쪽 |y| 10cm마다 집는 높이를 이만큼 낮춤 (옆에서 너무 위를 잡을 때). 예: |y|=15 → 1.05cm 낮게. 0 = 끔'),
    ('집기', 'grasp_z_corr.per_r_cm', '선 야쿠르트 멀수록 낮게 (15cm 넘는 10cm당 cm)', 'num', 0.0, '12-07: 로봇에서 15cm 넘는 거리 10cm마다 이만큼 낮춤. 0 = 끔'),
    ('집기', 'pick_never_skip', '멈추지 않고 무조건 시도', 'bool', True, '12-08: 도달 불가·이동 실패(접근·손가락 위치·손목)·접촉 높이 측정 불가·놓기 도착 미확인으로 중단하지 않고 그대로 진행. 성공은 초기 자세에서 위 카메라로 확인'),
    ('안전', 'exam_time.overtime', '제한 시간 지나도 계속', 'bool', True, '12-08: 시간이 지나도 남은 물체를 끝까지 (타이머·기록은 그대로)'),
    ('인식', 'transit_obs.mode', '옮기는 동안 관측: off / pytorch / ncnn', 'select:off,pytorch,ncnn', 'off', '12-08: off = 이전처럼 안 봄(기본). pytorch = 메인과 같은 모델로 1.2초마다 / ncnn = 따로 된 NCNN 모델로 0.5초마다 (설정 탭 [NCNN 변환] 먼저, 없으면 pytorch 로). 들어 올린 뒤~다음 관측 전 위 카메라로 봄 → 초기 자세에서 팔에 가려진 물체를 기억해 후보가 없을 때 바로 집음(좌우 비켜서 관측 전), 본 재질이 다르면 LLM 에 물어봄. 메인 인식·자세 분류기는 항상 PyTorch'),
    ('인식', 'peek_occlusion', '안 보이는 물체 → 그리퍼 좌우로 비켜서 관측', 'bool', True, '12-08: 다 해 봤는데도 시험 물체가 덜 보이면 베이스를 왼쪽 90°(멈춰서 최대 4초 관측) → 오른쪽 90°(같게) 천천히 돌려 가려진 곳을 봄. 찾는 즉시 그 자리에서 집기'),
    ('집기', 'pose_alt_on_repeat', '자세 애매 두 번째는 반대 자세로', 'bool', True, '12-08: 자세 애매(LLM 답 포함)로 실패한 뒤 다시 봐도 애매하면 야쿠르트·요플레를 지난번과 반대 자세(섬↔누움)로'),
    ('확인', 'empty_check_hard.enabled', '딱딱한 물체 빈손이면 바로 다시 (서보)', 'bool', True, '12-08: 야쿠르트·요플레·종이팩을 닫았는데 끝까지 닫혔으면(손가락 사이 0.6cm 미만) 색종이로 가지 않고 바로 다시 관측. 컵 벽·종이팩 꼬집기는 제외'),
    ('놓기', 'upright_place.tilt_tol', '세워 놓기 허용 기울기 (°)', 'num', 15, '12-08: 8 → 15. 클수록 가까운 색종이에서도 세워 놓기 계획이 나옴'),
    ('집기', 'task2_grasp.contact', 'task2: 닿을 때까지 조금씩 내려가기', 'bool', False, '12-08 기본 끔: 관절 밀림으로 닿음을 판단하면 일찍 멈춰 높게 잡음 → 추정 높이(LLM·원근)의 45% 높이로 바로 내려가 쥠'),
    ('집기', 'grip_close_ms', '그리퍼 닫는 시간 (ms)', 'num', 250, '12-09: 열린 상태에서 끝까지 닫는 데 걸리는 시간. 길게 = 천천히 닫음 (선 야쿠르트·컵을 덜 밀어 덜 쓰러뜨림, 대신 물체마다 그만큼 느림). 닫은 뒤 기다리는 시간은 자동으로 이보다 길게. 물체별로 다르게 하려면 설정 classes.<이름>.grip_close_ms'),
    ('집기', 'always_close', '무조건 그리퍼 닫기 (모든 물체)', 'bool', True, '12-07: 내려가다 막히거나 집는 높이까지 다 못 가도 그 자리에서 닫고, 단계별 막힘 감지 없이 끝까지 바로 닫음 (쥐면 멈춘 자리 + 조이기로 유지). 정지·비상 정지만 예외'),
    ('집기', 'collision_near_cm', '바닥 근처에서 막히면 그 자리에서 쥐기 (cm)', 'num', 2.0, '12-07: 막힌 높이가 목표 집는 높이에서 이 안이면 실패하지 않고 한 칸 위에서 쥠. 0 = 끔 (예전처럼 실패)'),
    ('놓기', 'stand_keep.enabled', '선 야쿠르트·컵은 선 채로 놓기', 'bool', True, '12-07: 쥘 때 그리퍼 기울기 그대로 천천히 내려가 놓음 (수직으로 쥔 경우도). 끄면 비스듬히 쥔 경우만'),
    # 확인
    ('확인', 'grasp_verify.mode', '들어 올린 뒤 빈손 판정', 'select:lenient,strict,off', 'off', 'off = 판정 없이 옮김 (못 집었으면 다음 관측에서 다시 집음)'),
    ('확인', 'grasp_verify.top', '옮기는 길에 위 카메라 확인', 'bool', False, '중간 지점에서 원래 자리를 다시 봄 (시간이 들고 경로가 꺾임)'),
    ('확인', 'rules.arrive_check', '구역 도착(각도) 확인', 'bool', False, '실패하면 놓지 않고 제자리에 내려놓음 → 끄면 명령한 위치에 갔으면 그대로 놓음'),
    ('확인', 'rules.carry_drop_check', '놓기 직전 떨어뜨림 판정', 'bool', False, '서보·손목으로 빈손이면 실패 처리'),
    # 놓기
    ('놓기', 'zone_teach.enabled', '팔로 가르친 구역 위치 우선', 'bool', True, '캘리브레이션 탭에서 저장한 위치 (카메라·팔 오차 없음)'),
    ('놓기', 'drop_height_cm', '놓는 높이 (물체 바닥, cm)', 'num', None, '0.5~3cm 권장 (둥근 물체는 낮게)'),
    ('놓기', 'release.lift_cm', '놓은 뒤 수직으로 빠지기 (cm)', 'num', 4.0, '열고 나서 이만큼 위로 → 옆 물체를 쓸지 않게'),
    ('놓기', 'rules.zone_fresh', '이번 판에 본 색종이 위치만', 'bool', False, '켜면 시작 뒤 색종이를 못 보면 놓지 않고 제자리로 → 시험 중 색종이는 안 움직이니 끔'),
    ('놓기', 'resort.enabled', '틀린 색종이 물체 다시 분류', 'bool', False, '이미 놓은 물체를 다시 집음'),
    ('놓기', 'zone_edge_retry', '색종이 가장자리 물체 다시 옮기기 (횟수)', 'num', 0, '걸친 것도 점수로 인정되면 0'),
    ('놓기', 'upright_place.enabled', '누운 야쿠르트 세워서 놓기', 'bool', True, '비스듬히 쥐고 공중에서 손목을 돌려 세움. 색종이가 로봇에서 약 18~20cm 이상일 때만, 목 방향을 알 때만 (아니면 눕혀 놓음)'),
    # 안전
    ('집기', 'lying_round_grasp.enabled', '누운 병: 손끝을 가운데보다 아래로 (위에서 잡히는 것 방지)', 'bool', True, '누운 야쿠르트처럼 둥근 병은 손끝을 병 가운데 높이보다 0.8cm 아래(바닥에서 최소 1cm)로 → 손가락 면이 가장 넓은 곳을 감쌈. 지름 3.8 → 손끝 1.1cm'),
    ('집기', 'lying_round_grasp.below_cm', '누운 병: 가운데보다 몇 cm 아래', 'num', 0.8, ''),
    ('안전', 'move_ms', '기본 이동 시간 (ms) — 작을수록 빠름', 'num', None, '접근·옮기기 같은 보통 이동 한 번에 쓰는 시간 (기본 1000). 최대 관절 속도보다 빨라지지는 않음 → 더 빠르게 하려면 둘 다 바꾸기 (예: 700 ms + 180°/초)'),
    ('안전', 'max_speed_dps', '최대 관절 속도 (°/초, 0 = 제한 없음)', 'num', 120, '급발진 방지: 모든 이동(관절 1~5, 손목 단독 이동 포함)이 이 속도를 넘지 않게 시간을 늘림 (12-07 기본 120 → 90° 도는 데 0.75초. 60 이면 1.5초). 물체 근처 마지막 내려가기·살포시 놓기는 따로 천천히'),
    ('안전', 'gentle_place.enabled', '선 병·컵은 살포시 놓기', 'bool', True, '같은 기울기로 수직으로 천천히 내려가 종이 위 2cm 부터 1.5초에 걸쳐 바닥 0.4cm 위까지 → 천천히 벌리고 같은 기울기로 위로 빠짐'),
    ('안전', 'rules.drop_collision', '놓으러 내려가다 충돌 → 높여 놓기', 'bool', False, '켜면 2.5cm 높은 곳에서 떨어뜨림'),
    ('안전', 'collision_detect', '충돌 감지 (전체 스위치)', 'bool', None, '끄면 위 두 충돌 규칙도 꺼짐'),
    ('안전', 'work_area.mode', '자동 분류 대상 범위', 'select:mat,arc,all', None, 'mat = 검정 작업판 안 / arc = 호 / all = 팔이 닿기만 하면'),
    ('안전', 'time_per_object_s', '한 물체 최대 시간 (초)', 'num', None, '넘으면 맨 뒤로 미룸'),
    ('집기', 'obj_dims.enabled', '물체 치수 (직접 잰 값) 사용 — task1 에서만', 'bool', None, '규칙 탭 물체 치수 카드에 잰 값을 넣고 켜면 task1(우리 조) 시험에서 그 값으로 높이·쥐는 폭·집는 높이 계산. task2 에서는 항상 기본 설정'),
    ('확인', 'empty_check_soft.enabled', '종이 뭉치·과자봉지 빈손 바로 판정', 'bool', True, '12-09: 그리퍼가 169° 이상(손가락 맞닿음)까지 닫히면 빈손 → 색종이로 옮기지 않고 바로 다시 관측 (약 10초 절약). 비닐봉지는 얇아서 제외'),
    ('시험 운영', 'skip_placed_near_zone', '색종이 옆의 이미 성공한 종류는 다시 안 집기', 'bool', True, '12-09: 그 재질이 시험 개수만큼 다 성공했고, 같은 이름 물체가 그 색종이 7cm 안에 있으면 놓은 물체(가장자리에 걸침)로 보고 집지 않음. 재질 자리가 남았으면 집음'),
    ('안전', 'defer_verify_fail', '집은 뒤 확인 실패도 미루기 (다른 물체 먼저)', 'bool', True, '12-09: 다음 관측에서 제자리에 남음·밀리기만 함으로 확인된 물체도 맨 뒤로 미룸 (예전엔 같은 물체를 바로 연달아 다시 시도)'),
    ('시험 운영', 'block_first.enabled', '가로막는 높은 물체 먼저', 'bool', True, '12-09: 비닐·과자봉지·종이공을 집을 차례에 야쿠르트·요플레·종이팩이 바로 옆(중심 5cm)이거나 로봇→물체 직선 옆 4cm 안(로봇 쪽)이면 그 높은 물체부터 (팔이 쳐서 흔들리거나 날아가는 것 방지). 떨어져 있으면 원래 순서. 높은 물체가 실패로 미뤄졌으면 규칙 풂'),
    ('시험 운영', 'block_first.near_cm', '가로막기 — 바로 옆 거리 (cm, 중심 사이)', 'num', 5.0, '12-09: 두 물체 중심 사이 거리. 요플레(반지름 3.4)처럼 큰 물체가 붙어 있어도 안 걸리면 키우기'),
    ('시험 운영', 'block_first.path_cm', '가로막기 — 팔 길 폭 (cm)', 'num', 4.0, '12-09: 로봇→낮은 물체 직선에서 옆으로 이 안 + 로봇 쪽이면 가로막음'),
    ('시험 운영', 'count_cap.enabled', '시험 물체 수 고정 (반반 보인 물체 합치기)', 'bool', True, '12-09: 책상 위 물체 수 ≤ 시험 개수(3·6) − 성공. 넘치면 8cm 안 같은 재질(또는 둘 다 말랑한) 두 물체를 하나로 (비닐 한 장이 비닐봉지·과자봉지 반반으로 보이는 경우). 위치는 두 중심의 가운데'),
    ('인식', 'yakult_shape_rule.enabled', '누운 야쿠르트 모양 규칙 (비닐로 본 것 → 야쿠르트)', 'bool', True, '12-11: 비닐봉지·과자봉지로 인식됐는데 위에서 본 모양이 누운 야쿠르트(길이 색종이의 1.3~2.1배·폭 0.7~1.1배·길쭉함 1.4~2.4·볼록하고 꽉 참·표면 매끈)면 누운 야쿠르트로. 라벨 실측: 누운 야쿠르트 67/79 통과, 비닐·과자봉지 0/634. 야쿠르트 자리(small 은 플라스틱 자리)가 비었을 때만, 비닐 수가 남은 비닐 자리보다 많지 않으면 더 엄격한 범위. 다른 조 물체(task2)엔 안 씀'),
    ('인식', 'lookalike.enabled', '헷갈리는 물체 바로잡기 (모양 + 색·결)', 'bool', True, '12-11: 요플레→비닐, 비닐→요플레, 종이팩→누운 야쿠르트, 비닐→종이공, 종이공→비닐, 종이공→선 야쿠르트(뚜껑 고리 보일 때만). 위 카메라 마스크 모양과 색·결 판별식이 확신하고, 7종류 전체로 봐도 그 물체가 1순위이고, 바꿀 재질·이름 자리가 비었을 때만. 라벨 실측(녹화 단위 교차검증): 바로잡음 52~90%, 진짜 물체를 잘못 바꿈 0~0.8%. 다른 조 물체(task2)엔 안 씀'),
    ('인식', 'lookalike.pairs.yogurt_cup_to_vinyl_bag.enabled', '요플레로 본 비닐 → 비닐', 'bool', True, '실측: 비닐 257/359 바로잡음, 진짜 요플레 잘못 1/294 (문턱 0.96)'),
    ('인식', 'lookalike.pairs.vinyl_bag_to_yogurt_cup.enabled', '비닐로 본 요플레 → 요플레', 'bool', True, '실측: 요플레 154/294, 진짜 비닐 잘못 0/359 (문턱 0.98)'),
    ('인식', 'lookalike.pairs.carton_to_yakult_lie.enabled', '종이팩으로 본 누운 야쿠르트 → 야쿠르트', 'bool', True, '실측: 누운 야쿠르트 71/79, 진짜 종이팩 잘못 0/289 (문턱 0.80)'),
    ('인식', 'lookalike.pairs.vinyl_bag_to_paper_ball.enabled', '비닐로 본 종이공 → 종이공', 'bool', True, '실측: 종이공 230/261, 진짜 비닐 잘못 1/359 (문턱 0.70)'),
    ('인식', 'lookalike.pairs.paper_ball_to_vinyl_bag.enabled', '종이공으로 본 구겨진 비닐 → 비닐', 'bool', True, '실측: 비닐 276/359, 진짜 종이공 잘못 2/261 (문턱 0.95 + 볼록함 0.93 이하)'),
    ('인식', 'lookalike.pairs.paper_ball_to_yakult_stand.enabled', '종이공으로 본 선 야쿠르트 → 야쿠르트', 'bool', True, '실측: 선 야쿠르트 90/160, 진짜 종이공 잘못 0/261 (문턱 0.60 + 뚜껑 고리 보일 때만)'),
    ('시험 운영', 'count_cap.merge_cm', '물체 수 고정 — 합칠 거리 (cm)', 'num', 8.0, '12-09: 이 안의 두 물체만 합침'),
    ('시험 운영', 'count_distinct', '성공은 재질별 시험 개수까지만 세기', 'bool', True, '12-09: 목표 개수 = 재질별로 시험 개수까지만 (full: 종이·비닐·플라스틱 각 2 / small: 각 1). 종이팩 3번 성공은 종이 2개로, 비닐봉지를 과자봉지로 기록해도 비닐 2개로 셈. 소거법도 놓은 물체를 이름이 아니라 재질(어느 색종이)로 맞춤'),
    ('안전', 'defer_after_fails', '몇 번 실패하면 미루기 (다른 물체 먼저)', 'num', 1, '12-07 기본 1: 한 번 실패하면 바로 맨 뒤로 미루고 다른 물체를 먼저 → 다 해 본 뒤 미룬 물체를 다시 (실패한 집기 방식은 기억해 다른 방식으로). 시간 끝까지 반복 (포기 안 함)'),
    ('안전', 'defer_by_time', '시간으로도 미루기 (물체당 50초·재시도 예산)', 'bool', False, '켜면 예전처럼 한 물체에 time_per_object_s 이상 쓰거나 남은 시간 예산이 모자라면 3번 전에 미룸'),
    # 시험 운영
    ('시험 운영', 'exam_set', '시험 세트', 'select:small,full', None, 'small = 종이·비닐·플라스틱 각 1개 (3개) / full = 6종류 6개'),
    ('시험 운영', 'exam_set_auto', '물체 수로 세트 자동 (4개 이상 보이면 full)', 'bool', True, 'small 로 두고 6개를 올려도 6종류 각 1자리로 이름 정하기(신뢰도 우선 + 소거법). 끄면 설정한 세트 그대로'),
    ('시험 운영', 'cycle_pose', '매번 돌아갈 자세', 'select:home,init', None, 'home = 관측 자세 / init = 초기 자세'),
    ('시험 운영', 'pick_order.enabled', '집는 순서 지정', 'bool', None, '실시간·자동 탭의 순서 목록대로'),
    ('시험 운영', 'rules.act', 'ACT 정책 사용', 'bool', False, '규칙 집기가 주 방식 — 시험에서는 끔'),
]


def cfg_path(path, default=None):
    cur = cfg.data
    for k in path.split('.'):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def cfg_set_path(path, value):
    ks = path.split('.')
    d = value
    for k in reversed(ks):
        d = {k: d}
    cfg.update(d)


def rule(key):
    """규칙 탭 스위치 (rules.<key>). 충돌 규칙은 전체 스위치 collision_detect 도 켜져 있어야"""
    v = bool((cfg.get('rules') or {}).get(key, True))
    if key in ('pick_collision', 'drop_collision'):
        v = v and bool(cfg.get('collision_detect', True))
    return v


def rules_state():
    out = []
    for cat, path, label, kind, exam, why in RULES:
        out.append({'cat': cat, 'path': path, 'label': label, 'kind': kind, 'exam': exam, 'why': why,
                    'value': cfg_path(path), 'is_exam': exam is None or cfg_path(path) == exam})
    return {'rules': out, 'exam_mode': bool(cfg.get('exam_mode')), 'backup': os.path.exists(P('rules_backup.json'))}


def rules_preset(name):
    """exam: 지금 값을 rules_backup.json 에 보관하고 시험 권장값 적용 / restore: 보관한 값으로 되돌림"""
    if name == 'exam':
        if not cfg.get('exam_mode') or not os.path.exists(P('rules_backup.json')):
            save_json(P('rules_backup.json'), {path: cfg_path(path) for _, path, _, _, _, _ in RULES})
        for _, path, _, _, exam, _ in RULES:
            if exam is not None:
                cfg_set_path(path, exam)
        cfg.update({'exam_mode': True})
        return '시험 모드: 권장값 적용 (이전 값은 보관 — [되돌리기])'
    if name == 'restore':
        bk = load_json(P('rules_backup.json'), None)
        if not bk:
            return '보관한 값이 없어요'
        for path, v in bk.items():
            cfg_set_path(path, v)
        cfg.update({'exam_mode': False})
        return '규칙을 시험 모드 이전 값으로 되돌렸어요'
    return '알 수 없는 프리셋'


EXAM_SEEN = {'n': 0, 'ts': 0.0}   # 화면(+이번 판에 옮긴 것)에서 센 시험 물체 수 — assign_names 가 갱신


def exam_set_name():
    """시험 세트: small = 재질별 1개 (종이·비닐·플라스틱 각 1개, 3개) / full = 6종류 6개.
    (11-28: 예전 custom(재질별 개수 직접, 예: 비닐 2개) 은 과제에 없는 조합이라 없앰 → 저장된 값이 custom 이면 small)
    11-30: exam_set_auto (기본 켬) — small 로 되어 있어도 물체가 4개 이상 보이면 full 로 봄.
    (예전: 6개를 놓고 small 이면 자리가 재질별 1개뿐이라 남은 3개는 이름 그대로 → 비닐 3개 같은 결과)"""
    v = str(cfg.get('exam_set', 'small')).lower()
    v = v if v in ('small', 'full') else 'small'
    # 12-11: task2(다른 조 물체)에서는 자동 전환 안 함 — 처음 보는 물체는 한 물체가 두세 개로 잡히기 쉬워(나뉜 종이팩 등)
    #   3개를 놓고 small 을 골라도 4개 이상으로 보여 full 로 바뀌던 문제
    if v == 'small' and cfg.get('exam_set_auto', True) and not task2_on() and EXAM_SEEN['n'] >= 4 and time.time() - EXAM_SEEN['ts'] < 60:
        return 'full'
    return v


def exam_small():
    return exam_set_name() == 'small'


def custom_quota():
    """(예전 custom 세트용, 지금은 안 씀)"""
    q = cfg.get('exam_quota') or {}
    return {m: max(0, int(q.get(m, 1))) for m in ('paper', 'vinyl', 'plastic')}


def exam_n():
    """시험 물체 수: small 3개 (재질별 1개) / full 6개 (expected_objects) / custom 재질별 개수 합"""
    st = exam_set_name()
    if st == 'custom':
        return max(1, sum(custom_quota().values()))
    return 3 if st == 'small' else int(cfg.get('expected_objects', 6))


def one_each_quota():
    """재질별 시험 물체 수: small {각 1} / full one_each.per_material (기본 각 2) / custom 직접 정한 개수"""
    oc = cfg.get('one_each', {}) or {}
    q = oc.get('per_material') or {'paper': 2, 'vinyl': 2, 'plastic': 2}
    st = exam_set_name()
    if st == 'custom':
        return custom_quota()
    if st == 'small':
        return {k: 1 for k in q}
    return {k: int(v) for k, v in q.items()}


def one_each_classes():
    oc = cfg.get('one_each', {}) or {}
    return [c for c in (oc.get('classes') or list(cfg.get('classes', {}))) if c in cfg.get('classes', {})]


def one_each_assign(objs, zone_cm=None):
    """시험 물체 수 규칙으로 이름 바로잡기 (one_each.enabled 일 때만).
    mode 'material'(기본): 재질별 개수(per_material, 기본 종이 2·비닐 2·플라스틱 2)를 넘는 재질이 있고 모자란 재질이 있으면,
      넘는 재질에서 그 재질 점수가 가장 낮은(가장 의심스러운) 물체를 모자란 재질로 옮김. 새 이름 = 그 물체가 받은 표 → 위에서 본 모양 순.
      → 다른 조가 같은 종류 비닐 2개를 내도 (비닐 2개 = 정상) 건드리지 않음
    mode 'class': 이름별 1개씩 (같은 이름 2개 + 빠진 이름 → 하나를 빠진 이름으로)
    이미 색종이 안에 있는 물체는 개수에만 세고 이름은 바꾸지 않음 (바꾸면 맞게 놓인 물체를 다시 옮기려 함).
    바꾼 물체에는 one_each = {from, to, ...} 를 남김. 바꾼 개수를 돌려줌"""
    oc = cfg.get('one_each', {}) or {}
    if not oc.get('enabled'):
        return 0
    classes = one_each_classes()
    items = [o for o in objs if o.get('name') in classes and not o.get('is_zone')]
    if not items:
        return 0
    w = float(oc.get('shape_weight', 0.05))
    sc = {id(o): _vote_scores(o) for o in items}

    def sim(o, c):
        return shape_sim(o.get('len_cm'), o.get('aspect'), zone_cm, c)

    def movable(o):
        return not o.get('in_zone')

    def relabel(o, new, frm):
        o['one_each'] = {'from': frm, 'to': new, 'score_from': round(sc[id(o)].get(frm, 0), 2),
                         'score_to': round(sc[id(o)].get(new, 0), 2)}
        o['name'] = new
        o['category'] = category_of(new)

    changed = 0
    if oc.get('mode', 'material') == 'class':
        groups = {}
        for o in items:
            groups.setdefault(o['name'], []).append(o)
        missing = [c for c in classes if c not in groups]
        losers = []
        for c, g in groups.items():
            if len(g) > 1:
                g.sort(key=lambda o: (movable(o), -(sc[id(o)].get(c, 0) + w * sim(o, c))))
                losers += [(o, c) for o in g[1:] if movable(o)]
        if not losers or not missing:
            return 0
        losers.sort(key=lambda t: sc[id(t[0])].get(t[1], 0))
        for o, c in losers:
            if not missing:
                break
            best = max(missing, key=lambda m: sc[id(o)].get(m, 0) + w * sim(o, m))
            missing.remove(best)
            relabel(o, best, c)
            changed += 1
        return changed

    quota = one_each_quota()
    by_mat = {}
    for o in items:
        by_mat.setdefault(o.get('category') or category_of(o['name']), []).append(o)
    over = {m: len(g) - quota.get(m, 0) for m, g in by_mat.items() if len(g) > quota.get(m, 0)}
    under = {m: quota[m] - len(by_mat.get(m, [])) for m in quota if len(by_mat.get(m, [])) < quota[m]}
    if not over or not under:
        return 0
    mat_names = {m: [c for c in classes if category_of(c) == m] for m in quota}

    def mat_score(o, m):                     # 그 재질 이름들이 받은 표 합 + 모양 (그 재질에서 가장 비슷한 이름)
        return sum(sc[id(o)].get(c, 0) for c in mat_names.get(m, [])) + w * max([sim(o, c) for c in mat_names.get(m, [])] or [0])
    cands = []
    for m, extra in over.items():
        g = sorted([o for o in by_mat[m] if movable(o)], key=lambda o: mat_score(o, m))
        cands += [(o, m) for o in g[:extra]]
    cands.sort(key=lambda t: mat_score(t[0], t[1]))
    for o, m in cands:
        if not under:
            break
        t = max(under, key=lambda u: mat_score(o, u))
        new = max(mat_names[t], key=lambda c: sc[id(o)].get(c, 0) + w * sim(o, c))
        relabel(o, new, o['name'])
        o['one_each']['material'] = f'{m} → {t}'
        under[t] -= 1
        if under[t] <= 0:
            del under[t]
        changed += 1
    return changed


def find_mat(img, seeds_px, erode_px=13):
    """위 카메라 화면에서 검정 작업판 찾기 → 볼록 다각형(px) 또는 None.
    밝기 Otsu 로 어두운 곳을 나눈 뒤, 판 위에 있는 게 확실한 점(seed, 로봇 앞)이 속한 덩어리만 → 깎았다 다시 불려 옆 바닥과 끊음 → 볼록 껍질"""
    if img is None:
        return None
    h, w = img.shape[:2]
    sc = 320.0 / max(w, h)
    sm = cv2.resize(img, (int(w * sc), int(h * sc)))
    v = cv2.GaussianBlur(cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)[:, :, 2], (5, 5), 0)
    valid = v > 0                                   # 왜곡 보정으로 생긴 검은 테두리 제외
    if valid.sum() < 100:
        return None
    t, _ = cv2.threshold(v[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ((v < t) & valid).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(erode_px), int(erode_px)))
    n, lab = cv2.connectedComponents(cv2.erode(m, k))
    ids = {int(lab[int(vv * sc), int(uu * sc)]) for uu, vv in seeds_px
           if 0 <= int(uu * sc) < lab.shape[1] and 0 <= int(vv * sc) < lab.shape[0] and lab[int(vv * sc), int(uu * sc)] > 0}
    if not ids:
        return None
    comp = cv2.dilate(np.isin(lab, list(ids)).astype(np.uint8) * 255, k)
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    return cv2.approxPolyDP(cv2.convexHull(c), 2.0, True).reshape(-1, 2).astype(np.float32) / sc


def mat_poly_cm():
    p = (cfg.get('work_area') or {}).get('poly_cm')
    return np.array(p, np.float32) if p and len(p) >= 3 else None


def reachable_xy(x, y, cc):
    """팔이 그 물체 위(접근 높이)까지 닿나 — 자동 분류 후보 거르기용 (가벼운 검사)"""
    cx, cy = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
    h = float(cc.get('height', 3.0) or 3.0)
    return core.reach_z(cx, cy, h + cfg['approach_height'], h + 2.0, cfg['kin'], cfg['limits']) is not None


def in_work_area(x, y, u=None, v=None, cc=None):
    """자동 분류 대상인가: 작업판(검정 종이, 저장한 꼭짓점 cm) 안 + 팔이 닿음. 작업판이 저장 안 됐으면 팔이 닿는 곳 모두, mode=arc 면 예전 호 기준"""
    wa = cfg.get('work_area') or {}
    mode = str(wa.get('mode', 'mat')).lower()
    r = math.hypot(x, y)
    arc_ok = cfg['workspace_min_r'] <= r <= cfg['workspace_radius'] and x > 0
    if mode == 'arc':
        return arc_ok
    # 12-08 기본: 팔이 닿는지로 대상에서 빼지 않음 (reach_filter 끔) — 작업판 안이면 거리 관계없이 대상
    reach = reachable_xy(x, y, cc or {}) if cfg.get('reach_filter', False) else (x > 0 and r <= float(cfg['workspace_radius']) + 8.0)
    if mode == 'all':
        return reach
    poly = mat_poly_cm()
    if poly is None:
        return reach and x > 0
    if not cfg.get('reach_filter', False):
        reach = x > 0                          # 작업판 미설정 → 팔이 닿으면 대상 (예전: 호 밖이면 회색·제외)
    inside = cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(x), float(y)), True) >= -float(wa.get('margin_cm', 0.5))
    return bool(inside and reach)


class Vision(threading.Thread):
    """선택한 카메라에서 주기적으로 검출 → 테이블 좌표까지 계산"""

    def __init__(self):
        super().__init__(daemon=True)
        self.enabled = True
        self.objects = []
        self.ts = 0
        self.ms = 0
        self.lock = threading.Lock()
        self.extra = {}        # 인식 카메라가 아닌 카메라(예: 손목)의 박스 — 화면에 그 영상을 보고 있을 때만 계산
        self.extra_ms = {}
        self.viewed = {}       # 카메라별 '인식 박스 영상'을 마지막으로 본 시각
        self._zsave = 0
        self.drift = {}        # 카메라 밀림 검사 결과
        self.vote_info = {}
        self._drift_t = 0

    def _check_drift(self, force=False):
        """기준 사진(좌표 보정 때 저장)과 지금 화면을 비교해 카메라가 밀렸는지 (15초마다)"""
        if not force and time.time() - self._drift_t < 15:
            return self.drift
        self._drift_t = time.time()
        cam = cfg['detect_camera']
        ref_path = P(f'calib_ref_{cam}.png')
        if not os.path.exists(ref_path):
            self.drift = {'cam': cam, 'px': None, 'msg': '기준 사진 없음 (좌표 변환 계산 시 자동 저장)'}
            return self.drift
        raw = cams[cam].get()
        if raw is None:
            return self.drift
        cur = cv2.cvtColor(calib[cam].undistort(raw), cv2.COLOR_BGR2GRAY)
        ref = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
        # 측정값에 '어떤 기준 사진과 비교했는지'(파일 시각)를 붙임 → 기준이 바뀐 뒤 옛 측정값으로 두 번 고치지 않음
        mid = time.time_ns()
        self._drift_cur = (mid, cur)            # 이 측정에 쓴 화면 (고칠 때 새 기준 사진으로)
        self.drift = {'cam': cam, 'ts': time.time(), 'mid': mid, 'ref_mtime': os.path.getmtime(ref_path),
                      **core.image_shift(ref, cur)}
        if cfg.get('drift_autofix', True):
            self.fix_drift()
        return self.drift

    def fix_drift(self, force=False):
        """카메라가 조금 밀렸으면 좌표 변환(H)을 그만큼 고침: 테이블 = H · M⁻¹ · 지금 픽셀"""
        d = self.drift or {}
        cam = d.get('cam', cfg['detect_camera'])
        if d.get('px') is None or not d.get('M'):
            return False, '밀림 측정값이 없어요 (밀림 지금 검사 먼저)'
        lo, hi = cfg.get('drift_fix_min_px', 3), cfg.get('drift_fix_max_px', 20)
        if d['px'] < lo and not force:
            return False, '밀림이 작아서 고칠 필요 없음'
        if d['px'] > hi or d.get('inliers', 0) < 40:
            return False, f"밀림이 너무 크거나({d['px']}px > {hi}) 믿을 만한 일치점이 적어요 → 기준점을 다시 찍으세요"
        c = calib[cam]
        if c.H is None:
            return False, '좌표 보정이 없어요'
        ref_path = P(f'calib_ref_{cam}.png')
        if not os.path.exists(ref_path) or d.get('ref_mtime') is None or abs(os.path.getmtime(ref_path) - d['ref_mtime']) > 1e-3:
            return False, '기준 사진이 측정 뒤에 바뀌었어요 → 밀림을 다시 검사한 뒤 고치세요 (같은 밀림을 두 번 반영하지 않게)'
        if d.get('mid') is not None and d['mid'] in getattr(self, '_fixed_mids', set()):
            return False, '이 측정값은 이미 반영했어요'
        # 좌표 변환과 기준 사진을 한 쌍으로: 새 기준 사진을 먼저 저장 → 성공해야 H 교체·저장. 하나라도 실패하면 둘 다 이전 값
        # (예전엔 기준 사진 저장이 실패해도 성공 반환 → 같은 밀림을 다시 재면 H 이동이 -5 → -10px 로 누적)
        M3 = np.vstack([np.array(d['M'], float), [0, 0, 1]])
        H_old = c.H.copy()
        ref_bak = ref_path + '.prev.png'
        shutil.copy2(ref_path, ref_bak)
        dc = getattr(self, '_drift_cur', None)
        cur = dc[1] if dc and dc[0] == d.get('mid') else None
        if cur is None:
            f_ = cams[cam].get()
            cur = cv2.cvtColor(c.undistort(f_), cv2.COLOR_BGR2GRAY) if f_ is not None else None
        if cur is None or not save_image(ref_path, cur):
            return False, '❌ 새 기준 사진 저장 실패 → 좌표 변환도 그대로 둠 (디스크 공간·권한 확인)'
        try:
            c.H_prev = H_old
            c.H = H_old @ np.linalg.inv(M3)
            c.save()
        except Exception as e:
            c.H = H_old
            shutil.copy2(ref_bak, ref_path)
            try:
                c.save()
            except Exception:
                pass
            return False, f'❌ 좌표 변환 저장 실패 → 기준 사진·좌표 변환 모두 이전 값: {e}'
        self._fixed_mids = getattr(self, '_fixed_mids', set()) | {d.get('mid', d.get('ts'))}
        old = d['px']
        self.drift = {'cam': cam, 'px': 0.0, 'rot': 0.0, 'inliers': d.get('inliers'), 'msg': '', 'ts': time.time(),
                      'fixed': {'px': old, 'when': datetime.now().strftime('%H:%M:%S')}}
        self.last_fix = self.drift['fixed']
        return True, f'카메라 밀림 {old}px 자동 보정 (좌표 변환 갱신)'

    def analyze_boxes(self, cam):
        """좌표 계산 없이 박스만 (손목 카메라 화면 표시용)"""
        raw = cams[cam].get()
        if raw is None:
            return []
        img = calib[cam].undistort(raw)
        t0 = time.time()
        dets = detector.detect(img, cam=cam)
        self.extra_ms[cam] = (time.time() - t0) * 1000
        out = []
        for d in dets:
            b = d['box']
            out.append({**d, 'u': (b[0] + b[2]) / 2, 'v': (b[1] + b[3]) / 2, 'category': d.get('material') or category_of(d['name'])})
        return out

    def analyze(self, cam=None):
        cam = cam or cfg['detect_camera']
        if cams[cam].is_fallback():                # 재연결 중 합성 화면 → 가짜 물체로 팔을 보내지 않음 (투표에서 '새 화면 부족' → 재관측)
            self.last_src = {'cam': cam, 'fallback': True}
            return [], None
        raw, seq, ts = cams[cam].get_seq()
        if raw is None:
            return [], None
        # 프레임 서명: 번호가 바뀌어도 화면이 픽셀 단위로 똑같으면(멈춘 카메라) 같은 화면으로 봄.
        # 평균 내지 않고 80×60 지점의 원래 픽셀을 그대로 씀 → 살아 있는 센서는 잡음 때문에 거의 항상 달라요.
        # 시뮬 카메라는 매번 같은 그림을 그려서 서명 비교를 하지 않음
        sig = None if (cams[cam].sim and not cfg.get('vote', {}).get('sig_check_sim')) else hash(cv2.resize(raw, (80, 60), interpolation=cv2.INTER_NEAREST).tobytes())
        src = f'{cam}:{seq}'
        self.last_src = {'cam': cam, 'seq': seq, 'ts': ts, 'sig': sig, 'src': src}
        img = calib[cam].undistort(raw)
        t0 = time.time()
        dets = detector.detect(img, cam=cam, src=src)
        self.ms = (time.time() - t0) * 1000
        cal = calib[cam]
        cam_xy = cal.camera_xy((img.shape[1], img.shape[0]))
        objs = []
        zone_cm = zone_side_cm(dets, cal)
        grip_boxes = list(getattr(detector, 'last_ignored_boxes', []) or [])
        self.last_ctx = (img, cal, cam, cam_xy, zone_cm, grip_boxes)
        for d in dets:
            o = self.obj_from_det(d, img, cal, cam, cam_xy, zone_cm, grip_boxes)
            objs.append(o)
        self._mark_zones(objs)
        mark_touching(objs, img.shape[:2])               # 색종이(구역)는 물체가 아님 → 구역 표시 뒤에
        return objs, img

    def analyze_transit(self, det, cam=None):
        """12-08 옮기는 동안 관측: analyze 와 같은 계산이지만 화면 표시·구역 위치·마지막 화면 등 공유 상태는 안 바꿈.
        det = 메인 인식기(PyTorch) 또는 옮기는 동안 전용 NCNN 인식기. 반환 (objs, img)"""
        cam = cam or cfg['detect_camera']
        if cams[cam].is_fallback():
            return [], None
        raw, seq, ts = cams[cam].get_seq()
        if raw is None:
            return [], None
        img = calib[cam].undistort(raw)
        conf = float(cfg['conf']) * float((cfg.get('transit_obs') or {}).get('conf_scale', 0.9))
        with det.lock:
            dets = det._detect(img, conf)
            grip_boxes = list(getattr(det, 'last_ignored_boxes', []) or [])
        for d in dets:
            d['src'] = f'{cam}:{seq}:transit'
        cal = calib[cam]
        cam_xy = cal.camera_xy((img.shape[1], img.shape[0]))
        zone_cm = zone_side_cm(dets, cal)
        objs = [self.obj_from_det(d, img, cal, cam, cam_xy, zone_cm, grip_boxes) for d in dets]
        self._mark_zones(objs, learn=False)
        return objs, img

    def obj_from_det(self, d, img, cal, cam, cam_xy, zone_cm, grip_boxes):
        """검출 1개 → 물체 (자세·높이 보정·테이블 좌표·크기). analyze 와 빠진 물체 재검색이 같이 씀"""
        mg = core.mask_geometry(d['poly']) if (d.get('poly') and cfg.get('use_mask', True)) else None
        if mg:
            cx, cy, ang, short_px, long_px = mg
            if d['name'] in (cfg.get('axis_rect_classes') or []):     # 상자 모양: 회전 사각형 긴 변 방향 (그리퍼는 그 직각으로 닫힘)
                h_ = float(class_cfg(d['name']).get('height', 0) or 0)
                Hc_ = cam_height()
                nad = None
                if cam == 'top' and Hc_ > h_ > 0:
                    nad = cal.nadir_px((img.shape[1], img.shape[0]))
                ra = core.rect_long_angle(d['poly'], nad, (h_ / (Hc_ - h_)) if nad is not None else 0.0)
                if ra is not None:
                    ang = ra
        else:
            cx, cy, ang, short_px = core.refine_object(img, d['box'])
            long_px = None
        o = {**d, 'u': cx, 'v': cy, 'angle_img': ang, 'category': d.get('material') or category_of(d['name']),
             'unknown': not is_known(d['name']) and not is_zone_name(d['name']), 'geom': 'mask' if mg else 'box'}
        if paper_size_rule(o, d, mg, cal, zone_cm, grip_boxes):
            d = {**d, 'name': o['name']}         # 아래 자세·높이 계산도 새 이름(paper_ball) 기준
        # 자세 먼저 판별 (마스크면 긴/짧은 축, 아니면 박스 비율) → 그 높이로 좌표 계산
        bw_, bh_ = max(1, d['box'][2] - d['box'][0]), max(1, d['box'][3] - d['box'][1])
        aspect = (long_px / max(1.0, short_px)) if mg else max(bw_, bh_) / min(bw_, bh_)
        lying, pc = pose_of(d['name'], aspect)
        bd_ = class_cfg(d['name']).get('box_dims')
        if (mg and pc.get('box_face') and cam == 'top' and cal.H is not None and cam_xy is not None and isinstance(bd_, dict)
                and (cfg.get('box_fit') or {}).get('enabled', True)):
            # 12-02 상자 놓인 면: 비율 대신 원근까지 계산한 모양 맞추기 (먼 곳·비스듬한 상자도)
            try:
                tp_ = [cal.px_to_table(float(u_), float(v_)) for u_, v_ in d['poly']]
                tp_ = [p_ for p_ in tp_ if p_ is not None]
                bf_ = core.box_face_fit(tp_, cam_xy, cam_height(), bd_)
                if bf_:
                    o['box_fit'] = bf_
                    if bf_['face'] != pc.get('box_face'):
                        o['box_fit']['by_aspect'] = pc.get('box_face')
                        lying, pc = pose_of(d['name'], aspect, bf_['face'])
            except Exception:
                pass
        if mg and cam == 'top' and cal.H is not None and cam_xy is not None:
            try:                                  # 12-07 task2: 원근으로 대략 높이 (치수 모를 때 접근 높이용)
                tp2_ = [cal.px_to_table(float(u_), float(v_)) for u_, v_ in d['poly']]
                ph_ = core.persp_height([p_ for p_ in tp2_ if p_ is not None], cam_xy, cam_height())
                # 바닥이 둥글거나 정사각형이라는 가정 → 카메라 바깥 방향이 아닌 쪽으로 길쭉하면 core 에서 안 씀 (LLM·기본값으로)
                if ph_ and ph_[0] >= 1.0:
                    o['h_persp'] = ph_[0]
            except Exception:
                pass
        lc_ = cfg.get('lying_cup') or {}
        cf = None
        if mg and lc_.get('enabled', True) and d['name'] in (lc_.get('classes') or []) and cam == 'top' and cal.H is not None:
            # 요플레 컵 자세 (11-27 6차): 선 컵(입구 위·뒤집힘) = 사각 테두리 그대로 → 사각형에 가까움 (꽉 참),
            # 누운 컵 = 사각 테두리(세로로 선 판) + 몸통 → T자 (빈 곳이 많음). 누운 컵이면 입구→바닥 방향을 모양 맞추기로 찾음
            cf = cup_pose(d['poly'], cal, img, d['name'])
            if img is not None:
                o['img_wh'] = [int(img.shape[1]), int(img.shape[0])]   # 12-11: 나중에 누움으로 정해질 때 T자 맞추기용
            if cf:
                o['cup'] = {k_: v_ for k_, v_ in cf.items() if k_ not in ('rim_xy', 'grasp_xy')}
                if cf['pose'] == 'lying':
                    lying, pc = True, lying_cup_pc(d['name'])
                elif cf['pose'] == 'unsure':
                    o['pose_unsure'] = True                    # 집으러 가서 손목 카메라로 다시 봄
                    lying, pc = pose_of(d['name'], 1.0)
                else:
                    lying, pc = pose_of(d['name'], 1.0)        # 선 컵 (입구 위 = 벽 잡기, 뒤집힘 = 몸통 옆-옆)
        sc_ = cfg.get('stand_check') or {}
        if (mg and cam == 'top' and sc_.get('enabled', True) and d['name'] in (sc_.get('classes') or []) and cal.H is not None
                and not o.get('cup')):
            pf = stand_fit(d['poly'], cal, img, d['name'])
            if pf:
                o['stand_fit'] = pf
                cc0 = class_cfg(d['name'])
                if pf['verdict'] == 'standing' and lying:
                    lying, pc = pose_of(d['name'], 1.0)
                    o['pose_fix'] = 'standing'                # 길쭉해 보였지만 원근 때문 → 선 병
                elif pf['verdict'] == 'lying' and not lying:
                    lying, pc = pose_of(d['name'], max(1.8, float(cc0.get('height', 7.5)) / float(cc0.get('diameter_cm', 3.8))))
                    o['pose_fix'] = 'lying'                   # 짧아 보였지만 누운 병 (카메라 쪽을 향함)
                elif pf['verdict'] == 'ambiguous':
                    o['pose_unsure'] = True                   # 집으러 가서 손목 카메라로 확인 (그 전엔 세워 놓기 안 함)
        rt_ = cfg.get('round_top') or {}
        if mg and cam == 'top' and rt_.get('enabled', True) and o.get('pose_unsure') and d.get('poly') is not None:
            # 12-11 종합 판단: 위에서 본 마스크가 매끈한 원·타원(볼록함 ≥ 0.95, 꽉 참 0.72~0.86 = 타원 0.785 근처, 긴/짧 ≤ 1.45)이면
            #   크기·모양 모델과 상관없이 '선 물체'(병·컵을 위에서 봄). 우리 치수로 맞추는 판정이 다른 조 물체(큰 요거트병)에서
            #   선·누움 둘 다 안 맞아 '자세 애매'가 되던 문제. 누운 병(긴/짧 ≈ 2)·누운 컵(T자, 꽉 참 ≈ 0.66)은 해당 없음
            try:
                Pr = np.asarray(d['poly'], np.float32).reshape(-1, 2)
                Ar = float(cv2.contourArea(Pr))
                solr = Ar / max(1e-6, float(cv2.contourArea(cv2.convexHull(Pr))))
                rr_ = cv2.minAreaRect(Pr)
                fillr = Ar / max(1e-6, rr_[1][0] * rr_[1][1])
                aspr = max(rr_[1]) / max(1e-6, min(rr_[1]))
                o['round_top'] = {'sol': round(solr, 2), 'fill': round(fillr, 2), 'asp': round(aspr, 2)}
                if (solr >= float(rt_.get('sol', 0.95)) and float(rt_.get('fill_min', 0.72)) <= fillr <= float(rt_.get('fill_max', 0.86))
                        and aspr <= float(rt_.get('asp_max', 1.45))):
                    if lying:
                        lying, pc = pose_of(d['name'], 1.0)
                    o.pop('pose_unsure', None)
                    o['pose_fix'] = 'standing'
                    o['pose_by'] = 'round_top'
                    o['pose_why'] = f"위에서 본 모양이 원·타원 (꽉 참 {fillr:.2f}, 긴/짧 {aspr:.2f}) → 선 물체"
            except Exception:
                pass
        if mg and cam == 'top' and sc_.get('enabled', True) and sc_.get('ring', True) and d['name'] in (sc_.get('classes') or []):
            rg = core.cap_ring(img, d['poly'])
            o['cap_ring'] = round(rg, 2)
            if rg >= float(sc_.get('ring_min', 0.2)):
                # 뚜껑(입구) 고리가 보임 = 입구가 위인 선 병 (누운 병에선 우리 사진 36장 모두 안 보임)
                if lying:
                    lying, pc = pose_of(d['name'], 1.0)
                o['pose_fix'] = 'standing'
                o['stand_by'] = 'ring'
                o.pop('pose_unsure', None)
        pr_ = cfg.get('pose_rules') or {}
        if (mg and cam == 'top' and cal.H is not None and pr_.get('enabled', True) and d['name'] in (pr_.get('classes') or ['yakult', 'yogurt_cup'])
                and (o.get('pose_unsure') or ((o.get('cup') or {}).get('pose') == 'standing' and (o.get('cup') or {}).get('kind') is None))):
            # 12-08 자세 애매 → ②모양 ①원근으로 한 번 더 (그래도 애매하면 LLM → 두 번째는 반대 자세)
            try:
                tpg_ = [cal.px_to_table(float(u_), float(v_)) for u_, v_ in d['poly']]
                pg_ = pose_geom(tpg_, cam_xy, d['name'])
            except Exception:
                pg_ = None
            if pg_:
                o['pose_geom'] = pg_
                why_ = None
                if o.get('pose_unsure'):
                    cfill_ = (o.get('cup') or {}).get('fill')
                    if d['name'] == 'yogurt_cup':
                        pass                              # 컵 선/누움은 cup_pose 에서 (fill 확실 구간 + 경계는 원근 모양 맞추기)
                    elif pg_['asp'] < float(pr_.get('round_asp', 1.25)):
                        lying, why_ = False, f"② 거의 원 (가로세로 {pg_['asp']}) → 선 자세"
                    elif d['name'] != 'yogurt_cup' and pg_['off'] is not None and pg_['off'] > float(pr_.get('off_lie_deg', 30)) and pg_['asp'] >= 1.4:
                        lying, why_ = True, f"① 길쭉한 방향이 카메라 바깥 방향에서 {pg_['off']:.0f}° 어긋남 → 누움 (선 병은 바깥 방향으로만 길어짐)"
                    elif d['name'] != 'yogurt_cup' and pg_['off'] is not None and pg_['off'] <= 15 and pg_['r'] >= 6:
                        es_, el_ = abs(pg_['L'] - pg_['pred_stand']), abs(pg_['L'] - pg_['pred_lie'])
                        if es_ + 0.4 < el_:
                            lying, why_ = False, f"① 길이 {pg_['L']}cm ≈ 선 병 예상 {pg_['pred_stand']}cm → 선 자세"
                        elif el_ + 0.4 < es_:
                            lying, why_ = True, f"① 길이 {pg_['L']}cm ≈ 누운 병 {pg_['pred_lie']}cm → 누움"
                    if why_:
                        o.pop('pose_unsure', None)
                        o['pose_fix'] = 'lying' if lying else 'standing'
                        o['pose_by'] = 'rule'
                        o['pose_why'] = why_
                        if lying:
                            cc1_ = class_cfg(d['name'])
                            lying, pc = (True, lying_cup_pc(d['name'])) if d['name'] == 'yogurt_cup' else pose_of(
                                d['name'], max(1.8, float(cc1_.get('height', 7.5)) / float(cc1_.get('diameter_cm', 3.8))))
                        else:
                            lying, pc = pose_of(d['name'], 1.0)
                            if o.get('cup') is not None:
                                o['cup']['pose'] = 'standing'
                if not lying and o.get('cup') is not None and o['cup'].get('kind') is None:
                    o['kind_unsure'] = True               # 선 컵인데 입구 위/뒤집힘 모름 → LLM → 두 번째는 반대
        pcf_ = cfg.get('pose_clf') or {}
        if (mg and cam == 'top' and pcf_.get('enabled', False) and d['name'] in PC.LABELS
                and (o.get('pose_unsure') or o.get('kind_unsure'))):
            # 12-08 ③ 자세 분류기 (대시보드에서 찍어 학습): 모양·원근으로도 애매할 때만, 자신 있을 때만 씀 → 아니면 LLM → 반대 자세
            try:
                r_ = pose_clf_predict(d['name'], img, d['poly'], cal)
            except Exception:
                r_ = None
            if r_ and r_[0] is not None:
                o['pose_clf'] = {'label': r_[0], 'conf': round(float(r_[1]), 2)}
            if r_ and r_[0] is not None and float(r_[1]) >= float(pcf_.get('min_conf', 0.7)):
                lab_ = r_[0]
                if lab_.endswith('_lie'):
                    cc2_ = class_cfg(d['name'])
                    lying, pc = (True, lying_cup_pc(d['name'])) if d['name'] == 'yogurt_cup' else pose_of(
                        d['name'], max(1.8, float(cc2_.get('height', 7.5)) / float(cc2_.get('diameter_cm', 3.8))))
                else:
                    lying, pc = pose_of(d['name'], 1.0)
                    if o.get('cup') is not None:
                        o['cup']['pose'] = 'standing'
                        o['cup']['kind'] = 'upright' if lab_.endswith('_up') else 'inverted'
                o.pop('pose_unsure', None)
                o['kind_unsure'] = False
                o['pose_fix'] = 'lying' if lying else 'standing'
                o['pose_by'] = 'clf'
                o['pose_why'] = f"③ 분류기 {PC.ALL.get(lab_, lab_)} ({float(r_[1]):.2f})"
        o['lying'] = lying
        o['pose_name'] = pc.get('pose_name') or ('lying' if lying else None)
        o['pose_applied'] = bool(pc.get('pose_applied'))
        if pc.get('box_face'):
            o['box_face'], o['box_grip_w'] = pc['box_face'], pc.get('box_grip_w')
        o['aspect'] = round(aspect, 2)
        o['eff_height'] = pc['height']
        o['eff_grasp_z'] = pc['grasp_z']
        xy = cal.px_to_table(cx, cy)
        o['xy0'] = None if xy is None else [round(xy[0], 2), round(xy[1], 2)]   # 높이 보정 전 (중심 높이 보정 버튼용)
        if xy is not None:
            h = pc['height'] * (box_center_frac() if pc.get('box_face') else center_frac(d['name']))   # 색종이 0, 누운 물체는 누운 높이 · 마스크 중심 높이 = 높이 × 비율
            Hc = cam_height()
            if cam_xy is not None and cam == 'top' and Hc > h:     # 윗면 → 바닥 위치로 높이 보정
                xy = (cam_xy[0] + (xy[0] - cam_xy[0]) * (Hc - h) / Hc,
                      cam_xy[1] + (xy[1] - cam_xy[1]) * (Hc - h) / Hc)
            a = math.radians(ang)
            p2 = cal.px_to_table(cx + 20 * math.cos(a), cy + 20 * math.sin(a))
            p1 = cal.px_to_table(cx, cy)
            axis = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) if p2 and p1 else None
            r = math.hypot(*xy)
            if p2 and p1:            # 박스 크기(px) → cm (긴 변·짧은 변)
                cm_px = math.hypot(p2[0] - p1[0], p2[1] - p1[1]) / 20.0
                bw, bh = d['box'][2] - d['box'][0], d['box'][3] - d['box'][1]
                if mg:                 # 마스크: 긴 축·짧은 축 방향으로 잰 실제 길이·폭
                    o['len_cm'] = round(long_px * cm_px, 1)
                    o['wid_cm'] = round(short_px * cm_px, 1)
                else:
                    o['len_cm'] = round(max(bw, bh) * cm_px, 1)
                    o['wid_cm'] = round(min(short_px, min(bw, bh)) * cm_px, 1)
            chg = cfg.get('chord_grasp') or {}
            if mg and chg.get('enabled', True) and o.get('category') in (chg.get('categories') or ['vinyl']) and not o.get('is_zone'):
                # 비닐류: 중심점을 지나는 가장 짧은 폭 방향으로 닫음 (모양이 꺾이거나 휘어도 중심이 마스크 안이면 그 자리, 아니면 가장 깊은 점)
                ch = core.min_chord(d['poly'])
                if ch:
                    pu, pv = ch['pt']
                    q0 = cal.px_to_table(pu, pv)
                    if q0 is not None:
                        hh = pc['height'] * center_frac(d['name'])
                        Hc_ = cam_height()
                        if cam_xy is not None and cam == 'top' and Hc_ > hh:
                            q0 = (cam_xy[0] + (q0[0] - cam_xy[0]) * (Hc_ - hh) / Hc_, cam_xy[1] + (q0[1] - cam_xy[1]) * (Hc_ - hh) / Hc_)
                        xy = q0
                        a_ = math.radians(ch['ang'] + 90.0)             # '긴 축' = 닫는 방향에 수직 (손가락은 긴 축에 수직으로 닫힘)
                        pa, pb = cal.px_to_table(pu, pv), cal.px_to_table(pu + 20 * math.cos(a_), pv + 20 * math.sin(a_))
                        if pa and pb:
                            axis = math.degrees(math.atan2(pb[1] - pa[1], pb[0] - pa[0]))
                            cm_px_ = math.hypot(pb[0] - pa[0], pb[1] - pa[1]) / 20.0
                            o['chord'] = {'u': round(pu, 1), 'v': round(pv, 1), 'ang_img': ch['ang'], 'len_cm': round(ch['len'] * cm_px_, 1),
                                          'moved': ch['moved']}
                            o['wid_cm'] = o['chord']['len_cm']
            if lying and cf and not cf.get('grasp_xy') and d['name'] in (lc_.get('classes') or []):
                # 12-11: 분류기가 '누움'으로 정했는데 cup_pose 는 선 컵 모양만 맞춰 컵 축이 없음 → 누운 컵 T자 맞추기만 따로
                lf_ = cup_lie_fit(d['poly'], cal, (img.shape[1], img.shape[0]) if img is not None else None, d['name'])
                if lf_:
                    cf = {**cf, **{k_: lf_[k_] for k_ in ('axis_deg', 'rim_xy', 'grasp_xy', 'grasp_frac', 'body_cm')}}
            if cf and cf.get('grasp_xy'):
                # 누운 컵 집기 계획: 손가락이 컵 축에 수직(옆-옆)으로 몸통을 쥠. 쥐는 점 = 입구 테두리에서 바닥 쪽으로 grasp_frac
                ax_ = cf['axis_deg']
                o['cup_lie'] = {'axis_deg': ax_, 'shift': [round(cf['grasp_xy'][0] - xy[0], 2), round(cf['grasp_xy'][1] - xy[1], 2)],
                                'body_cm': cf.get('body_cm'), 'grasp_frac': cf.get('grasp_frac')}
                gp = np.array(cf['grasp_xy'])
                ev, gn = np.array([math.cos(math.radians(ax_)), math.sin(math.radians(ax_))]), np.array([-math.sin(math.radians(ax_)), math.cos(math.radians(ax_))])
                zg_ = lying_cup_pc(d['name'])['grasp_z']           # 손가락이 닫히는 높이에서 본 선
                q1, q2 = proj_px(cal, *(gp - gn * 2.9), zg_, (img.shape[1], img.shape[0])), proj_px(cal, *(gp + gn * 2.9), zg_, (img.shape[1], img.shape[0]))
                rp, bp = cal.table_to_px(*cf['rim_xy']), cal.table_to_px(*(np.array(cf['rim_xy']) + ev * cup_geom(d['name'])['h']))
                if q1 and q2 and rp and bp:
                    o['cup_draw'] = {'grip': [list(map(float, q1)), list(map(float, q2))], 'axis': [list(map(float, rp)), list(map(float, bp))]}
                if cf['pose'] == 'lying' or lying:      # 12-11: 분류기가 '누움'으로 정한 경우도 컵 축 적용 (예전: 모양 판정이 누움일 때만)
                    axis = ax_
                    apply_cup_lie(o)
            if cf and cf.get('pose') == 'standing' and cf.get('kind') and cf.get('stand_xy') and not lying:
                # 선 컵: 마스크 면적 중심 대신 원근까지 맞춘 컵 축 위치 (뒤집힌 컵은 몸통이 위로 솟아 바깥쪽으로 보임)
                xy = (float(cf['stand_xy'][0]), float(cf['stand_xy'][1]))
                o['xy_from'] = 'cup_fit'
            if cf and cf.get('kind') == 'inverted' and not lying:
                o['grip_open'] = float(lc_.get('open_servo', 10))
                o['grip_w'] = round(cup_geom(d['name'])['bot'] + 0.1, 2)
            upc = cfg.get('upright_place') or {}
            if lying and mg and d['name'] in (upc.get('classes') or []) and p1:
                # 누운 병의 목(좁은 쪽) 방향: 마스크 폭이 축을 따라 줄어드는 쪽. 자신 없으면(차이 작음) 표시 안 함 → 세워 놓기 안 함
                ca_ = core.neck_axis(d['poly'], img=img if upc.get('hole_check', True) else None)
                if ca_:
                    b_ = d.get('box') or [0, 0, 1, 1]
                    ar_ = max(1.0, (b_[2] - b_[0]) * (b_[3] - b_[1]))
                    gov = max([max(0.0, min(b_[2], g[2]) - max(b_[0], g[0])) * max(0.0, min(b_[3], g[3]) - max(b_[1], g[1])) / ar_
                               for g in (grip_boxes or [])] or [0.0])
                    gripped = gov > float(upc.get('grip_block', 0.5))   # 그리퍼가 병을 가리면 한쪽 끝 폭이 틀어짐 → 믿지 않음
                    ok_ = ca_['taper'] >= float(upc.get('neck_min_taper', 0.12)) and not ca_.get('hole_veto') and not gripped
                    # 화면 표시용 (확실하지 않아도 표시 → 실험 전에 눈으로 확인). ok=False 면 세워 놓기 안 함
                    o['neck'] = {'img': round(ca_['angle'], 1), 'taper': ca_['taper'], 'ok': ok_, 'hole_veto': bool(ca_.get('hole_veto')), 'gripped': bool(gripped), 'grip_ov': round(gov, 2), 'dark': ca_.get('dark'),
                                 'min': float(upc.get('neck_min_taper', 0.12)),
                                 'len_px': round(float(long_px), 1) if long_px else None}
                    if ok_:
                        an = math.radians(ca_['angle'])
                        q2 = cal.px_to_table(cx + 20 * math.cos(an), cy + 20 * math.sin(an))
                        if q2:
                            o['neck_table'] = round(math.degrees(math.atan2(q2[1] - p1[1], q2[0] - p1[0])), 1)
                            o['neck_taper'] = ca_['taper']
            o.update(x=round(xy[0], 1), y=round(xy[1], 1), r=round(r, 1),
                     axis_table=None if axis is None else round(axis, 1),
                     in_workspace=(in_work_area(xy[0], xy[1], cx, cy, pc) if cam == 'top'
                                   else cfg['workspace_min_r'] <= r <= cfg['workspace_radius'] and xy[0] > 0))
        return o

    def analyze_voted(self, cam=None):
        """③ 인식 투표: '새' 화면 frames 장을 따로 인식 → 같은 자리(dist_cm 안)에 need 장 이상에서 나온 물체만.
        - 새 화면 = 카메라 프레임 번호가 바뀌고, 픽셀 서명도 다른 화면 (멈춘 카메라의 같은 화면은 1장으로 셈)
        - 표는 그 결과를 만든 화면(src) 기준으로 셈 → 예비 인식기 결과를 여러 장에 재사용해도 1표
        - 새 화면을 need 장 못 모으면 한 번 더 기다리고, 그래도 부족하면 물체 없이 'insufficient' 로 반환 (호출한 쪽이 재관측)
        이름 = 신뢰도 합이 가장 큰 이름, 위치 = 중앙값"""
        vc = cfg.get('vote', {})
        cam = cam or cfg['detect_camera']
        n, need = int(vc.get('frames', 4)), int(vc.get('need', 3))
        if not vc.get('enabled', True) or n <= 1:
            self.vote_info = {'frames': 1, 'fresh': 1, 'disabled': True, 'ts': time.time()}
            return self.analyze(cam)
        frames, img, seen_seq, seen_sig = [], None, set(), set()
        t0_vote = time.time()
        deadline = t0_vote + n * 0.6 + 1.5
        ov_on = cfg['open_vocab'].get('enabled')
        ov_need = int(cfg['open_vocab'].get('ov_only_need', 2))
        ov_force_at = set(np.linspace(0, n - 1, min(n, ov_need)).round().astype(int).tolist()) if ov_on else set()
        while len(frames) < n and time.time() < deadline:
            if len(frames) in ov_force_at:          # 이 새 화면에서는 예비 인식기를 캐시 없이 새로 돌림 (독립 확인)
                detector.ov.force.add(cam)
            t_wait = time.time()
            while time.time() - t_wait < 0.6:          # 새 프레임 번호가 올 때까지
                if getattr(cams[cam], 'frames', 0) not in seen_seq:
                    break
                time.sleep(0.01)
            t_an = time.time()
            objs, im = self.analyze(cam)
            dt_an = time.time() - t_an
            # 12-11: 인식 1장이 느리면(과열·스로틀 때 1.5초+) 기다리는 시간도 늘림 — 예전엔 4장×0.6초+1.5초 고정이라 2장만 받고 '카메라 멈춤'
            deadline = max(deadline, min(t0_vote + 15.0, t0_vote + n * (dt_an + 0.2) + 1.5))
            ls = getattr(self, 'last_src', {})
            if im is None or ls.get('seq') in seen_seq or (ls.get('sig') is not None and ls.get('sig') in seen_sig):
                continue                                  # 같은 화면 → 표로 안 셈
            seen_seq.add(ls['seq'])
            seen_sig.add(ls['sig'])
            img = im
            frames.append((ls['src'], objs))
        fresh = len(frames)
        last = frames[-1][1] if frames else []
        # 색종이: 마지막 한 장이 아니라 투표 창 전체에서 (마지막 화면에서 잠깐 가려도 유지) — 이름별로 가장 최근에 보인 것, 위치는 중앙값
        zs = {}
        for _src, objs_ in frames:
            for o in objs_:
                if o.get('is_zone'):
                    zs.setdefault(o['name'], []).append(o)
        zones = []
        for nm, lst in zs.items():
            z_ = dict(lst[-1])
            if all('x' in p for p in lst):
                z_['x'] = round(float(np.median([p['x'] for p in lst])), 1)
                z_['y'] = round(float(np.median([p['y'] for p in lst])), 1)
            z_['seen_frames'] = len(lst)
            zones.append(z_)
        if fresh < need:
            self.vote_info = {'frames': fresh, 'fresh': fresh, 'need': need, 'insufficient': True, 'ts': time.time(),
                              'msg': f'새 화면을 {fresh}/{need}장밖에 못 받음 (카메라 멈춤?)'}
            return zones, img
        clusters = []
        for src, objs in frames:
            for o in objs:
                if o.get('is_zone') or 'x' not in o:
                    continue
                best, bd = None, vc.get('dist_cm', 2.0)
                for cl in clusters:
                    if src in cl['frames']:
                        continue
                    d = math.hypot(o['x'] - cl['mx'], o['y'] - cl['my'])
                    if d <= bd:
                        best, bd = cl, d
                if best is None:
                    best = {'m': [], 'frames': set(), 'srcs': set()}
                    clusters.append(best)
                best['m'].append(o)
                best['frames'].add(src)
                best['srcs'].add(o.get('src') or src)      # 예비 인식기 재사용 결과는 원래 화면 번호
                best['mx'] = float(np.median([p['x'] for p in best['m']]))
                best['my'] = float(np.median([p['y'] for p in best['m']]))
        ov_runs = {o.get('src') for _, objs in frames for o in objs if o.get('ov')}
        out = []
        for cl in clusters:
            only_ov = all(p.get('ov') for p in cl['m'])
            votes = len(cl['srcs'])
            # 예비 인식기만 본 물체: 새 화면에서 따로 돌린 예비 인식기 결과 ov_only_need 번 이상 (한 번 결과 재사용은 1표)
            need_here = int(cfg['open_vocab'].get('ov_only_need', 2)) if only_ov else need
            if votes < need_here:
                continue
            # 이름 점수: 같은 화면(src)은 이름별 한 표만 (예비 인식기 결과를 여러 장에 재사용해도 반복 가산 안 함)
            best_by = {}
            for p in cl['m']:
                k_ = (p.get('src') or id(p), p['name'])
                best_by[k_] = max(best_by.get(k_, 0), p.get('conf', 0))
            score = {}
            for (_s, nm), cf in best_by.items():
                score[nm] = score.get(nm, 0) + cf
            # 재질 우선: 시험 점수는 구역(재질)으로 정해짐 → 재질별 점수가 가장 큰 재질을 먼저 고르고, 그 안에서 이름 점수가 큰 이름
            # 예) paper_ball 1.15 + carton 0.6 (종이 1.75) vs yogurt_cup 1.3 (플라스틱) → 종이, 이름은 paper_ball
            mat_of = {}
            for p in cl['m']:
                mat_of.setdefault(p['name'], p.get('category') or category_of(p['name']) or ('?' + p['name']))
            mscore = {}
            for nm, sc in score.items():
                mscore[mat_of.get(nm)] = mscore.get(mat_of.get(nm), 0) + sc
            if vc.get('by_material', True) and len(mscore) > 1:
                best_mat = max(mscore, key=mscore.get)
                name = max((nm for nm in score if mat_of.get(nm) == best_mat), key=score.get)
            else:
                name = max(score, key=score.get)
            same = [p for p in cl['m'] if p['name'] == name]
            # 자세(옆면·누움)도 다수결: 한 장만 다르게 보인 자세로 높이를 정하지 않게
            pv = {}
            for p in same:
                pv[p.get('pose_name')] = pv.get(p.get('pose_name'), 0) + 1
            if len(pv) > 1:
                maj = max(pv, key=pv.get)
                same_p = [p for p in same if p.get('pose_name') == maj]
            else:
                same_p = same
            rep = dict(max(same_p, key=lambda p: p.get('conf', 0)))
            if len(pv) > 1:
                rep['pose_votes'] = {str(k): v for k, v in pv.items()}
            rep['x'], rep['y'] = round(cl['mx'], 1), round(cl['my'], 1)
            rep['r'] = round(math.hypot(rep['x'], rep['y']), 1)
            rep['conf'] = float(np.mean([p.get('conf', 0) for p in same]))
            rep['votes'] = f"{votes}/{fresh}"
            if len(score) > 1:
                rep['name_votes'] = {k: round(v, 2) for k, v in score.items()}
            if len(mscore) > 1:
                rep['mat_votes'] = {str(k): round(v, 2) for k, v in mscore.items()}
            for k in ('u', 'v'):
                rep[k] = float(np.median([p[k] for p in same]))
            if rep.get('neck'):                          # 목 방향도 여러 장이 같은 쪽을 가리킬 때만 믿음 (한 장이라도 반대면 눕혀 놓기)
                nts = [p['neck_table'] for p in same if p.get('neck_table') is not None]
                ref = rep.get('neck_table')
                agree = sum(1 for a_ in nts if ref is not None and math.cos(math.radians(a_ - ref)) > 0)
                rep['neck'] = dict(rep['neck'], votes=f"{agree}/{len(same)}")
                if ref is not None and agree < len(nts):
                    rep['neck']['ok'] = False
                    rep['neck']['split'] = True
                    rep.pop('neck_table', None)
            out.append(rep)
        self.vote_info = {'frames': fresh, 'fresh': fresh, 'need': need, 'kept': len(out), 'dropped': len(clusters) - len(out),
                          'ov_runs': len(ov_runs), 'ts': time.time()}
        self.last_img = img
        zc = [((z.get('len_cm') or 0) + (z.get('wid_cm') or 0)) / 2 for z in zones if z.get('len_cm') and z.get('wid_cm')]
        llm_apply(out)                                # 12-02 LLM 재질 답을 먼저 붙여서 소거법이 그 재질을 씀
        try:
            rc = self.recover_missing(out + zones, img)
            if rc:
                out += rc
                self.vote_info['recovered'] = [{'name': o['name'], 'conf': round(o.get('conf', 0), 2), **(o.get('recovered') or {})} for o in rc]
            cm_ = self.count_cap(out)                 # 12-09 D: 이름 다시 정하기·소거법 전에 물체 수부터 맞춤 (반반 보인 비닐 → 한 물체)
            if cm_:
                self.vote_info['count_merge'] = cm_
                try:
                    for m_ in cm_:
                        auto.log(event=f"물체 수 맞추기 — 책상 위 {m_['allow']}개여야 하는데 더 많이 보임 → 가까운 {m_['from'][0]}·{m_['from'][1]} "
                                       f"({m_['dist_cm']}cm)를 한 물체로 합침 (시험 {m_['need']}개 − 성공 {m_['got']}개)")
                except Exception:
                    pass
            self._lookalike_scores(out, zones, img)       # 12-11: 모양·색·결 판별식 확률을 물체마다 (이름 다시 정하기의 근거로)
            ys_ = self.yakult_shape_rule(out, zones, img)   # 12-11: 비닐로 본 누운 야쿠르트 → 야쿠르트 (이름 다시 정하기 전에)
            w_ = getattr(self, '_ysr_why', None)
            if not ys_ and w_:
                self.vote_info['yakult_shape_skip'] = w_
                try:                                      # 같은 이유가 계속되면 한 번만 (기록 창이 넘치지 않게)
                    if auto.running and w_ != getattr(self, '_ysr_last', None):
                        auto.log(event=f'누운 야쿠르트 모양 규칙 안 씀 — {w_}')
                    self._ysr_last = w_
                except Exception:
                    pass
            if ys_:
                self.vote_info['yakult_shape'] = ys_
                try:
                    if auto.running:
                        for y_ in ys_:
                            auto.log(event=f"모양으로 이름 바꿈 — {y_['from']}({y_['conf']:.2f}) 가 누운 야쿠르트 모양 "
                                           f"(길이 {y_['lz']}·폭 {y_['wz']}×색종이, 꽉 참 {y_['fill']}, {y_['tier']}) → yakult",
                                     obj='yakult', x0=y_['x'], y0=y_['y'])
                except Exception:
                    pass
            la_ = self.lookalike_rule(out, zones, img)   # 12-11: 헷갈리는 물체 쌍 바로잡기 (모양 + 색·결)
            if la_:
                self.vote_info['lookalike'] = la_
                try:
                    if auto.running:
                        for l_ in la_:
                            auto.log(event=f"모양·결로 이름 바꿈 — {l_['from']}({l_['conf']:.2f}) → {l_['to']} "
                                           f"(판별 {l_['p']:.2f}, 전체 1순위 {l_['mc']:.2f}{', 뚜껑 고리 ' + str(l_['ring']) if l_.get('ring') is not None else ''})",
                                     obj=l_['to'], x0=l_['x'], y0=l_['y'])
                except Exception:
                    pass
            fx = self.assign_names(out, img, full=True, zone_cm=float(np.median(zc)) if zc else None)
            if fx:
                self.vote_info['dup_fix'] = fx
        except Exception as e:
            self.vote_info['dup_fix_error'] = str(e)
        # 이름 다시 정하기(assign_names)가 재질 개수까지 함께 맞춤 → 꺼져 있을 때만 예전 재질 개수 규칙
        n_fix = 0 if rule('dup_fix') else one_each_assign(out, float(np.median(zc)) if zc else None)
        if n_fix:
            self.vote_info['one_each'] = [o['one_each'] for o in out if o.get('one_each')]
        n_llm = llm_apply(out)                        # 이름이 바뀌었어도 여전히 처음 보는·자신 없는 물체면 LLM 재질
        try:                                          # 12-07: 재질 자리 확정 (이미 성공한 재질은 남은 개수만큼만) — LLM 답보다 우선
            mc_ = material_cap(out, self, float(np.median(zc)) if zc else None)
            if mc_:
                self.vote_info['mat_cap'] = mc_
        except Exception as e:
            self.vote_info['mat_cap_error'] = str(e)
        if n_llm or any(o.get('llm') for o in out):
            self.vote_info['llm'] = [{'name': o['name'], 'x': o['x'], 'y': o['y'], **o['llm']} for o in out if o.get('llm')]
        res = zones + out + [o for o in last if not o.get('is_zone') and 'x' not in o]
        self._mark_zones(res)
        return res, img

    # ---- 확대 재검출 · 같은 이름 중복 · 빠진 종류 다시 찾기 (11-27, 학습에 안 쓴 녹화 457개 실측:
    #      확대 재검출이 놓친 28개 중 15개·틀린 종류 6개 중 4개를 바로잡음 / 빠진 종류 낮은 문턱 재검색이 놓친 것 중 15개에서 맞는 종류)
    def zoom_detect(self, img, box, conf=None, pad=None):
        """박스 주변을 잘라 640 으로 키워 다시 인식 → 원래 박스와 겹치는 검출 [(이름, 신뢰도, 검출)] 신뢰도 순"""
        dc = cfg.get('dup_fix') or {}
        pad = float(dc.get('zoom_pad', 0.6) if pad is None else pad)
        if img is None or not box:
            return []
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box]
        side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        X0, Y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
        X1, Y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
        if X1 - X0 < 16 or Y1 - Y0 < 16:
            return []
        crop = np.ascontiguousarray(img[Y0:Y1, X0:X1])
        ds = detector.detect(crop, conf=float(dc.get('zoom_conf', 0.25) if conf is None else conf), cam='zoom')
        out = []
        for d in ds:
            b = d['box']
            B = [b[0] + X0, b[1] + Y0, b[2] + X0, b[3] + Y0]
            iw = max(0.0, min(B[2], x2) - max(B[0], x1))
            ih = max(0.0, min(B[3], y2) - max(B[1], y1))
            inter = iw * ih
            u = (B[2] - B[0]) * (B[3] - B[1]) + (x2 - x1) * (y2 - y1) - inter
            if u > 0 and inter / u >= 0.3:
                d2 = {**d, 'box': B}
                if d.get('poly'):
                    d2['poly'] = [[p[0] + X0, p[1] + Y0] for p in d['poly']]
                out.append((d['name'], float(d.get('conf', 0)), d2))
        return sorted(out, key=lambda t: -t[1])

    def _relabel(self, o, new, info):
        """이름 바꾸기 + 그 이름의 높이로 자세·위치(원근 보정) 다시 계산"""
        o['dup_fix'] = {'from': o['name'], 'to': new, **info}
        o['name'] = new
        o['category'] = category_of(new)
        lying, pc = pose_of(new, o.get('aspect'))
        o['lying'], o['eff_height'], o['eff_grasp_z'] = lying, pc['height'], pc['grasp_z']
        ctx = getattr(self, 'last_ctx', None)
        if ctx and o.get('xy0') and ctx[3] is not None and ctx[2] == 'top':
            cam_xy, Hc = ctx[3], cam_height()
            h = pc['height'] * (box_center_frac() if pc.get('box_face') else center_frac(new))
            if Hc > h:
                o['x'] = round(cam_xy[0] + (o['xy0'][0] - cam_xy[0]) * (Hc - h) / Hc, 1)
                o['y'] = round(cam_xy[1] + (o['xy0'][1] - cam_xy[1]) * (Hc - h) / Hc, 1)

    def _low_dets(self, img, full):
        """같은 화면 낮은 문턱(0.05) 재인식 — 다른 이름 후보의 신뢰도. 화면 표시용(full=False)은 2초에 한 번만"""
        dc = cfg.get('dup_fix') or {}
        now = time.time()
        if getattr(self, '_low_dets_override', None) is not None:
            return self._low_dets_override             # 12-11: 성공 직후 다시 정하기 — 같은 화면의 낮은 문턱 결과 재사용
        if not full and getattr(self, '_low_cache', None) and now - self._low_cache[0] < 2.0:
            return self._low_cache[1]
        try:
            low = detector.detect(img, conf=float(dc.get('dup_low_conf', 0.05)), cam='dup') if img is not None else []
        except Exception:
            low = []
        self._low_cache = (now, low)
        return low

    def assign_names(self, objs, img, full=True, zone_cm=None):
        """물체 이름 다시 정하기 (위로·집기 시험·모의 시험·실제 시험 모두 같은 규칙).
        ① 물체마다 이름별 신뢰도 표: 자기 이름 신뢰도, 투표·같은 자리 다른 이름(alt), 같은 자리 낮은 문턱(0.05) 재인식,
           (full) 애매한 물체는 확대 재인식, + 위에서 본 모양 (작게)
        ② 자리(slot): full 세트 = 서로 다른 6종류 각 1자리 / small = 재질별 1자리 (종이·비닐·플라스틱 각 1개)
           재질 자리는 그 재질 안의 어떤 이름이든 됨 (과자·비닐을 못 가려도 비닐 색종이)
        ③ 이미 색종이 안 물체, 신뢰도가 아주 높은(lock_conf, 기본 0.85) 물체는 먼저 자기 자리를 차지
        ④ 남은 물체·자리는 신뢰도 합이 가장 큰 짝짓기 (= 신뢰도 높은 물체부터 자기 이름, 겹치면 그 물체의 다음 높은 이름,
           근거가 없으면 남은 자리 = 소거법). 자리보다 물체가 많으면 가장 낮은 쪽은 이름 그대로.
        바꾼 물체에 dup_fix = {from, to, score, by} 기록. 바꾼 목록 반환"""
        if not rule('dup_fix'):
            return []
        dc = cfg.get('dup_fix') or {}
        items = [o for o in objs if not o.get('is_zone') and 'x' in o]
        if not items:
            return []
        # 물체 수로 세트 자동 판단 (exam_set_auto): 화면의 물체(색종이 안 포함) + 이번 판에 옮겼는데 안 보이는 것
        pl_ = list(getattr(self, 'run_placed', None) or [])
        seen_ = [o['name'] for o in items if o.get('in_zone')]
        extra_ = 0
        for nm in pl_:
            if nm in seen_:
                seen_.remove(nm)
            else:
                extra_ += 1
        EXAM_SEEN.update(n=len([o for o in items if o.get('in_workspace', True) or o.get('in_zone')]) + extra_, ts=time.time())
        st = exam_set_name()
        classes = list(cfg['classes'])
        if st == 'full':
            uniq = [c for c in (dc.get('uniq_classes') or classes) if c in classes]
            slots = [(c, [c]) for c in uniq]
        else:
            q = one_each_quota()
            slots = [(m, [c for c in classes if category_of(c) == m]) for m in ('paper', 'vinyl', 'plastic') for _ in range(int(q.get(m, 0)))]
        if not slots:
            return []
        names_in = [o['name'] for o in items]
        need_low = len(set(names_in)) < len(names_in) or any(float(o.get('conf', 0)) < float(dc.get('lock_conf', 0.85)) for o in items) \
            or st != 'full'
        low = self._low_dets(img, full) if need_low else []
        w = float((cfg.get('one_each') or {}).get('shape_weight', 0.05))
        S = {}
        for o in items:
            sc = {}
            base = _vote_scores(o)
            own = float(base.get(o['name'], 0) or 0)
            f = float(o.get('conf', 0)) / own if own > 0 else 1.0
            for c_, v in base.items():
                sc[c_] = max(sc.get(c_, 0.0), float(v) * f)
            sc[o['name']] = max(sc.get(o['name'], 0.0), float(o.get('conf', 0)))
            # 투표(재질 투표 포함)로 정해진 자기 이름이 그 물체의 1순위 — 다른 이름은 '다음 순위'로만 씀
            sc[o['name']] = max(sc[o['name']], max(sc.values()) + 0.01)
            # 12-11: 모양·색·결 판별식 확률 = 다음 순위 근거 (자기 이름보다는 항상 아래). 투표에 다른 이름이 없을 때 소거법이 이걸로 고름
            law_ = float(dc.get('lookalike_weight', 0.5))
            for c_, p_ in (o.get('la_pm') or {}).items():
                if c_ != o['name']:
                    sc[c_] = max(sc.get(c_, 0.0), law_ * float(p_))
            b = o.get('box')
            if b and low:
                for d in low:
                    db = d.get('box')
                    if not db:
                        continue
                    iw = max(0.0, min(b[2], db[2]) - max(b[0], db[0]))
                    ih = max(0.0, min(b[3], db[3]) - max(b[1], db[1]))
                    u_ = (b[2] - b[0]) * (b[3] - b[1]) + (db[2] - db[0]) * (db[3] - db[1]) - iw * ih
                    if u_ <= 0 or iw * ih / u_ < 0.3:
                        continue
                    for nm2, cf in [(d['name'], float(d.get('conf', 0)))] + [(a['name'], float(a.get('conf', 0))) for a in d.get('alt') or []]:
                        sc[nm2] = max(sc.get(nm2, 0.0), cf)
            if full and b and dc.get('zoom', True) and (names_in.count(o['name']) > 1 or float(o.get('conf', 0)) < 0.5):
                for nm2, cf, _ in self.zoom_detect(img, b, conf=float(dc.get('dup_low_conf', 0.05))):
                    sc[nm2] = max(sc.get(nm2, 0.0), cf)
            S[id(o)] = sc

        mat_w = float(dc.get('same_material_bonus', 0.0))   # 12-11: 0.1 → 0 (누운 야쿠르트를 비닐 자리로 보냄). 대신 판별식 확률(la_pm)

        def val(o, k):
            sc = S[id(o)]
            # 12-11: 근거가 약할 때(소거법)는 YOLO 가 본 재질과 같은 재질 자리를 먼저 — 과자봉지를 vinyl_bag 으로 본 물체가
            #   (vinyl_bag 성공 뒤) 모양만 비슷한 carton(종이)으로 바뀌던 문제. 같은 재질 안의 이름 착각(과자↔비닐)이 재질 착각보다 훨씬 흔함
            v_ = max(sc.get(c_, 0.0) + w * shape_sim(o.get('len_cm'), o.get('aspect'), zone_cm, c_)
                     + (mat_w * float(o.get('conf', 0)) if category_of(c_) == o.get('category') else 0.0) for c_ in slots[k][1])
            if o['name'] not in classes and st != 'full' and slots[k][0] == o.get('category'):
                v_ = max(v_, float(o.get('conf', 0)))     # 처음 보는 물체(예비 인식기 이름): 재질이 맞는 자리면 자기 신뢰도
            return v_

        def fits(o, k):
            return o['name'] in slots[k][1]
        lock_c = float(dc.get('lock_conf', 0.85))
        fixed = [o for o in items if o.get('in_zone')]
        hi = sorted([o for o in items if not o.get('in_zone') and float(o.get('conf', 0)) >= lock_c], key=lambda o: -float(o.get('conf', 0)))
        used = set()
        locked = []

        def slot_cat(k):
            return category_of(slots[k][1][0]) if slots[k][1] else slots[k][0]

        def take(nm=None, cat=None):
            """12-09 B: 그 이름 자리 → 없으면 같은 재질의 빈 자리 (색종이 안·놓은 물체는 이름이 달라 보여도 그 재질 자리 하나를 차지)"""
            k = next((k for k in range(len(slots)) if k not in used and nm is not None and nm in slots[k][1]), None)
            if k is None and cat:
                k = next((k for k in range(len(slots)) if k not in used and slot_cat(k) == cat), None)
            if k is not None:
                used.add(k)
            return k
        fixed_cats = []
        for o in fixed:                               # 색종이 안 물체 먼저 (그 색종이 재질 자리)
            take(o['name'], o.get('in_zone'))
            locked.append(o)
            fixed_cats.append(o.get('in_zone'))
        # 이번 판에 이미 옮긴 물체: 색종이 안에서 안 보여도(가려짐·밀림) 그 자리는 찬 것 (소거법이 그 자리를 남은 물체에 주지 않게)
        # 12-09 B: 색종이 안에 보이는 물체와 '같은 물체인지'는 이름이 아니라 재질(어느 색종이)로 맞춤
        #   (과자봉지를 놓았는데 색종이 안에서 비닐봉지로 보이면 예전엔 두 번 세서 비닐 자리 2개가 다 차고 남은 비닐이 다른 재질로 바뀜)
        placed = list(getattr(self, 'run_placed', None) or []) if full else []
        pcats = list(getattr(self, 'run_placed_cats', None) or [])
        for i_, nm in enumerate(placed):
            c_ = pcats[i_] if i_ < len(pcats) and pcats[i_] else category_of(nm)
            if c_ != category_of(nm):
                nm = None                             # 재질만 바뀐 채 놓인 물체 → 그 재질의 빈 자리 하나
            if c_ in fixed_cats:
                fixed_cats.remove(c_)
                continue
            take(nm, c_)
        pre_used = set(used)                          # 색종이 안·놓은 물체가 차지한 자리
        for o in hi:                                  # 아주 확실한 물체 (같은 이름이 둘이면 높은 쪽만)
            k = next((k for k in range(len(slots)) if k not in used and fits(o, k)), None)
            if k is not None:
                used.add(k)
                locked.append(o)
            # 12-11: 자기 자리를 이미 성공한 물체가 차지했으면 아주 확실해도 이름을 다시 정함 (이미 분리수거한 종류는 다시 안 씀)
        free = [o for o in items if o not in locked and not o.get('in_zone')
                and not (st == 'full' and o['name'] not in classes)]      # full(6종류)에서 처음 보는 이름은 그대로
        free.sort(key=lambda o: -float(o.get('conf', 0)))
        avail = [k for k in range(len(slots)) if k not in used]
        memo = {}

        def best(i, mask):
            if i == len(free):
                return 0.0, ()
            key_ = (i, mask)
            if key_ in memo:
                return memo[key_]
            o = free[i]
            r_, ch = best(i + 1, mask)
            out_ = (r_ - 0.0005, (None,) + ch)        # 자리 없이 이름 그대로 (자리보다 물체가 많을 때)
            for j, k in enumerate(avail):
                if mask & (1 << j):
                    continue
                r2, ch2 = best(i + 1, mask | (1 << j))
                v = val(o, k) + 0.001 + r2
                if v > out_[0] + 1e-9:
                    out_ = (v, (k,) + ch2)
            memo[key_] = out_
            return out_
        _, choice = best(0, 0)
        changed = []
        for o, k in zip(free, choice):
            if k is None:
                continue
            sc = S[id(o)]
            cands = slots[k][1]
            if o['name'] not in classes and slots[k][0] == o.get('category'):
                continue                                  # 처음 보는 물체가 재질 맞는 자리 → 이름 그대로
            new = max(cands, key=lambda c_: (sc.get(c_, 0.0) + w * shape_sim(o.get('len_cm'), o.get('aspect'), zone_cm, c_)
                                             + (mat_w * float(o.get('conf', 0)) if category_of(c_) == o.get('category') else 0.0), c_ == o['name']))
            if new != o['name']:
                v = sc.get(new, 0.0)
                by = ('이름 겹침·재질 개수 → 그 자리 다음 신뢰도' if v > 0 else '남은 자리 (소거법)')
                self._relabel(o, new, {'by': by, 'score': round(v, 2)})
                changed.append(o['dup_fix'])
        return changed

    def dup_fix(self, out, img):
        """첫 인식에서 시험 물체(서로 다른 종류)가 같은 이름으로 2개 이상 나오면:
        그 이름 묶음 안에서 신뢰도가 가장 높은 것(또는 이미 색종이 안)만 그 이름을 유지하고,
        나머지는 '아직 안 나온 이름'들 중 그 물체에 대한 신뢰도가 가장 높은 이름으로 다시 지정.
        신뢰도 근거 = ① 같은 자리 낮은 문턱(0.05) 재인식에서 나온 다른 이름의 신뢰도 ② 확대 재인식 ③ 투표에서 받은 다른 이름.
        근거가 하나도 없고 남은 이름이 하나뿐이면 그 이름 (소거법, dup_fix.elim). 그래도 없으면 이름은 두고 '중복' 표시만"""
        if not rule('dup_fix'):
            return []
        dc = cfg.get('dup_fix') or {}
        uniq = set(dc.get('uniq_classes') or [])
        items = [o for o in out if not o.get('is_zone') and 'x' in o]
        groups = {}
        for o in items:
            groups.setdefault(o['name'], []).append(o)
        losers = []
        for nm, g in groups.items():
            if nm not in uniq or len(g) < 2:
                continue
            g.sort(key=lambda o: (not o.get('in_zone'), -float(o.get('conf', 0))))
            losers += [(o, nm) for o in g[1:] if not o.get('in_zone')]
        if not losers:
            return []
        present = set(groups)
        known = [c for c in cfg['classes'] if c in uniq]
        missing = [c for c in known if c not in present]
        if exam_set_name() in ('small', 'custom'):     # 재질별 개수가 정해진 판: 모자란 재질의 이름만 후보 (재질이 맞으면 이름은 상관없음)
            quota, have = one_each_quota(), {}
            for o in items:
                have[o.get('category')] = have.get(o.get('category'), 0) + 1
            for o, _ in losers:
                have[o.get('category')] -= 1   # 다시 지정할 물체는 빼고 셈
            short = [m for m, q in quota.items() if have.get(m, 0) < q]
            missing = [c for c in missing if category_of(c) in short]
        if not missing:
            for o, nm in losers:
                o['dup'] = nm
            return []
        low = None
        score = {}
        for o, nm in losers:
            sc = {}
            b = o.get('box')
            if b:
                if low is None:                 # 낮은 문턱 재인식은 중복이 있을 때만 한 번
                    low = detector.detect(img, conf=float(dc.get('dup_low_conf', 0.05)), cam='dup') if img is not None else []
                for d in low:
                    db = d.get('box')
                    if not db:
                        continue
                    iw = max(0.0, min(b[2], db[2]) - max(b[0], db[0]))
                    ih = max(0.0, min(b[3], db[3]) - max(b[1], db[1]))
                    u = (b[2] - b[0]) * (b[3] - b[1]) + (db[2] - db[0]) * (db[3] - db[1]) - iw * ih
                    if u <= 0 or iw * ih / u < 0.3:
                        continue
                    for nm2, cf in [(d['name'], float(d.get('conf', 0)))] + [(a['name'], float(a.get('conf', 0))) for a in d.get('alt') or []]:
                        if nm2 in missing:
                            sc[nm2] = max(sc.get(nm2, 0), cf)
                if dc.get('zoom', True):
                    for nm2, cf, _ in self.zoom_detect(img, b, conf=float(dc.get('dup_low_conf', 0.05))):
                        if nm2 in missing:
                            sc[nm2] = max(sc.get(nm2, 0), cf)
            for nm2, v in _vote_scores(o).items():
                if nm2 in missing:
                    sc[nm2] = max(sc.get(nm2, 0), 0.5 * v)
            score[id(o)] = sc
        fixed = []
        # 신뢰도가 가장 높은 (물체, 이름) 짝부터 하나씩 배정 (한 이름은 한 물체에만)
        pairs = sorted(((v, id(o), o, nm, n2) for o, nm in losers for n2, v in score[id(o)].items()), key=lambda t: -t[0])
        done_o, left = set(), list(missing)
        for v, oid, o, nm, n2 in pairs:
            if oid in done_o or n2 not in left or v < float(dc.get('min_score', 0.05)):
                continue
            self._relabel(o, n2, {'by': '중복 → 그 자리 신뢰도', 'score': round(v, 2)})
            done_o.add(oid)
            left.remove(n2)
            fixed.append(o['dup_fix'])
        rest = [(o, nm) for o, nm in losers if id(o) not in done_o]
        if rest and len(rest) == 1 and len(left) == 1 and dc.get('elim', True):
            o, nm = rest[0]
            self._relabel(o, left[0], {'by': '중복 → 남은 이름 하나 (소거법)', 'score': 0.0})
            fixed.append(o['dup_fix'])
            rest = []
        for o, nm in rest:
            o['dup'] = nm
        return fixed

    def yakult_shape_rule(self, out, zones, img=None):
        """12-11 누운 야쿠르트 크기·모양 규칙. 비닐봉지·과자봉지로 인식된 물체의 위 카메라 마스크가 누운 야쿠르트 모양이면 yakult(누움)로.
        잰 값(같은 화면 px 기준, 라벨 실측과 같은 방법): 길이·폭 ÷ 색종이 한 변(최소 사각형), 길이/폭, 볼록함(넓이÷볼록 껍질), 꽉 참(넓이÷최소 사각형)
        반대 방향(진짜 비닐을 야쿠르트로) 막기: ① 모양 범위 안 (실측 비닐 0/360·과자봉지 0/275) ② 야쿠르트 자리가 빔
        (full: 화면·색종이 안·이번 판 성공에 야쿠르트 없음 / small: 플라스틱 자리 빔) ③ 비닐로 보인 물체가 남은 비닐 자리보다 많지 않으면 엄격 범위
        ④ 색종이 안 물체·자신 있는(max_conf↑) 물체 제외 ⑤ 여러 개면 범위 가운데에 가장 가까운 하나만. task2(다른 조 물체)는 안 씀. 바꾼 목록 반환"""
        rc = cfg.get('yakult_shape_rule') or {}
        self._ysr_why = None                       # 12-11: 안 바꾼 이유 (비닐·과자봉지 물체가 있을 때만 기록)
        if not rc.get('enabled', True) or task2_on() or 'yakult' not in cfg.get('classes', {}):
            return []
        items = [o for o in out if not o.get('is_zone') and 'x' in o]
        src0 = set(rc.get('from') or ['vinyl_bag', 'snack_wrapper'])
        has_src = any(o.get('name') in src0 and not o.get('in_zone') for o in items)

        def why(msg):
            if has_src:
                self._ysr_why = msg
            return []
        st = exam_set_name()
        placed = list(getattr(self, 'run_placed', None) or [])
        pcats = list(getattr(self, 'run_placed_cats', None) or [])
        for pn_, pc_ in list(getattr(self, 'run_pending', None) or []):   # 12-11: 놓았지만 확인 전인 물체도 자리를 차지한 것으로
            if pn_:
                placed = placed + [pn_]
                pcats = (pcats + [None] * (len(placed) - 1 - len(pcats)))[:len(placed) - 1] + [pc_ or category_of(pn_)]
        running = False
        try:
            running = bool(auto.running and not auto.single)
        except Exception:
            pass
        yk_ = [o for o in items if o.get('name') == 'yakult']
        if yk_:
            return why(f"이미 yakult 로 보이는 물체가 있음 ({yk_[0]['x']:.0f},{yk_[0]['y']:.0f}{' 색종이 안' if yk_[0].get('in_zone') else ''})")
        if 'yakult' in placed:
            return why('yakult 는 이번 판에 이미 성공(또는 놓고 확인 중)')
        q_ = one_each_quota()
        n_pl = sum(1 for o in items if (o.get('in_zone') or o.get('category')) == 'plastic') + sum(1 for c_ in pcats if c_ == 'plastic')
        if n_pl >= int(q_.get('plastic', 1)):            # 플라스틱 자리(small 1 · full 2)가 이미 다 참 → 야쿠르트일 수 없음
            return why(f'플라스틱 자리가 이미 다 참 ({n_pl}/{int(q_.get("plastic", 1))})')
        zs = []
        for z in zones:
            P = z.get('poly')
            if P is not None and len(P) >= 4:
                r_ = cv2.minAreaRect(np.asarray(P, np.float32).reshape(-1, 2))
                zs.append((r_[1][0] + r_[1][1]) / 2.0)
        if not zs:
            return why('색종이가 화면에 안 보여 크기를 못 잼')
        zpx = float(np.median(zs))
        src = set(rc.get('from') or ['vinyl_bag', 'snack_wrapper'])
        vin = [o for o in items if not o.get('in_zone') and o.get('category') == 'vinyl']
        rem_v = int(one_each_quota().get('vinyl', 2))
        if running:
            try:
                rem_v = int(auto.remaining_by_material().get('vinyl', rem_v))
            except Exception:
                pass
        rem_v -= sum(1 for o in items if o.get('in_zone') == 'vinyl')
        surplus = len(vin) > max(0, rem_v)
        tier_p = rc.get('box_loose') if surplus else rc.get('box_strict')     # 12-11: 640×480 원래 비율로 다시 잰 값 (예전 loose·strict 키는 안 씀)
        if not tier_p:
            return []

        def feats(P):
            P = np.asarray(P, np.float32).reshape(-1, 2)
            if len(P) < 5:
                return None
            m = P.mean(0)
            w_, v_ = np.linalg.eigh(np.cov((P - m).T))
            maj = v_[:, 1]
            mi = np.array([-maj[1], maj[0]])
            L = float(np.ptp((P - m) @ maj))
            W = float(np.ptp((P - m) @ mi))
            A = float(cv2.contourArea(P))
            r_ = cv2.minAreaRect(P)
            return {'lz': L / zpx, 'wz': W / zpx, 'asp': L / max(1.0, W),
                    'sol': A / max(1e-6, float(cv2.contourArea(cv2.convexHull(P)))), 'fill': A / max(1e-6, r_[1][0] * r_[1][1])}

        def inside(f, p):
            return (p['lz'][0] <= f['lz'] <= p['lz'][1] and p['wz'][0] <= f['wz'] <= p['wz'][1] and p['asp'][0] <= f['asp'] <= p['asp'][1]
                    and f['sol'] >= p['sol'] and f['fill'] >= p['fill'])
        cands = []
        miss = []
        for o in items:
            if o.get('name') not in src or o.get('in_zone') or not o.get('poly'):
                continue
            if float(o.get('conf', 0)) > float(rc.get('max_conf', 0.97)):
                miss.append(f"{o['name']}({o['x']:.0f},{o['y']:.0f}) 신뢰도 {float(o.get('conf', 0)):.2f} > {rc.get('max_conf', 0.97)}")
                continue
            f = feats(o['poly'])
            if not f:
                continue
            if not inside(f, tier_p):
                nm_ = {'lz': '길이', 'wz': '폭', 'asp': '길쭉함'}
                bad_ = [f"{nm_[k_]} {f[k_]:.2f}∉{tier_p[k_][0]}~{tier_p[k_][1]}" for k_ in ('lz', 'wz', 'asp')
                        if not (tier_p[k_][0] <= f[k_] <= tier_p[k_][1])]
                if f['sol'] < tier_p['sol']:
                    bad_.append(f"볼록함 {f['sol']:.2f}<{tier_p['sol']}")
                if f['fill'] < tier_p['fill']:
                    bad_.append(f"꽉 참 {f['fill']:.2f}<{tier_p['fill']}")
                miss.append(f"{o['name']}({o['x']:.0f},{o['y']:.0f}) {'기본' if surplus else '엄격'} 기준 밖: " + ', '.join(bad_))
                continue
            lm_ = rc.get('lap_max')
            if lm_ is not None and img is not None:
                # 표면 결: 누운 야쿠르트는 매끈(라플라시안 평균 6~9), 주름진 비닐·인쇄된 종이팩은 거침 (실측 비닐 중 모양만 같은 1개도 11)
                try:
                    g_ = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
                    mk_ = np.zeros(g_.shape[:2], np.uint8)
                    cv2.fillPoly(mk_, [np.asarray(o['poly'], np.int32).reshape(-1, 1, 2)], 1)
                    mk_ = cv2.erode(mk_, np.ones((5, 5), np.uint8)) > 0
                    if mk_.sum() >= 30:
                        f['lap'] = float(np.abs(cv2.Laplacian(g_, cv2.CV_32F))[mk_].mean())
                        if f['lap'] > float(lm_):
                            miss.append(f"{o['name']}({o['x']:.0f},{o['y']:.0f}) 표면 거칠기 {f['lap']:.1f} > {lm_}")
                            continue
                except Exception:
                    pass
            d_ = sum((math.log(f[k] / (sum(tier_p[k]) / 2.0))) ** 2 for k in ('lz', 'wz', 'asp'))
            cands.append((d_, o, f))
        if not cands:
            return why(' / '.join(miss[:3]) if miss else '비닐·과자봉지 물체가 집을 수 있는 자리에 없음')
        _, o, f = min(cands, key=lambda t: t[0])
        rec = {'from': o['name'], 'conf': round(float(o.get('conf', 0)), 2), 'x': o['x'], 'y': o['y'], 'tier': '기본' if surplus else '엄격',
               **{k: round(v, 2) for k, v in f.items()}}
        lying, pc = pose_of('yakult', max(1.8, f['asp']))
        if not lying:                                     # classes.yakult.pose = standing 이어도 모양이 누움이면 누운 병 높이로
            cc0 = class_cfg('yakult')
            dia = float(cc0.get('diameter_cm', 3.8))
            lg = cfg.get('lying_round_grasp') or {}
            gz = min(float(cc0.get('grasp_z', 4.5)), dia * 0.5)
            if lg.get('enabled', True):
                gz = max(float(lg.get('min_z', 1.0)), gz - float(lg.get('below_cm', 0.8)))
            pc = {'height': dia, 'grasp_z': round(gz, 2)}
        try:                                              # 위치: 높이 보정 전 좌표에서 누운 야쿠르트 높이로 다시
            ctx = getattr(self, 'last_ctx', None)
            cam_xy = ctx[3] if ctx else None
            xy0 = o.get('xy0')
            Hc = cam_height()
            h_ = float(pc['height']) * center_frac('yakult')
            if xy0 and cam_xy is not None and Hc > h_:
                o['x'] = round(cam_xy[0] + (xy0[0] - cam_xy[0]) * (Hc - h_) / Hc, 1)
                o['y'] = round(cam_xy[1] + (xy0[1] - cam_xy[1]) * (Hc - h_) / Hc, 1)
                o['r'] = round(math.hypot(o['x'], o['y']), 1)
        except Exception:
            pass
        o['shape_rule'] = rec
        o['name'] = 'yakult'
        o['category'] = category_of('yakult')
        o.update(lying=True, pose_name='lying', eff_height=pc['height'], eff_grasp_z=pc['grasp_z'], pose_fix='lying', pose_by='shape_rule',
                 pose_why=f"모양 규칙: 누운 야쿠르트 (길이 {rec['lz']}·폭 {rec['wz']}×색종이)")
        o.pop('pose_unsure', None)
        return [rec]

    def _lookalike_scores(self, out, zones, img):
        """12-11: 물체마다 7종류 판별식 확률 → o['la_pm'] (yakult = 누움+섬). 이름 다시 정하기(소거법)에서 '다른 근거가 없을 때'
        모양만 보던 것을 대신함 (예: 누운 야쿠르트를 vinyl_bag 으로 보고 소거법이 snack_wrapper 를 주던 문제)"""
        if img is None:
            return
        zs = []
        for z in zones:
            P = z.get('poly')
            if P is not None and len(P) >= 4:
                r_ = cv2.minAreaRect(np.asarray(P, np.float32).reshape(-1, 2))
                zs.append((r_[1][0] + r_[1][1]) / 2.0)
        if not zs:
            return
        zpx = float(np.median(zs))
        for o in out:
            if o.get('is_zone') or 'x' not in o or not o.get('poly'):
                continue
            try:
                f = core.lookalike_feats(img, o['poly'], zpx)
                if not f:
                    continue
                pm, _ = core.lookalike_probs(f)
                d = {}
                for k, v in pm.items():
                    k2 = 'yakult' if k.startswith('yakult') else k
                    d[k2] = round(d.get(k2, 0.0) + float(v), 3)
                o['la_pm'] = d
            except Exception:
                pass

    def lookalike_rule(self, out, zones, img=None):
        """12-11 헷갈리는 물체 쌍 바로잡기: 비닐↔요플레, 종이팩→누운 야쿠르트, 비닐↔종이공, 종이공→선 야쿠르트.
        위 카메라 마스크의 모양(크기÷색종이·길쭉함·볼록함·꽉 참) + 색·결(채도·밝기·밝기 흩어짐·경계·거칠기·어두운 비율)로
        ① 두 물체만 가르는 판별식 확신도 ≥ 쌍별 문턱 ② 7종류 전체 판별식도 바꿀 물체를 1순위 ③ 쌍별 추가 조건
        (종이공→비닐: 볼록함 ≤ 0.93 / 종이공→선 야쿠르트: 뚜껑 고리 보임) ④ 바꿀 쪽 재질 자리가 남고 (full) 같은 이름이 화면·성공에 없음
        ⑤ 색종이 안·자신 있는(max_conf↑) 물체·task2 제외. 확신도 높은 것부터 하나씩 (자리 다시 셈). 바꾼 목록 반환"""
        lc = cfg.get('lookalike') or {}
        if not lc.get('enabled', True) or task2_on() or img is None:
            return []
        pairs = {k.replace('_to_', '>'): v for k, v in (lc.get('pairs') or {}).items() if (v or {}).get('enabled', True)}   # 설정 키 a_to_b = 모델 키 a>b
        if not pairs:
            return []
        items = [o for o in out if not o.get('is_zone') and 'x' in o]
        zs = []
        for z in zones:
            P = z.get('poly')
            if P is not None and len(P) >= 4:
                r_ = cv2.minAreaRect(np.asarray(P, np.float32).reshape(-1, 2))
                zs.append((r_[1][0] + r_[1][1]) / 2.0)
        if not zs:
            return []
        zpx = float(np.median(zs))
        st = exam_set_name()
        q_ = one_each_quota()
        placed = list(getattr(self, 'run_placed', None) or [])
        pcats = list(getattr(self, 'run_placed_cats', None) or [])
        for pn_, pc_ in list(getattr(self, 'run_pending', None) or []):   # 12-11: 놓았지만 확인 전인 물체도 자리를 차지한 것으로
            if pn_:
                placed = placed + [pn_]
                pcats = (pcats + [None] * (len(placed) - 1 - len(pcats)))[:len(placed) - 1] + [pc_ or category_of(pn_)]
        tname = {'yakult_lie': 'yakult', 'yakult_stand': 'yakult'}

        def used(m, skip=None):
            inz = sum(1 for o in items if o.get('in_zone') == m)
            pl = sum(1 for c_ in pcats if c_ == m) if pcats else sum(1 for n_ in placed if category_of(n_) == m)
            tab = sum(1 for o in items if o is not skip and not o.get('in_zone') and o.get('category') == m)
            return max(inz, pl) + tab

        cands = []
        for o in items:
            if o.get('in_zone') or not o.get('poly') or float(o.get('conf', 0)) > float(lc.get('max_conf', 0.97)):
                continue
            mine = [(k, v) for k, v in pairs.items() if k.split('>')[0] == o.get('name')]
            if not mine:
                continue
            try:
                f = core.lookalike_feats(img, o['poly'], zpx)
                if not f:
                    continue
                pm, pp = core.lookalike_probs(f)
            except Exception:
                continue
            top = max(pm, key=pm.get)
            for k, v in mine:
                tgt = k.split('>')[1]
                if top != tgt or pp.get(k, 0.0) < float(v.get('p', 0.95)):
                    continue
                if v.get('sol_max') is not None and f['sol'] > float(v['sol_max']):
                    continue
                ring = None
                if v.get('ring_min') is not None:
                    try:
                        ring = round(float(core.cap_ring(img, o['poly'])), 2)
                    except Exception:
                        ring = 0.0
                    if ring < float(v['ring_min']):
                        continue
                cands.append((pp[k], o, k, tgt, f, pm[tgt], ring))
        done, changed = set(), []
        for pk, o, k, tgt, f, pmt, ring in sorted(cands, key=lambda t: -t[0]):
            if id(o) in done:
                continue
            nm = tname.get(tgt, tgt)
            cat = category_of(nm)
            if cat != o.get('category') and used(cat, skip=o) >= int(q_.get(cat, 0)):
                continue                                   # 바꿀 재질 자리가 이미 다 참
            if st == 'full' and (nm in placed or any(x is not o and x.get('name') == nm for x in items)):
                continue                                   # 그 이름이 이미 화면·성공에 있음
            rec = {'from': o['name'], 'to': nm, 'pose': 'lying' if tgt == 'yakult_lie' else ('standing' if tgt == 'yakult_stand' else None),
                   'conf': round(float(o.get('conf', 0)), 2), 'p': round(pk, 3), 'mc': round(pmt, 3), 'ring': ring, 'x': o['x'], 'y': o['y'],
                   'feats': {kk: round(vv, 3) for kk, vv in f.items()}}
            for kk in ('lying', 'pose_name', 'eff_height', 'eff_grasp_z', 'pose_applied', 'pose_fix', 'pose_by', 'pose_why', 'pose_unsure',
                       'chord', 'cup', 'cup_lie', 'lying_cup', 'grasp_shift', 'grip_open', 'grip_w', 'kind_unsure', 'stand_fit', 'box_face', 'box_grip_w'):
                o.pop(kk, None)
            o['name'], o['category'] = nm, cat
            if tgt == 'yakult_lie':
                lying, pc = pose_of('yakult', max(1.8, f['asp']))
                if not lying:
                    cc0 = class_cfg('yakult')
                    dia = float(cc0.get('diameter_cm', 3.8))
                    lg = cfg.get('lying_round_grasp') or {}
                    gz = min(float(cc0.get('grasp_z', 4.5)), dia * 0.5)
                    if lg.get('enabled', True):
                        gz = max(float(lg.get('min_z', 1.0)), gz - float(lg.get('below_cm', 0.8)))
                    pc = {'height': dia, 'grasp_z': round(gz, 2)}
                o.update(lying=True, pose_name='lying', eff_height=pc['height'], eff_grasp_z=pc['grasp_z'], pose_fix='lying', pose_by='lookalike')
                h_ = float(pc['height'])
            elif tgt == 'yakult_stand':
                o.update(lying=False, pose_fix='standing', pose_by='lookalike')
                h_ = float(class_cfg('yakult').get('height', 7.5))
            elif nm == 'yogurt_cup':
                o.update(lying=False, pose_unsure=True, pose_by='lookalike')   # 컵 자세는 모름 → 몸통 비스듬히 잡기·LLM·두 번째는 반대 자세
                o['img_wh'] = [int(img.shape[1]), int(img.shape[0])]
                h_ = float(class_cfg(nm).get('height', 5.5))
            else:
                o['lying'] = False
                h_ = float(class_cfg(nm).get('height', 2.0) or 2.0)
            try:                                           # 위치: 높이 보정 전 좌표에서 새 물체 높이로 다시
                ctx = getattr(self, 'last_ctx', None)
                cam_xy = ctx[3] if ctx else None
                xy0 = o.get('xy0')
                Hc = cam_height()
                hh = h_ * center_frac(nm)
                if xy0 and cam_xy is not None and Hc > hh:
                    o['x'] = round(cam_xy[0] + (xy0[0] - cam_xy[0]) * (Hc - hh) / Hc, 1)
                    o['y'] = round(cam_xy[1] + (xy0[1] - cam_xy[1]) * (Hc - hh) / Hc, 1)
                    o['r'] = round(math.hypot(o['x'], o['y']), 1)
            except Exception:
                pass
            o['lookalike'] = rec
            done.add(id(o))
            changed.append(rec)
        return changed

    def count_cap(self, out):
        """12-09 D 시험 물체 수 고정: 책상 위 물체 수 ≤ 시험 개수(small 3·full 6·모의 = 배치 수) − 확인된 성공(재질별).
        넘치면(비닐 한 장이 반반 두 물체로 보이는 등) 가까운(merge_cm) 같은 재질 또는 둘 다 말랑한 두 물체를 하나로 합침:
        신뢰도 높은 쪽 이름·모양을 쓰고 위치는 두 중심의 가운데(반반이면 가운데가 실제 중심). 자동 분류·모의 시험 판에서만. 바꾼 목록 반환"""
        cc_ = cfg.get('count_cap') or {}
        if not cc_.get('enabled', True):
            return []
        try:
            a_ = auto
            if not a_.running or a_.single or a_.mode != 'auto':
                return []
            need = int(a_.exam_target_n())
            got = int(a_._confirmed_n())
        except Exception:
            return []
        in_n = sum(1 for o in out if not o.get('is_zone') and o.get('in_zone'))
        allow = max(0, need - max(got, in_n))
        soft = set(cc_.get('soft_classes') or ['vinyl_bag', 'snack_wrapper', 'paper_ball'])
        mcm = float(cc_.get('merge_cm', 8.0))
        merged = []
        while True:
            tab = [o for o in out if not o.get('is_zone') and 'x' in o and not o.get('in_zone')]
            if len(tab) <= allow:
                break
            best = None
            for i in range(len(tab)):
                for j in range(i + 1, len(tab)):
                    a, b = tab[i], tab[j]
                    same = (a.get('category') or category_of(a['name'])) == (b.get('category') or category_of(b['name']))
                    if not same and not (cc_.get('cross_soft', False) and a['name'] in soft and b['name'] in soft):
                        # 12-11: 다른 재질(비닐·종이공)은 기본으로 안 합침 — 실제 시험에서 3.8cm 떨어진 진짜 비닐봉지·종이공을 합쳐 하나를 잃음
                        continue
                    d = math.hypot(a['x'] - b['x'], a['y'] - b['y'])
                    if d <= mcm and (best is None or d < best[0]):
                        best = (d, a, b)
            if best is None:
                break
            d, a, b = best
            keep, drop = (a, b) if float(a.get('conf', 0)) >= float(b.get('conf', 0)) else (b, a)
            info = {'from': [keep['name'], drop['name']], 'dist_cm': round(d, 1),
                    'xy_keep': [keep['x'], keep['y']], 'xy_drop': [drop['x'], drop['y']], 'allow': allow, 'need': need, 'got': got}
            keep['x'] = round((keep['x'] + drop['x']) / 2, 1)
            keep['y'] = round((keep['y'] + drop['y']) / 2, 1)
            keep['r'] = round(math.hypot(keep['x'], keep['y']), 1)
            keep['count_merge'] = info
            out.remove(drop)
            merged.append(info)
        return merged

    def recover_missing(self, objs, img):
        """보이는 물체(색종이 안 포함)가 시험 수보다 적으면: 그 화면을 낮은 문턱(dup_fix.low_conf)으로 한 번 더 인식해
        빠진 재질(또는 빠진 이름)의 검출만, 기존 물체와 안 겹치고 작업 범위 안이면 → 확대 재검출로 확인한 것만 추가"""
        if not rule('recover_missing') or img is None:
            return []
        dc = cfg.get('dup_fix') or {}
        cur = [o for o in objs if not o.get('is_zone') and 'x' in o]
        need = exam_n()
        if len(cur) >= need:
            return []
        quota = one_each_quota()
        have = {}
        for o in cur:
            have[o.get('category')] = have.get(o.get('category'), 0) + 1
        short = [m for m, q in quota.items() if have.get(m, 0) < q]
        names = [c for c in cfg['classes'] if (category_of(c) in short if short else True)]
        uniq = set(dc.get('uniq_classes') or [])
        seen = {o['name'] for o in cur}
        names = [c for c in names if not (c in uniq and c in seen)]
        if not names:
            return []
        ctx = getattr(self, 'last_ctx', None)
        if not ctx or ctx[0] is not img:
            return []
        _, cal, cam, cam_xy, zone_cm, grip_boxes = ctx
        dets = detector.detect(img, conf=float(dc.get('low_conf', 0.1)), cam=cam)
        added = []
        for d in sorted(dets, key=lambda d: -float(d.get('conf', 0))):
            if len(cur) + len(added) >= need:
                break
            if d['name'] not in names or not d.get('box'):
                continue
            bu, bv = (d['box'][0] + d['box'][2]) / 2, (d['box'][1] + d['box'][3]) / 2
            if any(abs(bu - o['u']) < 25 and abs(bv - o['v']) < 25 for o in cur + added if o.get('u') is not None):
                continue
            # 12-11: 이미 있는 물체 상자와 30% 넘게 겹치면 그 물체의 일부 (예: 합친 종이팩의 하늘색 부분을 yogurt_cup 으로 다시 찾음)
            b_ = d['box']
            ab_ = max(1.0, (b_[2] - b_[0]) * (b_[3] - b_[1]))
            if any(o.get('box') and max(0.0, min(b_[2], o['box'][2]) - max(b_[0], o['box'][0])) *
                   max(0.0, min(b_[3], o['box'][3]) - max(b_[1], o['box'][1])) / ab_ > 0.3 for o in cur + added):
                continue
            zd = self.zoom_detect(img, d['box'])
            zbest = next(((n_, c_, d_) for n_, c_, d_ in zd if n_ in cfg['classes']), None)
            if zbest and category_of(zbest[0]) in (short or [category_of(zbest[0])]):
                d = {**zbest[2], 'conf': max(float(d.get('conf', 0)), zbest[1])}
                why = f"확대 재검출 {zbest[0]} {zbest[1]:.2f}"
            elif float(d.get('conf', 0)) >= 0.3:
                why = f"낮은 문턱 {d['conf']:.2f}"
            else:
                continue
            o = self.obj_from_det(d, img, cal, cam, cam_xy, zone_cm, grip_boxes)
            if 'x' not in o or not o.get('in_workspace'):
                continue
            o['recovered'] = {'why': why, 'missing': short or names}
            o['votes'] = '재검색'
            o['uncertain'] = True
            added.append(o)
        return added

    def _mark_zones(self, objs, learn=True):
        """구역(색종이)은 집기 대상에서 빼고 위치를 기억, 구역 안 물체는 '분류됨'으로 표시 (learn=False: 위치 기억 안 함)"""
        zcfg = cfg.get('zones', {})
        m = float(cfg.get('zone_margin', 1.3))
        zones = [o for o in objs if o['name'] in zcfg]
        for z in zones:
            z['is_zone'] = True
            z['pickable'] = False
            if 'x' in z and learn:
                ZONES[z['category']] = {'name': z['name'], 'x': z['x'], 'y': z['y'], 'ts': time.time(),
                                        'conf': round(z['conf'], 2), 'len_cm': z.get('len_cm'), 'wid_cm': z.get('wid_cm')}
        rc = cfg.get('resort', {})
        fin = float(cfg.get('zone_in_frac', 1.0))
        for o in objs:
            if o.get('is_zone'):
                continue
            o['in_zone'] = None
            o.pop('zone_edge', None)
            inner = False
            for z in zones:
                x1, y1, x2, y2 = z['box']
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                hw0, hh0 = (x2 - x1) / 2, (y2 - y1) / 2
                if abs(o['u'] - cx) <= hw0 * fin and abs(o['v'] - cy) <= hh0 * fin:
                    # '들어갔다' = 중심이 색종이 박스 안 (채점·분류됨 기준). 예전엔 1.3배 띠까지 '분류됨' → 밖 8px 물체가 후보에서 빠짐
                    o['in_zone'] = z['category']
                    f_ = rc.get('inner_frac', 0.75)        # 색종이 원래 크기의 안쪽 75% 안이면 '확실히 안'
                    inner = abs(o['u'] - cx) <= hw0 * f_ and abs(o['v'] - cy) <= hh0 * f_
                    break
                if abs(o['u'] - cx) <= hw0 * m and abs(o['v'] - cy) <= hh0 * m and not o.get('zone_edge'):
                    o['zone_edge'] = z['category']          # 찾기용 여유 띠: 색종이 바로 밖 (분류 안 됨 → 다시 집어 안쪽으로)
            o['pickable'] = bool(o.get('in_workspace')) and 'x' in o and o['in_zone'] is None
            o.pop('resort', None)
            o.pop('resort_check', None)
            if o['in_zone'] and o['in_zone'] != o.get('category') and rc.get('enabled', True) and 'x' in o:
                # 틀린 색종이에 있음: 재질이 확실하고 색종이 안쪽이면 다시 분류할 후보 / 경계·애매하면 한 번 더 관측
                sure = (o.get('conf', 0) >= rc.get('min_conf', 0.6) and not o.get('uncertain') and not o.get('ov')
                        and (is_known(o['name']) or core.material_of(o['name'], cfg)))
                if sure and inner:
                    o['resort'] = True
                    o['pickable'] = bool(o.get('in_workspace', True))
                else:
                    o['resort_check'] = True

    def run(self):
        while True:
            # 12-11: 시연 녹화 중엔 위 카메라 인식(YOLO ~0.9초/장)을 쉼 → CPU 를 녹화에 (과열·스로틀 때 8~9fps 로 떨어지던 것)
            #   집기 시연의 시작 위치는 [위로] 때 본 값을 쓰므로 녹화 중 인식은 필요 없음
            rec_, ro_ = globals().get('recorder'), globals().get('REC_OPT') or {}     # 스레드가 이 둘보다 먼저 시작됨
            if self.enabled and not auto.running and not ((rec_ is not None and rec_.running) or ro_.get('pending')):
                try:
                    objs, img_ = self.analyze()
                    try:
                        self.assign_names(objs, img_, full=False)     # 위로·집기 시험도 자동 분류와 같은 이름 규칙
                    except Exception as e:
                        self.vote_info['dup_fix_error'] = str(e)
                    with self.lock:
                        self.objects, self.ts = objs, time.time()
                    if any(o.get('is_zone') for o in objs) and time.time() - self._zsave > 5:
                        save_json(P('zones_seen.json'), ZONES)
                        self._zsave = time.time()
                    self._check_drift()
                    for cam in cams:
                        if cam != cfg['detect_camera'] and time.time() - self.viewed.get(cam, 0) < 3:
                            ex = self.analyze_boxes(cam)
                            with self.lock:
                                self.extra[cam] = ex
                except Exception as e:
                    state_msg(f'검출 오류: {e}')
            time.sleep(cfg['detect_interval_s'])


MATERIAL_MIGRATED = core.migrate_material_rules(cfg)      # 예전 Pi 설정의 팀 규칙 살리기
MOCK = {'layout': [], 'id': None, 'show': False, 'last': None,
        'ab': {'on': False, 'A': {}, 'B': {}, 'next': 'A', 'names': {'A': 'A', 'B': 'B'}}, 'running_ab': None}
MOCK['ab'].update({k: v for k, v in load_json(P('mock_ab.json'), {}).items() if k in ('on', 'A', 'B', 'next', 'names')})


def _pick_paths(src, over, prefix=()):
    """over 에 있는 키 경로만 src 에서 꺼내기 (A/B 실행 뒤 되돌릴 원래 값)"""
    out = {}
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(src.get(k), dict) and k not in ('classes', 'prompts'):
            out[k] = _pick_paths(src[k], v)
        else:
            out[k] = json.loads(json.dumps(src.get(k)))
    return out


def draw_overlay(img, cam, objs):
    out = img.copy()
    cal = calib[cam]
    if WRIST_CAL and time.time() < WRIST_CAL.get('until', 0) and cam == 'top' and cal.H is not None:
        # 손목 방향 시험: 그리퍼 끝 높이에서 본 '손가락이 닫혀야 하는 방향' (굵은 핑크)
        hw_ = core.open_width_cm(cfg) / 2.0 + 1.0
        ca_, sa_ = math.cos(math.radians(WRIST_CAL['dir'])), math.sin(math.radians(WRIST_CAL['dir']))
        e1 = proj_px(cal, WRIST_CAL['x'] - hw_ * ca_, WRIST_CAL['y'] - hw_ * sa_, WRIST_CAL['z'], (out.shape[1], out.shape[0]))
        e2 = proj_px(cal, WRIST_CAL['x'] + hw_ * ca_, WRIST_CAL['y'] + hw_ * sa_, WRIST_CAL['z'], (out.shape[1], out.shape[0]))
        if e1 and e2:
            cv2.line(out, (int(e1[0]), int(e1[1])), (int(e2[0]), int(e2[1])), (0, 0, 0), 7)
            cv2.line(out, (int(e1[0]), int(e1[1])), (int(e2[0]), int(e2[1])), (255, 0, 255), 4)
            cv2.putText(out, 'wrist test: fingers should close along this line', (10, out.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
    if MOCK.get('show') and cam == cfg['detect_camera'] and cal.H is not None:     # 모의 시험: 놓을 위치 표시
        for it in MOCK['layout']:
            p = cal.table_to_px(it['x'], it['y'])
            q = cal.table_to_px(it['x'] + 2.5, it['y'])
            if not p:
                continue
            rr = int(abs(q[0] - p[0]) + abs(q[1] - p[1])) if q else 20
            col = (0, 200, 0) if it.get('placed') else (255, 0, 255)
            cv2.circle(out, (int(p[0]), int(p[1])), max(8, rr), col, 2)
            a_ = math.radians(it.get('angle', 0))
            e = cal.table_to_px(it['x'] + 2.5 * math.cos(a_), it['y'] + 2.5 * math.sin(a_))
            if e:
                cv2.line(out, (int(p[0]), int(p[1])), (int(e[0]), int(e[1])), col, 2)
            cv2.putText(out, f"{it['i']}:{it['name']}", (int(p[0]) - 30, int(p[1]) - max(8, rr) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    mp_ = mat_poly_cm()
    if cam == 'top' and mp_ is not None and cal.H is not None \
            and str((cfg.get('work_area') or {}).get('mode', 'mat')).lower() == 'mat':      # 검정 작업판 (자동 분류 대상 범위)
        pp_ = [cal.table_to_px(float(a_), float(b_)) for a_, b_ in mp_]
        pp_ = [[int(q[0]), int(q[1])] for q in pp_ if q is not None]
        if len(pp_) >= 3:
            cv2.polylines(out, [np.array(pp_, np.int32).reshape(-1, 1, 2)], True, (90, 200, 90), 1)
    if cal.H is not None and cfg.get('show_arc', True):            # 작업 영역 호 (참고용) + 베이스
        pts = []
        for deg in range(-90, 91, 5):
            p = cal.table_to_px(cfg['workspace_radius'] * math.cos(math.radians(deg)),
                                cfg['workspace_radius'] * math.sin(math.radians(deg)))
            if p:
                pts.append([int(p[0]), int(p[1])])
        if len(pts) > 1:
            cv2.polylines(out, [np.array(pts, np.int32)], False, (0, 255, 255), 1)
        b = cal.table_to_px(0, 0)
        if b:
            cv2.drawMarker(out, (int(b[0]), int(b[1])), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
    if cfg.get('show_ignored', True):          # 그리퍼(ignore_classes): 회색 점선 박스로만 표시 — 집기 대상 아님
        ts_, ign_ = (getattr(detector, 'ignored_by_cam', {}) or {}).get(cam, (0, []))
        if time.time() - ts_ < 3.0:
            for g in ign_:
                x1, y1, x2, y2 = [int(v) for v in g['box']]
                for k_ in range(x1, x2, 10):
                    cv2.line(out, (k_, y1), (min(k_ + 5, x2), y1), (170, 170, 170), 1)
                    cv2.line(out, (k_, y2), (min(k_ + 5, x2), y2), (170, 170, 170), 1)
                for k_ in range(y1, y2, 10):
                    cv2.line(out, (x1, k_), (x1, min(k_ + 5, y2)), (170, 170, 170), 1)
                    cv2.line(out, (x2, k_), (x2, min(k_ + 5, y2)), (170, 170, 170), 1)
                cv2.putText(out, f"{g['name']} {g['conf']:.2f} (ignore)", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1)
    for i, o in enumerate(objs):
        x1, y1, x2, y2 = [int(v) for v in o['box']]
        col = CAT_COLOR.get(o['category'], (200, 200, 200))
        if o.get('is_zone'):                 # 색종이 구역: 두꺼운 테두리, 집지 않음
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 3)
            cv2.putText(out, f"ZONE {o['category']}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            continue
        if not o.get('in_workspace', True) or o.get('in_zone'):
            col = (120, 120, 120)
        if o.get('poly') and len(o['poly']) >= 3:      # 분할 마스크 윤곽 = 물체 테두리 (박스는 바닥까지 포함하니 안 그림)
            cv2.polylines(out, [np.array(o['poly'], np.int32).reshape(-1, 1, 2)], True, col, 2)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        if o.get('angle_img') is not None:            # 긴 축 (집을 때 손가락은 이 축에 수직)
            a_ = math.radians(o['angle_img'])
            L = 18
            cv2.line(out, (int(o['u'] - L * math.cos(a_)), int(o['v'] - L * math.sin(a_))),
                     (int(o['u'] + L * math.cos(a_)), int(o['v'] + L * math.sin(a_))), col, 1)
        cv2.circle(out, (int(o['u']), int(o['v'])), 3, col, -1)
        if 'x' in o and cal.H is not None and not o.get('in_zone'):   # + = 손가락이 닫히는 곳 (원근·높이 보정 뒤 집는 위치를 그 높이에서 본 자리)
            gx_, gy_ = o['x'], o['y']
            if o.get('lying_cup') and o.get('grasp_shift'):
                gx_, gy_ = gx_ + o['grasp_shift'][0], gy_ + o['grasp_shift'][1]
            # 손가락이 닫히는 높이에서 본 자리: 위 카메라는 높은 곳을 바깥쪽으로 보이게 하니, 테이블 좌표를 그 높이만큼 카메라에서 멀어지게 옮겨 그림
            zg = o.get('eff_grasp_z')
            if (o.get('cup') or {}).get('kind') == 'inverted' and not o.get('lying'):
                zg = float(class_cfg(o['name']).get('height', 5.5)) - float((cfg.get('lying_cup') or {}).get('inv_depth_cm', 1.6))
            tq = proj_px(cal, gx_, gy_, zg, (out.shape[1], out.shape[0]))
            if tq:
                cv2.drawMarker(out, (int(tq[0]), int(tq[1])), (0, 0, 0), cv2.MARKER_CROSS, 13, 4)
                cv2.drawMarker(out, (int(tq[0]), int(tq[1])), (255, 255, 255), cv2.MARKER_CROSS, 13, 2)
            # 핑크 선 = 손가락이 실제로 닫히는 방향 (11-30: 모든 물체, 집을 때 쓰는 grip_dir_table 그대로 · 길이 = 그리퍼 벌림)
            gd_ = grip_dir_table(o) if not o.get('is_zone') else None
            if gd_ is not None:
                hw_ = core.open_width_cm(cfg) / 2.0
                ca_, sa_ = math.cos(math.radians(gd_)), math.sin(math.radians(gd_))
                e1 = proj_px(cal, gx_ - hw_ * ca_, gy_ - hw_ * sa_, zg, (out.shape[1], out.shape[0]))
                e2 = proj_px(cal, gx_ + hw_ * ca_, gy_ + hw_ * sa_, zg, (out.shape[1], out.shape[0]))
                if e1 and e2:
                    cv2.line(out, (int(e1[0]), int(e1[1])), (int(e2[0]), int(e2[1])), (0, 0, 0), 4)
                    cv2.line(out, (int(e1[0]), int(e1[1])), (int(e2[0]), int(e2[1])), (255, 0, 255), 2)
        cd_ = o.get('cup_draw')
        if cd_ and not o.get('in_zone') and o.get('lying_cup'):   # 누운 요플레: 입구→바닥 화살표 (손가락 선은 위 핑크 선)
            a1, a2 = cd_['axis']
            cv2.arrowedLine(out, (int(a1[0]), int(a1[1])), (int(a2[0]), int(a2[1])), (0, 230, 255), 2, tipLength=0.25)
        nk = o.get('neck')
        if nk and not o.get('in_zone'):                # 누운 야쿠르트 목(좁은 끝) 방향: 노랑 = 확실(세워 놓음) / 회색 = 불확실(눕혀 놓음)
            a_ = math.radians(nk['img'])
            L = max(16, int(0.55 * (nk.get('len_px') or 40)))
            ncol = (0, 230, 255) if nk['ok'] else (150, 150, 150)
            tip = (int(o['u'] + L * math.cos(a_)), int(o['v'] + L * math.sin(a_)))
            cv2.arrowedLine(out, (int(o['u']), int(o['v'])), tip, (0, 0, 0), 4, tipLength=0.35)
            cv2.arrowedLine(out, (int(o['u']), int(o['v'])), tip, ncol, 2, tipLength=0.35)
            cv2.putText(out, f"neck {nk['taper'] * 100:.0f}%" + ('' if nk['ok'] else '?'), (tip[0] + 4, tip[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, ncol, 1)
        txt = f"{i}:{'?' if o.get('ov') else ''}{o['name']} {o['conf']:.2f}"
        if o.get('ov_name'):
            txt += f" ->{o['category']}"
        if o.get('in_zone'):
            txt += ' [sorted]'
        elif 'x' in o:
            txt += f" ({o['x']:.0f},{o['y']:.0f})"
        cv2.putText(out, txt, (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return out


# ============================================================================= 자동 분류
LAST_CORR = {}                         # 12-01 5차: 마지막 집기에 실제로 쓴 위치 보정 (규칙 탭 실시간 보기)


EXAM_POSES = {'yakult': [('standing', '선 병'), ('lying', '누움')],
              'yogurt_cup': [('upright', '입구 위'), ('inverted', '뒤집힘'), ('lying', '누움')],
              'carton': [('standing', '선 상자'), ('wide', '누움 넓은 면 위'), ('narrow', '누움 좁은 면 위')],
              'paper_ball': [('any', '아무 자세')], 'vinyl_bag': [('any', '아무 자세')], 'snack_wrapper': [('any', '아무 자세')]}
CELL_R_KO, CELL_A_KO = ('가까움', '중간', '멀리'), ('왼쪽', '가운데', '오른쪽')
EXAM_STATS_LOCK = threading.Lock()


def exam_pose(o):
    """12-02 경우의 수 지도의 자세 (집는 계획과 상관없이 놓인 모양)"""
    n, ly = o.get('name') or o.get('obj'), bool(o.get('lying'))
    if n == 'yakult':
        return 'lying' if ly else 'standing'
    if n == 'yogurt_cup':
        return 'lying' if ly else ('upright' if (o.get('cup') or {}).get('kind') == 'upright' else 'inverted')
    if n == 'carton':
        f = o.get('box_face')
        return f if f in ('standing', 'wide', 'narrow') else ('wide' if ly else 'standing')
    return 'any'


def exam_cell(x, y):
    """9칸: 거리(가까움·중간·멀리) × 방향(왼쪽·가운데·오른쪽). 0~8, 위가 멀리"""
    ec = cfg.get('exam_cells') or {}
    rb, ab = (ec.get('r') or [15.0, 20.0]), float(ec.get('a', 20.0))
    r, ang = math.hypot(x, y), math.degrees(math.atan2(y, x))
    ri = 0 if r < rb[0] else (1 if r < rb[1] else 2)
    ai = 0 if ang > ab else (1 if ang >= -ab else 2)
    return ri * 3 + ai


def cell_ko(k):
    return f"{CELL_R_KO[k // 3]}·{CELL_A_KO[k % 3]}"


def exam_stats_load():
    return load_json(P('exam_stats.json'), [])


def exam_stats_add(e):
    with EXAM_STATS_LOCK:
        L = exam_stats_load()
        L.append(e)
        save_json(P('exam_stats.json'), L[-5000:])


def exam_stats_update(run, rid, **kw):
    if not run or rid is None:
        return
    with EXAM_STATS_LOCK:
        L = exam_stats_load()
        for e in reversed(L):
            if e.get('run') == run and e.get('rid') == rid:
                e.update(kw)
                break
        save_json(P('exam_stats.json'), L)


def stat_ok(e):
    return e['confirmed'] if e.get('confirmed') is not None else bool(e.get('ok'))


def wrist_cam_on():
    """12-01 5차: 손목 카메라 사용 여부. 기본 꺼짐(top_camera_only) → 집기 시험·모의·실제 시험의 모든 판단은 위(보조) 카메라만"""
    return not cfg.get('top_camera_only', True)


GRIP_POSES = {'yakult': [('standing', '선 병 (비스듬히)'), ('lying', '누움'), ('upright', '세워 놓기 쥐기')],
              'yogurt_cup': [('upright', '입구 위 (벽 잡기)'), ('inverted', '뒤집힘·애매 (비스듬히)'), ('lying', '누움')],
              'carton': [('standing', '선 상자'), ('wide', '누움 넓은 면 위'), ('narrow', '누움 좁은 면 위')],
              'paper_ball': [], 'vinyl_bag': [], 'snack_wrapper': []}


def grip_pose_key(o, plan, lying):
    n = o.get('name')
    pid = (plan or {}).get('id')
    if n == 'yakult':
        return 'upright' if pid == 'upright' else ('lying' if lying else 'standing')
    if n == 'yogurt_cup':
        return 'upright' if pid == 'wall' else ('lying' if lying else 'inverted')
    if n == 'carton':
        f = o.get('box_face')
        return f if f in ('wide', 'narrow', 'standing') else ('wide' if lying else 'standing')
    return None


def grip_default(name, pose):
    """그리퍼 기본값 (조절 안 했을 때): 닫는 각도·조이기"""
    gf_ = cfg.get('grip_full') or {}
    soft = name in ((cfg.get('grip_auto') or {}).get('full_close_classes') or [])
    close = float(gf_.get('wall_servo', 180)) if (name == 'yogurt_cup' and pose == 'upright') else \
        float(gf_.get('soft_servo', 180)) if soft else float(gf_.get('servo', 180))
    sq = max(float(class_cfg(name).get('grip_squeeze', cfg.get('grip_squeeze', 8))), float(gf_.get('hold_squeeze', 12)))
    return close, sq


def grip_tuned(name, pose):
    """조절값 찾기: 물체.자세 → 물체 → '*'(모든 물체). 반환 (닫는 각도, 조이기, 어디서 왔나)"""
    gt = cfg.get('grip_tune') or {}
    out, src = [None, None], [None, None]
    for i, fld in enumerate(('close', 'squeeze')):
        d_ = gt.get(fld) or {}
        for k in ([f'{name}.{pose}'] if pose else []) + [name, '*']:
            v = d_.get(k)
            if v is not None and v != '':
                out[i], src[i] = float(v), k
                break
    return out[0], out[1], src


def test_end_pose():
    """집기 시험이 끝나면 돌아갈 자세: 자동 분류가 매 물체마다 돌아가는 자세와 같음 (cycle_pose). 저장 안 됐으면 관측 자세"""
    p_ = cycle_pose_name()
    return p_ if p_ in poses() else (cfg['home_pose'] if cfg['home_pose'] in poses() else None)


def cycle_pose_name():
    """매 물체마다 돌아갈 자세 (cycle_pose: home = 관측 자세 / init = 초기 자세 — 저장 안 됐으면 관측 자세)"""
    if str(cfg.get('cycle_pose', 'home')).lower() == 'init' and cfg['init_pose'] in poses():
        return cfg['init_pose']
    return cfg['home_pose']


_CAMH = {'t': 0.0, 'v': None, 'src': None}


def cam_height():
    """12-08 위 카메라 높이(cm): 렌즈 보정 + 좌표 기준점으로 계산한 실제 높이를 우선 (25~150cm 일 때),
    없으면 설정값 camera_height_cm. 예전엔 곳에 따라 설정값(기본 60, 잰 적 없음)과 계산값을 섞어 써서 원근 보정이 서로 어긋남"""
    now = time.time()
    if now - _CAMH['t'] < 2.0 and _CAMH['v'] is not None:
        return _CAMH['v']
    v, src = float(cfg.get('camera_height_cm', 60.0)), 'config'
    if cfg.get('camera_height_auto', True):
        try:
            cp = calib['top'].camera_pose()
            if cp is not None and 25.0 <= float(cp[2]) <= 150.0:
                v, src = float(cp[2]), 'calib'
        except Exception:
            pass
    _CAMH.update(t=now, v=v, src=src)
    return v


def zone_taught(cat):
    """팔로 가르친 구역 위치 (zone_teach.enabled 일 때). {'x','y','taught': True, ...} 또는 None"""
    zt = cfg.get('zone_teach') or {}
    if not zt.get('enabled', True):
        return None
    p = (zt.get('points') or {}).get(cat)
    if not p or p.get('x') is None:
        return None
    z = ZONES.get(cat) or {}
    return {'x': float(p['x']), 'y': float(p['y']), 'taught': True, 'ts': time.time(),
            'len_cm': z.get('len_cm') or 5.0, 'wid_cm': z.get('wid_cm') or 5.0, 'name': z.get('name')}


def wrist_neutral():
    return 90.0 + cfg['kin'].get('wrist_rot_offset', 0)


def marker_off():
    """12-01 마커 부착 어긋남 [앞, 왼쪽] cm ('마커 어긋남 재기' 결과). 모든 마커 계산에 같이 씀"""
    m = cfg['aruco'].get('mount_cm') or [0.0, 0.0]
    try:
        return [float(m[0]), float(m[1])]
    except (TypeError, ValueError, IndexError):
        return [0.0, 0.0]


def center_frac(name):
    """마스크 중심을 물체 높이의 몇 배 높이로 볼지 (물체별 실측 > 기본 center_h_frac)"""
    by = cfg.get('center_h_frac_by') or {}
    v = by.get(name, cfg.get('center_h_frac', 0.5))
    try:
        return max(0.0, min(1.5, float(v)))
    except (TypeError, ValueError):
        return 0.5


def box_center_frac():
    """상자(종이팩)의 마스크 면적 중심 = 높이의 몇 배 지점인가 (12-01 시뮬: 윗면이 마스크를 거의 덮어서 0.6 이 맞음).
    0.5 일 때 손가락 닫는 방향 오차 중앙 0.11~0.15cm → 0.6 이면 0.04~0.06cm (누움), 세운 상자 0.41~0.63 → 0.20cm"""
    try:
        return max(0.0, min(1.5, float(cfg.get('box_center_frac', 0.6))))
    except (TypeError, ValueError):
        return 0.6


def det_center(d):
    """검출 중심: 마스크가 있으면 면적 중심 (기울어진·비스듬히 보인 물체에서 박스 중심보다 물체에 가까움), 없으면 박스 중심"""
    if d.get('poly') and cfg.get('use_mask', True):
        mg = core.mask_geometry(d['poly'])
        if mg:
            return (float(mg[0]), float(mg[1]))
    b = d['box']
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def pick_wrist_target(dets, name, target):
    same = [d for d in dets if d['name'] == name] or dets
    if not same:
        return None
    center = det_center
    d = min(same, key=lambda d: (center(d)[0] - target[0]) ** 2 + (center(d)[1] - target[1]) ** 2)
    return d, center(d)


BEEPS = {'start': [1], 'ok': [1], 'fail': [1, 1], 'error': [6], 'end': [1, 1, 1], 'test': [1, 2]}


def beep(kind):
    """⑤ 상태를 소리로: 시작 '삑' / 성공 '삑' / 실패 '삑삑' / 오류 긴 '삐-' / 끝 '삑삑삑'"""
    if not cfg.get('buzzer', {}).get('enabled', True):
        return
    pat = BEEPS.get(kind, [1])

    def run():
        for u in pat:
            arm.beep(u)
            time.sleep(u * 0.1 + 0.12)
    threading.Thread(target=run, daemon=True).start()


PHASE_CATS = [('관측', ('관측', '물체 찾는', '실패 원인 확인')), ('접근', ('위로 접근', '접근')),
              ('정렬', ('미세 보정', '정렬', '주름', '매듭')), ('집기', ('내려가기', '쥐기', '(ACT)', '집기')),
              ('확인', ('들어올리기', '확인')), ('운반', ('색종이로', '이동', '놓', '내려놓기', '들고'))]


def phase_cat(p):
    for cat, keys in PHASE_CATS:
        if any(k in p for k in keys):
            return cat
    return '기타'


class AutoSorter:
    """역기구학 접근 → (손목 미세 보정) → ACT 또는 규칙 집기 → 역기구학 들기 → 색종이"""

    def __init__(self):
        self.placed = {}
        self.last_slot = None
        self.phase_times = {}
        self._phase_t = time.time()
        self.running = False
        self.stop_evt = threading.Event()
        self.phase = '대기'
        self.target = None
        self.t_start = 0
        self.done = 0
        self.attempts = 0
        self.history = []
        self.dry_run = False
        self.single = False
        self.mode = 'auto'
        self.mock = False
        self.abort_evt = threading.Event()   # 정지 또는 '건너뛰기' → 지금 하던 이동을 멈춤
        self.tracks = []                     # 이번 판 물체 번호 (assign_tids)
        self.pending_learn = {}              # 들기 확인 없이 놓은 시도: 구역 확인 뒤에 학습 {aid: (o, rec, cc, (x0, y0, gx, gy))}
        self.skip_flag = False

    def skip(self):
        if not self.running:
            return '실행 중이 아니에요'
        self.skip_flag = True
        self.abort_evt.set()
        return '지금 물체 건너뛰기'

    def aborted(self):
        return self.stop_evt.is_set() or self.skip_flag

    # ---- 기록
    def choose_policy(self, name, excl, rec):
        """이 물체 이름에 쓸 ACT 정책 (없으면 None = 규칙 집기)"""
        if 'act' in excl:
            rec['act_fallback'] = 'ACT 가 실패해서 규칙 집기로'
            return None
        if name not in cfg['act']['enabled_classes'] or self.dry_run or not rule('act') or not wrist_cam_on():
            return None                    # ACT 는 손목 카메라 화면이 입력 → 보조 카메라만 쓰면 규칙 집기
        found = core.find_act_policy(name)
        if not found:
            return None
        try:
            return core.ActPolicy(*found)
        except Exception as e:
            rec['act_error'] = str(e)
            return None

    def rel_t(self):
        """시작부터 지난 시간 (채점용): 단조 시계, 반올림 없이(ms 까지) — 예전엔 0.1초 반올림이라 360.04초가 360.0초로 저장
        화면에는 표시할 때만 반올림"""
        return round(time.monotonic() - getattr(self, 't0_mono', time.monotonic()), 3)

    def elapsed(self):
        return time.monotonic() - getattr(self, 't0_mono', time.monotonic())

    # ---- ⑰ 단계별 시간: phase 를 바꿀 때마다 이전 단계 시간을 누적
    @property
    def phase(self):
        return self._phase

    @phase.setter
    def phase(self, v):
        now = time.time()
        prev = getattr(self, '_phase', None)
        if prev is not None and getattr(self, 'running', False) and prev != '대기':
            c = phase_cat(prev)
            self.phase_times[c] = self.phase_times.get(c, 0.0) + (now - self._phase_t)
        self._phase, self._phase_t = v, now

    def phase_summary(self):
        pt = dict(self.phase_times)
        cur = getattr(self, '_phase', '대기')
        if getattr(self, 'running', False) and cur != '대기':        # 지금 진행 중인 단계도 포함
            c = phase_cat(cur)
            pt[c] = pt.get(c, 0.0) + (time.time() - self._phase_t)
        tot = sum(pt.values()) or 1
        return {k: {'sec': round(v, 1), 'pct': round(100 * v / tot)} for k, v in
                sorted(pt.items(), key=lambda kv: -kv[1])}

    def log(self, **kw):
        kw['t'] = self.rel_t()
        self.history.append(kw)
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(json.dumps({**kw, 'mode': self.mode, 'dry_run': self.dry_run,
                                'when': datetime.now().isoformat()}, ensure_ascii=False) + '\n')

    # ---- 이동
    def go_pose(self, name, ms=None):
        a = poses()[name]
        if self.dry_run:
            return True
        return arm.move_and_wait(a, ms or cfg['move_ms'], self.abort_evt)

    # ---- 이동 결과: 'ok' 도착 / 'blocked' 명령과 실제 각도가 다름(걸림) / 'aborted' 정지·건너뜀 /
    #      'unreachable' IK 해 없음 / 'collision' 내려가다 충돌 / 'unknown' 각도를 못 읽어 확인 불가
    def arrive_check(self, target=None, tol=None):
        if self.dry_run or arm.sim:
            return 'ok'
        tgt = list(target or arm.cmd)[:4]
        tol = tol or cfg.get('arrive_tol_deg', 5.0)
        for _ in range(3):
            act = [arm.read(k) for k in (1, 2, 3, 4)]
            if all(v is not None for v in act):
                err = max(abs(a_ - b_) for a_, b_ in zip(tgt, act))
                self.last_arrive_err = round(err, 1)
                return 'ok' if err <= tol else 'blocked'
            time.sleep(0.05)
        return 'unknown'

    def go_xyz_checked(self, x, y, z, wrist, grip, ms=None, raw=False):
        cx, cy = x, y
        if cfg.get('ik_correction') and not raw:
            cx, cy, _, _ = core.ikcorr_apply(x, y)
        servos, _ = core.ik_auto(cx, cy, z, cfg['kin'], cfg['limits'])
        if servos is None:
            return 'unreachable'
        if self.dry_run:
            return 'ok'
        servos = self._j4(servos)
        if not backlash_move(servos + [wrist, grip], ms or cfg['move_ms'], self.abort_evt):
            return 'aborted'
        return self.arrive_check()

    def line_checked(self, x, y, z0, z1, wrist, grip, ms, steps=None, collide=True, raw=False):
        r = self.line(x, y, z0, z1, wrist, grip, ms, steps, collide=collide, raw=raw)
        if r == 'collision':
            return 'collision'
        if r is not True:
            return 'aborted' if self.aborted() else 'unreachable'
        return self.arrive_check()

    def go_xyz(self, x, y, z, wrist, grip, ms=None, pitch=None, raw=False):
        cx, cy = x, y
        if cfg.get('ik_correction') and not raw:
            cx, cy, _, _ = core.ikcorr_apply(x, y)
        servos = None
        if pitch is not None:
            servos, pitch = core.ik_near(cx, cy, z, cfg['kin'], cfg['limits'], pitch)
        if servos is None:
            servos, pitch = core.ik_auto(cx, cy, z, cfg['kin'], cfg['limits'])
        if servos is None:
            self.last_go = 'unreachable'
            return False, None
        servos = self._j4(servos)
        if not self.dry_run:
            # 실제 이동 결과를 돌려줌 (예전엔 정지·모터 꺼짐으로 거절돼도 성공 반환 → 그다음 하강까지 진행)
            if not backlash_move(servos + [wrist, grip], ms or cfg['move_ms'], self.abort_evt):
                self.last_go = 'aborted' if self.aborted() else 'blocked'
                return False, pitch
        self.last_go = 'ok'
        return True, pitch

    # ---- 손목 카메라 미세 보정
    def wrist_pose_check(self, o, rec):
        """선/누움이 애매한 병: 선 병 높이 + 접근 높이에서 바로 위로 가서 손목 카메라로 봄.
        바로 위에서는 원근이 거의 없어 선 병 = 거의 원(가로세로 ≤ 1.45), 누운 병 = 길쭉(≥ 1.65).
        결과로 o 의 자세·높이·위치를 고쳐 돌려줌. 끝내 모르면 누운 병으로 두되 세워 놓기는 안 함"""
        sc_ = cfg.get('stand_check') or {}
        cc0 = class_cfg(o['name'])
        info = {'result': None}
        rec['pose_check'] = info
        self.phase = '손목 카메라로 선/누움 확인'
        x, y = o['x'], o['y']
        z = float(cc0.get('height', 7.5)) + cfg['approach_height']
        cx, cy = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
        za = core.reach_z(cx, cy, z, float(cc0.get('height', 7.5)) + 2.0, cfg['kin'], cfg['limits'])
        if za is None or not self.go_xyz(x, y, za, wrist_neutral(), cfg['gripper_open'])[0]:
            info['result'] = '이동 실패 → 위 카메라 판정(' + ('누움' if o.get('lying') else '섬') + ') 그대로, 세우지 않음'
            return o
        time.sleep(float(cfg['wrist_align'].get('settle_s', 0.3)))
        f = cams['wrist'].get()
        ds = [] if f is None else [d for d in detector.detect(f, cam='wrist') if d['name'] == o['name']]
        if not ds:
            info['result'] = '손목 카메라에 안 보임 → 위 카메라 판정(' + ('누움' if o.get('lying') else '섬') + ') 그대로, 세우지 않음'
            return o
        tgt = np.array(cfg['wrist_align'].get('target_px') or [f.shape[1] / 2, f.shape[0] / 2], float)
        d = min(ds, key=lambda d: np.hypot((d['box'][0] + d['box'][2]) / 2 - tgt[0], (d['box'][1] + d['box'][3]) / 2 - tgt[1]))
        o = dict(o)
        if o['name'] in ((cfg.get('lying_cup') or {}).get('classes') or []):
            # 요플레: 바로 위에서 본 모양이 사각형(꽉 참) = 서 있음, T자(빈 곳 많음) = 누움
            lc_ = cfg.get('lying_cup') or {}
            fill = None
            if d.get('poly') and len(d['poly']) >= 5:
                Pw = np.asarray(d['poly'], np.float32).reshape(-1, 2)
                rr = cv2.minAreaRect(Pw)
                fill = float(cv2.contourArea(Pw)) / max(1e-6, rr[1][0] * rr[1][1])
            info['wrist_fill'] = None if fill is None else round(fill, 2)
            if fill is not None and fill <= float(lc_.get('wrist_fill_lying', 0.8)) and ensure_cup_lie(o):
                apply_cup_lie(o)
                o['pose_unsure'] = False
                info['result'] = '누운 컵'
            elif fill is not None and fill >= float(lc_.get('fill_stand', 0.85)):
                o.update(lying=False, pose_unsure=False)
                info['result'] = '선 컵'
            else:
                o['pose_unsure'] = False
                info['result'] = '모름 → 선 컵으로'
            self.log(event=f"손목 카메라 자세 확인: {o['name']} 꽉 참 {info['wrist_fill']} → {info['result']}", obj=o['name'])
            return o
        mg = core.mask_geometry(d['poly']) if d.get('poly') else None
        if mg:
            asp = mg[4] / max(1.0, mg[3])
        else:
            bw, bh = max(1, d['box'][2] - d['box'][0]), max(1, d['box'][3] - d['box'][1])
            asp = max(bw, bh) / min(bw, bh)
        info['wrist_aspect'] = round(float(asp), 2)
        if asp <= float(sc_.get('wrist_stand_max', 1.45)):
            _, pc = pose_of(o['name'], 1.0)
            bxy = (o.get('stand_fit') or {}).get('base_xy')
            if bxy:                                           # 누운 높이로 계산했던 위치 → 선 병 밑면 중심
                o['x'], o['y'] = float(bxy[0]), float(bxy[1])
            o.update(lying=False, pose_unsure=False, pose_name=None, eff_height=pc['height'], eff_grasp_z=pc['grasp_z'], pose_fix='standing')
            o.pop('neck_table', None)
            o.pop('neck', None)
            info['result'] = '선 병'
        elif asp >= float(sc_.get('wrist_lie_min', 1.65)):
            o['pose_unsure'] = False
            info['result'] = '누운 병'
        else:
            info['result'] = '모름 → 위 카메라 판정(' + ('누움' if o.get('lying') else '섬') + ') 그대로, 세우지 않음'
        self.log(event=f"손목 카메라 자세 확인: {o['name']} 가로세로 {info['wrist_aspect']} → {info['result']}", obj=o['name'])
        return o

    def align(self, name, x, y, z):
        wa = cfg['wrist_align']
        info = {'iters': 0, 'dx': 0.0, 'dy': 0.0, 'err_px': None, 'lost': False}
        if not wa.get('enabled') or wa.get('J') is None or self.dry_run or not wrist_cam_on():
            info['skipped'] = True
            return x, y, info
        J = np.array(wa['J'], float)
        try:
            Jinv = np.linalg.inv(J)
        except np.linalg.LinAlgError:
            info['skipped'] = True
            return x, y, info
        tgt = np.array(wa['target_px'], float)
        x0, y0 = x, y
        for it in range(int(wa['iterations']) + 1):
            time.sleep(wa['settle_s'])
            f = cams['wrist'].get()
            if f is None:
                info['lost'] = True
                break
            hit = pick_wrist_target(detector.detect(f, cam='wrist'), name, tgt)
            if hit is None:
                info['lost'] = True
                break
            e = tgt - np.array(hit[1])
            info['err_px'] = round(float(np.linalg.norm(e)), 1)
            if np.linalg.norm(e) <= wa['tol_px'] or it == int(wa['iterations']):
                break
            dr, dt = np.clip(Jinv @ e, -wa['max_step_cm'], wa['max_step_cm'])
            yaw = math.atan2(y, x)
            x += dr * math.cos(yaw) - dt * math.sin(yaw)
            y += dr * math.sin(yaw) + dt * math.cos(yaw)
            ok, _ = self.go_xyz(x, y, z, wrist_neutral(), cfg['gripper_open'], 600)
            if not ok:
                info['lost'] = True
                break
            info['iters'] = it + 1
        info['dx'], info['dy'] = round(x - x0, 2), round(y - y0, 2)
        return x, y, info

    # ---- 직선(수직) 이동: 지점마다 IK 를 풀어 그리퍼 끝이 정확히 수직선 위로 지나감 (기울기만 서서히 바뀜)
    def _j4(self, servos):
        """12-11 Y: 누운 종이팩(넓은 면 위) 집는 동안만 4번 서보에 고정 각도를 더함 (IK 가 푼 1·2·3·5번은 그대로)"""
        off = float(getattr(self, 'j4_off', 0.0) or 0.0)
        if not off or servos is None:
            return servos
        sv = list(servos)
        lo, hi = cfg['limits'][3]
        sv[3] = round(max(float(lo), min(float(hi), float(sv[3]) + off)), 1)
        return sv

    def line(self, x, y, z0, z1, wrist, grip, ms, steps=None, collide=True, pitch=None, raw=False, z_goal=None):
        """수직 직선 이동. 내려가는 중 관절이 명령보다 크게 밀리면(충돌) 한 칸 위로 물러나고 'collision' 반환.
        collide=False: 충돌 감지 안 함 / pitch: 끝(z1)에서의 그리퍼 기울기 (선 야쿠르트 비스듬히 잡기) / raw: 보정표 안 씀"""
        cx, cy = (core.ikcorr_apply(x, y)[:2] if (cfg.get('ik_correction') and not raw) else (x, y))
        if pitch is not None:
            _, p0 = core.ik_near(cx, cy, z0, cfg['kin'], cfg['limits'], pitch)
            p1 = pitch if core.ik(cx, cy, z1, cfg['kin'], pitch, cfg['limits']) is not None else core.ik_auto(cx, cy, z1, cfg['kin'], cfg['limits'])[1]
        else:
            _, p0 = core.ik_auto(cx, cy, z0, cfg['kin'], cfg['limits'])
            _, p1 = core.ik_auto(cx, cy, z1, cfg['kin'], cfg['limits'])
        if p0 is None or p1 is None:
            return self.go_xyz(x, y, z1, wrist, grip, ms, raw=raw)[0]
        n = max(1, int(steps or cfg.get('descent_steps', 6)))
        check = (z1 < z0 and collide and cfg.get('collision_detect', True) and not self.dry_run and not arm.sim)
        prev, prev_sv, hits = p0, None, 0
        for k in range(1, n + 1):
            t = k / n
            z = z0 + (z1 - z0) * t
            pw_ = prev + (p1 - prev) / (n - k + 1)
            sv, prev = core.ik_near(cx, cy, z, cfg['kin'], cfg['limits'], pw_)
            if sv is None:
                return False
            if getattr(self, 'j4_off', 0.0):
                # 12-11 Y: 4번을 더 돌리면 손끝이 0.3~0.8cm 올라감 → 그만큼 낮춰 다시 풀어 손끝 높이는 그대로 (앞으로 1~1.5cm 는 의도)
                try:
                    dz_ = core.fk(self._j4(sv), cfg['kin'])[2] - core.fk(sv, cfg['kin'])[2]
                    sv2_, pr2_ = core.ik_near(cx, cy, z - dz_, cfg['kin'], cfg['limits'], prev)
                    if sv2_ is not None and abs(dz_) < 3:
                        sv, prev = sv2_, pr2_
                except Exception:
                    pass
            sv = self._j4(sv)
            if not self.dry_run:
                if not arm.move_and_wait(sv + [wrist, grip], ms / n, self.abort_evt,
                                         settle=0.02 if k < n else 0.25):
                    return False
            if check and k >= 2:
                act = [arm.read(sid) for sid in (2, 3, 4)]
                lag = max([abs(sv[sid - 1] - v) for sid, v in zip((2, 3, 4), act) if v is not None] or [0])
                hits = hits + 1 if lag > cfg.get('collision_lag', 12) else 0
                if hits >= 2:                      # 두 번 연속 크게 밀림 = 테이블이나 물체에 걸림
                    self.last_collision = {'z': round(z, 1), 'lag': round(lag, 1)}
                    near_ = float(cfg.get('collision_near_cm', 2.0) or 0)
                    if z_goal is not None and ((near_ > 0 and z - float(z_goal) <= near_) or cfg.get('always_close', True)):
                        # 12-07 바닥 근처에서 막힘: 목표 집는 높이 near_ cm 안 → 손가락은 이미 물체 옆 → 한 칸 위(누르지 않게)에서 그대로 쥠
                        if prev_sv is not None:
                            arm.move_and_wait(prev_sv + [wrist, grip], 300, None)
                        self.near_contact = {'z': round(z, 1), 'goal': round(float(z_goal), 1), 'lag': round(lag, 1)}
                        return True
                    if prev_sv is not None:
                        arm.move_and_wait(prev_sv + [wrist, grip], 400, None)
                    return 'collision'
            prev_sv = sv
        return True

    def descend(self, x, y, z_app, z_grasp, wrist, grip, gentle=False, obj_top=None, pitch=None):
        """접근 높이 → 집는 높이: 수직 직선, 마지막 구간은 더 천천히 (pitch: 집는 높이에서의 기울기 고정)"""
        k = 1.6 if gentle else 1.0
        self.near_contact = None
        zs = min(z_app, z_grasp + cfg.get('final_slow_cm', 2.5))
        self.last_descent = 'vertical' if pitch is None else f'vertical·tilt {pitch:.0f}°'
        col = rule('pick_collision')
        ok = True if z_app <= zs else self.line(x, y, z_app, zs, wrist, grip, cfg.get('descent_ms', 1500) * k, collide=col, pitch=pitch,
                                                z_goal=z_grasp)
        if ok is not True or self.near_contact:
            return ok
        return self.line(x, y, zs, z_grasp, wrist, grip, cfg.get('final_ms', 1200) * k,
                         steps=max(2, cfg.get('descent_steps', 6) // 2), collide=col, pitch=pitch, z_goal=z_grasp)

    def descend_contact(self, x, y, z_app, z_grasp, wrist, grip, floor=None, opts=None):
        """① 테이블 닿기 감지: start_cm 까지는 보통으로 내려가고, 그 아래는 step_cm 씩 내려가며
        관절(2~4)이 명령보다 lag° 이상 두 번 연속 밀리면 = 테이블(또는 납작한 물체) 위에 닿음 → lift_cm 올린 높이 반환"""
        g = dict(cfg['contact_grasp'])
        if opts:
            g.update(opts)                               # 12-07 task2: 예상 윗면 위부터 더듬어 내려감
        if floor is not None:                            # 집는 높이 하한보다 아래로는 더듬어 내려가지 않음
            g['min_z'] = max(float(g.get('min_z', -1.0)), floor)
        start = max(z_grasp, g.get('start_cm', 1.5))
        ok = self.descend(x, y, z_app, start, wrist, grip)
        if ok is not True:
            return ok, None
        self.last_descent = 'contact'
        if self.dry_run or arm.sim:                      # 시뮬: 닿음 감지가 없으니 원래 집는 높이로
            r = self.line(x, y, start, z_grasp, wrist, grip, 600, steps=2)
            return r, {'found': False, 'sim': True, 'z': z_grasp}
        cx, cy = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
        z, hits, prev = start, 0, None
        z_ok = start                       # 마지막으로 '이동 성공 + 관절 측정'이 확인된 높이
        step, lag_th = g.get('step_cm', 0.2), g.get('lag', 6)
        lim = float(g.get('min_z', 0.3))
        if g.get('not_below_base', True):
            lim = max(lim, float(z_grasp))      # 11-30: 물체 기본 집는 높이(grasp_z)보다 더 내려가지 않음 (그리퍼가 너무 내려가던 문제)
        while z - step >= lim - 1e-6:
            if self.aborted():
                return False, None
            z -= step
            sv, _ = core.ik_auto(cx, cy, z, cfg['kin'], cfg['limits'])
            if sv is None:
                break
            # 이동이 거절·정지되면 거기서 멈춤 (예전엔 결과를 안 보고 계속 내려가 '성공' 반환)
            if not arm.move_and_wait(sv + [wrist, grip], g.get('step_ms', 220), self.abort_evt, settle=0.12):
                return False, {'found': False, 'z': round(z_ok, 2), 'move_fail_at': round(z, 2), 'expected_z': round(z_grasp, 2)}
            act = [arm.read(k) for k in (2, 3, 4)]
            got = [(k, v) for k, v in zip((2, 3, 4), act) if v is not None]
            if not got:
                # 관절을 하나도 못 읽음 → 닿았는지 잴 수 없음. 잰 적 없는 높이를 '쥔 높이'로 쓰지 않음
                info = {'found': False, 'unmeasured': True, 'z': round(z_ok, 2), 'at': round(z, 2), 'expected_z': round(z_grasp, 2)}
                s_ok, _ = core.ik_auto(cx, cy, z_ok, cfg['kin'], cfg['limits'])
                if s_ok is None or not arm.move_and_wait(s_ok + [wrist, grip], 300, self.abort_evt, settle=0.1):
                    return False, info
                if g.get('unmeasured', 'fallback') == 'fail':
                    return 'unmeasured', info
                # 설정된 집는 높이(물체별 grasp_z)까지 보통 하강 — 측정값(-0.9 등)이 아니라 검증된 설정값
                zg = max(z_grasp, g.get('min_z', -1.0))
                info.update(fallback=True, z=round(zg, 2))
                if z_ok > zg:
                    r = self.line(x, y, z_ok, zg, wrist, grip, 600, steps=2)
                    if r is not True:
                        return r, info
                return 'fallback', info
            lag = max(abs(sv[k - 1] - v) for k, v in got)
            z_ok = z
            hits = hits + 1 if lag > lag_th else 0
            if hits >= 2:
                zc = z + step                       # 처음 밀린 높이
                zg = zc + g.get('lift_cm', 0.2)
                s2, _ = core.ik_auto(cx, cy, zg, cfg['kin'], cfg['limits'])
                if s2 is None or not arm.move_and_wait(s2 + [wrist, grip], 300, self.abort_evt, settle=0.15):
                    return False, {'found': True, 'z': round(zc, 2), 'lift_fail': True}
                return True, {'found': True, 'contact_z': round(zc, 2), 'z': round(zg, 2), 'lag': round(lag, 1),
                              'expected_z': round(z_grasp, 2)}
            prev = sv
        return True, {'found': False, 'z': round(z_ok, 2), 'expected_z': round(z_grasp, 2)}

    def knot_shift(self, name, x, y, z):
        """말랑한 물체: 손목 카메라로 박스 안에서 주름(경계선)이 가장 많은 칸 = 매듭·솟은 부분 쪽으로 옮김"""
        wa = cfg['wrist_align']
        if not wrist_cam_on():
            return x, y, None
        f = cams['wrist'].get()
        if f is None or wa.get('J') is None:
            return x, y, None
        ds = [d for d in detector.detect(f, cam='wrist') if d['name'] not in cfg.get('zones', {})]
        tgt = np.array(wa.get('target_px') or [f.shape[1] / 2, f.shape[0] / 2], float)
        if not ds:
            return x, y, None
        d = min(ds, key=lambda d: np.hypot((d['box'][0] + d['box'][2]) / 2 - tgt[0], (d['box'][1] + d['box'][3]) / 2 - tgt[1]))
        x1, y1, x2, y2 = [int(v) for v in d['box']]
        crop = cv2.cvtColor(f[max(0, y1):y2, max(0, x1):x2], cv2.COLOR_BGR2GRAY)
        if crop.size < 100:
            return x, y, None
        ed = cv2.Canny(crop, 60, 160)
        h, w = ed.shape
        best, bv = None, -1
        for gy in range(3):
            for gx in range(3):
                c = ed[gy * h // 3:(gy + 1) * h // 3, gx * w // 3:(gx + 1) * w // 3]
                v = float(c.mean()) if c.size else 0
                if v > bv:
                    best, bv = ((x1 + (gx + 0.5) * w / 3), (y1 + (gy + 0.5) * h / 3)), v
        e = tgt - np.array(best)
        dr, dt = np.clip(np.linalg.inv(np.array(wa['J'], float)) @ e, -1.5, 1.5)
        yaw = math.atan2(y, x)
        nx, ny = x + dr * math.cos(yaw) - dt * math.sin(yaw), y + dr * math.sin(yaw) + dt * math.cos(yaw)
        self.go_xyz(nx, ny, z, wrist_neutral(), arm.cmd[5], 500)
        return nx, ny, {'dr': round(float(dr), 2), 'dt': round(float(dt), 2)}

    # ---- 그리퍼: 나눠 닫으며 닿는 순간 감지 / 쥐고 있는지 확인
    def marker_correct(self, x, y, z, wrist, grip, pitch=None):
        """그리퍼 마커로 손끝 위치 바로잡기 (12-01) — '목표로 이동 → 위 카메라로 실제 위치 측정 → 차이만큼 옮김' 을 최대 2번.
        손끝 실제 위치 = 관절 각도로 계산한 손끝 + (잰 마커 − 계산한 마커). 차이가 max_cm 보다 크면 오인식으로 보고 안 옮김"""
        ms_ = cfg.get('marker_servo') or {}
        dz = float(cfg['aruco'].get('dz_cm', 5.0))
        tx, ty = float(x), float(y)                 # 원하는 손끝 위치 (집는 점)
        cx_, cy_ = tx, ty                           # 지금 명령한 위치
        its = []
        for it in range(int(ms_.get('iters', 2))):
            time.sleep(float(ms_.get('settle_s', 0.4)))
            sv = [float(v) for v in arm.cmd[:5]]
            px, py, pz = core.marker_point(sv, cfg['kin'], dz, marker_off())
            m = autocal.measure(pz, tries=int(ms_.get('tries', 6)), sv=sv)
            if not m or not m.get('valid'):
                its.append({'found': False, 'why': (m or {}).get('why', '마커 안 보임')})
                break
            ex, ey = m['mx'] - px, m['my'] - py         # 실제 − 계산 (마커 = 손끝과 한 몸이라 손끝도 같은 만큼 어긋남)
            # 지금 명령 (cx_, cy_) 에서 실제 손끝 = (cx_ + ex, cy_ + ey) (보정표가 켜져 있어도 명령 좌표 기준으로 같은 만큼)
            err_x, err_y = (cx_ + ex) - tx, (cy_ + ey) - ty          # 실제 − 목표
            err = math.hypot(err_x, err_y)
            its.append({'found': True, 'err': round(err, 2), 'ex': round(err_x, 2), 'ey': round(err_y, 2), 'n': m.get('n')})
            if err > float(ms_.get('max_cm', 3.0)):
                its[-1]['why'] = f'차이 {err:.1f}cm — 너무 커서 오인식으로 봄'
                break
            if err <= float(ms_.get('tol_cm', 0.15)):
                break
            cx_, cy_ = cx_ - err_x, cy_ - err_y
            if not self.go_xyz(cx_, cy_, z, wrist, grip, 400, pitch=pitch)[0]:
                its[-1]['why'] = '옮기기 실패'
                cx_, cy_ = cx_ + err_x, cy_ + err_y
                break
        found = any(i.get('found') for i in its) and not any('오인식' in (i.get('why') or '') for i in its)
        return {'found': found, 'x': round(cx_, 2), 'y': round(cy_, 2), 'moved': round(math.hypot(cx_ - tx, cy_ - ty), 2), 'iters': its}

    def _close_stall(self, cc, start, extra_squeeze=0):
        """12-09 B안 '막히는 즉시 힘 빼기': 한 번에 부드럽게 닫으면서 poll_s(0.05초)마다 그리퍼 각도를 읽고,
        더 안 움직이는 순간(물체에 막힘) 바로 '막힌 각도 + 작은 조이기'로 바꿈 → 막힌 채 최대 힘으로 미는 시간 최소화.
        예전: 6°씩 끊어 닫기 + 막힌 뒤 추가 밀기 + 0.4초 최대 누르기(따닥따닥·드르륵). 말랑한 물체(soft_close)도 같은 방식.
        끝까지 닫혔으면(빈손·얇은 물체) 그대로 둠 → 'direct' 표시라 딱딱한 물체 빈손 판정은 그대로 작동."""
        gs = cfg.get('grip_stall') or {}
        tgt = float(cc['grip_close'])
        d = 1 if tgt >= start else -1
        soft = bool(cc.get('soft_close'))
        plus = soft and bool(gs.get('soft_plus', False))   # 12-11: A 비닐류 강화 스위치 (끄면 12-09 원래 동작)
        cms = max(150, int(grip_close_ms(cc)))
        poll = max(0.02, float(gs.get('poll_s', 0.05)))
        still_deg = float(gs.get('soft_still_deg', 1.0) if plus else gs.get('still_deg', 1.5))
        still_n = max(1, int(gs.get('soft_still_n', 6) if plus else gs.get('still_n', 2)))
        min_move = float(gs.get('min_move_deg', 10))      # 12-09 A: 출발 뒤 이만큼 움직이기 전엔 '막힘' 안 봄 (출발 전 멈춤 = 막힘 착각 방지)
        tol = float(cfg.get('grip_soft_tol', 3.0))
        if cc.get('squeeze_tune') is not None:
            sq = float(cc['squeeze_tune'])         # 규칙 탭 '그리퍼 닫기 조절' 표의 물체별 조이기가 있으면 우선
        else:
            if plus:
                sq = float(gs.get('soft_plus_squeeze', 14)) + float(extra_squeeze or 0)
            else:
                sq = float(gs.get('soft_squeeze' if soft else 'squeeze', 8 if soft else 6)) + float(extra_squeeze or 0)
        sq += float(cc.get('retry_sq') or 0)          # 12-09: 이번 판에서 이 물체를 실패한 횟수만큼 조금씩 더 조임
        t0 = time.time()
        arm.write(6, tgt, cms)
        t_end = t0 + cms / 1000.0 + float(gs.get('extra_s', 0.4))
        time.sleep(min(0.1, cms / 1000.0))
        prev, still, g, why, trace, g_first = None, 0, None, 'timeout', [], None
        while time.time() < t_end:
            if self.aborted():
                why = 'abort'
                break
            g_ = arm.read(6)
            trace.append([round(time.time() - t0, 2), None if g_ is None else round(g_, 1)])
            if g_ is not None:
                g = g_
                if g_first is None:
                    g_first = g
                if (tgt - g) * d < tol:
                    why = 'reached'
                    break
                moved_ = (g - g_first) * d >= min_move or (g - float(start)) * d >= min_move \
                    or time.time() - t0 >= cms / 1000.0 + 0.15        # 충분히 움직였거나 닫는 시간이 다 지남
                if prev is not None and moved_ and (g - prev) * d < still_deg:
                    still += 1
                    if still >= still_n:
                        why = 'stall'
                        break
                else:
                    still = 0
                prev = g
            time.sleep(poll)
        out_ = {'contact': False, 'cmd': tgt, 'adaptive': False, 'direct': True, 'stall_close': True, 'why': why,
                'at': None if g is None else round(g, 1), 'gap_cm': None if g is None else round(core.grip_geom(g)[0], 2),
                'ms': cms, 'squeeze': sq, 't_stop': round(time.time() - t0, 2), 'trace': trace[-40:]}
        if g is not None and why != 'reached' and (tgt - g) * d >= tol:
            hold = g + d * sq
            if (hold - tgt) * d > 0:
                hold = tgt
            arm.write(6, hold, 150)
            time.sleep(0.15)
            out_.update(contact=True, cmd=round(hold, 1))
        return out_

    def close_grip(self, cc, start, extra_squeeze=0):
        tgt = cc['grip_close']
        if self.dry_run:
            return {'contact': False, 'cmd': tgt, 'adaptive': False}
        if not cfg.get('adaptive_grip', True) or arm.sim:
            arm.write(6, tgt, 500)
            time.sleep(0.8)
            return {'contact': False, 'cmd': tgt, 'adaptive': False}
        if (cfg.get('grip_stall') or {}).get('enabled', True):
            # 12-09 B안: 막히는 즉시 힘 빼기 (규칙 탭에서 끄면 아래 예전 방식)
            return self._close_stall(cc, start, extra_squeeze)
        if cfg.get('always_close', True):
            # 12-07 '무조건 닫기' (기본): 모든 물체 — 단계별 막힘 감지 없이 끝까지 바로 닫음.
            #   실제로 멈춘 각도가 명령보다 덜 닫혔으면(물체를 쥠) 그 자리 + 조이기로 유지(서보 과부하 방지, 여전히 쥔 상태).
            #   말랑한 물체(soft_close)는 끝까지 유지
            d0 = 1 if tgt >= start else -1
            cms_ = grip_close_ms(cc)
            arm.write(6, tgt, cms_)
            time.sleep(max(float(cfg.get('close_wait_s', 0.6)), cms_ / 1000.0 + 0.35))   # 12-09: 다 닫힌 뒤에 각도를 잼
            g = arm.read(6)
            out_ = {'contact': False, 'cmd': tgt, 'adaptive': False, 'direct': True, 'full': True,
                    'at': None if g is None else round(g, 1), 'gap_cm': None if g is None else round(core.grip_geom(g)[0], 2)}
            if g is not None and not cc.get('soft_close') and (tgt - g) * d0 >= float(cfg.get('grip_soft_tol', 3.0)):
                gf_ = cfg.get('grip_full') or {}
                sq_ = float(cc['squeeze_tune']) if cc.get('squeeze_tune') is not None else max(
                    float(cc.get('grip_squeeze', cfg.get('grip_squeeze', 8)) + extra_squeeze), float(gf_.get('hold_squeeze', 12)))
                hold = g + d0 * sq_
                if (hold - tgt) * d0 > 0:
                    hold = tgt
                arm.write(6, hold, 200)
                time.sleep(0.2)
                out_.update(contact=True, cmd=hold, full=False)
            return out_
        if cc.get('soft_close'):
            # 12-07 말랑한 물체(종이 뭉치·비닐·과자봉지): 단계별 막힘 감지 없이 끝까지 바로 닫음 → 어떤 경우에도 닫힘
            cms_ = max(300, grip_close_ms(cc))
            arm.write(6, tgt, cms_)
            time.sleep(max(0.6, cms_ / 1000.0 + 0.3))
            g = arm.read(6)
            return {'contact': False, 'cmd': tgt, 'adaptive': False, 'soft_direct': True,
                    'at': None if g is None else round(g, 1), 'gap_cm': None if g is None else round(core.grip_geom(g)[0], 2)}
        d = 1 if tgt >= start else -1
        step, sms = abs(cfg.get('grip_step', 6)), cfg.get('grip_step_ms', 150)
        false_ = 0
        # 물체별 조이기 세기 (미끄러운 야쿠르트병 등은 classes.<이름>.grip_squeeze 로 더 세게)
        lag_th, sq = cfg.get('grip_contact_lag', 8), cc.get('grip_squeeze', cfg.get('grip_squeeze', 8)) + extra_squeeze
        a, lagged = start, 0
        trace = []
        while (tgt - a) * d > 0:
            a = a + d * step
            if (a - tgt) * d > 0:
                a = tgt
            arm.write(6, a, sms)
            time.sleep(sms / 1000 + 0.08)
            g = arm.read(6)
            trace.append([round(a, 1), None if g is None else round(g, 1)])
            ew_ = cc.get('expect_w')
            if (g is not None and (a - g) * d >= lag_th and ew_ and false_ < 6
                    and core.grip_geom(g)[0] > float(ew_) + float(cfg.get('grip_false_margin_cm', 1.5))):
                # 12-07 잘못된 막힘: 손가락 사이가 물체 폭보다 훨씬 넓은데 '막힘' (서보가 늦게 따라오거나 각도를 잘못 읽음) → 계속 닫기
                false_ += 1
                lagged = 0
                trace.append([round(a, 1), round(g, 1), 'false'])
                continue
            if g is not None and (a - g) * d >= lag_th:      # 명령보다 덜 닫힘 = 물체에 막힘
                lagged += 1
                if lagged >= 2:
                    # 11-30 확인 밀기: 그 자리에서 몇 번 더 밀어 봄. 각도가 계속 닫혀 들어가면(말랑한 물체가 눌림·미끄러짐)
                    # 진짜 막힘이 아님 → 계속 닫기. 정말 안 움직이면 그때 멈춤 (early stopping)
                    moved = False
                    for _ in range(int(cfg.get('grip_confirm_push', 2))):
                        arm.write(6, a, sms)
                        time.sleep(sms / 1000 + 0.08)
                        g2 = arm.read(6)
                        trace.append([round(a, 1), None if g2 is None else round(g2, 1), 'push'])
                        if g2 is not None and (g2 - g) * d >= max(2.0, step / 2.0):
                            moved, g = True, g2
                            break
                    if moved:
                        lagged = 0
                        continue
                    hold = g + d * sq
                    gm = cc.get('grip_min')
                    if gm is not None and (gm - hold) * d > 0:
                        hold = gm                           # 확실히 쥐기: 잰 폭 - squeeze 각도까지는 반드시 닫음 (닿음 감지가 일찍 멈춰도)
                    gf_ = cfg.get('grip_full') or {}
                    press = None
                    if gf_.get('hold_max', True):
                        # 12-01 3차 '최대로 눌렀다가 멈춘 자리에서 유지' (기본):
                        #   ① 끝까지 닫힘(176°, 벽 179°)으로 press_s 초만 최대 힘으로 눌러 말랑한 물체를 끝까지 다져 넣음
                        #   ② 그때 실제로 멈춘 각도를 다시 읽어 '멈춘 각도 + hold_squeeze'로 유지 → 서보가 오래 최대 힘으로
                        #      버티지 않음(과부하·열 방지). 명령이 멈춘 각도와 같으면 서보 힘이 0 이라 + 조금은 꼭 필요
                        arm.write(6, tgt, 150)
                        time.sleep(float(gf_.get('press_s', 0.4)))
                        gp = arm.read(6)
                        if gp is not None and (gp - g) * d > 0:
                            g_hold = gp                      # 눌러서 더 들어간 자리
                        else:
                            g_hold = g
                        press = {'at': None if gp is None else round(gp, 1), 's': float(gf_.get('press_s', 0.4))}
                        hold = g_hold + d * (float(cc['squeeze_tune']) if cc.get('squeeze_tune') is not None
                                             else max(float(sq), float(gf_.get('hold_squeeze', 12))))
                        if gm is not None and (gm - hold) * d > 0:
                            hold = gm
                    if (hold - tgt) * d > 0:
                        hold = tgt
                    arm.write(6, hold, 200)
                    time.sleep(0.35)
                    out_ = {'contact': True, 'at': g, 'cmd': hold, 'adaptive': True,
                            'gap_cm': round(core.grip_geom(g)[0], 2), 'trace': trace[-12:]}   # 막힌 각도 → 손가락 사이 실제 폭 (URDF 표)
                    if press:
                        out_['press'] = press
                    return out_
            else:
                lagged = 0
        time.sleep(0.3)
        g = arm.read(6)
        return {'contact': False, 'cmd': tgt, 'adaptive': True, 'trace': trace[-12:],
                'gap_cm': None if g is None else round(core.grip_geom(g)[0], 2)}

    def holding(self, cc, grip):
        """지금 물체를 쥐고 있나: True / False / None(그리퍼 각도를 못 읽음 = 모름 → 카메라 확인으로)"""
        if self.dry_run or arm.sim:
            return True
        g = None
        for _ in range(3):
            g = arm.read(6)
            if g is not None:
                break
            time.sleep(0.05)
        if g is None:
            return None
        d = 1 if cc['grip_close'] >= cfg['gripper_open'] else -1
        if grip.get('contact'):
            return (grip['cmd'] - g) * d >= cfg.get('grip_hold_lag', 4)
        if grip.get('full'):
            # 끝까지 닫는 말랑한 물체 (11-30): 빈 그리퍼는 명령 각도(손가락 틈 약 0.2cm)까지 감 → 그보다 몇 도라도 덜 닫혔으면 뭔가 끼어 있음
            return (cc['grip_close'] - g) * d >= float(cfg.get('grip_soft_tol', 3.0))
        return (cc['grip_close'] - g) * d > cfg['grip_empty_tol']

    # ---- ② 카메라로 집기 확인
    def wrist_check(self, name=None):
        """손목 화면 손가락 사이(roi)가 빈 그리퍼 기준 사진과 얼마나 다른가 + 그 안에 물체가 인식되나"""
        gv = cfg['grasp_verify']
        if not gv.get('wrist') or not wrist_cam_on():
            return {'verdict': 'unknown', 'why': '꺼짐' if wrist_cam_on() else '보조 카메라만 사용'}
        # 확인을 시작한 뒤에 찍힌 새 화면만 (멈춘 카메라의 마지막 화면 = 집기 전 화면일 수 있음 → 판정하지 않음)
        got, seq0 = cams['wrist'].fresh_after_now(float(gv.get('fresh_timeout_s', 1.5)))
        if got is None:
            return {'verdict': 'unknown', 'stale': True,
                    'why': f"손목 화면이 {gv.get('fresh_timeout_s', 1.5)}초 동안 새로 안 찍힘 (멈춤·끊김) — 빈손/쥠 판정 안 함"}
        f = got[0]
        h, w = f.shape[:2]
        x1, y1, x2, y2 = [int(round(v * s)) for v, s in zip(gv.get('roi', [0.3, 0.45, 0.7, 1.0]), (w, h, w, h))]
        out = {'roi': [x1, y1, x2, y2]}
        ref = cv2.imread(P('wrist_empty_ref.png'))
        if ref is not None and ref.shape[:2] != f.shape[:2]:
            out['why'] = f'빈 그리퍼 기준 사진 크기({ref.shape[1]}×{ref.shape[0]})가 손목 화면({f.shape[1]}×{f.shape[0]})과 달라요 → 다시 저장'
        if ref is not None and ref.shape[:2] == f.shape[:2]:
            a_ = cv2.GaussianBlur(cv2.cvtColor(f[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (7, 7), 0).astype(np.float32)
            b_ = cv2.GaussianBlur(cv2.cvtColor(ref[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (7, 7), 0).astype(np.float32)
            a_ += float(b_.mean() - a_.mean())             # 전체 밝기 차이는 빼고 모양만 비교
            out['score'] = round(float(np.abs(a_ - b_).mean()), 1)
        det = None
        try:
            for d in detector.detect(f, cam='wrist'):
                if d['name'] in cfg.get('zones', {}):
                    continue
                bx = d['box']
                ix = max(0, min(bx[2], x2) - max(bx[0], x1)) * max(0, min(bx[3], y2) - max(bx[1], y1))
                if ix > 0.3 * (x2 - x1) * (y2 - y1):
                    det = {'name': d['name'], 'conf': round(d['conf'], 2)}
                    break
        except Exception:
            pass
        out['det'] = det
        thr = float(gv.get('diff_thr', 18.0))
        s = out.get('score')
        if det or (s is not None and s >= thr):
            out['verdict'] = 'holding'
        elif s is not None and s < 0.6 * thr:
            out['verdict'] = 'empty'
        else:
            out['verdict'] = 'unsure'
            if s is None and not out.get('why'):
                out['why'] = '빈 그리퍼 기준 사진 없음'
        return out

    def top_origin_check(self, o):
        """위 카메라로 원래 자리를 다시 봄: 같은 이름/재질 물체가 top_dist_cm 안에 그대로 있으면 못 집은 것"""
        gv = cfg['grasp_verify']
        time.sleep(0.25)
        cam_ = cfg['detect_camera']
        # 팔이 중간 지점에 온 '지금' 뒤에 찍힌 새 화면이 와야 판정. 안 오면 확인 불가
        # (카메라가 멈추면 마지막 화면·시각이 그대로 남음 → 집기 전 화면에 물체가 안 보였으면 '사라짐 = 들었음'으로 잘못 판정할 수 있었음)
        got, seq0 = cams[cam_].fresh_after_now(float(gv.get('fresh_timeout_s', 1.5)))
        if got is None:
            return {'still_there': None, 'no_frame': True, 'stale': True,
                    'why': f"위 카메라 화면이 {gv.get('fresh_timeout_s', 1.5)}초 동안 새로 안 찍힘 (멈춤·끊김)"}
        objs, im = vision.analyze()
        used = (vision.last_src or {}).get('seq')
        if im is None or cams[cam_].is_fallback():
            # 위 카메라 화면 없음·재연결 중 → '원래 자리에 없음'이 아니라 '확인 불가' (예전엔 빈 목록 = 사라짐 = 들었음으로 해석)
            return {'still_there': None, 'no_frame': True, 'why': '위 카메라 화면 없음'}
        if used is not None and used <= seq0:
            return {'still_there': None, 'no_frame': True, 'stale': True, 'why': '검출에 쓴 화면이 확인 시작 전 것'}
        def near_of(objs_):
            return [p for p in objs_ if 'x' in p and not p.get('is_zone') and (p['name'] == o['name'] or p['category'] == o['category'])
                    and math.hypot(p['x'] - o['x'], p['y'] - o['y']) < gv.get('top_dist_cm', 3.0)]
        near = near_of(objs)
        n_frames = 1
        # 12-01: 한 장에서 안 보였다고 바로 '들었음'으로 치지 않음 — 인식이 한 장 놓치는 경우(과자봉지·요플레 약 20%)
        #        새 화면을 더 봐서 모두 비어 있을 때만 '들었음' (못 집었는데 완료로 나오던 원인)
        for _ in range(int(gv.get('top_frames', 3)) - 1):
            if near:
                break
            got2, seq1 = cams[cam_].fresh_after_now(float(gv.get('fresh_timeout_s', 1.5)))
            if got2 is None:
                break
            objs2, im2 = vision.analyze()
            if im2 is None:
                break
            n_frames += 1
            near = near_of(objs2)
        if near:
            p = min(near, key=lambda p: math.hypot(p['x'] - o['x'], p['y'] - o['y']))
            return {'still_there': True, 'name': p['name'], 'conf': round(p.get('conf', 0), 2),
                    'dist': round(math.hypot(p['x'] - o['x'], p['y'] - o['y']), 1), 'frames': n_frames}
        return {'still_there': False, 'seen': len(objs), 'frames': n_frames}

    def _verify_log(self, rec):
        v = rec.get('verify')
        if not v or not v.get('wrist') or v['wrist'].get('score') is None:
            return
        if rec['ok']:
            label = 'holding'
        elif rec.get('stage') in ('집기 실패(빈손)', '못 집음(위 카메라 확인)'):
            label = 'empty'
        else:
            return
        try:
            with open(P('grasp_verify.jsonl'), 'a', encoding='utf-8') as f:
                f.write(json.dumps({'t': time.time(), 'obj': rec.get('obj'), 'score': v['wrist']['score'],
                                    'det': bool(v['wrist'].get('det')), 'lag_ok': v.get('lag_ok'), 'label': label},
                                   ensure_ascii=False) + '\n')
        except Exception:
            pass

    # ---- 실패 기록용 사진
    def snap(self, snaps, key, cams_=('top', 'wrist')):
        if not cfg.get('save_failures', True):
            return
        for c in cams_:
            if c == 'wrist' and not wrist_cam_on():
                continue
            f = cams[c].get()
            if f is not None:
                snaps[f'{key}_{c}'] = f

    def save_failure(self, rec, snaps, objs_after=None):
        if not cfg.get('save_failures', True) or self.dry_run:
            return None
        name = datetime.now().strftime('%Y%m%d_%H%M%S_') + str(rec.get('obj'))
        d = P('failures', name)
        os.makedirs(d, exist_ok=True)
        for k, img in snaps.items():
            if k.startswith('after_top') and objs_after is not None:
                try:
                    img = draw_overlay(calib['top'].undistort(img), 'top', objs_after)
                except Exception:
                    pass
            cv2.imwrite(os.path.join(d, k + '.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        save_json(os.path.join(d, 'info.json'), {k: v for k, v in rec.items() if k != 'snaps'})
        return name

    # ---- 물체 하나 집기 (자동 분류와 집기 시험이 같이 사용)
    def pick_one(self, o, place='bin', hint=None):
        self.j4_off = 0.0
        self.j4_pending = 0.0                        # 12-11 Y: 지난 시도의 4번 각도가 남지 않게
        try:
            TRANSIT.stop_and_wait()              # 12-08: 집는 동안(내려가기·닫기)은 옮기는 동안 관측 안 함
            if 'x' in o:
                TRANSIT.forget(o['x'], o['y'])
        except NameError:
            pass
        self.aid = getattr(self, 'aid', 0) + 1
        self._upright = None
        self._grasp_pitch = None
        self.near_contact = None
        if self.mock:
            ft = cams[cfg['detect_camera']].get()
            mock_snap(self.aid, 'pre', calib[cfg['detect_camera']].undistort(ft) if ft is not None else None,
                      (o.get('u'), o.get('v')) if o.get('u') is not None else None, f"#{self.aid} {o['name']} before")
        self._rid = getattr(self, '_rid', 0) + 1
        rec = {'obj': o['name'], 'category': o['category'], 'x0': o['x'], 'y0': o['y'], 'aid': self.aid, 'rid': self._rid,
               'exam_pose': exam_pose(o), 'cell': exam_cell(o['x'], o['y']),
               'tid': o.get('tid'), 't_start': self.rel_t(),
               'method': 'rule', 'stage': None, 'ok': False, 'place': place, 'conf': round(o.get('conf', 0), 2)}
        self._ikrec_start(o, rec)                # 12-11 X: 이 시도를 ACT 시연 형식으로 자동 기록 (ik_episodes/)
        nm_ = {k: o.get(k) for k in ('votes', 'name_votes', 'mat_votes', 'dup_fix', 'pose_votes', 'src') if o.get(k) is not None}
        try:
            nm_['conf_pct'] = round(float(o.get('conf') or 0) * 100)      # 최종 신뢰도 (%)
            for k_, d_ in (('name_votes', 'name_pct'), ('mat_votes', 'mat_pct')):
                if isinstance(nm_.get(k_), dict) and sum(nm_[k_].values()) > 0:
                    t_ = sum(nm_[k_].values())
                    nm_[d_] = {kk: round(vv / t_ * 100) for kk, vv in nm_[k_].items()}   # 이름·재질별 비율 (%)
        except (TypeError, ValueError):
            pass
        if nm_:
            rec['naming'] = nm_          # 12-09: 이름을 어떻게 정했나 (투표 점수·재질 점수·소거법으로 바꾼 기록) — 소거법 판단 분석용
        try:
            rec['remain'] = self.remaining_by_material()      # 12-09: 이때 소거법이 본 재질별 남은 자리
        except Exception:
            pass
        t0 = time.time()
        if not self.stop_evt.is_set():
            self.abort_evt.clear()
        self.skip_flag = False
        snaps = {}
        self.snap(snaps, 'before')
        rec['snaps'] = snaps
        rec['obj_box'] = list(o.get('box', []))
        cc = dict(class_cfg(o['name']))
        if not is_known(o['name']):
            rec['unknown'] = True                # 처음 보는 물체 → ACT 없음, 규칙 집기
        t2_ = task2_on()
        if t2_:
            # 12-07 task2(다른 조 물체): 이름이 우리 물체로 나와도 우리 물체 전용 높이·집기는 안 씀 → 공용 집기
            tg_ = cfg.get('task2_grasp') or {}
            safe_ = any(str(p_).startswith('task2') for p_ in ((hint or {}).get('exclude_plan') or ()))
            t2h_ = task2_height(o, safe_)
            cc = dict(cfg.get('unknown_class') or {'height': 4, 'grasp_z': 1.5, 'round': False, 'grip_close': 150})
            cc.update(height=t2h_['h_top'], grasp_z=float(tg_.get('floor_cm', 1.0)), round=False, task2=True)
            if not tg_.get('contact', False):
                # 12-08: '닿을 때까지 내려가기'(관절 밀림으로 닿음 판단)는 d1 측정과 같은 이유로 일찍 멈춰 높게 잡음 →
                #   추정 높이(LLM·원근·우리 물체 중 큰 값)의 45% (윗면 1.5cm 아래까지) 높이로 바로 내려가 쥠
                h_ = float(t2h_['h_top'])
                cc['grasp_z'] = round(max(float(tg_.get('floor_cm', 1.0)), min(h_ * 0.45, h_ - 1.5)), 2)
                if str(t2h_.get('src', '')).startswith('기본값'):
                    # 높이 추정이 없으면(가정 12cm) 45% = 5.4cm 는 낮은 물체(누운 종이팩 등) 위 허공 → 바닥 쪽(2cm)으로
                    cc['grasp_z'] = round(float(tg_.get('floor_cm', 1.0)) + 1.0, 2)
            rec['task2'] = dict(t2h_, safe=safe_, grasp_z=cc['grasp_z'])
        # ACT 를 쓸지 먼저 정함 (ACT 는 시연 시작 상태와 같아야 하므로 집기 후보·넓게 열기를 쓰지 않음)
        excl = (hint or {}).get('exclude', ())
        pol = None if t2_ else self.choose_policy(o['name'], excl, rec)
        if (o.get('pose_unsure') and pol is None and not t2_ and not self.dry_run and wrist_cam_on() and (cfg.get('stand_check') or {}).get('wrist', False)
                and (cfg.get('stand_check') or {}).get('enabled', True)):
            o = self.wrist_pose_check(o, rec)
            if self.aborted():
                return self._abort(rec, t0, cfg['gripper_open'])
        # 자세(누움)는 인식 단계에서 좌표와 함께 정한 값을 그대로 씀 (좌표와 접근 높이가 같은 가정)
        if 'lying' in o:
            lying, pc = pose_of(o['name'], None)
            if o['lying']:
                lying = True
                pc.update(height=o['eff_height'], grasp_z=o['eff_grasp_z'], round=False)
            elif o.get('pose_applied') and o.get('eff_height') is not None:
                # 상자 놓인 면·옆면 자세 (11-30): 인식 때 정한 높이·집는 높이 그대로 (예전: 집을 때 다시 세운 높이로 돌아감)
                pc.update(height=o['eff_height'], grasp_z=o['eff_grasp_z'])
        else:
            b = o.get('box') or [0, 0, 1, 1]
            bw, bh = max(1, b[2] - b[0]), max(1, b[3] - b[1])
            lying, pc = pose_of(o['name'], max(bw, bh) / min(bw, bh))
        if lying:
            rec['lying'] = True
            cc.update(height=pc['height'], grasp_z=pc['grasp_z'], round=False)
        elif o.get('pose_applied') and o.get('eff_height') is not None:
            rec['pose'] = o.get('pose_name')         # 예: 옆면으로 누운 종이팩 → 그 자세의 높이·집는 높이 (인식 때 좌표 계산과 같은 값)
            cc.update(height=o['eff_height'], grasp_z=o.get('eff_grasp_z', cc['grasp_z']))
        if t2_:                                            # task2: 자세별 높이 대신 공용 (높이 추정 → 닿으면 멈춤)
            lying = False
            rec.pop('lying', None)
            rec.pop('pose', None)
            # 12-11: 위에서 정한 높이(추정 높이의 45%)를 그대로 — 예전엔 여기서 바닥 1cm 로 덮어써서 키 큰 컵·병의 맨 아래 테두리만 잡고 놓침
            cc.update(height=rec['task2']['h_top'], grasp_z=float(rec['task2'].get('grasp_z', (cfg.get('task2_grasp') or {}).get('floor_cm', 1.0))), round=False)
        if place == 'bin' and pol is None and lying and not self.dry_run:
            upl = upright_plan(o, cc, lying, o['x'], o['y'])
            if upl:
                return self.upright_pick(o, rec, cc, upl, t0)
            if o.get('neck'):                              # 세우지 않은 이유를 기록 (진행 기록에 표시)
                rec['upright_skip'] = upright_status(o, failed_plan=True)['msg']
        if o.get('pose_unsure'):                           # 기록: 자세 애매 + 이유 → 기본 규칙(위에서 수직)
            sc_ = cfg.get('stand_check') or {}
            if float(o.get('touch') or 0) > float(sc_.get('touch_frac', 0.15)):
                why = f"다른 물체와 붙음 (윤곽 {round(float(o['touch']) * 100)}%)"
            elif o.get('cup'):
                why = f"컵 모양이 사각형·T자 사이 (꽉 참 {(o.get('cup') or {}).get('fill')})"
            elif o.get('stand_fit'):
                why = f"선/누운 모양이 비슷 (겹침 선 {o['stand_fit'].get('iou_stand')} · 누움 {o['stand_fit'].get('iou_lie')})"
            else:
                why = '모양 판정 불확실'
            tg_ = cfg.get('tilt_grasp') or {}
            cup_t = (tg_.get('enabled', True) and tg_.get('cup_inverted', True)
                     and o['name'] in ((cfg.get('grasp_rules') or {}).get('wall_classes') or ['yogurt_cup']))
            pl_ = '비스듬히 (요플레)' if cup_t else '기본(위에서 수직)'
            rec['pose_unsure'] = {'why': why, 'plan': pl_, 'top_pose': '누움' if lying else '섬'}
            self.log(event=f"자세 애매 — {o['name']}: {why} → {pl_}로 집음", obj=o['name'])
        mode = (hint or {}).get('mode') if rule('retry_modes') else None
        if mode:
            rec['retry_mode'] = mode
        if o.get('grip_open') is not None and pol is None:     # 누운 컵·뒤집힌 컵 몸통: 거의 끝까지 벌림 (몸통 약 5cm, 최대 5.86cm)
            cc['grip_open'] = float(o['grip_open'])
        openg = cc.get('grip_open', cfg['gripper_open']) if pol is None else cfg['gripper_open']
        if mode == 'gentle' and pol is None:           # 건드려 밀렸던 물체: 더 넓게 열고 더 천천히
            lo, hi = cfg['limits'][5]
            d = 1 if cc['grip_close'] >= openg else -1
            openg = min(hi, max(lo, openg - d * cfg.get('retry_open_extra', 20)))
        # 집기 후보 고르기 (실패한 후보는 빼고, 잘 되던 후보를 자동으로)
        vid = 'base'
        if cfg.get('use_variants', True) and pol is None:
            # 방향을 계산해서 정한 물체(비닐류 가장 짧은 폭, 누운 컵 옆-옆)는 손목 90° 돌리기·옆으로 옮기기·주름 찾기를 후보에서 뺌
            gfx = cfg.get('grip_fixed') or {}
            fixed_dir = bool(o.get('chord') or o.get('lying_cup')) or gfx.get('enabled', True)
            excl_v = set((hint or {}).get('exclude', ()))
            if fixed_dir:
                # 11-30 기본: 손가락 방향·위치는 화면의 핑크 선·흰 + 그대로 (다시 시도해도 손목 90° 돌리기·옆으로 옮기기 안 함)
                excl_v |= {'rot90', 'along+', 'along-', 'edge+', 'edge-', 'knot'}
            if not (hint or {}).get('exclude') and not (hint or {}).get('variant'):
                if gfx.get('base_first', True):
                    vid = 'base'                    # 11-30 기본: 첫 시도는 모든 물체 기본 규칙 (예전: 비닐·과자봉지 첫 시도 = 0.8cm 더 눌러 쥐기)
                else:
                    # 첫 시도는 항상 그 종류의 첫 후보 (예전: 성공 기록이 없으면 무작위라 첫 시도에 '손목 90°'가 뽑혀 긴 쪽을 쥐기도 함)
                    kc = [v for v in (cc.get('variants') or core.KIND_VARIANTS[core.object_kind(o['name'], cc)]) if v in core.VARIANTS and v not in excl_v]
                    vid = kc[0] if kc else 'base'
            else:
                vid = ((hint or {}).get('variant')
                       or core.choose_variant(o['name'], cc, exclude=tuple(excl_v)) or 'base')
        V = core.VARIANTS.get(vid, {})
        rec['variant'] = vid
        if V.get('dz') == -9:                       # 납작한 물체 가장자리: 거의 바닥 높이
            cc['grasp_z'] = cfg.get('flat_grasp_z', 0.3)
        elif V.get('dz'):
            cc['grasp_z'] = max(0.2, cc['grasp_z'] + V['dz'])
        if V.get('press'):                          # 말랑한 물체: 더 깊이 눌러 쥐기
            cc['grasp_z'] = max(0.2, cc['grasp_z'] - V['press'])
        z_app = cc['height'] + cfg['approach_height']
        x0, y0 = o['x'], o['y']
        x, y, rec['offset'] = core.grasp_target(cfg, o['name'], x0, y0, o.get('axis_table'), cc.get('round', True))
        if o.get('lying_cup') and lying:                  # 누운 요플레: 손목 보정(물체 가운데 맞춤) 뒤에 몸통 쥐는 점으로 옮김
            rec['lying_cup'] = o.get('lying_cup')
        al, pe = V.get('along', 0), V.get('perp', 0)
        if isinstance(al, str):                     # 'edge±': 긴 축 끝에서 edge_inset 안쪽
            L = o.get('len_cm') or 6.0
            al = (1 if al == 'edge+' else -1) * max(0.0, L / 2 - cfg.get('edge_inset_cm', 1.0))
            ua, up, _ = core.object_frame(x0, y0, o.get('axis_table'), False)
        else:
            ua, up, _ = core.object_frame(x0, y0, o.get('axis_table'), cc.get('round', True))
        if al or pe:
            x += al * ua[0] + pe * up[0]
            y += al * ua[1] + pe * up[1]
            rec['variant_shift'] = [round(al, 1), round(pe, 1)]

        # 12-11 Z: 누운 종이팩(넓은 면) 4번 각도·높이 — 첫 시도는 기록 최고 조합, 다시 시도는 지난 시도 결과로 보정 (task1·task2 모두)
        bgz_ = cfg.get('box_grasp') or {}
        prev_j4 = (hint or {}).get('j4_prev') or (getattr(self, '_j4_hist', {}) or {}).get(o.get('tid'))
        jd_ = (j4_decide(o, prev_j4) if (bgz_.get('j4_ik', True) and (not t2_ or bgz_.get('j4_task2', True))) else None)
        j4o_ = j4_tilt_sign() * jd_['deg'] if jd_ else 0.0
        if jd_:
            rec['j4_applied'] = round(jd_['deg'], 1)        # 실제로 돌리면 아래에서 다시 씀, 못 돌리면 0
            rec['j4_dz'] = round(jd_['dz'], 2)
            rec['j4_dir'] = jd_['dir']
            rec['j4_why'] = jd_['why']
        if t2_:
            tg_ = cfg.get('task2_grasp') or {}
            plan = {'id': 'task2_safe' if rec['task2']['safe'] else 'task2', 'grasp_z': float(tg_.get('floor_cm', 1.0)),
                    'open': float(tg_.get('open_servo', 5)), 'pitch': None}     # 최대로 벌림 (모르는 물체)
            self.j4_pending = j4o_
            if jd_:
                rec['j4_off'] = j4o_
                self.log(event=f"누운 종이팩(넓은 면, task2) → 4번 {jd_['deg']:+.0f}° · 높이 {jd_['dz']:+.1f}cm ({jd_['why']})", obj=o['name'])
        else:
            exp_ = list((hint or {}).get('exclude_plan', ())) + (['box_low'] if j4o_ else [])   # 4번으로 기울이니 바닥 잡기(IK 기울기)는 안 겹치게
            plan = grasp_plan(o, cc, lying, exp_, open_servo=cc.get('grip_open', cfg['gripper_open']))
            self.j4_pending = j4o_          # 12-11 Y2: 바로 적용하지 않고 물체 위(손목 돌린 뒤)에서 4번만 따로 돌림 ([위로]와 같은 순서)
            if jd_:
                rec['j4_off'] = j4o_
                self.log(event=f"누운 종이팩(넓은 면) → 물체 위에서 4번만 {jd_['deg']:+.0f}°(+ = 먼 쪽) · 높이 {jd_['dz']:+.1f}cm ({jd_['why']})", obj=o['name'])
        rec['plan'] = plan['id']
        if plan.get('tilt'):
            rec['tilt'] = plan['tilt']
        if plan.get('from'):
            rec['plan_from'] = plan['from']               # 지난번 실패한 계획 대신 기본 집기로
        if plan.get('est_w') is not None:
            rec['est_w'] = plan['est_w']
        if plan.get('box_check'):
            rec['box_check'] = plan['box_check']
        if pol is None:                                   # ACT 는 학습한 동작 그대로 (높이·열림은 규칙 집기만)
            if plan.get('grasp_z') is not None:
                cxp, cyp = (core.ikcorr_apply(x0, y0)[:2] if cfg.get('ik_correction') else (x0, y0))
                zz = [plan['grasp_z'], plan['grasp_z'] + cfg.get('final_slow_cm', 2.5)]
                if all(core.ik_auto(cxp, cyp, z_, cfg['kin'], cfg['limits'])[0] is not None for z_ in zz):
                    cc['grasp_z'] = plan['grasp_z']
                else:
                    rec['plan_z_unreach'] = plan['grasp_z']     # 그 높이에 팔이 안 닿음 → 원래 집는 높이로
            if plan.get('open') is not None:
                openg = plan['open']
        if jd_ and pol is None and abs(jd_['dz']) > 1e-6:
            cc['grasp_z'] = round(max(float(bgz_.get('j4_z_floor', 0.6)), float(cc['grasp_z']) + jd_['dz']), 2)
            rec['j4_gz'] = cc['grasp_z']
        pp = plan.get('pitch') if pol is None else None    # 선 야쿠르트: 집는 높이에서의 그리퍼 기울기 (경로 전체 미리 검사함)
        self._shift = (0.0, 0.0)
        gf = grasp_floor(o['name']) if not t2_ else float((cfg.get('task2_grasp') or {}).get('floor_cm', 1.0))
        if (lying and gf is not None and (cfg.get('lying_round_grasp') or {}).get('enabled', True)
                and class_cfg(o['name']).get('diameter_cm') and not o.get('lying_cup')):   # 12-07 누운 병은 하한 2cm 대신 lying_round_grasp.min_z (기본 1cm)
            gf = min(gf, float((cfg.get('lying_round_grasp') or {}).get('min_z', 1.0)))
        if gf is not None and cc['grasp_z'] < gf:        # 집는 높이 하한 (테이블 긁기·충돌 방지)
            rec['grasp_floor'] = {'from': round(cc['grasp_z'], 2), 'to': gf}
            cc['grasp_z'] = gf
        self.phase = f"{o['name']} 위로 접근"
        cx, cy = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
        za = core.reach_z(cx, cy, z_app, cc['height'] + 2.0, cfg['kin'], cfg['limits'])
        if za is None and cfg.get('pick_never_skip', True):
            # 12-08 무조건 시도: 접근 높이에 못 가면 집는 높이까지 낮춰서라도 접근, 그래도 못 풀면 그대로 시도 (멈추지 않음)
            za = core.reach_z(cx, cy, z_app, float(cc['grasp_z']), cfg['kin'], cfg['limits']) or z_app
            rec['reach_forced'] = round(za, 1)
            self.log(event=f"접근 높이 도달 애매 → {za:.1f}cm 로 낮춰 그대로 시도 (로봇에서 {math.hypot(x, y):.1f}cm)", obj=o['name'])
        if za is None:
            rec['stage'] = '도달 불가'
            rec['err'] = (f"로봇에서 {math.hypot(x, y):.1f}cm — 팔이 닿지 않는 거리"
                          + (' (너무 가까움)' if math.hypot(x, y) < 13 else ' (너무 멂)' if math.hypot(x, y) > 22 else ''))
            return self._finish(rec, t0)
        if za < z_app:
            rec['approach_z'] = za
        z_app = za
        ok, _ = self.go_xyz(x, y, z_app, wrist_neutral(), openg, pitch=pp)
        if not ok:
            if self.aborted():
                return self._abort(rec, t0, openg)
            if cfg.get('pick_never_skip', True):
                rec.setdefault('forced', []).append('이동 실패(접근)')
                self.log(event='이동 실패(접근) → 멈추지 않고 그대로 진행 (무조건 시도)', obj=o['name'])
            else:
                rec['stage'] = '도달 불가' if self.last_go == 'unreachable' else '이동 실패(접근)'
                return self._finish(rec, t0)
        if self.aborted():
            return self._abort(rec, t0, openg)

        self.phase = '손목 카메라 미세 보정'
        wa = cfg['wrist_align']
        if mode == 'realign':          # 빗나갔던 물체: 보정을 한 번 더
            wa['iterations'] = int(wa.get('iterations', 2)) + 1
        try:
            x, y, rec['align'] = self.align(o['name'], x, y, z_app)
        finally:
            if mode == 'realign':
                wa['iterations'] = int(wa['iterations']) - 1

        # 신뢰도가 낮으면 물체 바로 위에서 손목 카메라로 종류를 다시 확인
        if o.get('conf', 1) < cfg.get('recheck_conf', 0.6) and not self.dry_run and rule('wrist_rename') and wrist_cam_on():
            self.phase = '손목 카메라로 종류 재확인'
            f = cams['wrist'].get()
            if f is not None:
                ds = [d for d in detector.detect(f, cam='wrist') if d['name'] not in cfg.get('zones', {})]
                tgt = np.array(cfg['wrist_align'].get('target_px') or [f.shape[1] / 2, f.shape[0] / 2], float)
                if ds:
                    d = min(ds, key=lambda d: np.hypot((d['box'][0] + d['box'][2]) / 2 - tgt[0],
                                                       (d['box'][1] + d['box'][3]) / 2 - tgt[1]))
                    rec['recheck'] = {'top': o['name'], 'top_conf': round(o['conf'], 2),
                                      'wrist': d['name'], 'wrist_conf': round(d['conf'], 2)}
                    if d['name'] != o['name'] and d['conf'] > o['conf']:
                        # 이름이 바뀌면 정책·재질·집는 높이를 모두 새 이름으로 다시 정함 (예전엔 처음 고른 ACT 정책이 남았음)
                        old = o['name']
                        o = {**o, 'name': d['name'], 'category': d.get('material') or category_of(d['name']), 'conf': d['conf']}
                        rec['obj'], rec['category'] = o['name'], o['category']
                        _, cc = pose_of(o['name'], o.get('aspect'))
                        cc = dict(cc)
                        pol_old = pol is not None
                        pol = self.choose_policy(o['name'], excl, rec)
                        rec['method'] = 'act' if pol is not None else 'rule'
                        openg = cc.get('grip_open', cfg['gripper_open']) if pol is None else cfg['gripper_open']
                        z_need = cc['height'] + cfg['approach_height']
                        rec['renamed'] = {'from': old, 'to': o['name'], 'policy': f"{'ACT' if pol_old else '규칙'} → {'ACT' if pol is not None else '규칙'}",
                                          'height': cc['height'], 'grasp_z': cc['grasp_z']}
                        if z_need > z_app + 0.5:               # 새 물체가 더 높으면 접근 높이를 올림
                            cx2, cy2 = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
                            za2 = core.reach_z(cx2, cy2, z_need, cc['height'] + 2.0, cfg['kin'], cfg['limits'])
                            if za2 is None and cfg.get('pick_never_skip', True):
                                za2 = z_app
                            if za2 is None:
                                rec['stage'] = '도달 불가'
                                rec['err'] = f"손목 재확인: {o['name']} 는 더 높아서 접근 높이에 못 감"
                                return self._finish(rec, t0)
                            z_app = za2
                            if not self.go_xyz(x, y, z_app, wrist_neutral(), openg, 500)[0]:
                                if self.aborted():
                                    return self._abort(rec, t0, openg)
                                if not cfg.get('pick_never_skip', True):
                                    rec['stage'] = '이동 실패(접근 높이 올리기)'
                                    return self._finish(rec, t0)
                        self.log(event=f"손목 재확인: {old} → {o['name']} ({rec['renamed']['policy']}, 집는 높이 {cc['grasp_z']}cm)", obj=o['name'])
        if self.aborted():
            return self._abort(rec, t0, openg)
        if V.get('knot') and not self.dry_run and pol is None and wrist_cam_on():
            self.phase = '주름·매듭 쪽 찾기 (손목 카메라)'
            x, y, rec['knot'] = self.knot_shift(o['name'], x, y, z_app)

        sdx, sdy = core.finger_shift(cfg, o['name'], x, y, o.get('axis_table'), cc.get('round', True), bool(o.get('lying') or rec.get('lying')))
        if o.get('lying_cup') and lying and o.get('grasp_shift'):
            sdx, sdy = float(o['grasp_shift'][0]), float(o['grasp_shift'][1])
        if not (sdx or sdy):
            sdx, sdy = plan_shift(plan, o, x, y, cc)    # 넓은 컵 벽 잡기 (물체별 수동 값이 없을 때)
        self._shift = (sdx, sdy)
        if sdx or sdy:                              # 보정으로 중심을 맞춘 뒤 손가락 위치 이동 (예: 넓은 컵의 벽 집기)
            self.phase = f"{o['name']} 손가락 위치로 이동"
            x, y = x + sdx, y + sdy
            rec['finger_shift'] = [round(sdx, 2), round(sdy, 2)]
            if not self.go_xyz(x, y, z_app, wrist_neutral(), openg, 500, pitch=pp)[0]:
                if self.aborted():
                    return self._abort(rec, t0, openg)
                if cfg.get('pick_never_skip', True):
                    rec.setdefault('forced', []).append('이동 실패(손가락 위치)')
                    self.log(event='이동 실패(손가락 위치) → 멈추지 않고 그대로 진행 (무조건 시도)', obj=o['name'])
                else:
                    rec['stage'] = '도달 불가' if self.last_go == 'unreachable' else '이동 실패(손가락 위치)'
                    return self._finish(rec, t0)
        wrist, rec['grasp_pitch'] = grasp_wrist(x, y, o, cc, cc['grasp_z'], pitch=pp)
        rec['grip_dir'] = grip_dir_table(o, x0, y0)            # 핑크 선 방향 (기록 확인용)
        rec['grasp_z'], rec['wrist'] = round(float(cc['grasp_z']), 2), round(float(wrist), 1)
        if V.get('wrist_add'):
            wrist = wrap_wrist(wrist + V['wrist_add'] * float(cfg['kin'].get('wrist_rot_scale', 1.0)))   # 실제로 90° 더 돌리기
        up_ = None                                        # 누운 병 세워 놓기는 pick_one 앞부분 upright_pick 으로 (2차)
        if up_:                                           # 평소처럼 병 축에 수직으로 쥠 → 놓을 때 손목을 돌려 병 축을 반지름 방향으로, 그리퍼를 세우면 병이 섬
            rec['upright'] = dict(up_)
        if not self.go_xyz(x, y, z_app, wrist, openg, 500, pitch=pp)[0]:      # 손목 돌리기 실패 → 내려가지 않음
            if self.aborted():
                return self._abort(rec, t0, openg)
            if cfg.get('pick_never_skip', True):
                rec.setdefault('forced', []).append('이동 실패(손목 돌리기)')
                self.log(event='이동 실패(손목 돌리기) → 멈추지 않고 그대로 진행 (무조건 시도)', obj=o['name'])
            else:
                rec['stage'] = '이동 실패(손목 돌리기)'
                return self._finish(rec, t0)
        j4p_ = float(getattr(self, 'j4_pending', 0.0) or 0.0)
        self.j4_pending = 0.0
        if j4p_:
            # 12-11 Y2: [위로]와 똑같이 — 물체 위에 멈춘 상태에서 4번 서보만 먼 쪽으로 돌림 (1·2·3·5번 그대로), 그 뒤 내려가기·잡기는 4번 각도 유지
            cur_ = [float(v) for v in arm.cmd[:4]]
            lo_, hi_ = cfg['limits'][3]
            cur_[3] = round(max(float(lo_), min(float(hi_), cur_[3] + j4p_)), 1)
            if self.dry_run or backlash_move(cur_ + [wrist, openg], 500, self.abort_evt):
                self.j4_off = j4p_
                rec['j4_applied'] = round(j4p_ * j4_tilt_sign(), 1)     # + = 먼 쪽 (서보 방향과 무관하게)
            elif self.aborted():
                return self._abort(rec, t0, openg)
            else:
                rec['j4_applied'] = 0.0
                self.log(event='⚠ 4번 서보 돌리기 실패 → 원래 자세로 집기', obj=o['name'])
        ms_ = cfg.get('marker_servo') or {}
        tgt_xy = (x, y)                                  # 12-01 5차: 보정 실시간 보기용 (마커로 바로잡기 전 목표)
        z_desc = z_app                                   # 내려가기 시작 높이 (마커로 바로잡았으면 잰 높이부터)
        if (ms_.get('enabled', True) and not self.dry_run and not arm.sim and pol is None and calib['top'].H is not None
                and (plan.get('id') in (ms_.get('plans') or ['box']) or o['name'] in (ms_.get('classes') or []))
                and getattr(self, '_marker_miss', 0) < int(ms_.get('give_up_after', 2))):
            # 12-01 마커로 바로잡기: 물체 위(접근 높이)에서 위 카메라로 그리퍼 마커를 재서, 실제 손끝이 목표와 어긋난 만큼 옮김
            # 집는 높이와 비슷한 자세에서 재야 오차가 같음 → 물체 윗면 1.5cm 위까지 내려가서 잼 (접근 높이 12cm 대신)
            z_m = min(z_app, float(cc.get('height', z_app)) + float(ms_.get('above_top_cm', 1.5)))
            if z_m < z_app - 0.5 and not self.go_xyz(x, y, z_m, wrist, openg, 500, pitch=pp)[0]:
                z_m = z_app
            mc = self.marker_correct(x, y, z_m, wrist, openg, pp)
            mc['z'] = round(z_m, 1)
            rec['marker_servo'] = mc
            if mc.get('found'):
                self._marker_miss = 0
                x, y = mc['x'], mc['y']
                z_desc = z_m
            else:
                self._marker_miss = getattr(self, '_marker_miss', 0) + 1
                if self._marker_miss >= int(ms_.get('give_up_after', 2)):
                    self.log(event='마커로 바로잡기: 마커가 연속으로 안 보여 이번 판은 끔 (그리퍼 위 마커·가림 확인)', obj=o['name'])
        try:
            tx_, ty_ = tgt_xy
            cx_, cy_ = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
            cx0, cy0 = (core.ikcorr_apply(tx_, ty_)[:2] if cfg.get('ik_correction') else (tx_, ty_))
            mc_ = rec.get('marker_servo') or {}
            corr_ = {'t': datetime.now().strftime('%H:%M:%S'), 'obj': o['name'], 'target': [round(tx_, 2), round(ty_, 2)],
                     'table_on': bool(cfg.get('ik_correction')), 'table_mm': [round((cx0 - tx_) * 10, 1), round((cy0 - ty_) * 10, 1)],
                     'bias_mm': [round(float(v) * 10, 1) for v in (cfg.get('ikcorr_bias') or [0, 0])],
                     'mount_mm': [round(v * 10, 1) for v in marker_off()],
                     'marker': ({'found': bool(mc_.get('found')), 'mm': [round((x - tx_) * 10, 1), round((y - ty_) * 10, 1)]} if mc_ else None),
                     'sent': [round(cx_, 2), round(cy_, 2)]}
            rec['corr'] = corr_
            LAST_CORR.clear(); LAST_CORR.update(corr_)
        except Exception:
            pass
        self.snap(snaps, 'above', ('wrist',))

        grip = {'contact': False, 'cmd': cc['grip_close']}
        if pol is not None:
            zs, why_ = act_start_z(x, y, cc)
            if zs is None:
                self.log(event='⚠ ' + why_, obj=o['name'])
                rec['act_skip'] = why_
                pol = None
            elif abs(zs - z_app) > 0.2:
                # 시연 때와 같은 시작 높이로 (바닥 기준 고정) → 그 다음 ACT
                if not self.go_xyz(x, y, zs, wrist, openg, 600)[0]:
                    if self.aborted():
                        return self._abort(rec, t0, openg)
                    self.log(event='⚠ ACT 시작 높이로 이동 실패 → 규칙 집기', obj=o['name'])
                    rec['act_skip'] = 'ACT 시작 높이 이동 실패'
                    pol = None
                    if not self.go_xyz(x, y, z_app, wrist, openg, 600)[0] and not cfg.get('pick_never_skip', True):
                        rec['stage'] = '이동 실패(접근 높이로)'
                        return self._finish(rec, t0)
                else:
                    rec['act_start_z'] = round(zs, 1)
        if pol is not None:
            zs_now = rec.get('act_start_z', z_app)
            tsv_, tp_, tt_ = act_tilt_servos(o, x, y, zs_now) if not getattr(self, 'j4_off', 0.0) else (None, None, 0)   # 이미 4번을 돌린 채 왔으면 또 안 돌림
            if tsv_ is not None:
                # 12-11 시연([위로])과 같은 시작 자세: 누운 종이팩은 손목을 먼 쪽으로 기울인 뒤 ACT
                if backlash_move(tsv_ + [wrist, openg], 500, self.abort_evt):
                    rec['act_tilt'] = {'deg': tt_, 'pitch': tp_}
                elif self.aborted():
                    return self._abort(rec, t0, openg)
        if pol is not None:
            rec['method'] = 'act'
            rec['variant'] = 'act'              # 실패하면 다음 시도는 규칙 집기로 (exclude 'act')
            self.phase = f"{o['name']} 집기 (ACT)"
            lc = light_check(o['name'])
            if lc.get('ok') is False:
                rec['light_warn'] = lc['msg']
                self.log(event='⚠ ' + lc['msg'], obj=o['name'])
            # 정지(stop_evt)와 건너뛰기(abort_evt) 둘 다 ACT 를 멈춤 (예전엔 건너뛰기가 ACT 에 전달 안 됨)
            res_act = core.run_act(pol, wrist_fresh_frame, arm, cfg['act'], AnyEvent(self.stop_evt, self.abort_evt), guard=act_guard)
            rec['act_stats'] = {k: v for k, v in core.ACT_STATS.items() if k != 'running'}
            if res_act is False:
                if not self.stop_evt.is_set():
                    rec['act_skipped'] = True
                return self._abort(rec, t0, openg)
            if res_act == 'invalid':
                # 실제로 보고 움직이지 않음 (영상 0장 / 추론 0번 / 전송 0번) → '정상'으로 치지 않고 규칙 집기로
                rec['act_invalid'] = core.ACT_STATS.get('why')
                self.log(event=f"⚠ ACT 실행 무효 — {core.ACT_STATS.get('why')} → 규칙 집기로", obj=o['name'])
                pol = None
                rec['method'] = 'rule'
                rec['variant'] = None
                openg = cc.get('grip_open', cfg['gripper_open'])
                # 전송이 거절됐을 수 있으니 '명령했던 자세'가 아니라 실제 자세를 읽어서 기준으로 (읽히는 관절만)
                rd_ = [arm.read(k) for k in range(1, 7)] if not (self.dry_run or arm.sim) else []
                if rd_ and any(v is not None for v in rd_):
                    arm.cmd = [v if v is not None else arm.cmd[i] for i, v in enumerate(rd_)]
                    rec['act_pose_read'] = [None if v is None else round(v, 1) for v in rd_]
                if not self.go_xyz(x, y, z_app, wrist, openg, 600)[0]:      # 접근 높이로 돌아가 다시 시작
                    if self.aborted():
                        return self._abort(rec, t0, openg)
                    if not cfg.get('pick_never_skip', True):
                        rec['stage'] = '이동 실패(ACT 뒤 접근 높이로)'
                        return self._finish(rec, t0)
            else:
                if not core.ACT_STATS.get('hz_ok', True):
                    self.log(event=f"⚠ ACT 실행 {core.ACT_STATS.get('real_hz')}Hz (목표 {core.ACT_STATS.get('target_hz')}Hz) — 느려서 시연과 다르게 움직일 수 있어요",
                             obj=o['name'])
                gx, gy, _ = tip_xyz()          # ACT 가 실제로 잡은 위치
                # ACT 가 마지막으로 명령한 그리퍼 각도보다 덜 닫혀 있으면 물체를 쥔 것
                grip = {'contact': True, 'cmd': arm.cmd[5], 'act': True}
        if pol is None:
            gx, gy = x, y
            sk0_ = cfg.get('stand_keep') or {}
            if (pp is None and sk0_.get('enabled', True) and sk0_.get('common_pitch', True) and not lying and not o.get('lying')
                    and o['name'] in (sk0_.get('classes') or []) and not cc.get('task2') and place == 'bin'):
                # 12-08: 선 병·컵은 쥘 때 기울기 = 놓을 때 기울기여야 선 채로 놓임. 쥐는 자리와 색종이 둘 다 같은 기울기로 갈 수 있는
                #   기울기를 미리 고름 (수직 -90° 에 가장 가까운 것). 예전: 쥐는 자리 기준으로만 정해 색종이에서 기울기가 바뀌며 눕혀짐
                sp_ = stand_pick_pitch(o, x, y, float(cc['grasp_z']))
                rec['stand_pitch'] = sp_                      # None = 공통 기울기 없음 → 놓을 때 색종이 안에서 자리를 옮겨 찾음
                if sp_ is not None:
                    pp = sp_
            zc_ = cfg.get('grasp_z_corr') or {}
            if (zc_.get('enabled', True) and not cc.get('task2') and not lying and not o.get('lying')
                    and o['name'] in (zc_.get('classes') or [])):
                # 12-07 선 야쿠르트(정방향·역방향): 왼쪽·오른쪽(|y|)으로 갈수록, 멀수록 실제로 높게 잡힘 → 그만큼 집는 높이를 낮춤
                oy_, or_ = abs(float(o.get('y', y))), math.hypot(float(o.get('x', x)), float(o.get('y', y)))
                tb_ = zcorr_dz(float(o.get('x', x)), float(o.get('y', y)), 'yakult') if o['name'] in ((cfg.get('zcorr_table') or {}).get('classes') or ['yakult']) else None
                if tb_ is not None:                     # 12-08 높이 보정표(실측)가 있으면 그것만 씀
                    dz_ = max(-3.0, min(3.0, tb_))
                else:
                    dz_ = (float(zc_.get('per_side_cm', 0.7)) * oy_ / 10.0
                           + float(zc_.get('per_r_cm', 0.0)) * max(0.0, or_ - float(zc_.get('r0_cm', 15.0))) / 10.0)
                    dz_ = min(dz_, float(zc_.get('max_cm', 2.0)))
                if abs(dz_) >= 0.05:
                    z0_ = float(cc['grasp_z'])
                    cc['grasp_z'] = round(max(float(gf) if gf is not None else 1.0, z0_ - dz_), 2)
                    rec['grasp_z_corr'] = {'dz': round(z0_ - cc['grasp_z'], 2), 'from': z0_, 'to': cc['grasp_z'], 'side': round(oy_, 1),
                                           'by': 'table' if tb_ is not None else 'side'}
            elif not cc.get('task2') and (cfg.get('zcorr_table') or {}).get('general', True):
                # 12-08 공통 높이 보정표 (선 야쿠르트 외 모든 물체): 손끝 2cm 로 잰 위치별 차이만큼 집는 높이를 옮김
                tg_ = zcorr_dz(float(o.get('x', x)), float(o.get('y', y)), 'general')
                if tg_ is not None and abs(tg_) >= 0.05:
                    z0_ = float(cc['grasp_z'])
                    cc['grasp_z'] = round(max(float(gf) if gf is not None else 1.0, z0_ - max(-3.0, min(3.0, tg_))), 2)
                    rec['grasp_z_corr'] = {'dz': round(z0_ - cc['grasp_z'], 2), 'from': z0_, 'to': cc['grasp_z'], 'by': 'general'}
            self.phase = f"{o['name']} 내려가기 (수직{', 천천히' if mode == 'gentle' else ''})"
            cg = cfg.get('contact_grasp', {})
            if cc.get('task2') and (cfg.get('task2_grasp') or {}).get('contact', False):
                # 12-07 task2: 예상 윗면(h_top) + 여유 까지는 보통 속도, 그 아래는 조금씩 → 손바닥·손끝이 닿으면 멈춰 거기서 쥠 (안 닿으면 바닥 1cm)
                tg_ = cfg.get('task2_grasp') or {}
                st_ = min(z_app - 0.5, cc['height'] + float(tg_.get('margin_cm', 3.0)))
                rec['task2']['slow_from'] = round(st_, 1)
                self.phase = f"{o['name']} 내려가기 (높이 모름 → {st_:.0f}cm 부터 닿을 때까지 조금씩)"
                ok_d, ci = self.descend_contact(x, y, z_app, cc['grasp_z'], wrist, openg, floor=gf,
                                                opts={'start_cm': st_, 'step_cm': float(tg_.get('step_cm', 0.3)), 'step_ms': int(tg_.get('step_ms', 180)),
                                                      'lift_cm': float(tg_.get('lift_cm', 0.3)), 'min_z': gf, 'not_below_base': True,
                                                      'unmeasured': 'fallback'})
                rec['contact'] = ci
                if ok_d == 'fallback':
                    ok_d = True
                if ok_d is True and ci and ci.get('z') is not None:
                    cc['grasp_z'] = ci['z']
                    rec['task2']['grip_z'] = ci['z']
                    rec['task2']['touched'] = bool(ci.get('found'))
            elif cg.get('enabled') and (o.get('category') in cg.get('categories', ['vinyl']) or cc.get('flat')):
                self.phase = f"{o['name']} 내려가기 (테이블 닿을 때까지 조금씩)"
                ok_d, ci = self.descend_contact(x, y, z_app, cc['grasp_z'], wrist, openg, floor=gf)
                rec['contact'] = ci
                if ok_d == 'fallback':
                    self.log(event=f"⚠ 접촉 높이 측정 불가 (관절 2~4 안 읽힘) → 설정 높이 {ci['z']}cm 로 집기", obj=o['name'])
                    ok_d = True
                if ok_d == 'unmeasured' and cfg.get('pick_never_skip', True):
                    # 12-08: 닿음을 못 재도 LLM·우리 물체로 추정한 높이로 집기 (멈추지 않음)
                    self.log(event=f"접촉 높이 측정 불가 → 추정 집는 높이 {cc['grasp_z']}cm 로 그대로 집기", obj=o['name'])
                    rec['contact_unmeasured'] = True
                    ok_d = self.descend(x, y, ci.get('z', z_app), cc['grasp_z'], wrist, openg, pitch=pp)
                    if ok_d is not True and not self.aborted():
                        ok_d = True
                if ok_d == 'unmeasured':
                    rec['stage'] = '접촉 높이 측정 불가'
                    rec['err'] = '관절 2~4 를 읽지 못해 닿음을 확인할 수 없음 → 쥐지 않고 올림'
                    self.line(x, y, ci.get('z', cc['grasp_z']), z_app, wrist, openg, 600, steps=2)
                    return self._finish(rec, t0)
                if ok_d is True and ci and ci.get('z') is not None:
                    cc['grasp_z'] = ci['z']             # 들어올리기는 실제로 쥔(확인된) 높이부터
            else:
                ok_d = self.descend(x, y, z_desc, cc['grasp_z'], wrist, openg, gentle=(mode == 'gentle'), obj_top=cc['height'], pitch=pp)
            rec['descent'] = getattr(self, 'last_descent', None)
            if ok_d is True and getattr(self, 'near_contact', None):
                rec['near_contact'] = dict(self.near_contact)
                self.log(event=f"내려가다 막힘 (목표 {self.near_contact['goal']}cm 근처 {self.near_contact['z']}cm) → 그 자리에서 쥠", obj=o['name'])
            if ok_d is True:
                try:                                  # 12-07 쥘 때 그리퍼 기울기 (선 병을 같은 기울기로 놓기용)
                    self._grasp_pitch = float(core.fk(arm.cmd[:4], cfg['kin'])[3])
                except Exception:
                    self._grasp_pitch = None
            bg_ = cfg.get('box_grasp') or {}
            if ok_d == 'collision' and str(plan.get('id', '')).startswith('box') and bg_.get('side_retry', False):
                # 11-30 C: 누운 상자에서 손가락이 윗면에 걸리면 올라가서 상자 폭 방향(손가락 닫는 방향)으로 +0.3 → -0.3cm 옮겨 다시 내려감
                cd_ = grip_dir_table(o, x, y)
                ux_, uy_ = math.cos(math.radians(cd_ or 0)), math.sin(math.radians(cd_ or 0))
                bx_, by_ = x, y
                tried = []
                for off in bg_.get('side_offsets', [0.3, -0.3]):
                    self.open_grip(openg)
                    self.line(x, y, cc['grasp_z'] + 2, z_app, wrist, openg, 600, steps=2, pitch=pp)
                    x2, y2 = bx_ + float(off) * ux_, by_ + float(off) * uy_
                    if not self.go_xyz(x2, y2, z_app, wrist, openg, 500, pitch=pp)[0]:
                        tried.append({'off': off, 'ok': False, 'why': '이동 실패'})
                        continue
                    ok2 = self.descend(x2, y2, z_app, cc['grasp_z'], wrist, openg, obj_top=cc['height'], pitch=pp)
                    tried.append({'off': off, 'ok': ok2 is True, 'why': ok2 if ok2 is not True else None})
                    x, y = x2, y2
                    if ok2 is True:
                        ok_d = True
                        break
                    if ok2 != 'collision':
                        ok_d = ok2
                        break
                rec['side_retry'] = tried
                self.log(event=f"상자 윗면에 걸림 → 옆으로 옮겨 다시: " + ', '.join(f"{t['off']:+.1f}cm {'✓' if t['ok'] else '✗'}" for t in tried), obj=o['name'])
            if ok_d == 'collision':
                rec['stage'] = '내려가다 충돌'
                rec['collision'] = getattr(self, 'last_collision', None)
                self.open_grip(openg)
                self.line(x, y, cc['grasp_z'] + 2, z_app, wrist, openg, 600, steps=2)
                self._variant(o, rec, False)
                rec['fail_o'] = {**{k: o.get(k) for k in ('name', 'category', 'x', 'y', 'box', 'axis_table', 'box_face', 'lying')}, 'pose': exam_pose(o)}
                return self._finish(rec, t0)
            if not ok_d:
                if self.aborted():
                    return self._abort(rec, t0, openg)
                if cfg.get('always_close', True):
                    # 12-07 무조건 닫기: 집는 높이까지 못 갔어도(경로 일부 IK 실패 등) 지금 자리에서 닫아 봄 (정지·비상만 예외)
                    rec['descend_fail_closed'] = True
                    self.log(event='집는 높이까지 다 못 내려감 → 그 자리에서 그리퍼 닫음 (무조건 닫기)', obj=o['name'])
                    ok_d = True
                else:
                    rec['stage'] = '집는 높이 도달 불가'
                    return self._finish(rec, t0)
            self.phase = f"{o['name']} 쥐기"
            gf_ = cfg.get('grip_full') or {}
            full_mode = bool(gf_.get('enabled', True))
            ga_ = None if full_mode else grip_auto_min(o, cc, lying, plan)
            if full_mode:
                # 11-30 3차 기본: 끝까지 닫기. 막히면 close_grip 이 확인 밀기 뒤 그 자리 + 조이기에서 멈춤 (최소 각도 강제 없음)
                rec['grip_full'] = {'cmd': float(gf_.get('servo', 180)), 'class_close': cc.get('grip_close')}
                cc['grip_close'] = float(gf_.get('servo', 180))
                if o['name'] in ((cfg.get('grip_auto') or {}).get('full_close_classes') or []):
                    # 12-01 4차: 말랑·얇은 물체(종이 뭉치·비닐·과자봉지)는 179°(틈 0.05cm)까지. 176°는 틈 0.21cm 라
                    #   납작하게 눌린 빈 과자봉지·비닐(두 겹 0.1~0.15cm)이 손가락 사이로 빠질 수 있음
                    cc['grip_close'] = float(gf_.get('soft_servo', 180))
                    rec['grip_full']['cmd'] = cc['grip_close']
                    cc['soft_close'] = True              # 12-07: 말랑한 물체는 '막힘 감지' 없이 끝까지 바로 닫음 (잘못된 막힘 감지로 안 닫히던 문제)
                if plan.get('id') == 'wall':
                    # 컵 벽(약 0.1cm)을 한 손가락 안·한 손가락 밖으로 꼬집음: 176°는 손가락 틈이 0.26cm 남아 헐거움 → 179°(0.05cm)
                    cc['grip_close'] = float(gf_.get('wall_servo', 180))
                    rec['grip_full']['cmd'] = cc['grip_close']
                cc.pop('grip_min', None)
                gk_ = grip_pose_key(o, plan, lying)
                tc_, ts_, tsrc_ = grip_tuned(o['name'], gk_)
                if tc_ is not None:
                    cc['grip_close'] = max(100.0, min(180.0, tc_))       # 12-01 5차 규칙 탭 '그리퍼 닫기 조절'
                    rec['grip_full']['cmd'] = cc['grip_close']
                if ts_ is not None:
                    cc['squeeze_tune'] = max(0.0, min(40.0, ts_))
                rec['grip_tune'] = {'pose': gk_, 'close': cc['grip_close'], 'squeeze': cc.get('squeeze_tune'), 'from': tsrc_}
            if ga_:
                rec['grip_auto'] = ga_
                cc['grip_min'] = ga_['servo']
                if (ga_['servo'] - cc['grip_close']) * (1 if cc['grip_close'] >= openg else -1) > 0:
                    cc['grip_close'] = ga_['servo']
            if not full_mode:
                # 12-09: '끝까지 닫기'(grip_full)가 꺼져 있어도 그리퍼 닫기 조절 표의 '물체별' 값(이름 · 이름.자세)은 적용
                #   (예전엔 끝까지 닫기 모드에서만 적용돼 요플레 168°·야쿠르트 조이기 12° 가 무시됨. '*' 공통값은 예전처럼 끝까지 닫기 모드에서만)
                gk2_ = grip_pose_key(o, plan, lying)
                tc2_, ts2_, src2_ = grip_tuned(o['name'], gk2_)
                if tc2_ is not None and src2_[0] not in (None, '*'):
                    cc['grip_close'] = max(100.0, min(180.0, tc2_))
                if ts2_ is not None and src2_[1] not in (None, '*'):
                    cc['squeeze_tune'] = max(0.0, min(40.0, ts2_))
                if src2_[0] not in (None, '*') or src2_[1] not in (None, '*'):
                    rec['grip_tune'] = {'pose': gk2_, 'close': cc['grip_close'], 'squeeze': cc.get('squeeze_tune'), 'from': src2_, 'mode': 'auto_min'}
            if cc.get('task2'):
                # 12-11: task2(다른 조) 전용 쥐는 힘 — 우리 물체용 닫기 조절표(요플레 168° 등)·처음 보는 물체 기본(150°: 손가락 틈 1.6cm 남음) 대신
                #   끝까지(close) 닫다가 막히면 그 자리 + 조이기(squeeze). 규칙 탭 'task2 쥐는 힘'
                tg2_ = cfg.get('task2_grasp') or {}
                cc['grip_close'] = float(tg2_.get('close', 178))
                cc['squeeze_tune'] = float(tg2_.get('squeeze', 12))
                cc.pop('grip_min', None)
                rec['task2_grip'] = {'close': cc['grip_close'], 'squeeze': cc['squeeze_tune']}
            if ((cfg.get('grip_stall') or {}).get('soft_plus', False)          # 12-11: A 비닐류 강화 스위치 (기본 끔)
                    and o['name'] in ((cfg.get('grip_auto') or {}).get('full_close_classes') or []) and not cc.get('task2')
                    and plan.get('id') != 'wall'):
                # 12-09 A: 말랑한 물체는 '끝까지 닫기'를 꺼도 180°(손가락 맞닿음)까지 + 말랑한 물체 처리(오래 멈춰야 막힘, 조이기 14°)
                #   (예전: 끝까지 닫기 끔이면 176°·딱딱한 물체 조이기 6° → 납작한 봉지가 손가락 사이로 빠짐)
                gk3_ = grip_pose_key(o, plan, lying)
                tc3_, _, src3_ = grip_tuned(o['name'], gk3_)
                if not (tc3_ is not None and src3_[0] not in (None, '*')):        # 물체별로 직접 정한 닫는 각도가 있으면 그걸 존중
                    cc['grip_close'] = float((cfg.get('grip_full') or {}).get('soft_servo', 180))
                cc['soft_close'] = True
                cc.pop('grip_min', None)
                rec['soft_grip'] = {'close': cc['grip_close']}
            if o.get('wid_cm'):
                cc['expect_w'] = float(o['wid_cm'])      # 12-07: 이보다 훨씬 넓은 자리에서 '막힘' = 잘못된 감지 → 계속 닫음
            cc['retry_sq'] = self._retry_sq(o['name'])
            if cc['retry_sq']:
                rec['retry_sq'] = cc['retry_sq']
            grip = self.close_grip(cc, openg, extra_squeeze=(6 if mode == 'firm' else 0) + (4 if V.get('press') else 0))
            if full_mode or (ga_ and str(ga_.get('why', '')).startswith('끝까지')):
                grip['full'] = True
            rec['grip'] = grip
            ec_ = cfg.get('empty_check_hard') or {}
            if (ec_.get('enabled', True) and not self.dry_run and not arm.sim and grip.get('direct') and not grip.get('contact')
                    and not cc.get('soft_close') and o['name'] in (ec_.get('classes') or ['yakult', 'yogurt_cup', 'carton'])
                    and plan.get('id') not in ('wall', 'box_pinch') and grip.get('at') is not None
                    and core.grip_geom(float(grip['at']))[0] < float(ec_.get('gap_cm', 0.6))):
                # 12-08 딱딱한 물체 빈손 (시간 0초): 끝까지 닫혔음 = 손가락 사이 0.6cm 미만 → 색종이로 옮기지 않고 바로 다시 관측
                rec['stage'] = '빈손(서보: 끝까지 닫힘)'
                rec['err'] = f"그리퍼 {grip['at']}° (손가락 사이 {core.grip_geom(float(grip['at']))[0]:.2f}cm) — 쥔 물체 없음"
                self.open_grip(openg)
                self.line(x, y, cc['grasp_z'], z_app, wrist, openg, 600, steps=2, pitch=pp)
                self._variant(o, rec, False)
                rec['fail_o'] = {**{k: o.get(k) for k in ('name', 'category', 'x', 'y', 'box', 'axis_table', 'box_face', 'lying')}, 'pose': exam_pose(o)}
                return self._finish(rec, t0)
            es_ = cfg.get('empty_check_soft') or {}
            if (es_.get('enabled', True) and not self.dry_run and not arm.sim and grip.get('at') is not None
                    and o['name'] in (es_.get('classes') or ['paper_ball', 'snack_wrapper'])
                    and float(grip['at']) >= float(es_.get('min_servo', 169))):
                # 12-09 말랑한 물체 빈손: 손가락끼리 맞닿을 때까지 닫힘(169° 이상, 실측 171°) → 색종이로 옮기지 않고 바로 다시 관측
                #   (오늘 기록: 종이 뭉치·과자봉지 실패는 모두 171~172°, 성공은 114~153°. 비닐봉지는 얇아서 겹쳐 빼둠)
                rec['stage'] = '빈손(서보: 손가락 맞닿음)'
                rec['err'] = f"그리퍼 {grip['at']}° — 손가락이 맞닿을 때까지 닫힘 = 쥔 물체 없음"
                self.open_grip(openg)
                self.line(x, y, cc['grasp_z'], z_app, wrist, openg, 600, steps=2, pitch=pp)
                self._variant(o, rec, False)
                rec['fail_o'] = {**{k: o.get(k) for k in ('name', 'category', 'x', 'y', 'box', 'axis_table', 'box_face', 'lying')}, 'pose': exam_pose(o)}
                return self._finish(rec, t0)
            rec['t_close'] = self.rel_t()
        if self.aborted():
            return self._abort(rec, t0, openg)

        if 't_close' not in rec:
            rec['t_close'] = self.rel_t()            # ACT 집기 끝
        self.phase = '들어올리기'
        lift_r = self.line(x, y, cc['grasp_z'], z_app, wrist, arm.cmd[5], 800, steps=3, pitch=pp)
        self.j4_off = 0.0                        # 12-11 Y: 들어 올린 뒤부터는 4번 원래대로 (옮기기·놓기에 영향 없게)
        # 들기 '명령' 시각 (확인 전). 실제로 든 게 확인돼야 t_lift 를 씀 → 채점 0.6점·집기 통계는 t_lift 기준
        rec['t_lift_cmd'] = self.rel_t()
        rec['lift_move'] = 'ok' if lift_r is True else ('collision' if lift_r == 'collision' else 'fail')
        if not self.dry_run and self.mode == 'auto' and not self.single:
            TRANSIT.evt.set()                    # 12-08: 들어 올린 뒤 ~ 다음 관측 전 (옮기기·놓기·돌아오기) 위 카메라로 계속 관측
        if lift_r is not True and self.aborted():
            return self._abort(rec, t0, openg)
        self.snap(snaps, 'lift', ('wrist',))
        if self.mock:
            if wrist_cam_on():
                mock_snap(rec['aid'], 'lift', cams['wrist'].get(), None, f"#{rec['aid']} lifted?")
        lag_ok = self.holding(cc, grip)
        _gm0 = str(cfg['grasp_verify'].get('mode', 'off')).lower()
        wv = ({'verdict': 'unknown', 'why': '확인 끔'} if _gm0 == 'off'
              else self.wrist_check(o['name']) if not (self.dry_run or arm.sim) else {'verdict': 'unknown', 'why': '시뮬'})
        rec['verify'] = {'lag_ok': lag_ok, 'wrist': wv}
        # 판단: 서보(관절 지연) + 손목 카메라, 애매하면 옮기는 길에 위 카메라로 한 번 더
        can_top = bool(cfg['grasp_verify'].get('top') and place == 'bin' and ZONES.get(o['category']) and not self.dry_run)
        v = wv['verdict']
        gmode = str(cfg['grasp_verify'].get('mode', 'lenient')).lower()
        rec['verify']['mode'] = gmode
        if gmode == 'off':
            fail = False                         # 판정 안 함: 그대로 옮김 (빈손이면 다음 관측에서 물체가 다시 보여 다시 집음)
        elif gmode == 'lenient' and lag_ok is False and v != 'empty':
            fail = False                         # 서보만 '없음' (말랑한 물체는 서보로 못 잼) → 옮기는 길에 위 카메라로 확인
        elif lag_ok is False and v in ('empty', 'unknown'):
            fail = True                          # 둘 다 '없음' (또는 카메라 정보 없음 = 예전과 같음)
        elif lag_ok is False and v == 'unsure':
            fail = not can_top                   # 애매 → 위 카메라로 확인할 수 있으면 계속
        elif lag_ok is None and v == 'empty':
            fail = not can_top                   # 서보는 모름, 카메라는 '없음' → 위 카메라로 확인할 수 있으면 확인
        else:
            fail = False                         # 서보 '없음'+카메라 '있음'(말랑한 물체) / 서보 '있음' / 서보 모름+카메라 '있음'·모름
        if lag_ok is None:
            rec['verify']['lag_unknown'] = True
        doubt = ((lag_ok is not True) or v in ('empty', 'unsure')) and gmode != 'off'   # off: 위 카메라 확인도 안 함
        rec['verify']['doubt'] = doubt
        if fail:
            rec['stage'] = '집기 실패(빈손)'
            self.open_grip(openg)
            self._learn(o, cc, x0, y0, gx, gy, False)
            self._variant(o, rec, False)
            rec['fail_o'] = {**{k: o.get(k) for k in ('name', 'category', 'x', 'y', 'box', 'axis_table', 'box_face', 'lying')}, 'pose': exam_pose(o)}
            return self._finish(rec, t0)
        if (lag_ok is True and v != 'empty') or v == 'holding':
            rec['t_lift'] = rec['t_lift_cmd']           # 든 것이 확인됨 (서보 또는 손목 카메라)
            rec['lift_by'] = '서보' if lag_ok is True else '손목 카메라'

        if place == 'bin':
            # 다른 물체 위를 낮게 지나가지 않도록 먼저 수직으로 올리고 이동
            zc = core.reach_z(cx, cy, max(cfg.get('carry_height_cm', 15.0), z_app), z_app, cfg['kin'], cfg['limits'])
            if zc and zc > z_app:
                self.line(x, y, z_app, zc, wrist, arm.cmd[5], 600, steps=3)
            zc = zc or z_app
            gv = cfg['grasp_verify']
            z_ = ZONES.get(o['category'])
            if gv.get('top') and z_ and not self.dry_run and (doubt or gv.get('top_always', False)):
                # 옮기는 길 중간(구역 쪽)으로 먼저 → 팔이 원래 자리를 가리지 않을 때 위 카메라로 확인
                f_ = gv.get('mid_frac', 0.45)
                mx, my = x + (z_['x'] - x) * f_, y + (z_['y'] - y) * f_
                self.phase = '위 카메라로 집었는지 확인'
                if self.go_xyz(mx, my, zc, wrist_neutral(), arm.cmd[5], 700)[0]:
                    tc = self.top_origin_check(o)
                    rec['verify']['top'] = tc
                    if tc.get('still_there') is False and 't_lift' not in rec:
                        rec['t_lift'] = rec['t_lift_cmd']       # 정상 화면에서 원래 자리가 비어 있음 = 들었음
                        rec['lift_by'] = '위 카메라'
                    elif tc.get('still_there') is None:
                        rec['verify']['top_unknown'] = True     # 확인 불가 → 들기 미확인 그대로 (학습 보류, 위 카메라 최종 확인으로)
                        self.log(event=f"⚠ {tc.get('why', '위 카메라 화면 없음')} — 들었는지 확인 못 함 (들기 미확인으로 진행)", obj=o['name'])
                    if tc.get('still_there'):
                        rec['stage'] = '못 집음(위 카메라 확인)'
                        self.open_grip(openg)
                        self._learn(o, cc, x0, y0, gx, gy, False)
                        self._variant(o, rec, False)
                        rec['fail_o'] = {**{k: o.get(k) for k in ('name', 'category', 'x', 'y', 'box', 'axis_table', 'box_face', 'lying')}, 'pose': exam_pose(o)}
                        return self._finish(rec, t0)
            self.phase = f"{CAT_KO[o['category']]} 색종이로 이동"
            if (not up_ and plan.get('id') == 'tilt' and pp is not None
                    and (cfg.get('tilt_grasp') or {}).get('keep_pitch', True)):
                # 12-01: 비스듬히 쥔 선 야쿠르트·요플레는 쥘 때와 같은 기울기로 놓음. 손에 쥔 병은 그리퍼와 같이 기울어서
                #        예전처럼 색종이 위에서 기울기가 바뀌면(예: −55° → −80°) 병이 25° 기운 채 내려가 넘어짐 → 선 채로 놓기
                up_ = {'pitch': float(pp), 'z': 0.0, 'keep_tilt': True}
                rec['keep_pitch'] = round(float(pp), 1)
            if rec.get('grasp_z_corr'):
                cc['grasp_z'] = rec['grasp_z_corr']['from']   # 손 안의 병 위치는 원래 집는 높이 기준 → 놓는 높이는 보정 전 값으로
            sk_ = cfg.get('stand_keep') or {}
            if (not up_ and sk_.get('enabled', True) and not lying and not o.get('lying') and o['name'] in (sk_.get('classes') or [])
                    and getattr(self, '_grasp_pitch', None) is not None and not rec.get('task2')):
                # 12-07: 선 채로 쥔 병·컵(수직으로 쥔 경우도)은 쥘 때와 같은 기울기로 살포시 놓기 → 선 채로 전달
                #   (예전엔 비스듬히 쥔 경우만. 수직으로 쥐어도 색종이 위에서 기울기가 바뀌면 병이 기운 채 내려가 넘어짐)
                up_ = {'pitch': float(self._grasp_pitch), 'z': 0.0, 'keep_tilt': True}
                rec['keep_pitch'] = round(float(self._grasp_pitch), 1)
                rec['stand_keep'] = True
            if up_:
                self._upright = up_                       # drop_at_zone 이 그리퍼를 세운 기울기로 내려가 놓음
            if cfg['carry_pose'] and cfg['carry_pose'] in poses():
                self.go_pose(cfg['carry_pose'], 800)
            self.last_slot = None
            self.last_drop_xy = None
            dz = self.drop_at_zone(o['category'], cc, zc, arm.cmd[5])
            rec['drop_move'] = {k: v for k, v in dz.items() if k in ('code', 'step', 'retried', 'unconfirmed', 'gentle')}
            if self.last_slot:
                rec['drop_slot'] = self.last_slot
            if getattr(self, 'last_arrive_err', None) is not None:
                rec['drop_move']['arrive_err'] = self.last_arrive_err
            # 도착 확인: 각도 → (모르면) 다시 읽기 → 손목 색종이 색 → 그래도 모르면 한 번 더 이동
            arrived, by = (self.confirm_arrival(dz['code'], o['category']) if dz['code'] in ('ok', 'unknown') else (False, dz['code']))
            if not rule('arrive_check') and dz['code'] in ('ok', 'unknown'):
                arrived, by = True, '명령 위치 (도착 확인 끔)'
            if not arrived and dz['code'] == 'unknown':
                self.phase = '도착 확인 안 됨 → 한 번 더 이동'
                zz = ZONES.get(o['category'])
                if zz:
                    self.go_xyz(zz['x'], zz['y'], zc, wrist_neutral(), arm.cmd[5], 600)
                dz2 = self.drop_at_zone(o['category'], cc, zc, arm.cmd[5])
                rec['drop_move']['retry'] = dz2.get('code')
                if dz2['code'] in ('ok', 'unknown'):
                    dz = dz2
                    arrived, by = self.confirm_arrival(dz2['code'], o['category'])
                elif dz2['code'] == 'aborted' or self.aborted():
                    dz = dict(dz2, code='aborted')       # 재이동 중 정지·건너뜀 → '도착 미확인 놓기'로 열지 않음
            rec['drop_move']['arrived'] = arrived
            rec['drop_move']['confirmed_by'] = by if arrived else None
            if getattr(self, 'last_color', None) is not None:
                rec['drop_move']['color'] = self.last_color
                self.last_color = None
            unconfirmed_release = (not arrived) and dz['code'] == 'unknown'
            how = dz['where'] if (arrived or unconfirmed_release) else None
            if dz['code'] == 'aborted':
                # 정지·건너뜀: 아무 데서나 놓지 않음 (그리퍼 닫은 채로 멈춤)
                rec['stage'] = '정지(옮기는 중)' if self.stop_evt.is_set() else '건너뜀(옮기는 중)'
                return self._finish(rec, t0)
            if how is None and dz['code'] in ('collision', 'blocked') and ZONES.get(o['category']):
                zz = ZONES[o['category']]                # 걸린 곳에서 일단 위로 빠져나옴
                self.go_xyz_checked(zz['x'], zz['y'], dz.get('za') or zc, wrist_neutral(), arm.cmd[5], 600)
            if how is None and cfg.get('pick_never_skip', True) and ZONES.get(o['category']) and dz['code'] != 'no_zone':
                # 12-08: 도착 확인 실패여도 제자리로 되돌아가지 않고 색종이 위에서 그대로 놓음 → 성공 여부는 초기 자세에서 위 카메라로 확인
                how = f"{dz.get('where') or '구역'} (도착 확인 없이 놓음)"
                rec['drop_forced'] = dz['code']
            if how is None:
                pn = cfg['drop_pose'].get(o['category'])
                if pn in poses():
                    ok_p = self.go_pose(pn)
                    cp = self.arrive_check(poses()[pn]) if ok_p else ('aborted' if self.aborted() else 'blocked')
                    arr_p, by_p = self.confirm_arrival(cp, o['category']) if cp in ('ok', 'unknown') else (False, cp)
                    rec['drop_move']['fallback'] = {'pose': pn, 'code': cp, 'arrived': arr_p, 'by': by_p if arr_p else None}
                    if arr_p or cp == 'unknown':
                        how = f'저장 자세 {pn}'
                        unconfirmed_release = not arr_p
                if how is None:
                    # 구역에 도착했다고 확인 못 함 → 엉뚱한 곳에 놓지 않고 원래 자리에 내려놓음 (다음 관측에서 다시 시도)
                    rec['stage'] = '놓기 실패(이동)'
                    rec['err'] = (f"{CAT_KO[o['category']]} 구역으로 이동 결과 '{dz['code']}'"
                                  + ((' · 이번 판에서 이 색종이를 아직 못 봄 (지난 위치는 안 씀)' if dz.get('stale') else
                                      ' · 구역이 안 보이고 drop 자세도 없음') if dz['code'] == 'no_zone' else '') + ' → 제자리에 내려놓음')
                    c_back = self.go_xyz_checked(x, y, zc, wrist, arm.cmd[5], 900)
                    c_down = self.line_checked(x, y, zc, cc['grasp_z'] + 0.5, wrist, arm.cmd[5], 1200) if c_back in ('ok', 'unknown') else c_back
                    rec['return_move'] = {'up': c_back, 'down': c_down}
                    if c_down == 'aborted' or self.aborted():
                        rec['stage'] = '정지(옮기는 중)'
                        return self._finish(rec, t0)
                    if self.open_grip(openg):
                        time.sleep(0.4)
                    self.line(x, y, cc['grasp_z'] + 0.5, zc, wrist, openg, 700, steps=2)
                    rec['fail_o'] = {**{k: o.get(k) for k in ('name', 'category', 'x', 'y', 'box', 'axis_table', 'box_face', 'lying')}, 'pose': exam_pose(o)}
                    return self._finish(rec, t0)
            rec['drop'] = how
            # 놓기 직전 확인: 옮기는 중에 떨어뜨렸나 (서보가 '없음'이어도 손목 카메라가 '쥐고 있음'이면 계속)
            h_ = self.holding(cc, grip) if rule('carry_drop_check') else True
            wv2 = self.wrist_check()['verdict'] if (h_ is not True and not (self.dry_run or arm.sim)) else None
            # 11-30: 끝까지 닫게 정한 물체(종이공·비닐·과자봉지 = grip_auto 'full')는 눌리면 서보가 끝까지 가서 '빈손'처럼 보임
            #   → 서보만으로 떨어뜨림 판정 안 함 (집은 직후 판정의 lenient 와 같은 규칙). 손목 카메라가 '없음'일 때만 떨어뜨림
            soft_ = (str((rec.get('grip_auto') or {}).get('why', '')).startswith('끝까지')
                     or o['name'] in ((cfg.get('grip_auto') or {}).get('full_close_classes') or [])
                     or rec.get('plan') == 'wall')     # 컵 벽 잡기: 얇은 벽(약 0.1cm)이라 끝까지 닫혀도 쥐고 있음 → 서보로 판정 못 함
            if soft_ and h_ is False and wv2 != 'empty':
                rec['carry_soft_skip'] = True
                h_ = None
            if (h_ is False and wv2 != 'holding') or (h_ is None and wv2 == 'empty'):
                rec['stage'] = '옮기다 떨어뜨림'
                self.open_grip(openg)
                self._variant(o, rec, False)
                rec['fail_o'] = {**{k: o.get(k) for k in ('name', 'category', 'x', 'y', 'box', 'axis_table', 'box_face', 'lying')}, 'pose': exam_pose(o)}
                return self._finish(rec, t0)
        elif place == 'point':
            # 12-08 놓고 보기 보정: 정해진 자리(target)에 그대로 내려놓음 (보정표가 켜져 있으면 보정된 명령으로)
            tx_, ty_ = (hint or {}).get('target') or (x, y)
            self.phase = f"보정 자리 ({tx_:g}, {ty_:g}) 에 놓기"
            self.go_xyz(tx_, ty_, z_app, wrist, arm.cmd[5], 900)
            self.line(tx_, ty_, z_app, cc['grasp_z'] + 0.3, wrist, arm.cmd[5], 1300, collide=False)
            x, y = tx_, ty_
            rec['target'] = [tx_, ty_]
        elif place == 'back':
            self.phase = '제자리에 내려놓기'
            self.line(x, y, z_app, cc['grasp_z'] + 0.5, wrist, arm.cmd[5], 1200)
        else:  # hold: 들고 2초 보여주기
            self.phase = '들고 있기'
            time.sleep(2.0)
            self.line(x, y, z_app, cc['grasp_z'] + 0.5, wrist, arm.cmd[5], 1200)
        if self.aborted():                          # 놓기 직전 정지·건너뜀 → 열지 않음
            rec['stage'] = '정지(놓기 직전)' if self.stop_evt.is_set() else '건너뜀(놓기 직전)'
            return self._finish(rec, t0)
        rec['t_open_cmd'] = self.rel_t()            # 채점 기준 사건: 그리퍼 열기 명령을 보낸 시각
        if place == 'bin':
            self.phase = f"{CAT_KO.get(o['category'], '')} 색종이에 놓기"
        gentle_ = getattr(self, '_gentle', None) if place == 'bin' else None
        if not self.dry_run:
            open_ms_ = int((cfg.get('release') or {}).get('open_ms', 500))
            if gentle_:
                open_ms_ = int((cfg.get('gentle_place') or {}).get('open_ms', 900))    # 12-01 4차: 선 병은 천천히 벌림 (확 벌어지며 병을 툭 치지 않게)
            if not self.open_grip(openg, open_ms_):
                # 열기 명령이 거절됨(모터 꺼짐·정지) → '놓음'·성공으로 기록하지 않음
                rec['stage'] = '놓기 명령 거절'
                rec['err'] = '그리퍼 열기 명령이 거절됨 (모터 정지?)'
                rec.pop('t_open_cmd', None)
                return self._finish(rec, t0)
            time.sleep(0.6)
        rec['t_release'] = rec['t_open_cmd']        # 놓은 시각 = 열기 명령 시각 (360초 판정에 씀)
        rec['t_release_done'] = self.rel_t()        # 열고 기다린 뒤 (참고용)
        rec['released'] = True
        if place == 'bin' and rec.get('drop_slot') and str(rec.get('drop', '')).startswith('구역'):
            self.placed.setdefault(o['category'], []).append((rec['drop_slot']['x'], rec['drop_slot']['y']))
        if place != 'bin':
            self.line(x, y, cc['grasp_z'] + 0.5, z_app, wrist, openg, 800, steps=3)
        elif not self.dry_run:
            if gentle_:
                time.sleep(0.3)
            self.release_lift(openg, pitch=(gentle_ or {}).get('pitch'))
        self._upright = None
        self._gentle = None
        if place == 'bin' and unconfirmed_release and not cfg.get('pick_never_skip', True):
            # 도착을 끝까지 확인 못 하고 놓음 → 완료·성공으로 치지 않음 (다음 관측의 위 카메라 확인 또는 판독으로 결정)
            rec['ok'] = False
            rec['stage'] = '놓기 미확인'
            rec['x'], rec['y'] = round(x, 1), round(y, 1)
            self.log(event=f"⚠ {o['name']}: 구역 도착을 확인 못 하고 놓음 → 성공으로 안 침 (다음 관측에서 확인)", obj=o['name'])
            return self._finish(rec, t0)
        # 증거 3단계를 따로 기록: 집기 확인(서보·손목·위 카메라) / 놓기 명령 / 최종 구역 확인(다음 관측)
        # 예전엔 들기가 확인 안 돼도 '놓기 완료'로 t_lift 를 채우고 집기 방식·위치 학습에 성공 기록 → 빈손 운반이 성공 데이터로 들어감
        lift_ok = rec.get('t_lift') is not None
        rec['evidence'] = {'grasp': rec.get('lift_by') if lift_ok else None, 'release_cmd': rec.get('t_open_cmd'),
                           'zone': None}
        if lift_ok:
            self._variant(o, rec, True)             # 끝까지 성공한 집기 방식만 성공으로 집계
            self._learn(o, cc, x0, y0, gx, gy, True)
        elif not self.dry_run:
            rec['lift_unconfirmed'] = True
            # 위 카메라가 구역에서 확인하면 그때 학습 (verify_place → apply_pending_learn)
            self.pending_learn[rec['aid']] = (dict(o), dict(rec), dict(cc), (x0, y0, gx, gy))
        rec['ok'] = True
        rec['stage'] = '완료'
        rec['x'], rec['y'] = round(x, 1), round(y, 1)
        if place == 'bin' and cams['top'].sim and cams['top'].sim_scene and not self.dry_run:
            sc = cams['top'].sim_scene
            sc.remove(min(sc, key=lambda s: (s['u'] - o['u']) ** 2 + (s['v'] - o['v']) ** 2))
        return self._finish(rec, t0)

    # ---- 실패 원인 판정 (관측 자세에서 다시 본 화면으로)
    def classify_fail(self, rec, objs):
        fo = rec.get('fail_o') or {}
        if not fo or 'x' not in fo:
            return None
        x0, y0 = fo['x'], fo['y']
        cands = [p for p in objs if not p.get('is_zone') and 'x' in p and not p.get('in_zone')]
        same = sorted([p for p in cands if p['name'] == fo['name'] or p['category'] == fo['category']],
                      key=lambda p: math.hypot(p['x'] - x0, p['y'] - y0))

        def aspect(bx):
            if not bx or len(bx) < 4:
                return 1.0
            w, h = max(1, bx[2] - bx[0]), max(1, bx[3] - bx[1])
            return max(w, h) / min(w, h)
        tgt, mode = None, None
        dist = math.hypot(same[0]['x'] - x0, same[0]['y'] - y0) if same else None
        if rec['stage'] == '옮기다 떨어뜨림':
            cause = '옮기다 떨어뜨림 (쥐는 힘 부족)'
            tgt, mode = (same[0] if same else None), 'firm'
        elif same and dist < 10.0 and not (1 / 1.5 <= aspect(same[0].get('box')) / aspect(fo.get('box')) <= 1.5):
            cause, tgt, mode = '넘어짐 (자세가 바뀜)', same[0], 'gentle'      # 박스 모양이 크게 바뀜 → 누움/일어섬
        elif same and dist < 2.0:
            cause, tgt, mode = '집는 점 빗나감 (물체는 제자리)', same[0], 'realign'
        elif same and dist < 10.0:
            cause, tgt, mode = f'건드려서 밀림 ({dist:.1f}cm 이동)', same[0], 'gentle'
        else:
            cause = '물체가 사라짐 (떨어졌거나 가려짐)'
        rec['cause'] = cause
        if 'j4_dz' in rec:
            # 12-11 Z: 실패 뒤 물체가 로봇 기준 앞뒤로 얼마나 움직였나 (+ 멀어짐 = 짧았음, − 끌려옴 = 길었음)
            dr_ = (math.hypot(same[0]['x'], same[0]['y']) - math.hypot(x0, y0)) if (same and dist is not None and dist < 10.0) else None
            jp_ = dict((getattr(self, '_j4_hist', {}) or {}).get(rec.get('tid')) or {
                'deg': float(rec.get('j4_applied') or 0.0), 'dz': float(rec.get('j4_dz') or 0.0)})
            jp_.update(dr=None if dr_ is None else round(dr_, 2), cause=cause)
            rec['j4_evidence'] = jp_
            if rec.get('tid') is not None:
                self._j4_hist = getattr(self, '_j4_hist', {}) or {}
                self._j4_hist[rec['tid']] = jp_
        chg = []
        if same:
            n_ = same[0]
            if fo.get('pose') and exam_pose(n_) != fo.get('pose'):
                chg.append(f"자세 {fo.get('pose')} → {exam_pose(n_)}")
            if fo.get('axis_table') is not None and n_.get('axis_table') is not None:
                da_ = abs(((float(n_['axis_table']) - float(fo['axis_table'])) + 90) % 180 - 90)
                if da_ >= 5:
                    chg.append(f'방향 {da_:.0f}° 돌아감')
        rec['changed'] = chg
        self.log(event=f'원인: {cause}' + (f" · {', '.join(chg)}" if chg else '') + ' → 새로 본 위치·자세·방향으로 다시', obj=fo['name'], x0=x0, y0=y0,
                 moved=None if dist is None else round(dist, 1), cause=cause)
        snaps = rec.pop('snaps', {})
        self.snap(snaps, 'after', ('top',))
        rec['failure_dir'] = self.save_failure(rec, snaps, objs)
        if tgt is None:
            return None
        return {'x': tgt['x'], 'y': tgt['y'], 'name': tgt['name'], 'mode': mode, 'cause': cause,
                **({'j4_prev': rec['j4_evidence']} if rec.get('j4_evidence') else {})}

    def zone_color_check(self, cat):
        """손목 카메라로 아래 색종이 색 확인 (각도를 못 읽을 때 도착 확인용). 쥔 물체가 가리는 손가락 사이(roi)는 빼고 셈"""
        if self.dry_run or arm.sim:
            return {'ok': True, 'sim': True}
        if not wrist_cam_on():
            return {'ok': False, 'why': '보조 카메라만 사용 (손목 색 확인 안 함)', 'off': True}
        f = cams['wrist'].get()
        if f is None:
            return {'ok': False, 'why': '손목 화면 없음'}
        hsv = cv2.cvtColor(cv2.resize(f, (160, 120)), cv2.COLOR_BGR2HSV)
        mask_ok = np.ones(hsv.shape[:2], bool)
        x1, y1, x2, y2 = cfg['grasp_verify'].get('roi', [0.3, 0.45, 0.7, 1.0])
        mask_ok[int(y1 * 120):int(y2 * 120), int(x1 * 160):int(x2 * 160)] = False
        zh = cfg.get('zone_hsv', {})
        s_min, v_min = zh.get('s_min', 80), zh.get('v_min', 50)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        sat = (s >= s_min) & (v >= v_min) & mask_ok
        tot = max(1, int(mask_ok.sum()))
        frac = {}
        # 색 범위는 색종이 색(red/green/blue_zone) 기준 → 설정 zones 로 분류 이름에 연결 (구역 매핑을 바꿔도 따라감)
        hue_by_zone = zh.get('hue_zone', {'red_zone': [[0, 10], [170, 180]], 'green_zone': [[40, 85]], 'blue_zone': [[95, 130]]})
        hue = {c: hue_by_zone[zn] for zn, c in cfg.get('zones', {}).items() if zn in hue_by_zone}
        hue.update(zh.get('hue', {}))      # 예전 방식(분류 이름 키)으로 직접 적은 값이 있으면 그걸 우선
        if cat not in hue:
            return {'ok': False, 'why': f'{cat} 구역 색 범위 없음'}
        for k, ranges in hue.items():
            m = np.zeros_like(sat)
            for lo, hi in ranges:
                m |= (h >= lo) & (h <= hi)
            frac[k] = round(float((m & sat).sum()) / tot, 3)
        need = zh.get('min_frac', 0.12)
        best = max(frac, key=frac.get)
        return {'ok': best == cat and frac[cat] >= need, 'frac': frac, 'dominant': best}

    def confirm_arrival(self, code, cat):
        """놓기 직전 도착 확인: 각도 OK → 확인 / 각도 모름 → 한 번 더 읽기 → 손목으로 색종이 색. 반환 (확인됨?, 방법)"""
        if code == 'ok':
            return True, '각도'
        if code != 'unknown':
            return False, code
        c2 = self.arrive_check()
        if c2 == 'ok':
            return True, '각도(다시 읽음)'
        if c2 == 'blocked':
            return False, 'blocked'
        zc_ = self.zone_color_check(cat) if cat else {'ok': False, 'why': '구역 없음'}
        self.last_color = zc_
        if zc_.get('ok'):
            return True, '손목 색종이 색'
        return False, 'unknown'

    def drop_spot(self, cat, z, cc):
        """같은 구역에 두 번째·세 번째 물체: 이번 실행에서 놓은 자리와 지금 구역 안에 보이는 물체를 피해 놓을 자리 고르기.
        후보 = 중심 → 접선(좌우) → 반지름(앞뒤) → 대각선 (간격 zone_slot_cm), 색종이 안쪽(가장자리 1.5cm 안)만"""
        zx, zy = z['x'], z['y']
        if cfg.get('exam_zone_cleared', True) and self.mode == 'auto':
            return zx, zy, {'slot': 0, 'occupied': 0, 'cleared': True}     # 12-01 5차: 놓은 물체는 사람이 치움 → 늘 가운데
        occ = list(self.placed.get(cat, []))
        with vision.lock:
            occ += [(o['x'], o['y']) for o in vision.objects if o.get('in_zone') == cat and 'x' in o]
        if not occ:
            return zx, zy, {'slot': 0, 'occupied': 0}
        s = cfg.get('zone_slot_cm', 3.5)
        half = min([v for v in (z.get('len_cm'), z.get('wid_cm')) if v] or [10.0]) / 2 - 1.5
        r = math.hypot(zx, zy) or 1.0
        ur = (zx / r, zy / r)                    # 반지름 방향 (로봇에서 멀어지는 쪽)
        ut = (-ur[1], ur[0])                     # 접선 방향 (같은 거리 → 팔이 닿기 쉬움)
        offs = [(0, 0), (0, s), (0, -s), (-s, 0), (s, 0), (-s, s), (-s, -s), (s, s), (s, -s), (0, 2 * s), (0, -2 * s)]
        clear = cfg.get('zone_slot_clear_cm', 4.0)
        best = None
        for k, (dr, dt) in enumerate(offs):
            if max(abs(dr), abs(dt)) > max(0.0, half) and k:
                continue
            x, y = zx + dr * ur[0] + dt * ut[0], zy + dr * ur[1] + dt * ut[1]
            cx, cy = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
            if core.reach_z(cx, cy, max(cfg.get('drop_height_cm', 2.0) + cc.get('grasp_z', 1.5), float(cfg.get('drop_min_tip_cm', 2.0))) + 4, 2.0, cfg['kin'], cfg['limits']) is None:
                continue
            dmin = min(math.hypot(x - ox, y - oy) for ox, oy in occ)
            if dmin >= clear:
                return x, y, {'slot': k, 'occupied': len(occ), 'clear': round(dmin, 1)}
            if best is None or dmin > best[2]:
                best = (x, y, dmin, k)
        if best:
            return best[0], best[1], {'slot': best[3], 'occupied': len(occ), 'clear': round(best[2], 1), 'crowded': True}
        return zx, zy, {'slot': 0, 'occupied': len(occ), 'crowded': True}

    def drop_at_zone(self, cat, cc, z_carry, grip):
        """인식한 색종이 구역 위로 이동 → 수직으로 내려감. 결과 코드와 함께 반환 (놓기는 호출한 쪽에서 도착 확인 후)
        {'code': 'ok'|'no_zone'|'unreachable'|'aborted'|'collision'|'blocked'|'unknown', 'where': ...}"""
        if cfg.get('drop_mode', 'zone') != 'zone':
            return {'code': 'no_zone', 'where': None}
        zt = zone_taught(cat)
        z = zt or ZONES.get(cat)
        if not z:
            return {'code': 'no_zone', 'where': None}
        if not zt and not self.dry_run and rule('zone_fresh') and (z.get('ts') or 0) < getattr(self, 't_start', 0) - float(cfg.get('zone_fresh_s', 10)):
            # 이번 판(시작 직전 zone_fresh_s 초 포함)에 한 번도 안 본 색종이 위치(디스크에 남은 지난 위치)는 쓰지 않음 — 색종이를 옮겼을 수 있음
            # (시작하면 화면 검출 루프가 쉬므로, 시작 직전에 본 위치는 인정 — [집기 시험] 은 시작 뒤 새 관측 없이 바로 집음)
            return {'code': 'no_zone', 'where': None, 'stale': True}
        zx, zy, slot = self.drop_spot(cat, z, cc)
        raw = bool(zt)            # 팔로 가르친 위치는 팔 자신의 좌표 → 보정표를 또 빼지 않음 (12-08: 옆 자리(slot)도 — 이중 보정 방지)
        self.last_slot = {'x': round(zx, 1), 'y': round(zy, 1), **slot, **({'taught': True} if zt else {})}
        zd = cfg.get('drop_height_cm', 2.0) + cc.get('grasp_z', 1.5)      # 물체 바닥이 종이 위 drop_height 에 오도록
        zd = max(zd, float(cfg.get('drop_min_tip_cm', 2.0)))               # 그리퍼 끝은 이 높이 아래로 안 내려감
        if getattr(self, '_upright', None):                                # 누운 병 세워 놓기: 손끝 높이 = 매달린 길이 + 여유
            zd = max(zd, self._upright['z'])
        cx, cy = (core.ikcorr_apply(zx, zy)[:2] if (cfg.get('ik_correction') and not raw) else (zx, zy))
        za = core.reach_z(cx, cy, max(z_carry, zd + 4), zd, cfg['kin'], cfg['limits'])
        zl = core.reach_z(cx, cy, zd, max(1.0, cc.get('grasp_z', 1.5), float(cfg.get('drop_min_tip_cm', 2.0))), cfg['kin'], cfg['limits'])
        if za is None or zl is None:
            return {'code': 'unreachable', 'where': f"구역 ({zx:.0f}, {zy:.0f})"}
        yaw = math.degrees(math.atan2(zy, zx))
        wr = core.wrist_angle(yaw, None, cfg['kin'], True)
        if getattr(self, '_upright', None):
            wr = self._upright.get('wrist', wr)
        where = f"구역 ({zx:.0f}, {zy:.0f})" + (' · 가르친 위치' if zt else '')
        self.last_drop_xy = (zx, zy, raw)
        c1 = self.go_xyz_checked(zx, zy, za, wr, grip, raw=raw)
        if c1 not in ('ok', 'unknown'):
            if c1 == 'blocked' and not rule('arrive_check'):
                c1 = 'ok'                        # 도착 확인 끔: 명령은 받아들여졌으니 계속 (각도 차이는 기록만)
            else:
                return {'code': c1, 'where': where, 'step': '구역 위로'}
        if getattr(self, '_upright', None):
            # 12-01 4차 '살포시 놓기' (선 채로 놓는 병·컵, 세워 놓기): 예전엔 구역 위에서 놓는 높이까지 관절 한 번에 이동(0.9초)
            #   → 경로가 곡선이라 휙 내려가며 병이 흔들려 넘어짐. 이제 같은 기울기로 수직 직선을 따라 천천히 내려가고,
            #   바닥이 종이 위 gentle.start_cm(2cm)부터는 더 천천히(gentle.final_ms) 바닥 gentle.clear_cm(0.4cm) 위까지
            gp_ = cfg.get('gentle_place') or {}
            pg_ = self._upright['pitch']
            zg_ = float(cc.get('grasp_z', 1.5))
            if self._upright.get('keep_tilt') and gp_.get('enabled', True):
                zl = max(zg_ + float(gp_.get('clear_cm', 0.4)), float(cfg.get('drop_min_tip_cm', 2.0)), zl - 10.0)
                if core.ik(cx, cy, zl, cfg['kin'], pg_, cfg['limits']) is None:
                    # 12-08: 색종이 가운데서 쥔 기울기가 안 되면 색종이 안(±2cm)에서 되는 자리를 찾음 (기울기가 바뀌면 병이 눕혀짐)
                    for dr_, dt_ in ((-1, 0), (1, 0), (-2, 0), (2, 0), (0, -1.5), (0, 1.5), (-1, -1.5), (-1, 1.5), (1, -1.5), (1, 1.5)):
                        r0_ = math.hypot(cx, cy) or 1.0
                        ux_, uy_ = cx / r0_, cy / r0_
                        nx_, ny_ = cx + ux_ * dr_ - uy_ * dt_, cy + uy_ * dr_ + ux_ * dt_
                        if (core.ik(nx_, ny_, zl, cfg['kin'], pg_, cfg['limits']) is not None
                                and core.ik(nx_, ny_, zl + 2.0, cfg['kin'], pg_, cfg['limits']) is not None):
                            zx, zy = zx + (nx_ - cx), zy + (ny_ - cy)
                            cx, cy = nx_, ny_
                            where = where + f' · 기울기 맞춰 {dr_:+.0f}/{dt_:+.1f}cm 옮김'
                            break
            z_slow = zl + float(gp_.get('start_cm', 2.0))
            st_ = 'ok'
            if za > z_slow + 0.2:
                r1 = self.line(zx, zy, za, z_slow, wr, grip, max(900, int(gp_.get('ms_per_cm', 120) * (za - z_slow))),
                               steps=max(3, int((za - z_slow) / 1.5)), pitch=pg_, raw=raw, collide=rule('drop_collision'))
                st_ = 'ok' if r1 is True else ('collision' if r1 == 'collision' else 'unreachable')
            if st_ == 'ok':
                r2 = self.line(zx, zy, z_slow, zl, wr, grip, int(gp_.get('final_ms', 1500)), steps=4, pitch=pg_, raw=raw, collide=False)
                st_ = 'ok' if r2 is True else ('collision' if r2 == 'collision' else 'unreachable')
            self._gentle = {'pitch': pg_, 'z': zl}
            return {'code': st_, 'where': where + ' · 살포시 놓기', 'z': zl, 'za': za, 'step': '내려가기', 'gentle': True}
        c2 = self.line_checked(zx, zy, za, zl, wr, grip, 900, steps=4, collide=rule('drop_collision'), raw=raw)   # 구역 위에서 수직으로 내려가 놓기
        if c2 == 'blocked' and not rule('arrive_check'):
            c2 = 'ok'
        if c2 == 'collision':                    # 이미 놓인 물체 등에 걸림 → 조금 높은 곳에서 놓기 한 번 더
            zl2 = core.reach_z(cx, cy, zl + 2.5, zl, cfg['kin'], cfg['limits'])
            if zl2 is not None:
                c2 = self.line_checked(zx, zy, za, zl2, wr, grip, 700, steps=3)
                if c2 in ('ok', 'unknown'):
                    return {'code': c2, 'where': where + ' (높게)', 'z': zl2, 'retried': True}
        return {'code': c2, 'where': where, 'z': zl, 'za': za, 'step': '내려가기', 'unconfirmed': c1 == 'unknown' or c2 == 'unknown'}

    def upright_pick(self, o, rec, cc, pl, t0):
        """누운 병 → 공중에서 세워 색종이에 똑바로 내려놓기 (계획 = core.upright2_plan, 좌표는 팔 좌표(보정표 적용 뒤) → raw 이동)"""
        openg = cc.get('grip_open', cfg['gripper_open'])
        k, lim = cfg['kin'], cfg['limits']
        rec['plan'] = 'upright'
        rec['upright'] = {kk: v for kk, v in pl.items() if kk != 'score'}
        app_h = float(cfg['approach_height'])
        cc = dict(cc, grip_min=core.grip_servo_for_width(max(0.2, float(cc.get('diameter_cm', 3.8)) - 1.0)))
        gf_ = cfg.get('grip_full') or {}
        if gf_.get('enabled', True):
            # 12-01: 세워 놓기도 다른 집기와 같은 규칙 — 끝까지(176°) 닫다가 병에 막히면(확인 밀기 뒤) 그 자리 + 조이기에서 멈춤
            cc['grip_close'] = float(gf_.get('servo', 180))
            rec['grip_full'] = {'cmd': cc['grip_close']}
            tc_, ts_, tsrc_ = grip_tuned(o['name'], 'upright')
            if tc_ is not None:
                cc['grip_close'] = max(100.0, min(180.0, tc_))
                rec['grip_full']['cmd'] = cc['grip_close']
            if ts_ is not None:
                cc['squeeze_tune'] = max(0.0, min(40.0, ts_))

        def grasp_at(gx, gy, zg, pg, sg):
            self.phase = f"{o['name']} 비스듬히 쥐기 ({pg:.0f}°)"
            za = zg + app_h
            if not self.go_xyz(gx, gy, za, sg, openg, pitch=pg, raw=True)[0]:
                return None
            if self.line(gx, gy, za, zg, sg, openg, cfg.get('descent_ms', 1500), pitch=pg, raw=True,
                         collide=rule('pick_collision')) is not True:
                return None
            g_ = self.close_grip(cc, openg)
            rec['t_close'] = self.rel_t()
            self.line(gx, gy, zg, zg + 6.0, sg, arm.cmd[5], 800, steps=3, pitch=pg, raw=True)
            return g_

        if pl['mode'] == 'stage':
            # ① 평소처럼 쥐어 중간 자리로 → 병 축이 로봇 반지름 방향, 밑면이 바깥을 향하게 눕혀 놓고 놓음
            cx, cy = (core.ikcorr_apply(o['x'], o['y'])[:2] if cfg.get('ik_correction') else (o['x'], o['y']))
            zg0 = max(float(cc.get('diameter_cm', 3.8)) / 2.0, grasp_floor(o['name']) or 0.0)
            _, p0 = core.ik_auto(cx, cy, zg0, k, lim)
            w0, _ = grasp_wrist(o['x'], o['y'], o, cc, zg0)
            if p0 is None or grasp_at(cx, cy, zg0, p0, w0) is None:
                rec['stage'] = '세워 놓기: 처음 쥐기 실패'
                return self._finish(rec, t0)
            nk_ = o.get('neck_table') if o.get('neck_table') is not None else pl.get('neck_table_guess', 0.0)
            e = np.array([math.cos(math.radians(nk_ + 180)), math.sin(math.radians(nk_ + 180)), 0.0])
            a_, c_, n_ = core.grip_frame(math.degrees(math.atan2(cy, cx)), p0, w0, k)
            ea, ec, en = float(e @ a_), float(e @ c_), float(e @ n_)
            sx, sy = pl['stage_xy']
            ys = math.degrees(math.atan2(sy, sx))
            _, ps = core.ik_auto(sx, sy, zg0, k, lim)
            out = np.array([math.cos(math.radians(ys)), math.sin(math.radians(ys)), 0.0])
            bestw = None
            for s10 in range(int(lim[4][0] * 10), int(lim[4][1] * 10) + 1, 25):
                a2, c2, n2 = core.grip_frame(ys, ps, s10 / 10.0, k)
                es = ea * a2 + ec * c2 + en * n2
                hz = math.hypot(es[0], es[1])
                # 병이 45° 이내로 기울어 있어도 낮은 끝이 먼저 바닥에 닿고 반대쪽으로 넘어가 눕는다 → 위에서 본 방향(수평 성분)이 바깥이면 됨 (실물 확인 필요)
                if hz > 0.65 and abs(es[2]) < 0.72:
                    pj = float(es[0] * out[0] + es[1] * out[1]) / hz
                    if pj >= 0.9 and (bestw is None or pj - 0.3 * abs(es[2]) > bestw[0]):
                        bestw = (pj - 0.3 * abs(es[2]), s10 / 10.0, abs(float(es[2])))
            if not bestw:
                rec['stage'] = '세워 놓기: 중간 자리 방향 못 맞춤'
                self.line(cx, cy, zg0 + 6, zg0 + 0.5, w0, arm.cmd[5], 900, raw=True)
                self.open_grip(openg)
                return self._finish(rec, t0)
            self.phase = '중간 자리에 밑면이 바깥을 향하게 놓기'
            Lb, Rb = float(class_cfg(o['name']).get('height', 7.5)), float(cc.get('diameter_cm', 3.8)) / 2.0
            zst = max(zg0 + 0.3, Lb / 2.0 * bestw[2] + Rb + 0.5)      # 기울어진 병의 낮은 끝이 바닥 0.5cm 위
            rec['upright']['stage_drop'] = {'wrist': bestw[1], 'tilt_sin': round(bestw[2], 2), 'z': round(zst, 2)}
            self.go_xyz(sx, sy, zst + 6, bestw[1], arm.cmd[5], raw=True)
            self.line(sx, sy, zst + 6, zst, bestw[1], arm.cmd[5], 1000, raw=True, collide=False)
            self.open_grip(openg)
            time.sleep(0.4)
            self.line(sx, sy, zst, zst + 6, bestw[1], openg, 600, steps=2, raw=True)
            rec['upright']['staged'] = True
        # ② 비스듬히 쥐기 → ③ 공중에서 손목·기울기 바꿔 세우기 → ④ 색종이 위에서 수직으로 내려 놓기
        grip = grasp_at(pl['gx'], pl['gy'], pl['z_g'], pl['p_g'], pl['s_g'])
        if grip is None:
            rec['stage'] = '세워 놓기: 비스듬히 쥐기 실패'
            return self._finish(rec, t0)
        rec['grip'] = grip
        rec['t_lift_cmd'] = self.rel_t()
        if self.holding(cc, grip) is not False:
            rec['t_lift'] = rec['t_lift_cmd']
        zone = zone_taught(o['category'])
        zx, zy = (zone['x'], zone['y']) if zone else (core.ikcorr_apply(*pl['zone_xy'])[:2] if cfg.get('ik_correction') else tuple(pl['zone_xy']))
        self.phase = '공중에서 병 세우기 → 색종이 위로'
        if not self.go_xyz(zx, zy, pl['z_air'], pl['s_f'], arm.cmd[5], pitch=pl['p_f'], raw=True)[0]:
            if cfg.get('pick_never_skip', True) and not self.aborted():
                # 12-08: 세운 자세로 색종이 위에 못 가면 쥔 채 끝내지 않고 보통 놓기(눕혀서)로 색종이에 놓음
                self.log(event='세워 놓기: 색종이 위로 이동 실패 → 보통 놓기로 색종이에 놓음', obj=o['name'])
                self._upright = None
                dz_ = self.drop_at_zone(o['category'], cc, float(cfg.get('carry_height_cm', 15.0)), arm.cmd[5])
                if dz_.get('code') not in ('no_zone', 'aborted'):
                    rec['t_open_cmd'] = self.rel_t()
                    if self.open_grip(openg, int((cfg.get('release') or {}).get('open_ms', 500))):
                        time.sleep(0.5)
                        rec['t_release'] = rec['t_open_cmd']
                        rec['released'] = True
                        rec['ok'] = True
                        rec['stage'] = '완료'
                        rec['drop'] = '구역 (세워 놓기 실패 → 보통 놓기)'
                        self.release_lift(openg)
                        return self._finish(rec, t0)
            rec['stage'] = '세워 놓기: 색종이 위로 이동 실패'
            return self._finish(rec, t0)
        self.go_xyz(zx, zy, pl['z_f'] + 3.0, pl['s_f'], arm.cmd[5], 700, pitch=pl['p_f'], raw=True)
        self.line(zx, zy, pl['z_f'] + 3.0, pl['z_f'], pl['s_f'], arm.cmd[5], 900, steps=3, pitch=pl['p_f'], raw=True, collide=False)
        self.last_drop_xy = (zx, zy, True)
        rec['drop_slot'] = {'x': round(zx, 1), 'y': round(zy, 1), 'slot': 0, 'upright': True}
        rec['drop'] = '구역 (세워 놓기)'
        rec['t_open_cmd'] = self.rel_t()
        self.phase = f"{CAT_KO.get(o['category'], '')} 색종이에 세워 놓기"
        if not self.open_grip(openg, int((cfg.get('release') or {}).get('open_ms', 500))):
            rec['stage'] = '놓기 명령 거절'
            rec.pop('t_open_cmd', None)
            return self._finish(rec, t0)
        time.sleep(0.6)
        rec['t_release'] = rec['t_open_cmd']
        rec['released'] = True
        self.placed.setdefault(o['category'], []).append((zx, zy))
        self.release_lift(openg)
        rec['ok'] = True
        rec['stage'] = '완료'
        rec['x'], rec['y'] = o['x'], o['y']
        if cams['top'].sim and cams['top'].sim_scene:
            sc = cams['top'].sim_scene
            if sc and o.get('u') is not None:
                sc.remove(min(sc, key=lambda s_: (s_['u'] - o['u']) ** 2 + (s_['v'] - o['v']) ** 2))
        return self._finish(rec, t0)

    def release_lift(self, openg, pitch=None):
        """놓은 뒤: 연 그리퍼 그대로 수직으로 release.lift_cm 올림 (예전엔 바로 관측 자세로 → 옆 물체를 쓸거나 놓은 물체를 건드림)"""
        lc = float((cfg.get('release') or {}).get('lift_cm', 4.0) or 0)
        d = getattr(self, 'last_drop_xy', None)
        if lc <= 0 or not d:
            return
        try:
            tip = core.fk(arm.cmd[:4], cfg['kin'])
            z0 = tip[2]
        except Exception:
            return
        zx, zy, raw = d
        self.phase = f'놓은 뒤 위로 빠지기 {lc:.0f}cm'
        cx, cy = (core.ikcorr_apply(zx, zy)[:2] if (cfg.get('ik_correction') and not raw) else (zx, zy))
        z1 = core.reach_z(cx, cy, z0 + lc, z0, cfg['kin'], cfg['limits']) or z0
        if z1 > z0 + 0.3:
            if pitch is not None:
                # 12-01 4차: 선 채로 놓은 병 — 같은 기울기로 수직으로 천천히 빠짐 (기울기가 바뀌며 손가락이 병을 쓸어 넘어뜨리지 않게)
                self.line(zx, zy, z0, z1, arm.cmd[4], openg, 900, steps=3, pitch=pitch, raw=raw)
            else:
                self.line(zx, zy, z0, z1, arm.cmd[4], openg, 500, steps=2, raw=raw)

    def open_grip(self, openg, ms=400):
        """그리퍼 열기 — 정지(stop_evt) 뒤에는 보내지 않음 (쥔 물체를 아무 데나 떨어뜨리지 않게, 정지 후 명령 0회)"""
        if self.dry_run:
            return True
        if self.stop_evt.is_set():
            return False
        return arm.write(6, openg, ms) is not False

    def _abort(self, rec, t0, openg):
        rec['stage'] = '정지' if self.stop_evt.is_set() else '건너뜀'
        self.open_grip(openg)               # 건너뛰기면 열고, 정지면 열지 않음
        return self._finish(rec, t0)

    def _variant(self, o, rec, ok):
        if self.dry_run or rec.get('method') != 'rule' or not rec.get('variant'):
            return
        core.variant_update(o['name'], rec['variant'], ok)

    def _learn(self, o, cc, x0, y0, gx, gy, ok):
        gl = cfg.get('grasp_learn', {})
        if self.dry_run or not gl.get('enabled', True):
            return
        if not gl.get('learn_from_test' if self.mode == 'test' else 'learn_from_auto', True):
            return
        sdx, sdy = getattr(self, '_shift', (0.0, 0.0))
        core.grasp_add(o['name'], x0, y0, gx - sdx, gy - sdy, o.get('axis_table'), cc.get('round', True),
                       source=self.mode, ok=ok)   # 손가락 이동분은 빼고 저장 (다음에 또 더해지니 두 번 더해지지 않게)

    def _ikrec_start(self, o, rec):
        """12-11 X: 집기 시도(IK·ACT)마다 ACT 시연과 같은 형식(frames/ 손목 · top/ 위 · joints.csv · data.csv · meta.json)으로
        ~/recycle_project/dashboard/ik_episodes/ep_* 에 자동 기록. 시도가 끝나면(_finish) 저장하고 meta.json 'attempt' 에 시도 기록 전체를 넣음.
        ACT 학습 폴더(episodes/)와 따로라 학습 데이터에 섞이지 않음. 규칙 탭 '확인' ik_record.enabled 로 끄고 켬"""
        ir = cfg.get('ik_record') or {}
        if self.dry_run or not ir.get('enabled', True):
            return
        try:
            if ik_recorder.running or ik_recorder.saving():
                return
            info = record_start_info(o['name'], 'grasp')
            info['start_obj'] = {**obj_snapshot(o), 'source': '집기 시도 시작 때 인식'}
            info['attempt_mode'] = getattr(self, 'mode', None)
            ik_recorder.start(cams, arm, o['name'], float(ir.get('hz', 10) or 0), task='attempt',
                              dest=o.get('category'), save_top=bool(ir.get('save_top', True)), extra=info)
            rec['ik_ep'] = os.path.basename(ik_recorder.ep_dir)
        except Exception as e:
            rec['ik_ep_error'] = str(e)

    def _ikrec_stop(self, rec):
        if not rec.get('ik_ep') or not ik_recorder.running or os.path.basename(ik_recorder.ep_dir or '') != rec['ik_ep']:
            return
        try:
            at = json.loads(json.dumps({k: v for k, v in rec.items() if k not in ('snaps', 'fail_o')}, default=str))
            ik_recorder.meta.update(attempt=at, method=rec.get('method'), stage=rec.get('stage'))   # 저장 스레드와 같은 dict
            ik_recorder.stop(bool(rec.get('ok')))
        except Exception as e:
            rec['ik_ep_error'] = str(e)

    def _finish(self, rec, t0):
        self.j4_off = 0.0
        self.j4_pending = 0.0
        if 'j4_dz' in rec and rec.get('tid') is not None:
            # 12-11 Z: 다음 시도(같은 물체) 보정용 증거 — 막힘(손가락이 윗면에 얹힘)·빈손(끝까지 닫힘)
            self._j4_hist = getattr(self, '_j4_hist', {}) or {}
            if rec.get('ok'):
                self._j4_hist.pop(rec['tid'], None)
            else:
                self._j4_hist[rec['tid']] = {
                    'deg': float(rec.get('j4_applied') or 0.0), 'dz': float(rec.get('j4_dz') or 0.0),
                    'blocked': bool(rec.get('collision') or rec.get('near_contact')),
                    'empty': str(rec.get('stage', '')).startswith('빈손') or bool(rec.get('descend_fail_closed')),
                    'cause': rec.get('stage')}
        rec['sec'] = round(time.time() - t0, 1)
        self._ikrec_stop(rec)
        self._verify_log(rec)
        if not self.dry_run and rec.get('stage') != '건너뜀':
            beep('ok' if rec['ok'] else 'fail')
        self.attempts += 1
        if rec['ok']:
            self.done += 1
            rec.pop('snaps', None)
        self.log(event='시도', **{k: v for k, v in rec.items() if k not in ('snaps', 'fail_o')})
        if not self.dry_run and rec.get('stage') != '건너뜀' and rec.get('cell') is not None:
            try:
                exam_stats_add({'ts': time.time(), 'when': datetime.now().strftime('%m-%d %H:%M:%S'), 'run': getattr(self, 'run_id', None),
                                'mode': 'mock' if self.mock else self.mode, 'obj': rec['obj'], 'pose': rec.get('exam_pose'),
                                'cell': rec['cell'], 'x': rec.get('x0'), 'y': rec.get('y0'), 'sec': rec.get('sec'), 'ok': bool(rec.get('ok')),
                                'confirmed': None, 'stage': rec.get('stage'), 'rid': rec.get('rid'), 'plan': rec.get('plan'),
                                't_run': round(self.elapsed(), 1) if self.mode == 'auto' else None,
                                'limit': self.limit() if self.mode == 'auto' else None, 'task': getattr(self, 'task', 'task1')})
            except Exception:
                pass
        return rec

    # ---- 실행 제어
    def _check_ready(self, need_bins=True):
        if not arm.enabled or not arm.torque:
            return '모터 정지(또는 토크 해제) 상태예요 — 모터 활성화 먼저'
        zone_mode = cfg.get('drop_mode', 'zone') == 'zone'
        names = [cfg['home_pose']] + (list(cfg['drop_pose'].values()) if need_bins and not zone_mode else [])
        missing = [n for n in names if n not in poses()]
        if missing:
            return f'저장 안 된 자세가 있어요: {missing} (수동 조작 탭에서 저장)'
        if calib[cfg['detect_camera']].H is None:
            return f"{cfg['detect_camera']} 카메라 좌표 보정(호모그래피)이 아직 안 됐어요"
        se = calib[cfg['detect_camera']].space_error()
        if se:
            return se
        return None

    # ---- 12-01 실행 상태: '이미 실행 중'이 풀리지 않던 문제
    #      (원인 후보: 실행 스레드가 시작 전에 실패하면 running 이 True 로 남음 · start() 는 잠금 밖에서 스레드를 시작해
    #       그 사이 다른 시작과 겹칠 수 있음 · 무엇이 실행 중인지 안 보여 사람이 끝났다고 생각함) → 스레드 생존 확인 + 단계 표시
    def _thread_alive(self):
        t = getattr(self, '_worker', None)
        return t is not None and t.is_alive()

    def _clear_stale(self):
        """running 이 켜져 있는데 실행 스레드가 없으면 (시작 실패·예외) 상태를 풀어 줌. 풀었으면 True"""
        if self.running and not self._thread_alive():
            self.running, self.phase, self.target = False, '대기', None
            try:
                self.log(event='이전 실행 상태가 남아 있어 정리함 (실행 중인 작업 없음)')
            except Exception:
                pass
            return True
        return False

    def _running_msg(self):
        what = '모의 시험' if getattr(self, 'mock', False) else {'auto': '자동 분류', 'test': '집기 시험'}.get(self.mode, self.mode)
        el = time.time() - getattr(self, 't_start', time.time())
        return f"이미 실행 중 — {what} · 지금 단계: {self.phase} · {el:.0f}초째 (끝날 때까지 기다리거나 [정지])"

    def _spawn(self, fn):
        th = threading.Thread(target=fn, daemon=True)
        self._worker = th
        try:
            th.start()
        except Exception as e:                 # 스레드 시작 실패 → running 이 남지 않게
            self.running, self.phase, self.target = False, '대기', None
            self._worker = None
            return f'시작 실패: {e}'
        return None

    def start(self, dry_run=False, single=False):
        with START_LOCK:
            if self.running and not self._clear_stale():
                return self._running_msg()
            b = busy_reason(('auto',))
            if b:
                return b
            err = self._check_ready()
            if err:
                return err
            self._begin(dry_run, single, 'auto')
            e = self._spawn(self._run)          # 잠금 안에서 시작 (예전: 잠금 밖 → 그 틈에 다른 시작과 겹칠 수 있음)
            if e:
                return e
        return '자동 분류 시작' + (' (DRY RUN: 팔 안 움직임)' if dry_run else '')

    def start_test(self, index, place, x=None, y=None, name=None):
        with START_LOCK:
            if self.running and not self._clear_stale():
                return self._running_msg()
            b = busy_reason(('auto',))
            if b:
                return b
            return self._start_test(index, place, x, y, name)

    @staticmethod
    def _match_obj(objs, x, y, name=None):
        """위치(+이름)로 같은 물체 찾기: 같은 이름 3cm 안 → 이름 상관없이 2cm 안"""
        cand = [o for o in objs if not o.get('is_zone') and 'x' in o]
        if not cand:
            return None
        if name:
            same = [o for o in cand if o['name'] == name and math.hypot(o['x'] - x, o['y'] - y) < 3.0]
            if same:
                return min(same, key=lambda o: math.hypot(o['x'] - x, o['y'] - y))
        near = min(cand, key=lambda o: math.hypot(o['x'] - x, o['y'] - y))
        return near if math.hypot(near['x'] - x, near['y'] - y) < 2.0 else None

    def _refresh_view(self, pose=None):
        """그 자세로 가서 새 화면 여러 장으로 다시 인식 → 화면 목록·시각 갱신 (집기 시험 끝 / 오래된 인식)"""
        if pose and pose in poses():
            self.go_pose(pose)
            time.sleep(0.6)
        objs2, _ = vision.analyze_voted()
        with vision.lock:
            vision.objects, vision.ts = objs2, time.time()
        return objs2

    def _start_test(self, index, place, x=None, y=None, name=None):
        with vision.lock:
            objs = list(vision.objects)
        if x is not None and y is not None:
            # 12-01: 누른 줄의 위치·이름으로 찾음 (예전: 번호만 → 그 사이 목록이 새로 고쳐지면 다른 물체를 집을 수 있음)
            o = self._match_obj(objs, float(x), float(y), name)
            if o is None:
                return f'누른 물체({name or ""} {x}, {y})가 지금 인식 목록에 없어요 — 화면을 확인하고 다시 누르세요'
        else:
            if index >= len(objs) or 'x' not in objs[index]:
                return '해당 번호의 물체가 없거나 좌표 보정이 안 됐어요'
            o = objs[index]
        if o.get('is_zone'):
            return '색종이 구역은 집는 대상이 아니에요'
        stale = time.time() - vision.ts > cfg.get('frame_max_age_s', 3.0)
        err = self._check_ready(need_bins=(place == 'bin'))
        if err and 'home' not in err:
            return err
        self._begin(False, True, 'test')

        def run():
            o_ = o
            try:
                if stale:
                    # 12-01: 예전엔 '인식 결과가 오래됐어요'로 거절 → 사람이 다시 누를 때까지 기다림.
                    #        지금은 바로 새 화면으로 다시 인식해서 같은 자리 물체를 찾아 집음
                    self.phase = '인식 새로 고침 (오래된 결과)'
                    o2 = self._match_obj(self._refresh_view(), o['x'], o['y'], o['name'])
                    if o2 is None:
                        self.log(event=f"집기 시험 취소 — 새 화면에서 {o['name']} ({o['x']}, {o['y']}) 를 다시 못 찾음", obj=o['name'])
                        return
                    o_ = o2
                self.target = {k: o_[k] for k in ('name', 'category', 'x', 'y', 'conf')}
                rec = self.pick_one(o_, place)
                if not self.stop_evt.is_set():
                    # 12-01: 끝나면 그 자리에 멈추지 않고 자동 분류와 같은 자세(초기·관측 자세)로 돌아와 바로 다시 인식
                    #        → 다음 [집기 시험]을 기다림 없이 누를 수 있음 (실패면 그 화면으로 원인도 판정)
                    self.phase = '초기 자세로 돌아와 다시 인식'
                    objs2 = self._refresh_view(test_end_pose())
                    if not rec['ok'] and rec.get('fail_o'):
                        self.classify_fail(rec, objs2)
            except Exception as e:
                self.log(event='오류', err=str(e))
            finally:
                self.phase, self.target, self.running = '대기', None, False
        e = self._spawn(run)
        if e:
            return e
        return f"집기 시험: {o['name']} ({o['x']}, {o['y']}) → {PLACE_KO[place]}" + (' · 인식이 오래돼 먼저 다시 봄' if stale else '')

    def _begin(self, dry_run, single, mode):
        self.stop_evt.clear()
        self.abort_evt.clear()
        self.skip_flag = False
        self.dry_run, self.single, self.mode = dry_run, single, mode
        self.history, self.done, self.attempts = [], 0, 0
        self.t_start = time.time()
        self.t0_mono = time.monotonic()
        self.phase_times = {}
        self._phase_t = time.time()
        self.placed = {}                # 이번 실행에서 구역별로 놓은 자리
        self.running = True
        self.run_id = datetime.now().strftime('%m%d_%H%M%S_') + f'{int(time.time() * 1000) % 1000:03d}'   # 12-02 연습 기록 묶음
        self._j4_hist = {}        # 12-11 Z: 누운 종이팩 4번·높이 보정 기록은 판마다 새로
        self._stalls = 0          # 12-11: 관측 실패 횟수는 판마다 새로 (예전엔 지난 판 횟수가 남아 첫 실패에 바로 '중단')
        LLM.reset(self.run_id)                       # 12-02 LLM 재질 보조: 판마다 새로 (횟수·답)
        self.task = str(cfg.get('task', 'task1'))    # 12-07 이번 판 과제 (task1 우리 조 / task2 다른 조)
        if not dry_run:
            try:
                beep('start')                # 12-01: 소리 실패(스레드·장치)가 running 만 남기고 시작을 끊지 않게
            except Exception:
                pass

    def stop(self):
        self.stop_evt.set()
        self.abort_evt.set()
        return '정지 요청'

    def verify_place(self, v, objs):
        """놓은 뒤 다시 본 화면으로 확인: 맞는 구역에 있나 / 원래 자리에 남았나"""
        same = [o for o in objs if o['name'] == v['name'] and not o.get('is_zone')]
        left = [o for o in objs if not o.get('is_zone') and 'x' in o and math.hypot(o['x'] - v['x0'], o['y'] - v['y0']) < 3
                and (o['name'] == v['name'] or o.get('category') == v['category'])]
        # 놓기 전부터 색종이 안에 있던 물체(예: 먼저 넣은 다른 컵)는 이번 물체의 확인으로 치지 않음:
        # 위치(3cm) 대신 '그 색종이 안 같은 이름 물체 수가 늘었는지'로 판정 → 두 번째 컵을 첫 컵 바로 옆에 놓아도 확인됨
        cats = ('paper', 'vinyl', 'plastic')
        cnt = lambda lst, nm, cat: sum(1 for b in lst if (nm is None or b[2] == nm) and b[3] == cat)
        now_l = [(o['x'], o['y'], o['name'], o.get('in_zone')) for o in objs if not o.get('is_zone') and o.get('in_zone') and 'x' in o]
        zb = []                                                                  # (x, y, 이름, 구역)
        for b in (v.get('zone_before') or []):
            if len(b) >= 4:
                zb.append(tuple(b[:4]))
            else:                         # 위치만 있는 옛 기록: 지금 그 자리(3cm 안)에 있는 물체로 이름·구역을 채움
                m_ = min(now_l, key=lambda o: math.hypot(o[0] - b[0], o[1] - b[1]), default=None)
                if m_ and math.hypot(m_[0] - b[0], m_[1] - b[1]) < 3:
                    zb.append((b[0], b[1], m_[2], m_[3]))
        inc = [c_ for c_ in cats if cnt(now_l, v['name'], c_) > cnt(zb, v['name'], c_)]
        if not inc:                       # 이름이 다르게 보여도, 놓은 자리 근처에서 그 색종이 물체 수(이름 무관)가 늘었으면
            ds = (v.get('rec') or {}).get('drop_slot') or {}
            if ds.get('x') is not None:
                inc = [c_ for c_ in cats if cnt(now_l, None, c_) > cnt(zb, None, c_)
                       and any(b[3] == c_ and math.hypot(b[0] - ds['x'], b[1] - ds['y']) < 4 for b in now_l)]
        if not zb and v.get('zone_before') is None:     # 옛 호출(놓기 전 기록 없음): 예전 방식
            inc = sorted({o['in_zone'] for o in same if o.get('in_zone')})
        inz = [o for o in objs if not o.get('is_zone') and o.get('in_zone') in inc]
        if v['category'] in inc:
            inz = [o for o in inz if o['in_zone'] == v['category']] + [o for o in inz if o['in_zone'] != v['category']]
        edge = [o for o in same if o.get('zone_edge') and not o.get('in_zone')
                and not any(math.hypot(o['x'] - b[0], o['y'] - b[1]) < 1.5 for b in (v.get('edge_before') or []))]
        aid = (v.get('rec') or {}).get('aid')
        if self.mock and aid is not None:                # 놓은 뒤 팔이 비킨 화면 (관측 자세)
            ft = cams[cfg['detect_camera']].get()
            ds = (v.get('rec') or {}).get('drop_slot') or {}
            mk = calib[cfg['detect_camera']].table_to_px(ds['x'], ds['y']) if ds.get('x') is not None and calib[cfg['detect_camera']].H is not None else None
            mock_snap(aid, 'post', calib[cfg['detect_camera']].undistort(ft) if ft is not None else None, mk, f"#{aid} after place")
        # 12-01: 3cm 밖으로 밀렸어도 색종이 밖 책상 위에 같은 이름이 8cm 안에 있으면 '못 집고 밀기만 함'
        nudged = [] if left else [o for o in objs if not o.get('is_zone') and 'x' in o and not o.get('in_zone') and o['name'] == v['name']
                                  and math.hypot(o['x'] - v['x0'], o['y'] - v['y0']) < float(cfg.get('verify_nudge_cm', 8.0))]
        was_ok = bool((v.get('rec') or {}).get('ok'))
        if left or nudged:
            if was_ok:
                self.done = max(0, self.done - 1)
                self._unmark_success(v, '못 집음 (다시 본 화면: ' + ('제자리에 그대로' if left else '조금 밀리기만 함') + ')')
            self.log(event='확인 ❌ ' + ('원래 자리에 남음' if left else '옆으로 밀리기만 함') + ' → 다시 시도' + (' · 완료 기록을 실패로 고침' if was_ok else ''),
                     obj=v['name'], x0=v['x0'], y0=v['y0'], aid=aid, confirm='left')
            self._retry_sq(v['name'], add=True)        # 12-09: 집은 뒤 확인 실패도 '실패 1번'
            if cfg.get('defer_verify_fail', True):     # 12-09: 집은 뒤 확인 실패도 미룸 (예전엔 같은 물체를 바로 다시 → 연속 실패)
                try:
                    self._verify_defer = (getattr(self, '_verify_defer', None) or []) + [(v['name'], float(v['x0']), float(v['y0']))]
                except (TypeError, ValueError, KeyError):
                    pass
        elif any(o['in_zone'] == v['category'] for o in inz):
            self.log(event='확인 ✅ 맞는 구역', obj=v['name'], aid=aid, confirm='zone', placed_zone=v['category'])
            ds_ = (v.get('rec') or {}).get('drop_slot') or {}
            if ds_.get('x') is not None:
                # 12-09 B: 놓은 자리(4cm 안) 색종이 안 물체가 다른 재질로 확실히(0.7 이상) 보이면 = 집을 때 이름이 틀렸을 수 있음 → 기록
                sus_ = [o for o in inz if o['in_zone'] == v['category'] and o.get('category') not in (None, v['category'])
                        and float(o.get('conf', 0)) >= 0.7 and math.hypot(o['x'] - ds_['x'], o['y'] - ds_['y']) < 4.0]
                if sus_:
                    self.log(event=f"⚠ 잘못 놓음 의심 — {v['name']}(으)로 집어 {CAT_KO.get(v['category'])} 색종이에 놓았는데 지금 "
                                   f"{sus_[0]['name']}({CAT_KO.get(sus_[0].get('category'))}, {float(sus_[0].get('conf', 0)):.2f})로 보임",
                             obj=v['name'], aid=aid, misplace=sus_[0]['name'])
            if was_ok:
                self._confirm_done(v, '맞는 구역')
        elif inz:
            self.log(event=f"확인 ❌ 다른 구역({CAT_KO.get(inz[0]['in_zone'], '?')})", obj=v['name'], aid=aid, confirm='zone',
                     placed_zone=inz[0]['in_zone'])
        elif edge:
            self.log(event=f"확인 — {CAT_KO.get(edge[0]['zone_edge'], '?')} 색종이 가장자리 밖 (들어간 것으로 안 침) → 다시 옮길 후보",
                     obj=v['name'], aid=aid, confirm='edge')
        else:
            self.log(event='확인 — 구역에서 안 보임 (구역 밖이나 가려짐) · 원래 자리는 비었음', obj=v['name'], aid=aid, confirm='unseen')
            if was_ok:
                # 12-01: '확실히 색종이에 놓은 것'만 셈 (예전: 원래 자리가 비면 무조건 완료).
                #   들기 확인(서보·손목·위 카메라) + 색종이 도착 확인(각도·색)까지 된 시도면 색종이 안 인식만 놓친 것 → 완료.
                #   둘 중 하나라도 확인 안 됐으면 보류 → 다음 관측에서 그 재질 색종이 안 물체 수가 늘어 보이면 그때 완료 (_reconcile_unseen)
                rc_ = v.get('rec') or {}
                cleared_ = cfg.get('exam_zone_cleared', True) and self.mode == 'auto'
                dm_ = rc_.get('drop_move') or {}
                if cleared_ and rc_.get('released') and (dm_.get('code') == 'ok' or dm_.get('arrived')):
                    # 12-01 5차: 실제 시험은 놓은 물체를 사람이 바로 치움 → 색종이 안에서 안 보이는 게 정상.
                    #   색종이 위에서 놓음 + 원래 자리 빔 + 책상 다른 곳에도 없음 → 완료
                    self._confirm_done(v, '색종이에 놓음 + 원래 자리 빔 (놓은 물체는 치워짐)')
                elif rc_.get('t_lift') is not None and (rc_.get('drop_move') or {}).get('arrived'):
                    self._confirm_done(v, '들기·색종이 도착 확인 + 원래 자리 빔 (색종이 안 인식만 놓침)')
                else:
                    self._unseen_pending = getattr(self, '_unseen_pending', []) + [v]
                    self.log(event='완료 보류 — 들기 또는 색종이 도착이 확인 안 된 시도라서 색종이 안에서 보일 때까지 안 셈', obj=v['name'])
        last = next((h for h in reversed(self.history) if h.get('confirm')), {}) if self.history else {}
        verdict = last.get('confirm')
        if verdict == 'zone' and last.get('placed_zone') != v['category']:
            verdict = 'wrong'
        if aid is not None:
            self.apply_pending_learn(aid, verdict or 'unseen')

    def remaining_by_material(self):
        """재질별 남은 개수 = 시험 개수(small 각 1 / full 각 2) − 이번 판에 확인된 성공 (12-01)"""
        q = one_each_quota()
        done = self._done_by_material()               # 12-09 B: 재질별 (같은 재질 안 이름 바뀐 성공도 셈, 넘치면 0 에서 멈춤)
        return {m: max(0, int(q.get(m, 0)) - done.get(m, 0)) for m in ('paper', 'vinyl', 'plastic')}

    def remaining_text(self):
        r = self.remaining_by_material()
        return ' · '.join(f"{CAT_KO.get(m, m)} {r[m]}" for m in ('paper', 'vinyl', 'plastic'))

    # ---- 12-02 LLM 재질 보조: 배경에서 묻고, 답을 기다리는 건 '남은 후보가 모두 물어본 물체'일 때만
    def _llm_kick(self, objs):
        if self.dry_run or not LA.conf_of(cfg)['enabled']:
            return False
        mode = 'mock' if self.mock else self.mode
        run = self.run_id

        def _log(r, items):
            llm_log_write(r, items, run, mode)
            if r['ok']:
                s_ = ' · '.join(f"#{i}({next((it.get('guess') for it in items if it['id'] == i), '?')}) {a['material']} {a['confidence']:.2f}"
                                for i, a in r['answers'].items())
                self.log(event=f"LLM 재질 답 {r['sec']}초 — {s_}", llm=True)
            else:
                self.log(event=f"LLM 재질 보조 실패 ({r['kind']}, {r['sec']}초) → 원래 방식으로 계속: {r['error']}", llm=True)
        try:
            if getattr(vision, 'last_img', None) is None or vision.vote_info.get('insufficient'):
                return False          # 12-11: 관측이 부족한 화면이면 묻지 않음 (예전: 첫 관측 실패 때 last_img 없음 오류)
            ok = LLM.start(cfg, run, vision.last_img, objs, is_known, P('llm'), cv2, _log, mode, str(cfg.get('task', 'task1')))
        except Exception as e:
            self.log(event=f'LLM 재질 보조 시작 실패 → 원래 방식: {e}')
            return False
        if ok:
            it_ = (LLM.pending or {}).get('items') or []
            self.log(event=f"LLM 재질 보조 질문 {LLM.calls}/{int(LA.conf_of(cfg)['max_calls'])} — {len(it_)}개 ({', '.join(str(i.get('guess')) for i in it_)})", llm=True)
        return ok

    def _llm_order(self, order, objs):
        """LLM 답을 기다리는 동안: 물어본 물체 말고 다른 물체부터. 남은 게 전부 물어본 물체면 잠깐(wait_s, 남은 시간 고려) 기다림"""
        c = LA.conf_of(cfg)
        if not c['enabled'] or not order:
            return order
        llm_apply(objs)                               # 이미 받은 답은 지금 화면 물체에 붙임 (위치로)
        if not LLM.busy() or LLM.run != self.run_id:
            return order
        asked = [(it['x'], it['y']) for it in ((LLM.pending or {}).get('items') or [])]
        tol = float(c['match_cm'])

        def waiting(o):
            return any(math.hypot(o['x'] - x, o['y'] - y) <= tol for x, y in asked)
        other = [o for o in order if not waiting(o)]
        if other:
            return other + [o for o in order if waiting(o)]
        left = self.limit() - self.elapsed()
        w = max(0.0, min(float(c['wait_s']) - LLM.waited, left - 20.0))     # 기다림은 판 전체 합으로 wait_s 까지
        if w > 0:
            self.phase = f'LLM 재질 답 기다리는 중 (최대 {w:.0f}초)'
            t_w = time.monotonic()
            LLM.wait(w, self.stop_evt)
            LLM.waited += time.monotonic() - t_w
        llm_apply(objs)
        return order

    def limit(self):
        """12-02 이번 판 제한 시간: small(3개) 3분 · full(6개) 6분. 모의 시험은 배치 물체 수로. 끄면 time_limit_s"""
        et = cfg.get('exam_time') or {}
        if not et.get('enabled', True):
            return float(cfg['time_limit_s'])
        n = len(MOCK['layout']) if getattr(self, 'mock', False) and MOCK.get('layout') else exam_n()
        lim = float(et.get('small', 180)) if n <= 3 else float(et.get('full', 360))
        return min(lim, float(cfg['time_limit_s']))       # time_limit_s(기본 360)는 전체 상한

    def _confirm_done(self, v, why):
        """다시 본 화면으로 성공이 확인됨 → 이번 판 '옮긴 것'에 넣음 (소거법이 그 재질 자리를 하나 지움)"""
        exam_stats_update(getattr(self, 'run_id', None), (v.get('rec') or {}).get('rid'), confirmed=True, confirm_why=why,
                          t_confirm=round(self.elapsed(), 1))
        nm = v['name']
        dup_ = nm in (getattr(self, '_done_names', None) or set())
        self._done_names = getattr(self, '_done_names', set()) | {nm}
        dl = getattr(self, '_done_list', None)
        if dl is None:
            self._done_list = dl = []
            vision.run_placed = dl
        dl.append(nm)
        dc_ = getattr(self, '_done_cats', None)          # 12-11: 실제로 놓은 색종이 재질 (LLM·소거법으로 재질만 바뀐 물체도 정확히)
        if dc_ is None:
            self._done_cats = dc_ = []
            vision.run_placed_cats = dc_
        dc_.append(v.get('category') or category_of(nm))
        if cfg.get('count_distinct', True):
            q_ = one_each_quota()
            c_ = category_of(nm)
            n_ = self._done_by_material().get(c_, 0)
            if n_ > int(q_.get(c_, 0)):
                self.log(event=f"{CAT_KO.get(c_, c_)} 성공이 시험 개수({q_.get(c_)})보다 많음 ({n_}번) → 목표 개수에는 {q_.get(c_)}개까지만 셈 "
                               f"(놓은 물체를 다시 옮겼거나 다른 재질 물체를 {nm}(으)로 잘못 봤을 수 있음)", obj=nm)
            elif dup_:
                self.log(event=f"같은 이름({nm}) 성공이 또 나옴 → 같은 {CAT_KO.get(c_, c_)} 재질의 다른 물체로 보고 셈", obj=nm)
        self.log(event=f"성공 확인 ({why}) — {nm} → 남은 재질: {self.remaining_text()}", obj=nm, remaining=self.remaining_by_material())

    def _unmark_success(self, v, stage):
        """완료로 기록했던 시도를 실패로 고침 (기록 탭의 ✅ → ❌)"""
        rid = (v.get('rec') or {}).get('rid')
        exam_stats_update(getattr(self, 'run_id', None), rid, confirmed=False, ok=False, stage=stage)
        for h in reversed(self.history):
            if h.get('event') == '시도' and h.get('rid') == rid and h.get('ok'):
                h['ok'] = False
                h['stage'] = stage
                h['confirm_fail'] = True
                break
        if v.get('rec') is not None:
            v['rec']['ok'] = False
            v['rec']['stage'] = stage

    def _reconcile_unseen(self, objs):
        """'안 보임'으로 보류한 완료: 지금 화면에서 그 재질 색종이 안 물체 수가 확인된 완료 수보다 많으면 확인으로 바꿈"""
        pend = list(getattr(self, '_unseen_pending', []) or [])
        if not pend:
            return
        keep = []
        for v in pend:
            cat = v['category']
            in_cat = sum(1 for o in objs if not o.get('is_zone') and 'x' in o and o.get('in_zone') == cat)
            done_cat = sum(1 for nm in (getattr(self, '_done_list', []) or []) if category_of(nm) == cat)
            if in_cat > done_cat:
                self._confirm_done(v, f'다시 관측에서 {CAT_KO.get(cat, cat)} 색종이 안에 보임')
            else:
                keep.append(v)
        self._unseen_pending = keep

    def _retry_sq(self, name, add=False):
        """12-09 실패할 때마다 조이기 +step_deg(1°)씩, 최대 max_deg(4°). 판(run)마다 새로 셈. add=True 면 실패 1번 추가"""
        rs = cfg.get('retry_squeeze') or {}
        rid = getattr(self, 'run_id', None)
        if getattr(self, '_rsq_run', 'x') != rid:
            self._rsq_run, self._rsq = rid, {}
        if add and name:
            self._rsq[name] = self._rsq.get(name, 0) + 1
        if not rs.get('enabled', True):
            return 0.0
        return min(float(rs.get('max_deg', 4)), float(rs.get('step_deg', 1)) * self._rsq.get(name, 0))

    def _guard_done_names(self, objs, cands):
        """12-11: full(6종류)에서 이번 판에 이미 성공한 이름으로는 다시 집지 않음 (예: 종이공 성공 뒤 다른 물체를 또 종이공으로 집어
        종이 색종이에 놓음). 그 이름인 후보는 ① 모양·결/누운 야쿠르트 규칙이 바꾼 이름이면 YOLO 원래 이름으로 되돌림
        ② 아니면 이름 다시 정하기(소거법)를 한 번 더 ③ 그래도 이미 성공한 이름이면 이번엔 집지 않음 (기록)"""
        done = list(getattr(self, '_done_list', None) or [])
        if not done:
            return cands
        bad = [o for o in cands if o.get('name') in done and not o.get('in_zone')]
        if not bad:
            return cands
        for o in bad:
            src_ = (o.get('lookalike') or {}).get('from') or (o.get('shape_rule') or {}).get('from')
            if src_ and src_ not in done:
                old_ = o['name']
                o['name'], o['category'] = src_, category_of(src_)
                for kk in ('lying', 'pose_name', 'eff_height', 'eff_grasp_z', 'pose_fix', 'pose_by', 'pose_why', 'pose_unsure'):
                    o.pop(kk, None)
                o.pop('lookalike', None)
                o.pop('shape_rule', None)
                self.log(event=f"이미 성공한 이름({old_})으로 다시 집으려 함 → 모양·결 규칙이 바꾼 이름을 원래 {src_} 로 되돌림",
                         obj=src_, x0=o['x'], y0=o['y'])
        if any(o.get('name') in done for o in bad) and rule('dup_fix'):
            self._rename_after_confirm(objs)
        # 12-11: 그래도 이미 성공한 이름이면 → 같은 재질의 아직 안 쓴 이름으로 (예: vinyl_bag 성공 뒤 과자봉지를 또 vinyl_bag 으로 봄 → snack_wrapper)
        for o in [o for o in cands if o.get('name') in done and not o.get('in_zone')]:
            taken = set(done) | {x.get('name') for x in objs if x is not o and not x.get('is_zone')}
            # 12-11: 남은 이름 중 모양·색·결 판별식이 가장 높게 본 것 (0.4 이상일 때만). 재질이 같다는 이유만으로 고르지 않음
            #   (누운 야쿠르트를 vinyl_bag 으로 본 물체를 snack_wrapper 로 바꿔 비닐 색종이에 놓았던 문제)
            pm_ = o.get('la_pm') or {}
            alt_ = sorted([c for c in cfg['classes'] if c not in taken], key=lambda c: -float(pm_.get(c, 0.0)))
            if alt_ and float(pm_.get(alt_[0], 0.0)) >= 0.4:
                old_ = o['name']
                o['name'], o['category'] = alt_[0], category_of(alt_[0])
                self.log(event=f"{old_} 은(는) 이미 성공 → 모양·색·결로 가장 가까운 남은 이름 {alt_[0]} ({float(pm_.get(alt_[0], 0)):.2f}) 로 집음",
                         obj=alt_[0], x0=o['x'], y0=o['y'])
        out = []
        for o in cands:
            if o.get('name') in done and not o.get('in_zone'):
                self.log(event=f"{o['name']} 은(는) 이번 판에 이미 성공한 종류 → 이 물체를 그 이름으로 다시 집지 않음 (다음 관측에서 이름 다시 정함)",
                         obj=o['name'], x0=o['x'], y0=o['y'])
                continue
            out.append(o)
        return out

    def _rename_after_confirm(self, objs):
        """12-11: 이번 관측에서 방금 성공이 확인됨 → 이름 다시 정하기·재질 자리를 지금 화면에 한 번 더
        (예: 과자봉지 성공 확인 직후 같은 화면의 비닐을 과자봉지로 부르지 않게). 낮은 문턱 재인식 결과는 그대로 씀"""
        if not rule('dup_fix'):
            return
        lc_ = getattr(vision, '_low_cache', None)
        try:
            before = {id(o): o['name'] for o in objs if not o.get('is_zone') and 'x' in o}
            vision._low_dets_override = lc_[1] if lc_ else []
            vision.assign_names(objs, None, full=True)
            material_cap(objs, vision)
            ch_ = [(before[id(o)], o['name']) for o in objs if id(o) in before and before[id(o)] != o['name']]
            if ch_:
                self.log(event='방금 성공한 종류를 반영해 이름 다시 정함: ' + ', '.join(f'{a}→{b}' for a, b in ch_))
        except Exception as e:
            self.log(event=f'성공 후 이름 다시 정하기 실패: {e}')
        finally:
            vision._low_dets_override = None
            if lc_:
                vision._low_cache = lc_

    def _done_by_material(self):
        """12-09 B: 이번 판 확인된 성공을 재질별로 셈 (놓은 색종이 재질 = 집을 때 이름의 재질)"""
        out = {}
        dl_ = list(getattr(self, '_done_list', None) or [])
        dc_ = list(getattr(self, '_done_cats', None) or [])
        for i_, nm in enumerate(dl_):
            c_ = dc_[i_] if i_ < len(dc_) and dc_[i_] else category_of(nm)
            out[c_] = out.get(c_, 0) + 1
        return out

    def _confirmed_n(self):
        """12-09 B 확인된 성공 수 = 재질별로 시험 개수까지만 (full: 종이·비닐·플라스틱 각 2 / small: 각 1).
        같은 재질 안에서 이름이 바뀐 성공(비닐봉지를 과자봉지로 기록)도 제대로 세고, 넘치는 성공(종이팩 3번)은 그 재질 개수까지만.
        모의 시험(배치)·규칙 끔은 예전처럼 전체 개수"""
        dl = list(getattr(self, '_done_list', None) or [])
        if not cfg.get('count_distinct', True) or (self.mock and MOCK.get('layout')):
            return len(dl)
        q = one_each_quota()
        dm = self._done_by_material()
        return sum(min(int(q.get(m, 0)), dm.get(m, 0)) for m in q)

    def exam_target_n(self):
        """이번 판 목표 개수: 모의 시험 = 배치 물체 수 / 실제 시험 = 세트 (small 3 · full 6)"""
        return len(MOCK['layout']) if self.mock and MOCK.get('layout') else exam_n()

    def exam_complete(self, objs):
        """시험 완료 = 색종이에 놓은 것이 '확인된' 물체 수 ≥ 목표. 또는 화면에서 맞는 색종이 안 물체가 목표만큼이고 책상 위 후보가 없음"""
        need = self.exam_target_n()
        got = self._confirmed_n()          # 12-09: 같은 종류 중복 성공은 한 번만
        if got >= need:
            return True, got, need, '확인된 성공'
        zone_ok = [o for o in objs if not o.get('is_zone') and 'x' in o and o.get('in_zone') and o['in_zone'] == o.get('category')]
        left = [o for o in objs if not o.get('is_zone') and 'x' in o and not o.get('in_zone') and o.get('pickable', o.get('in_workspace'))]
        if len(zone_ok) >= need and not left:
            return True, len(zone_ok), need, '화면의 맞는 색종이 안 물체'
        return False, got, need, ''

    def apply_pending_learn(self, aid, verdict):
        """들기 확인 없이 놓은 시도의 학습을 최종 확인 결과로: 구역(맞든 틀리든) 안 = 집기 성공, 원래 자리에 남음 = 실패"""
        p = self.pending_learn.pop(aid, None)
        if not p or verdict not in ('zone', 'wrong', 'left'):
            if p and verdict == 'unseen':
                self.pending_learn[aid] = p          # 아직 모름 → 다음 확인까지 보류
            return
        o, rec, cc, (x0, y0, gx, gy) = p
        ok = verdict in ('zone', 'wrong')
        self._variant(o, rec, ok)
        self._learn(o, cc, x0, y0, gx, gy, ok)
        self.log(event=f"집기 학습 반영 ({'성공' if ok else '실패'} — 위 카메라 최종 확인)", obj=o['name'], aid=aid)

    # ---- 이번 판 물체 번호 (tid): 같은 이름의 서로 다른 물체(컵 2개 등)를 이름 대신 번호로 구분
    def assign_tids(self, objs):
        """관측마다 물체를 지난 위치와 1:1 로 짝지어 번호 유지. 가까우면(track_cm) 같은 물체,
        조금 밀렸으면(track_far_cm) 이름이 같을 때만 같은 물체, 아니면 새 번호"""
        tr = self.tracks
        cand = [o for o in objs if not o.get('is_zone') and 'x' in o]
        near_cm, far_cm = float(cfg.get('track_cm', 5.0)), float(cfg.get('track_far_cm', 8.0))
        done_o, done_t = set(), set()
        for d, i, j in sorted((math.hypot(o['x'] - t['x'], o['y'] - t['y']), i, j)
                              for i, o in enumerate(cand) for j, t in enumerate(tr)):
            if i in done_o or j in done_t:
                continue
            if d < near_cm or (d < far_cm and cand[i]['name'] == tr[j]['name']):
                done_o.add(i)
                done_t.add(j)
                cand[i]['tid'] = tr[j]['tid']
                tr[j].update(x=cand[i]['x'], y=cand[i]['y'], name=cand[i]['name'])
        for i, o in enumerate(cand):
            if i not in done_o:
                self._tid_n = getattr(self, '_tid_n', 0) + 1
                o['tid'] = f"#{self._tid_n}"
                tr.append({'tid': o['tid'], 'x': o['x'], 'y': o['y'], 'name': o['name']})
        return objs

    def blob_target(self, objs, failed_spots=()):
        """인식은 안 됐는데 빈 테이블 사진과 달라진 덩어리 → 남은 이름(1개씩 짝짓기 기준)으로 추정해 집기 대상 하나.
        one_each 를 켰을 때만, 덩어리 크기가 물체 크기 범위 안일 때만. 없으면 None"""
        oc, bc = cfg.get('one_each', {}) or {}, cfg.get('blob_pick', {}) or {}
        if not oc.get('enabled') or not bc.get('enabled', True):
            return None
        classes = one_each_classes()
        if oc.get('mode', 'material') == 'class':
            present = {o['name'] for o in objs if not o.get('is_zone') and o.get('name') in classes} | set(getattr(self, '_done_names', set()))
            missing = [c for c in classes if c not in present]
        else:                                    # 재질별 개수: 보이는 것(색종이 안 포함)과 이번 판에 옮긴 것 중 큰 쪽
            table, inzone, done = {}, {}, {}
            for o in objs:
                if not o.get('is_zone') and o.get('name') in classes:
                    m = o.get('category') or category_of(o['name'])
                    d_ = inzone if o.get('in_zone') else table
                    d_[m] = d_.get(m, 0) + 1
            for nm in getattr(self, '_done_list', []):
                done[category_of(nm)] = done.get(category_of(nm), 0) + 1
            # 책상 위 물체 + (색종이 안에 보이는 수와 이번 판에 옮긴 수 중 큰 쪽: 놓은 물체가 색종이 안에서 안 보여도 셈)
            short = [m for m, q in one_each_quota().items() if table.get(m, 0) + max(inzone.get(m, 0), done.get(m, 0)) < q]
            missing = [c for c in classes if category_of(c) in short]
        if not missing:
            return None
        ch = table_changes(objs)
        if not ch.get('ref'):
            self.log(event='덩어리 집기 불가 — 빈 테이블 기준 사진이 없어요 (설정: 📷 빈 테이블 기준 저장)')
            return None
        zc = [((z.get('len_cm') or 0) + (z.get('wid_cm') or 0)) / 2 for z in objs if z.get('is_zone') and z.get('len_cm') and z.get('wid_cm')]
        zone_cm = float(np.median(zc)) if zc else None
        for b in ch.get('blobs', []):
            if 'x' not in b:
                continue
            if not in_work_area(b['x'], b['y'], b.get('u'), b.get('v')):
                continue
            if any(math.hypot(b['x'] - fx, b['y'] - fy) < 3 for fx, fy in failed_spots):
                continue
            if any(math.hypot(b['x'] - o['x'], b['y'] - o['y']) < 3 for o in objs if 'x' in o and not o.get('is_zone')):
                continue                         # 이미 인식된 물체 가장자리·그림자
            name, why = None, None
            if b.get('box') and getattr(vision, 'last_img', None) is not None and rule('recover_missing'):
                zd = vision.zoom_detect(vision.last_img, b['box'], conf=float((cfg.get('dup_fix') or {}).get('zoom_conf', 0.25)))
                zb = next(((n_, c_) for n_, c_, _ in zd if n_ in missing), None) or next(((n_, c_) for n_, c_, _ in zd if n_ in cfg['classes']), None)
                if zb:
                    name, why = zb[0], f'확대 재검출 {zb[1]:.2f}'
            if name is None:
                name, why = self._blob_llm(b, missing)       # 12-11: YOLO 가 못 찾은 덩어리 → LLM 이 물체인지·재질 판단
                if name is False:
                    continue
            if name is None:
                name, why = blob_guess(b, missing, zone_cm)
            if name is None:
                self.log(event=f'인식 안 된 덩어리 건너뜀 — {why}', x0=b['x'], y0=b['y'])
                continue
            o = {'name': name, 'category': category_of(name), 'conf': 0.0, 'x': b['x'], 'y': b['y'], 'u': b['u'], 'v': b['v'],
                 'box': b.get('box'), 'r': round(math.hypot(b['x'], b['y']), 1), 'axis_table': None, 'aspect': b.get('aspect'),
                 'len_cm': b.get('len_cm'), 'wid_cm': b.get('wid_cm'), 'in_workspace': True, 'pickable': True, 'in_zone': None,
                 'blob': {'why': why, 'missing': list(missing), 'area': b['area']}}
            self.assign_tids([o])
            return o
        return None

    def _blob_llm(self, b, missing):
        """12-11: 빈 테이블과 다른 덩어리(YOLO 가 못 찾은 물체 후보, 예: 학습 안 한 검은 비닐)를 LLM 에 물어봄.
        위치는 사진 비교(정확), 판단만 LLM. 반환 (이름, 이유) / (False, None)=LLM 이 물체 아님·모름 → 건너뜀 / (None, None)=LLM 못 씀 → 예전 방식
        판마다 blob_llm_max(기본 2)번까지, LLM 재질 보조가 켜져 있을 때만"""
        c = LA.conf_of(cfg)
        lb = cfg.get('blob_llm') or {}
        if not c.get('enabled') or not lb.get('enabled', True) or LLM.busy():
            return None, None
        n_ = getattr(self, '_blob_llm_n', {})
        rid = getattr(self, 'run_id', None) or id(self)
        if n_.get(rid, 0) >= int(lb.get('max', 2)):
            return None, None
        img = getattr(vision, 'last_img', None)
        if img is None or b.get('u') is None:
            return None, None
        n_[rid] = n_.get(rid, 0) + 1
        self._blob_llm_n = n_
        items = [{'id': 1, 'u': b['u'], 'v': b['v'], 'x': b.get('x'), 'y': b.get('y'),
                  'guess': 'nothing (our detector found no object here; it may be a shadow, stain, or an unknown object)'}]
        self.log(event='인식 안 된 덩어리 → LLM 에 물체인지·재질 물어봄', x0=b['x'], y0=b['y'])
        r = LA.ask(cfg, img, items, P('llm'), cv2, tag='blob')
        try:
            llm_log_write(r, items, run=rid, mode='blob')
        except Exception:
            pass
        a = (r.get('answers') or {}).get(1) if r.get('ok') else None
        if not a:
            self.log(event=f"LLM 답 없음 ({r.get('kind') or '?'}, {r.get('sec')}초) → 예전 방식(소거법)", x0=b['x'], y0=b['y'])
            return None, None
        m, cf = a.get('material'), float(a.get('confidence', 0))
        if m not in ('paper', 'vinyl', 'plastic') or cf < float(lb.get('min_conf', 0.5)):
            self.log(event=f"LLM: 물체 아님·모름 ({m}, {cf:.2f}, {r.get('sec')}초) — {a.get('reason', '')[:60]} → 건너뜀", x0=b['x'], y0=b['y'])
            return False, None
        cand = [c_ for c_ in missing if category_of(c_) == m]
        if not cand:
            self.log(event=f"LLM: {CAT_KO.get(m, m)}({cf:.2f}) — 그 재질은 이미 다 참 → 건너뜀", x0=b['x'], y0=b['y'])
            return False, None
        self.log(event=f"LLM: {CAT_KO.get(m, m)} {cf:.2f} ({r.get('sec')}초) — {a.get('reason', '')[:60]} → {cand[0]} 로 집기", x0=b['x'], y0=b['y'])
        return cand[0], f'LLM {m} {cf:.2f}'

    def tid_track(self, tid, x, y):
        """옮긴 물체: 놓은 자리로 번호 위치를 옮겨 둠 (다음 관측에서 같은 번호로 이어짐)"""
        for t in self.tracks:
            if t['tid'] == tid:
                t.update(x=x, y=y)

    def _peek_scan(self, deg):
        """12-08 가려진 물체 찾기: 베이스를 왼쪽 deg° → 멈춰서 hold 초 동안 계속 인식 → 못 찾으면 오른쪽 deg° → 똑같이.
        천천히 돌고(peek_speed_dps), 찾는 즉시 나머지 관측 없이 그 화면의 물체를 돌려줌 → 그 자리에서 바로 집기
        (초기 자세로 돌아가면 팔·그리퍼가 다시 가려서 못 볼 수 있음). 끝까지 못 찾으면 마지막 관측 결과"""
        deg = abs(float(deg or cfg.get('peek_deg', 90)))
        hold = float(cfg.get('peek_hold_s', 4.0))
        vdeg = max(10.0, float(cfg.get('peek_speed_dps', 60)))
        lo, hi = cfg['limits'][0]
        base0 = float(arm.cmd[0])
        objs = []
        for side, sgn in (('왼쪽', 1), ('오른쪽', -1)):
            if self.aborted():
                break
            sv_ = list(arm.cmd)
            sv_[0] = max(lo, min(hi, base0 + sgn * deg))
            self.phase = f"가려진 물체 찾기 — {side} {deg:.0f}°로 천천히 이동"
            ms_ = int(abs(sv_[0] - float(arm.cmd[0])) / vdeg * 1000)
            if not arm.move_and_wait(sv_, max(400, ms_), self.stop_evt, settle=0.6):
                break
            self.phase = f"가려진 물체 찾기 — {side}에서 멈춰서 관측 (최대 {hold:.0f}초)"
            t_h, n_ = time.monotonic(), 0
            while not self.aborted():
                objs, _ = vision.analyze_voted()
                n_ += 1
                cand = [o for o in objs if not o.get('is_zone') and not o.get('in_zone') and 'x' in o]
                if cand:
                    self.log(event=f"가려진 물체 찾기: {side} {deg:.0f}°에서 {len(cand)}개 발견 ("
                                   + ', '.join(o['name'] for o in cand[:4]) + ") → 나머지 관측 없이 이 자리에서 바로 집기")
                    return objs
                if time.monotonic() - t_h >= hold:
                    break
            self.log(event=f"가려진 물체 찾기: {side} {deg:.0f}°에서 {time.monotonic() - t_h:.1f}초 동안 {n_}번 관측 — 못 찾음")
        return objs

    def _left(self):
        """12-08: 남은 시간. 제한 시간이 지나도 멈추지 않음(exam_time.overtime, 기본 켬) → 아주 큰 값.
        타이머 표시·기록은 그대로 실제 남은 시간을 씀"""
        real = self.limit() - self.elapsed()
        if (cfg.get('exam_time') or {}).get('overtime', True):
            if real <= 0 and not getattr(self, '_over_logged', False):
                self._over_logged = True
                self.log(event='제한 시간 지남 → 멈추지 않고 계속 진행 (남은 물체를 끝까지)')
            return 1e6
        return real

    def _edge_reach(self, objs, failed_spots, hard_spots, reach_doubt, edge_try_n):
        """후보에서 빠진 물체 중 '팔이 닿는지 가벼운 검사'만 못 넘은 것: 작업판 안(여유 2cm, 없으면 반경+6cm), 실제 도달 실패 자리 아님"""
        def near(o, spots):
            return any(math.hypot(o['x'] - a, o['y'] - b) < 3 for a, b in spots)
        poly = mat_poly_cm()
        R = float(cfg['workspace_radius']) + 6.0
        best = None
        for o in objs:
            if o.get('is_zone') or 'x' not in o or o.get('in_zone') or o.get('tid') is None or o['x'] <= 0:
                continue
            if o.get('pickable', o.get('in_workspace')) and not near(o, reach_doubt):
                continue                                  # 보통 후보 (다른 이유로 빠진 것)
            if near(o, hard_spots) or (near(o, failed_spots) and not near(o, reach_doubt)):
                continue
            if edge_try_n.get((round(o['x']), round(o['y'])), 0) >= int(cfg.get('edge_reach_tries', 3)):
                continue
            r = math.hypot(o['x'], o['y'])
            if poly is not None:
                if (cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(o['x']), float(o['y'])), True) < -2.0
                        and r > float(cfg['workspace_radius']) + 3.0):
                    continue                              # 작업판 밖이고 멀기까지 함 (판 밖 물건) — 작업판 저장값이 어긋났어도 반경+3cm 안이면 시도
            elif r > R:
                continue
            if r < float(cfg['workspace_min_r']):
                continue
            if best is None or float(o.get('conf', 0)) > float(best.get('conf', 0)):
                best = o
        return best

    def _run(self):
        TRANSIT.evt.clear()
        TRANSIT.reset()
        if TRANSIT.conf()['enabled'] and not self.dry_run and self.mode == 'auto':
            def _pre():
                f_ = TRANSIT.preload()
                c_ = TRANSIT.conf()
                self.log(event=f"옮기는 동안 관측: {'NCNN' if f_ == 'ncnn' else 'PyTorch'} 인식기, "
                               f"{float(c_['interval_ncnn'] if f_ == 'ncnn' else c_['interval_pt']):.1f}초마다"
                               + (f" (NCNN 요청 → {TRANSIT.ncnn_err} → PyTorch 로)" if c_.get('ncnn') and f_ != 'ncnn' else ''))
            threading.Thread(target=_pre, daemon=True).start()
        if not self.dry_run and not arm.sim:
            try:
                time.sleep(max(0.0, arm.move_end + 0.15 - time.time()))
                arm.read_all()                       # 12-08: 시작 전 실제 자세 → 첫 이동을 실제 자세 기준으로 (밀렸으면 느리게)
            except Exception:
                pass
        self._over_logged = False
        self._amb_used = {}
        self._kind_used = {}                       # 12-08: 자세 애매로 실패한 물체 → 그때 쓴 자세 (다음엔 반대 자세로)
        self.tracks, self._tid_n = [], 0             # 이번 판 물체 번호 (재시도·미루기·포기는 이름이 아니라 번호로)
        self._done_names = set()                     # 이번 판에 옮긴 이름 (덩어리 집기: 남은 이름 계산)
        self._done_list = []                         # 이번 판에 옮긴 이름 (중복 포함, 재질별 개수 계산)
        self._done_cats = []                         # 12-11: 이번 판에 실제로 놓은 색종이 재질 (_done_list 와 같은 순서)
        vision.run_placed = self._done_list          # 매 관측의 이름 다시 정하기가 '이미 옮긴 자리'를 알게
        vision.run_placed_cats = self._done_cats
        self._unseen_pending = []                    # 12-01: 놓았는데 색종이 안에서 안 보여 확인을 미룬 것
        wait_n = 0                                   # 12-01: 목표 개수가 확인될 때까지 계속 관측한 횟수
        hard_spots = []                              # 12-01: 도달 불가 자리 (다시 후보로 하지 않음)
        reach_doubt, edge_try_n = [], {}             # 12-07: 가벼운 도달 검사만 불통과한 자리 / 그 자리 시도 횟수
        edge_tries, empty_rechecks, blob_tries = {}, 0, 0
        failed_spots, retries, verify = [], {}, None
        pending, hints, fails_by_name = None, [], {}
        spent, deferred, deferred_once, failed_vars = {}, set(), set(), {}
        deferred_n = {}                   # 12-02 물체 번호 → 미룬 횟수 (기록용)
        failed_plans = {}                 # 물체 번호 → 이번 실행에서 실패한 집기 계획 (다음엔 다른 계획)
        failed_pose = {}                  # 12-02 물체 번호 → 실패했을 때의 자세 (다시 봤을 때 자세가 바뀌면 실패 기록 초기화)
        tried_xy, first_secs = [], []                # 재시도 예산: 시도한 자리, 첫 시도에 걸린 시간
        cstats = class_success()                 # 지난 실험 기록의 물체별 성공률·평균 시간
        try:
            while not self.stop_evt.is_set():
                left = self._left()
                if left <= 0:
                    self.log(event='시간 초과')
                    break
                cp_ = cycle_pose_name()
                self.phase = '초기 자세로 이동' if cp_ != cfg['home_pose'] else '관측 자세로 이동'
                self.go_pose(cp_)
                time.sleep(0.6)
                TRANSIT.stop_and_wait()                          # 12-08: 메인 관측 전 옮기는 동안 관측 끝
                peek_ = getattr(self, '_peek', 0) or 0
                self._peek = 0
                self.phase = '물체 찾는 중'
                low = getattr(self, '_recheck_low', False)
                if isinstance(low, float):                       # 12-08: 인식 문턱을 이 값(절대)으로
                    detector.conf_scale = max(0.05, low / max(0.05, float(cfg.get('conf', 0.5))))
                else:
                    detector.conf_scale = float(cfg.get('empty_recheck', {}).get('conf_scale', 0.7)) if low else 1.0
                # 12-11: 직전에 놓았지만 아직 확인 전인 물체 → 이번 관측의 이름 바꾸기 규칙(모양·결, 누운 야쿠르트)이 그 자리를 빈 것으로 보지 않게
                vision.run_pending = [(verify.get('name'), verify.get('category'))] if (verify and not self.single) else []
                try:
                    objs = self._peek_scan(peek_) if (peek_ and not self.dry_run) else None
                    if objs is None:
                        objs, _ = vision.analyze_voted()
                finally:
                    detector.conf_scale = 1.0
                    self._recheck_low = False
                    vision.run_pending = []
                self.assign_tids(objs)
                for o_, nm_, e_ in TRANSIT.crosscheck(objs):
                    if not e_.get('logged'):
                        e_['logged'] = True
                        self.log(event=f"재질 애매 — 초기 자세에서 {o_['name']}, 옮기는 동안 {nm_} ({e_['n']}번) → "
                                       + ('LLM 에 물어봄' if LA.conf_of(cfg)['enabled'] else 'LLM 꺼짐 → 지금 인식대로'),
                                 obj=o_['name'], x0=o_['x'], y0=o_['y'])
                self._llm_kick(objs)
                if vision.vote_info.get('insufficient'):       # 새 화면 부족 → '물체 없음'으로 끝내지 말고 다시 관측
                    stalls = getattr(self, '_stalls', 0) + 1
                    self._stalls = stalls
                    self.log(event=f"관측 실패 — {vision.vote_info.get('msg')} → 카메라 다시 연결 후 재관측 ({stalls}/3)")
                    if stalls >= 3:
                        self.log(event='카메라 화면이 계속 멈춰 있어 중단')
                        break
                    try:
                        cams[cfg['detect_camera']].reopen()
                    except Exception:
                        pass
                    time.sleep(1.0)
                    continue
                self._stalls = 0
                amb = [o for o in objs if o.get('resort_check')]
                if amb and not getattr(self, '_resort_rechecked', False):
                    self._resort_rechecked = True              # 틀린 색종이 경계·애매 → 한 번만 더 관측
                    self.log(event='틀린 색종이에 있는 듯한 물체 (경계·애매) → 한 번 더 관측', obj=', '.join(o['name'] for o in amb))
                    time.sleep(0.3)
                    continue
                self._resort_rechecked = False
                for o in amb:
                    self.log(event=f"재분류 보류 — {o['name']} 가 {CAT_KO.get(o['in_zone'])} 색종이 경계에 있거나 재질이 애매해요", obj=o['name'])
                with vision.lock:
                    vision.objects, vision.ts = objs, time.time()
                if self.mock:
                    mock_mark_seen(objs)
                if verify:
                    n0_ = len(getattr(self, '_done_list', None) or [])
                    self.verify_place(verify, objs)
                    verify = None
                    if len(getattr(self, '_done_list', None) or []) > n0_ and not self.single and not self.dry_run:
                        self._rename_after_confirm(objs)
                if not self.single and not self.dry_run:
                    # 12-01: 시험은 목표 개수(small 3 · full 6 · 모의 = 배치 수)가 '색종이에 놓은 것으로 확인'됐을 때만 끝남
                    self._reconcile_unseen(objs)
                    done_, got_, need_, by_ = self.exam_complete(objs)
                    if done_:
                        self.log(event=f'시험 완료 — {by_} {got_}/{need_}개 (남은 재질: {self.remaining_text()})', done_n=got_, need_n=need_)
                        break
                left = self._left()       # 관측에 걸린 시간 반영해서 다시
                if left <= cfg.get('min_start_left_s', 8):
                    self.log(event=f'시간 종료 — 남은 {max(0, left):.1f}초로는 새 집기를 시작하지 않음')
                    break
                if pending is not None:          # 직전 실패의 원인을 지금 화면으로 판정 → 재시도 방식 결정
                    h = self.classify_fail(pending, objs)
                    if h:
                        hints.append(h)
                    pending = None
                cands = [o for o in objs if o.get('pickable', o.get('in_workspace')) and 'x' in o
                         and not any(math.hypot(o['x'] - fx, o['y'] - fy) < 3 for fx, fy in failed_spots)]
                if not self.single and not self.dry_run and exam_set_name() == 'full' and not task2_on():
                    cands = self._guard_done_names(objs, cands)
                # 색종이 가장자리 밖에 걸친 물체: 다시 옮기기는 번호당 zone_edge_retry 번까지 (계속 같은 자리 맴돌기 방지)
                for o in [o for o in cands if o.get('zone_edge')]:
                    if edge_tries.get(o['tid'], 0) >= int(cfg.get('zone_edge_retry', 1)):
                        cands.remove(o)
                vd_ = getattr(self, '_verify_defer', None) or []
                if vd_:
                    self._verify_defer = []
                    for nm_, vx_, vy_ in vd_:
                        for c_ in cands:
                            d_ = math.hypot(c_['x'] - vx_, c_['y'] - vy_)
                            if c_['tid'] not in deferred and ((c_.get('name') == nm_ and d_ < 12.0) or d_ < 3.0):
                                deferred.add(c_['tid'])
                                self.log(event=f"집은 뒤 확인 실패 → 미룸: {c_['name']} — 다른 물체를 먼저 해 본 뒤 다시", obj=c_['name'])
                if cfg.get('skip_placed_near_zone', True):
                    # 12-09: 이미 성공한 종류와 같은 이름이 그 색종이 가까이(7cm) 있으면 = 놓은 물체가 색종이 가장자리 밖에 걸친 것 → 다시 집지 않음
                    done_ = set(getattr(self, '_done_list', None) or [])
                    rem_ = self.remaining_by_material()
                    for c_ in list(cands):
                        z_ = ZONES.get(category_of(c_['name'])) if (c_.get('name') in done_ and rem_.get(category_of(c_['name']), 0) == 0) else None
                        if z_ and z_.get('x') is not None and math.hypot(c_['x'] - z_['x'], c_['y'] - z_['y']) < float(cfg.get('placed_near_zone_cm', 7.0)):
                            cands.remove(c_)
                            if c_['tid'] not in getattr(self, '_skip_logged', set()):
                                self._skip_logged = getattr(self, '_skip_logged', set()) | {c_['tid']}
                                self.log(event=f"{c_['name']} 이(가) 이미 성공한 종류이고 색종이 옆({math.hypot(c_['x'] - z_['x'], c_['y'] - z_['y']):.1f}cm)에 있음 → 놓은 물체로 보고 다시 집지 않음", obj=c_['name'])
                ranked = rank_candidates(cands, objs, cstats, deferred)
                for o, why in ranked['dropped']:
                    failed_spots.append((o['x'], o['y']))
                    if '닿지 않아' in why or '그리퍼 최대' in why:   # 12-07: 폭 검사로 빠진 것도 (상자는 꼬집기 등으로 잡힘) 마지막에 직접 시도
                        reach_doubt.append((o['x'], o['y']))
                    self.log(event='제외', obj=o['name'], x0=o['x'], y0=o['y'], err=why)
                order = ranked['order']
                if order and order[0].get('block_first'):
                    bf_ = order[0]['block_first']
                    key_ = (order[0].get('tid'), bf_.get('before'))
                    if key_ not in getattr(self, '_bf_logged', set()):
                        self._bf_logged = getattr(self, '_bf_logged', set()) | {key_}
                        self.log(event=f"{order[0]['name']} 먼저 — {bf_['before']}을(를) 집을 때 걸림 ({bf_['why']}) → 가로막는 높은 물체 먼저",
                                 obj=order[0]['name'])
                order = self._llm_order(order, objs)
                if order and order[0]['tid'] in deferred:          # 남은 게 미룬 물체뿐
                    if left < cfg.get('defer_min_left_s', 12):
                        self.log(event=f'시간 부족 — 미룬 물체 {len(order)}개 남김', obj=', '.join(o['name'] for o in order))
                        break
                    # 12-02: 다른 물체를 다 해 본 뒤 → 미룬 물체를 모두 다시 후보로 (먼저 미룬 것부터, 각 3번까지)
                    self.log(event=f"다른 물체를 다 해 봄 → 미룬 물체 다시 시도 ({', '.join(o['name'] for o in order if o['tid'] in deferred)})",
                             obj=order[0]['name'], tid=order[0]['tid'])
                    deferred.clear()
                if not order and not self.single and cfg.get('edge_reach_try', False) and rule('edge_reach'):   # 12-08 기본 끔 (폭·도달 제외가 없어 필요 없음)
                    # 12-07: 다른 후보가 없으면 '가벼운 도달 검사'(접근 높이 기준)만 못 넘은 작업판 안 물체를 직접 시도
                    #   (집기 시험으로는 잡히는데 자동 분류에서 계속 관측만 하던 문제 — 예: 먼 오른쪽 종이팩 (23, -15))
                    eo = self._edge_reach(objs, failed_spots, hard_spots, reach_doubt, edge_try_n)
                    if eo is not None:
                        k_e = (round(eo['x']), round(eo['y']))
                        edge_try_n[k_e] = edge_try_n.get(k_e, 0) + 1
                        self.log(event=f"닿는지 애매한 물체 직접 시도 {edge_try_n[k_e]}/{int(cfg.get('edge_reach_tries', 3))} — "
                                       f"{eo['name']} ({eo['x']}, {eo['y']}), 로봇에서 {math.hypot(eo['x'], eo['y']):.1f}cm",
                                 obj=eo['name'], x0=eo['x'], y0=eo['y'], tid=eo.get('tid'))
                        order = [eo]
                if not order and not self.single and not self.dry_run:
                    mo, me = TRANSIT.target(objs, list(failed_spots) + list(hard_spots))
                    if mo is not None:
                        self.assign_tids([mo])
                        self.log(event=f"후보 없음 → 옮기는 동안 {me['n']}번 본 물체를 바로 집기 (초기 자세에선 팔에 가려짐): "
                                       f"{mo['name']} ({mo['x']}, {mo['y']})", obj=mo['name'], x0=mo['x'], y0=mo['y'], tid=mo.get('tid'))
                        order = [mo]
                if not order and blob_tries < int((cfg.get('blob_pick', {}) or {}).get('max_tries', 3)):
                    bo = self.blob_target(objs, failed_spots)      # 1개씩 짝짓기를 켰을 때만: 인식 안 된 덩어리를 남은 이름으로
                    if bo is not None:
                        blob_tries += 1
                        self.log(event=f"인식 안 된 덩어리 → {bo['name']} 로 추정해 집기 ({bo['blob']['why']}, 남은 이름 {', '.join(bo['blob']['missing'])})",
                                 obj=bo['name'], x0=bo['x'], y0=bo['y'], tid=bo['tid'])
                        order = [bo]
                if not order:
                    # '남은 물체 없음' → 바로 끝내지 않음: 색종이 안에서 확인된 물체 수가 시험 물체 수보다 적고 시간이 남으면
                    # 인식 문턱을 낮추고 빈 테이블 사진과 비교해 한 번 더 관측 (예전엔 후보가 한 번 비면 시간이 남아도 끝남)
                    exp_n = len(MOCK['layout']) if self.mock and MOCK.get('layout') else exam_n()
                    in_n = sum(1 for o in objs if not o.get('is_zone') and o.get('in_zone'))
                    er = cfg.get('empty_recheck', {})
                    ch = table_changes(objs)
                    lv_ = [float(v) for v in (er.get('conf_levels') or [0.35, 0.2])]   # 12-08: 문턱을 확확 낮춤 (기본 0.5 → 0.35 → 0.2)
                    if (in_n < exp_n and empty_rechecks < len(lv_) and not self.single
                            and self._left() > cfg.get('min_start_left_s', 8) + 5):
                        empty_rechecks += 1
                        self._recheck_low = lv_[empty_rechecks - 1]
                        self.log(event=f"후보 없음 — 색종이 안 확인 {in_n}/{exp_n}개 → 인식 문턱 {self._recheck_low} 로 낮춰 다시 관측 ({empty_rechecks}/{len(lv_)})"
                                       + (f" · 빈 테이블과 다른 곳 {len(ch['blobs'])}곳 (인식 안 됨)" if ch.get('blobs') else
                                          ' · 빈 테이블 사진 없음' if not ch.get('ref') else ''), changes=ch.get('blobs'))
                        time.sleep(0.3)
                        continue
                    got_n = self._confirmed_n()
                    if (not self.single and not self.dry_run and got_n < self.exam_target_n()
                            and self._left() > cfg.get('min_start_left_s', 8) + 5):
                        # 12-01: 확인된 성공이 목표 개수보다 적으면 끝내지 않음 → 포기·미룬 자리도 다시 후보로 하고 계속 관측
                        wait_n += 1
                        if (self.limit() - self.elapsed() < 0 and wait_n > int(cfg.get('overtime_idle_cycles', 8))):
                            # 12-08: 제한 시간이 지난 뒤에도 집을 물체가 계속 안 보이면 끝없이 관측하지 않고 판을 끝냄 (집을 게 보이면 계속 진행)
                            self.log(event=f"제한 시간 지남 + 집을 물체가 {wait_n}번 관측에도 안 보임 → 판 종료 (확인 {got_n}/{self.exam_target_n()}개)")
                            break
                        soft_ = [s_ for s_ in failed_spots if s_ not in hard_spots]
                        if soft_ or deferred:
                            self.log(event=f"후보 없음 — 확인 {got_n}/{self.exam_target_n()}개 → 포기·미룬 물체 {len(soft_) + len(deferred)}개를 다시 후보로")
                            failed_spots, deferred = list(hard_spots), set()
                            retries, fails_by_name, failed_vars, failed_plans = {}, {}, {}, {}
                            failed_pose = {}
                            spent, deferred_once = {}, set()
                        elif wait_n == 1 or wait_n % 5 == 0:
                            self.log(event=f"후보 없음 — 확인 {got_n}/{self.exam_target_n()}개 → 시험 물체가 다 확인될 때까지 계속 관측 ({wait_n}번째)"
                                           + (f" · 빈 테이블과 다른 곳 {len(ch['blobs'])}곳" if ch.get('blobs') else ''), changes=ch.get('blobs'))
                        self._recheck_low = lv_[-1]                    # 12-08: 계속 관측은 가장 낮은 문턱으로
                        if cfg.get('peek_occlusion', True) and not soft_ and not deferred:
                            # 12-08: 다 해 봤는데도 안 보임 → 로봇 가까이 그리퍼에 가려졌을 수 있음: 좌·우로 번갈아 비켜서 관측
                            self._peek = float(cfg.get('peek_deg', 90))      # 다음 관측: 왼쪽 → 오른쪽 차례로 (찾으면 바로 멈춤)
                        time.sleep(1.0)
                        continue
                    self.log(event=f"남은 물체 없음 (색종이 안 확인 {in_n}/{exp_n}개)"
                                   + (f" · ⚠ 빈 테이블과 다른 곳 {len(ch['blobs'])}곳이 인식되지 않음 — 처음 보는 물체일 수 있어요" if ch.get('blobs') else ''),
                             changes=ch.get('blobs'))
                    break
                wait_n = 0
                empty_rechecks = 0
                o = order[0]
                if self._left() <= cfg.get('min_start_left_s', 8):   # 새 동작 직전 한 번 더
                    self.log(event='시간 종료 — 새 집기 시작 안 함')
                    break
                self.target = {k: o[k] for k in ('name', 'category', 'x', 'y', 'conf')}
                hint = next((dict(h) for h in reversed(hints)
                             if math.hypot(h['x'] - o['x'], h['y'] - o['y']) < 4 and h['name'] == o['name']), None) or {}
                hint['exclude'] = list(failed_vars.get(o['tid'], []))      # 이번 실행에서 '이 물체'에 실패한 집기 방식은 빼기
                fp_ = failed_pose.get(o['tid'])
                if fp_ is not None and exam_pose(o) != fp_:
                    # 12-02: 다시 본 화면에서 자세가 바뀌었으면(예: 선 → 누움) 지난 자세에서 실패한 계획 기록은 버리고 새 자세로 처음부터
                    self.log(event=f"자세 바뀜 ({fp_} → {exam_pose(o)}) → 새 자세 기준으로 처음 시도부터", obj=o['name'])
                    failed_plans.pop(o['tid'], None)
                    failed_vars.pop(o['tid'], None)
                    failed_pose.pop(o['tid'], None)
                hint['exclude_plan'] = list(failed_plans.get(o['tid'], []))   # 실패한 자세 계획(벽 잡기 등)도 빼기 → 다른 자세를 가정해 다시
                first_try = not any(math.hypot(o['x'] - tx, o['y'] - ty) < 3 for tx, ty in tried_xy)
                zone_before = [(z['x'], z['y'], z['name'], z['in_zone']) for z in objs if not z.get('is_zone') and z.get('in_zone') and 'x' in z]
                if o.get('zone_edge'):
                    edge_tries[o['tid']] = edge_tries.get(o['tid'], 0) + 1
                if ((o.get('pose_unsure') or o.get('pose_by') == 'llm') and cfg.get('pose_alt_on_repeat', True) and o.get('tid') in self._amb_used
                        and o['name'] in (cfg.get('pose_alt_classes') or ['yakult', 'yogurt_cup'])):
                    # 12-08: 다시 봐도 자세 애매 → 지난번(기본 규칙)과 반대 자세로 (예: 선 병으로 실패 → 누운 병으로)
                    alt_ = not self._amb_used[o['tid']]
                    set_pose(o, alt_, 'alt')
                    o['pose_alt'] = True
                    self.log(event=f"자세 또 애매 — {o['name']}: 지난번 {'누움' if not alt_ else '섬'} 으로 실패 → 이번엔 {'누움' if alt_ else '섬'} 으로 시도", obj=o['name'])
                kd_ = getattr(self, '_kind_used', None)
                if kd_ is None:
                    kd_ = self._kind_used = {}
                if ((o.get('kind_unsure') or o.get('kind_by') == 'llm') and o.get('tid') in kd_ and o.get('cup') is not None and not o.get('lying')
                        and cfg.get('pose_alt_on_repeat', True)):
                    # 12-08: 선 컵 입구 위/뒤집힘을 또 모르면(또는 LLM 답으로 실패) 지난번과 반대로 (뒤집힘으로 실패 → 입구 위(벽 잡기))
                    o['cup']['kind'] = 'inverted' if kd_[o['tid']] == 'upright' else 'upright'
                    o['kind_unsure'] = False
                    o['kind_alt'] = True
                    self.log(event=f"컵 방향 또 애매 — 지난번 {'입구 위' if kd_[o['tid']] == 'upright' else '뒤집힘'} 으로 실패 → 이번엔 "
                                   f"{'입구 위(벽 잡기)' if o['cup']['kind'] == 'upright' else '뒤집힘'} 으로", obj=o['name'])
                kamb_ = bool(o.get('kind_unsure') or o.get('kind_alt') or o.get('kind_by') == 'llm') and o.get('cup') is not None
                kused_ = (o.get('cup') or {}).get('kind') or 'inverted'
                amb_now_ = bool(o.get('pose_unsure') or o.get('pose_alt') or o.get('pose_by') == 'llm')
                rec = self.pick_one(o, 'bin', hint)
                if not rec.get('ok'):
                    self._retry_sq(o['name'], add=True)
                if amb_now_ and not rec.get('ok') and o.get('tid') is not None:
                    self._amb_used[o['tid']] = bool(rec.get('lying'))
                if kamb_ and not rec.get('ok') and o.get('tid') is not None:
                    kd_[o['tid']] = 'upright' if rec.get('plan') == 'wall' else kused_
                if o.get('blob'):
                    rec['blob'] = o['blob']
                if rec.get('ok') and (self.dry_run or self.single):
                    self._done_names.add(rec.get('obj') or o['name'])
                    self._done_list.append(rec.get('obj') or o['name'])
                # 12-01: 그 밖에는 '완료'라도 다음 관측(초기 자세에서 다시 본 화면)에서 확인된 뒤에만 옮긴 것으로 셈
                #        (예전: 못 집었는데 완료로 나오면 그 이름이 '이미 옮김'으로 들어가 소거법이 남은 물체 이름을 바꿈)
                tried_xy.append((o['x'], o['y']))
                if first_try:
                    first_secs.append(rec.get('sec', 0))
                if self.stop_evt.is_set():
                    break
                k_ = o['tid']
                spent[k_] = spent.get(k_, 0) + rec.get('sec', 0)
                if rec.get('released') and (rec.get('drop_slot') or {}).get('x') is not None:
                    self.tid_track(k_, rec['drop_slot']['x'], rec['drop_slot']['y'])
                if not rec['ok'] and rec.get('released') and not self.dry_run:
                    # '놓기 미확인': 놓긴 했으니 다음 관측에서 위 카메라로 어디 있는지 확인 (채점은 그 확인으로)
                    verify = {'name': rec['obj'], 'category': rec['category'], 'x0': o['x'], 'y0': o['y'], 'rec': rec,
                              'zone_before': zone_before}
                if not rec['ok']:
                    retries[k_] = retries.get(k_, 0) + 1       # 물체별 재시도 횟수는 번호로 (밀려도 이어서 셈)
                    fails_by_name[k_] = fails_by_name.get(k_, 0) + 1
                    if rec.get('variant'):
                        failed_vars.setdefault(k_, []).append(rec['variant'])
                    if rec.get('plan') and rec['plan'] != 'base' and rec.get('stage') not in ('도달 불가',):
                        failed_plans.setdefault(k_, []).append(rec['plan'])
                    failed_pose[k_] = rec.get('exam_pose')
                    self.log(event=f"실패({rec.get('stage')}) → 초기 자세로 돌아가 위치·자세·방향을 다시 보고 다시 시도"
                                   + (f" (다음: {'꼬집기' if rec['plan'] == 'box_flat' else '똑바로'})" if str(rec.get('plan', '')).startswith('box_') else '')
                                   + (' · 바닥 잡기 실패 → 이 물체는 다음부터 예전 방식' if rec.get('plan') == 'box_low' else ''),
                             obj=o['name'])
                    if rec.get('fail_o'):
                        pending = rec                  # 다음 관측 때 원인 판정
                    # 남은 시간에 맞춘 재시도 예산: 아직 안 해 본 물체들의 첫 시도 시간 + 끝 여유를 먼저 떼어 둠
                    untried = [c for c in order[1:] if not any(math.hypot(c['x'] - tx, c['y'] - ty) < 3 for tx, ty in tried_xy)]
                    left_now = self._left()
                    avg_first = (float(np.mean(first_secs)) if first_secs else
                                 float(np.mean([cstats.get(c['name'], {}).get('sec', 30.0) for c in untried])) if untried else 30.0)
                    margin = cfg.get('end_margin_s', 10)
                    est = max(rec.get('sec', 0), 5.0)
                    budget, _ = retry_budget(left_now, len(untried), avg_first, margin, est)
                    rec_budget = {'left': round(left_now), 'untried': len(untried), 'avg_first': round(avg_first, 1),
                                  'margin': margin, 'budget': round(budget), 'est_retry': round(est)}
                    budget_defer = (bool(cfg.get('defer_by_time', False)) and bool(untried) and budget < est
                                    and not rec['stage'].startswith('도달'))   # 12-02 기본 끔: 시간보다 '3번 실패'로 미룸
                    if budget_defer and k_ not in deferred:
                        deferred.add(k_)
                        self.log(event=f"재시도 예산: 남은 {left_now:.0f}초 − 여유 {margin}초 − 미시도 {len(untried)}개×{avg_first:.0f}초 "
                                       f"= {budget:.0f}초 < 이 물체 재시도 예상 {est:.0f}초 → 안 해 본 물체 먼저", obj=o['name'], budget=rec_budget)
                    elif untried and cfg.get('defer_by_time', False):
                        self.log(event=f"재시도 예산 {budget:.0f}초 (남은 {left_now:.0f} − 여유 {margin} − 미시도 {len(untried)}×{avg_first:.0f}) → 다시 시도 가능",
                                 obj=o['name'], budget=rec_budget)
                    if rec['stage'].startswith('도달') or rec['stage'] == '건너뜀':
                        failed_spots.append((o['x'], o['y']))
                        if rec['stage'].startswith('도달'):
                            hard_spots.append((o['x'], o['y']))     # 팔이 안 닿는 자리: 계속 관측할 때도 다시 후보로 안 함
                    else:
                        # 12-02 기본 규칙: 한 물체를 defer_after_fails(3)번 연속 실패하면 미룸 → 다른 물체를 먼저 (각자 3번까지) 해 보고,
                        #   다 해 본 뒤 남은 시간에 미룬 물체를 다시 (다시 3번 → 또 미룸 …). 포기하지 않고 시간 끝까지 돌아가며 시도
                        #   (예전: 50초를 쓰거나 3번 실패하면 미루고, 미룬 뒤 또 막히면 포기)
                        lim_f = max(1, int(cfg.get('defer_after_fails', 1)))   # 12-07 기본 1: 한 번 실패하면 바로 다른 물체 먼저
                        t_def = bool(cfg.get('defer_by_time', False)) and spent[k_] > cfg.get('time_per_object_s', 50)
                        if fails_by_name[k_] >= lim_f or t_def:
                            deferred.add(k_)
                            deferred_n[k_] = deferred_n.get(k_, 0) + 1
                            fails_by_name[k_] = 0
                            if len(failed_vars.get(k_, [])) >= 3:   # 12-07: 1번 실패에 미뤄도 실패한 방식은 기억 → 다시 올 때 다른 방식 (3개 다 해 봤으면 처음부터)
                                failed_vars.pop(k_, None)
                            self.log(event=(f"{lim_f}번 실패 → 미룸 ({deferred_n[k_]}번째): 다른 물체를 먼저 (각 {lim_f}번까지) 해 본 뒤 다시"
                                            if not t_def else f"미룸 — {spent[k_]:.0f}초 사용, 다른 물체 먼저"), obj=o['name'], tid=k_)
                else:
                    if not self.dry_run:
                        verify = {'name': rec['obj'], 'category': rec['category'], 'x0': o['x'], 'y0': o['y'], 'rec': rec,
                                  'zone_before': zone_before}
                    if self.single:
                        break
            # 끝나기 전 마지막으로 놓은 물체 확인 (채점용, 정지가 아닐 때)
            if verify and not self.stop_evt.is_set() and not self.single:
                self.phase = '마지막 물체 확인'
                self.go_pose(cycle_pose_name())
                time.sleep(0.6)
                objs, _ = vision.analyze_voted()
                with vision.lock:
                    vision.objects, vision.ts = objs, time.time()
                self.verify_place(verify, objs)
                verify = None
        except Exception as e:
            self.log(event='오류', err=str(e))
            beep('error')
        finally:
            vision.run_placed = []                   # 판이 끝나면 화면 표시용 이름 정하기는 다시 지금 화면만
            vision.run_placed_cats = []
            try:
                ps = self.phase_summary()
                if ps:
                    self.log(event='단계별 시간: ' + ' · '.join(f"{k} {v['sec']}초({v['pct']}%)" for k, v in ps.items()),
                             phase_times=ps)
            except Exception:
                pass
            try:
                end_pose = cfg['init_pose'] if (cfg.get('return_to_init_after_auto') or cycle_pose_name() == cfg['init_pose']) else cfg['home_pose']
                if self.stop_evt.is_set():
                    # 정지 직후에는 복귀 이동도 보내지 않음 (팀원이 손을 넣었을 수 있음) — 다시 시작하거나 [자세로 이동]으로
                    self.log(event='정지 — 팔 복귀 안 함 (필요하면 [자세로 이동])')
                else:
                    if not self.dry_run and end_pose in poses():
                        arm.move_and_wait(poses()[end_pose], cfg['move_ms'])
                    self.log(event='팔 복귀')
            except Exception:
                pass
            if self.mock:
                try:
                    mock_score(self)
                except Exception as e:
                    self.log(event='모의 시험 채점 오류', err=str(e))
                mock_ab_restore()
                self.mock = False
            self.phase = '대기'
            self.target = None
            self.running = False
            if not self.dry_run:
                beep('end')


STAGE_SCORE = [('맞는 구역', 1.0), ('구역에 놓음', 0.8), ('들어 올림', 0.6), ('집기 시도', 0.3), ('시도 못 함', 0.0)]


def mock_score(a=None, run=None):
    """모의 시험 채점 (run 을 주면 저장해 둔 판을 다시 채점 — 사람 판독 반영) — 배치의 물체마다(번호) 사람이 정한 정답 구역과 실제 시각으로:
    맞는 구역 1.0 / 다른 구역 0.8 / 들어 올렸다 떨어뜨림 0.6 / 쥐어 봄 0.3 / 시도 못 함·도달 불가 0.
    360초(time_limit_s) 뒤에 놓은 것은 점수에서 뺌. 시도는 이름이 아니라 위치로 배치 물체와 짝지음"""
    if run:
        H, items, meta = list(run['history']), run['layout'], run['meta']
        lim = float(meta.get('limit', cfg['time_limit_s']))
    else:
        H, items = list(a.history), MOCK['layout']
        lim = float(a.limit()) if hasattr(a, 'limit') else float(cfg['time_limit_s'])
        meta = {'id': MOCK.get('id'), 'when': datetime.now().strftime('%m-%d %H:%M'), 'time_s': round(time.time() - a.t_start, 1),
                'limit': lim, 'set': MOCK.get('set'), 'seed': MOCK.get('seed'), 'layout_id': MOCK.get('layout_id'),
                'ab': (MOCK.get('running_ab') or {}).get('label'), 'ab_name': (MOCK.get('running_ab') or {}).get('name'),
                'act': {'ensemble': cfg['act'].get('ensemble', True), 'query_every': cfg['act'].get('query_every'),
                        'classes': list(cfg['act']['enabled_classes'])},
                'open_vocab': bool(cfg['open_vocab'].get('enabled')),
                'phase_times': a.phase_summary() if hasattr(a, 'phase_summary') else {}}
    def num(v):
        try:
            v = float(v)
            return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None
    try:
        lim = float(lim)
    except (TypeError, ValueError):
        lim = float(cfg['time_limit_s'])
    # 기록 값 정리: 시각·위치가 빠지거나 None·문자열이어도 채점이 멈추지 않게 (예전엔 경계 입력 일부에서 예외)
    tries = []
    for h in H:
        if not isinstance(h, dict) or h.get('event') != '시도':
            continue
        r = dict(h)
        for k_ in ('t_start', 't_release', 't_lift', 't_lift_cmd', 't_close', 'x0', 'y0'):
            r[k_] = num(r.get(k_))
        r['sec'] = num(r.get('sec')) or 0.0
        tries.append(r)
    confirms = {h['aid']: h for h in H if isinstance(h, dict) and h.get('confirm') and h.get('aid') is not None}
    in_t = lambda r, k_: r.get(k_) is not None and r[k_] <= lim        # 360초 안에 일어난 일인지
    match_cm = cfg.get('mock_match_cm', 6.0)
    by_item = {it['i']: [] for it in items}
    name_map, extra = {}, []
    bound_items = {}                       # 배치점 → 짝지은 물체 번호 (한 배치점엔 한 물체만)
    # 시도를 시간순으로: 물체 번호(tid)가 처음 나온 시도에서 '번호 → 배치점'을 고정하고, 같은 번호의 다음 시도는 위치와 상관없이 그 배치점으로
    # (예전엔 가까운 배치점을 먼저 골라서, 밀린 1번 컵의 재시도가 2번 컵 자리 점수로 넘어갔음)
    for r in sorted(tries, key=lambda r: (r['t_start'] is None, r['t_start'] or 0)):
        key_ = r.get('tid') or (('name', r.get('obj')) if sum(1 for it in items if it.get('name') == r.get('obj')) == 1 else None)
        if key_ is not None and key_ in name_map:
            by_item[name_map[key_]['i']].append(r)
            continue
        best = None
        if r['x0'] is not None and r['y0'] is not None:
            near = sorted((math.hypot(r['x0'] - it['x'], r['y0'] - it['y']), k_i) for k_i, it in enumerate(items))
            near = [(d, k_i) for d, k_i in near if d < match_cm]
            free = [(d, k_i) for d, k_i in near if items[k_i]['i'] not in bound_items]   # 다른 번호가 이미 차지한 배치점은 제외
            # 번호가 있는데 가까운 빈 배치점이 없으면 '매칭 불명' (예전엔 이미 쓴 배치점을 다시 골라 #1·#2 가 한 자리로 합쳐짐)
            pick_ = (free if key_ is not None else (free or near))[:1]
            if pick_:
                best = items[pick_[0][1]]
            elif near and key_ is not None:
                r['_unmatched'] = f"가까운 배치점({', '.join(str(items[k_i]['i'] + 1) for _, k_i in near)}번)은 이미 다른 번호({', '.join(str(bound_items[items[k_i]['i']]) for _, k_i in near)})"
        if best is None:
            extra.append(r)
            continue
        if key_ is not None:
            name_map[key_] = best
            bound_items.setdefault(best['i'], key_)
        by_item[best['i']].append(r)
    rows = []
    for it in items:
        rs = sorted(by_item[it['i']], key=lambda r: (r['t_start'] is None, r['t_start'] or 0))
        truth = it.get('truth')
        rs_in = [r for r in rs if r['t_start'] is None or r['t_start'] <= lim]       # 360초 안에 시작한 시도
        # 놓은 시도 (360초 안): 성공 기록이든 '놓기 미확인'이든 실제로 그리퍼를 연 것
        rel = [r for r in rs if in_t(r, 't_release')]
        rel = [r for r in rel if (confirms.get(r.get('aid')) or {}).get('confirm') != 'left']   # 원래 자리에 남음 = 못 옮김
        late = [r for r in rs if r['t_release'] is not None and r['t_release'] > lim]
        target = rel[-1].get('category') if rel else None              # 놓으려던(목표) 구역
        confirmed, csrc = None, None                                     # 확인된 최종 구역
        jd = it.get('judge') if isinstance(it.get('judge'), dict) else {}
        lifted = [r for r in rs if in_t(r, 't_lift')]        # 든 것이 '확인'된 시도만
        closed = [r for r in rs if in_t(r, 't_close')]
        late_only = False
        if jd.get('result') == 'zone' and jd.get('zone'):                 # 사람 판독이 가장 우선
            confirmed, csrc = jd.get('zone'), '사람 판독'
            if not rel:
                # 놓은 시각 기록이 없는 시도만 (360초 안에 시작한 것) 인정. 360초 뒤에 놓은 것은 사람이 '구역 안'이라 해도 점수 없음
                # 놓은 시각이 없으면 '시작 + 걸린 시간'이 360초 안일 때만 (끝난 시각을 모르면 인정 안 함)
                cand = [r for r in rs_in if r['t_release'] is None and r['t_start'] is not None and r['sec'] > 0
                        and r['t_start'] + r['sec'] <= lim]
                rel = cand[-1:] if (cand and not late) else []
                late_only = bool(late) and not rel
        elif jd.get('result') == 'dropped':                               # 들었다가 떨어뜨림 (구역 아님)
            rel, csrc = [], '사람 판독'
            # 사람이 '들었다 떨어뜨림'이라 해도 360초 안에 든 증거가 있어야 0.6: 센서 확인(t_lift) 또는 들기 명령(t_lift_cmd)이 360초 안
            # (예전엔 359초 시작·361초 닫기·362초 들기도 0.6 → 이제 0) / 360초 안에 닫기만 했으면 0.3
            lifted = lifted or [r for r in rs_in if in_t(r, 't_lift_cmd')][-1:]
        elif jd.get('result') == 'empty':                                 # 빈손 (들지 못함)
            rel, lifted, csrc = [], [], '사람 판독'
        elif rel:
            c = confirms.get(rel[-1].get('aid')) or {}
            if c.get('placed_zone'):
                confirmed, csrc = c['placed_zone'], '위 카메라 확인'
        status = None
        if rel and confirmed and truth:
            status = 'correct' if confirmed == truth else 'wrong'
            s, why = (1.0, '맞는 구역') if status == 'correct' else (0.8, f"다른 구역 ({CAT_KO.get(confirmed, confirmed)})")
        elif rel and confirmed:
            status, s, why = 'no_truth', None, '정답 구역 미입력'
        elif rel:
            status, s = 'unconfirmed', None
            why = f"놓았지만 어디 있는지 확인 못 함 (목표 {CAT_KO.get(target, target)}) → 판독 필요"
        elif lifted:
            status, s, why = 'lifted', 0.6, ('떨어뜨림 (사람 판독)' if jd.get('result') == 'dropped' else
                                              '든 것은 확인, 못 놓음 (' + (lifted[-1].get('stage') or '360초 안에 못 놓음') + ')')
        elif closed:
            status, s, why = 'closed', 0.3, ('빈손 (사람 판독)' if jd.get('result') == 'empty' else
                                             '쥐어 봤지만 든 것 확인 안 됨 (' + (closed[-1].get('stage') or '') + ')')
        else:
            status, s = 'none', 0.0
            why = ('도달 불가' if any(str(r.get('stage', '')).startswith('도달') for r in rs)
                   else '시도 못 함' if not rs else rs[-1].get('stage') or '실패')
        if late and not rel:
            why = (why or '') + f' · 360초 뒤에 놓음({late[-1]["t_release"]}초) → 점수 없음'
            if late_only:
                why += ' (사람 판독: 구역 안)'
        ftype = None
        if status not in ('correct', 'unconfirmed', 'no_truth'):
            if not it.get('seen') and not rs:
                ftype = '발견 실패'
            elif truth and (status == 'wrong' or (it.get('seen_cat') and it['seen_cat'] != truth)):
                ftype = '재질 오답'
            elif rs and not rel and not late:
                ftype = '집기 실패'
            elif late or not rs:
                ftype = '시간 부족'
        retry_sec = round(sum(r['sec'] for r in rs[1:]), 1)
        # 첫 시도에 든 것이 확인됨 — 360초 안에 시작하고 360초 안에 든 것만 (362초에 시작한 시도는 안 셈)
        first_ok = bool(rs_in) and rs[0] is rs_in[0] and in_t(rs_in[0], 't_lift')
        rows.append({'i': it['i'], 'name': it['name'], 'truth': truth, 'target': target, 'zone': confirmed, 'zone_src': csrc,
                     'status': status, 'score': s, 'why': why, 'fail_type': ftype, 'attempts': len(rs), 'first_lift_ok': first_ok,
                     'sec': round(sum(r['sec'] for r in rs), 1), 'retry_sec': retry_sec,
                     't_release': rel[-1]['t_release'] if rel else None,
                     'aids': [r.get('aid') for r in rs], 'judge': it.get('judge'),
                     'seen': bool(it.get('seen')), 'seen_cat': it.get('seen_cat')})
    scored = [r for r in rows if r['score'] is not None]
    total = round(sum(r['score'] for r in scored), 2)
    ev_t = lambda name: next((h.get('t') for h in reversed(H) if h.get('event') == name), None)
    confirm_ts = [h.get('t') for h in H if h.get('confirm') and h.get('t') is not None]
    res = {'id': meta.get('id'), 'when': meta.get('when'), 'rows': rows, 'total': total,
           'max': len(rows), 'pct': round(100 * total / max(1, len(rows))), 'time_s': meta.get('time_s'),
           'correct': sum(r['status'] == 'correct' for r in rows),            # 확인된 정답만 (A/B·누적 정답률도 이 값)
           'unconfirmed_n': sum(r['status'] == 'unconfirmed' for r in rows),
           'complete': ('확정' if not any(r['status'] in ('unconfirmed', 'no_truth') for r in rows) else '미확정'),
           'all_correct': bool(rows) and all(r['status'] == 'correct' for r in rows),
           'first_lift_ok': sum(r['first_lift_ok'] for r in rows),
           'untried': sum(r['attempts'] == 0 for r in rows),
           'retry_sec': round(sum(r['retry_sec'] for r in rows), 1),
           'unscored': sum(r['status'] == 'no_truth' for r in rows),
           'unconfirmed': sum(r['status'] == 'unconfirmed' for r in rows),
           'after_deadline': sum(1 for r in tries if (r['t_start'] or 0) > lim),
           'extra_attempts': len(extra),
           # 배치점에 못 붙인 시도 (특히 '다른 번호인데 빈 배치점 없음') → 판독 화면에서 사람이 봄
           'unmatched': [{'aid': r.get('aid'), 'tid': r.get('tid'), 'obj': r.get('obj'), 't_start': r.get('t_start'),
                          'x0': r.get('x0'), 'y0': r.get('y0'), 'why': r.get('_unmatched') or '가까운 배치점 없음'} for r in extra],
           't_last_release': max([r['t_release'] for r in rows if r['t_release'] is not None], default=None),
           't_last_confirm': max(confirm_ts) if confirm_ts else None,
           't_return': ev_t('팔 복귀'),
           'fail_types': {k: sum(1 for r in rows if r['fail_type'] == k) for k in ('발견 실패', '재질 오답', '집기 실패', '시간 부족')},
           'judged': sum(1 for r in rows if r.get('judge')),
           **{k: meta.get(k) for k in ('set', 'seed', 'layout_id', 'ab', 'ab_name', 'act', 'open_vocab', 'phase_times')}}
    if run:
        return res
    # 판(배치·기록·조건)을 저장 → 판독 화면에서 사람이 판정하면 다시 채점
    rd = P('mock_runs', meta['id'] or 'unknown')
    os.makedirs(rd, exist_ok=True)
    save_json(os.path.join(rd, 'run.json'), {'layout': items, 'history': H, 'meta': meta})
    MOCK['last'] = res
    MOCK['last_run'] = meta['id']
    with open(P('mock_results.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(res, ensure_ascii=False) + '\n')
    a.log(event=f"모의 시험 끝: 확인 정답 {res['correct']}/{res['max']} · 미확인 {res['unconfirmed']} · 완주 {res['complete']}"
          + f", 점수 {res['pct']}%" + (f", 정답 미입력 {res['unscored']}개" if res['unscored'] else ''))


def mock_snap(aid, kind, img, mark=None, text=None):
    """모의 시험 판독용 사진: mock_runs/<판>/aid<번호>_<pre|lift|post>.jpg"""
    if img is None or not MOCK.get('id') or aid is None:
        return
    try:
        im = img.copy()
        if mark is not None:
            cv2.circle(im, (int(mark[0]), int(mark[1])), 22, (0, 255, 255), 2)
        if text:
            cv2.putText(im, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        rd = P('mock_runs', MOCK['id'])
        os.makedirs(rd, exist_ok=True)
        cv2.imwrite(os.path.join(rd, f'aid{aid}_{kind}.jpg'), cv2.resize(im, (480, int(480 * im.shape[0] / im.shape[1]))),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
    except Exception:
        pass


def mock_rescore(run_id):
    """사람 판독을 반영해 그 판을 다시 채점 → mock_results.jsonl 의 그 줄을 바꿈"""
    rd = P('mock_runs', os.path.basename(run_id))
    run = load_json(os.path.join(rd, 'run.json'), None)
    if not run:
        return None
    res = mock_score(run=run)
    p = P('mock_results.jsonl')
    lines = open(p, encoding='utf-8').read().splitlines() if os.path.exists(p) else []
    out, hit = [], False
    for line in lines:
        try:
            if json.loads(line).get('id') == res['id']:
                line, hit = json.dumps(res, ensure_ascii=False), True
        except Exception:
            pass
        out.append(line)
    if not hit:
        out.append(json.dumps(res, ensure_ascii=False))
    open(p, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    if (MOCK.get('last') or {}).get('id') == res['id']:
        MOCK['last'] = res
    return res


def mock_ab_restore():
    """A/B 로 바꿨던 설정을 원래 값으로, 다음 판은 반대쪽"""
    r = MOCK.get('running_ab')
    if not r:
        return
    if not cfg.clear_overlay() and r.get('restore'):
        cfg.update(r['restore'])
    ab = MOCK['ab']
    ab['next'] = 'B' if r['label'] == 'A' else 'A'
    MOCK['running_ab'] = None


def ab_summary(hist):
    """A/B 비교: 판 수, 360초 안에 맞게 놓은 개수(평균·신뢰구간), 6개 전부 성공한 판, 미시도, 재시도 시간 + 같은 배치끼리 짝"""
    out = {}
    full_n = exam_n()
    for lab in ('A', 'B'):
        hs_all = [h for h in hist if h.get('ab') == lab]
        # 6개 완주판(물체 수 = 시험 수)과 1~2개 연습판을 따로: 비교 통계는 완주판만, 연습판은 개수만 (예전엔 섞여서 1개 연습 성공이 완주처럼 보임)
        hs = [h for h in hs_all if (h.get('max') or 0) >= full_n]
        practice = [h for h in hs_all if (h.get('max') or 0) < full_n]
        if not hs:
            if practice:
                out[lab] = {'name': practice[-1].get('ab_name') or lab, 'runs': 0, 'practice_runs': len(practice),
                            'practice_correct': sum(h.get('correct', 0) for h in practice),
                            'practice_max': sum(h.get('max', 0) for h in practice), 'rate': None, 'ci': [None, None]}
            continue
        k = sum(h.get('correct', 0) for h in hs)
        n = sum(h.get('max', 0) for h in hs)
        out[lab] = {'name': hs[-1].get('ab_name') or lab, 'runs': len(hs), 'correct_avg': round(k / len(hs), 2),
                    'rate': round(100 * k / n, 1) if n else None, 'ci': core.wilson(k, n),
                    'all_correct_runs': sum(1 for h in hs if h.get('all_correct')),
                    'untried_avg': round(sum(h.get('untried', 0) for h in hs) / len(hs), 2),
                    'retry_sec_avg': round(sum(h.get('retry_sec', 0) for h in hs) / len(hs), 1),
                    'practice_runs': len(practice), 'judged_rate': round(sum(1 - (h.get('unconfirmed', 0) / max(1, h.get('max', 1)))
                                                                             for h in hs) / len(hs), 2)}
    # 같은 배치 안에서 시간 순서대로 A·B 를 하나씩 짝 (같은 배치로 A→B 를 두 번 = 2쌍; 예전엔 배치별로 마지막 값만 남아 1쌍)
    pl, pend = [], {}
    for h in hist:
        if not (h.get('ab') in ('A', 'B') and h.get('layout_id')) or (h.get('max') or 0) < full_n:
            continue
        q = pend.setdefault(h['layout_id'], {'A': [], 'B': []})
        other = 'B' if h['ab'] == 'A' else 'A'
        if q[other]:
            o_ = q[other].pop(0)
            pl.append({'layout': h['layout_id'], h['ab']: h.get('correct'), other: o_.get('correct'),
                       'runs': [o_.get('id'), h.get('id')]})
        else:
            q[h['ab']].append(h)
    res = {'by': out, 'pairs': pl, 'pairs_n': len(pl), 'full_n': full_n,
           'a_wins': sum(1 for p in pl if p['A'] > p['B']), 'b_wins': sum(1 for p in pl if p['B'] > p['A']),
           'ties': sum(1 for p in pl if p['A'] == p['B'])}
    if 'A' in out and 'B' in out and out['A']['ci'][0] is not None and out['B']['ci'][0] is not None:
        hi, lo = sorted([out['A'], out['B']], key=lambda v: -(v['rate'] or 0))
        res['overlap'] = hi['ci'][0] <= lo['ci'][1]
    return res


def table_changes(objs=None):
    """빈 테이블 기준 사진(table_empty_ref.png)과 지금 위 카메라 화면 비교 → 색종이·인식된 물체 밖에서 달라진 곳(처음 보는 물체 후보)
    반환: {'ref': 기준 사진 있음, 'blobs': [{'u','v','area','x','y'}]}"""
    er = cfg.get('empty_recheck', {})
    cam = cfg['detect_camera']
    ref = cv2.imread(P('table_empty_ref.png'), cv2.IMREAD_GRAYSCALE)
    if ref is None:
        return {'ref': False, 'blobs': []}
    f = cams[cam].get()
    if f is None or cams[cam].is_fallback():
        return {'ref': True, 'blobs': [], 'no_frame': True}
    g = cv2.cvtColor(calib[cam].undistort(f), cv2.COLOR_BGR2GRAY)
    if g.shape != ref.shape:
        g = cv2.resize(g, (ref.shape[1], ref.shape[0]))
    d = cv2.absdiff(cv2.GaussianBlur(g, (7, 7), 0), cv2.GaussianBlur(ref, (7, 7), 0))
    _, m = cv2.threshold(d, int(er.get('diff_th', 35)), 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    for o in (objs or []):                       # 색종이·이미 인식된 물체 자리는 지움
        if o.get('box') is not None:
            x1, y1, x2, y2 = [int(v) for v in o['box']]
            pad = 8
            m[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad] = 0
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    blobs = []
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < int(er.get('min_area_px', 400)):
            continue
        u, v = float(cen[k][0]), float(cen[k][1])
        xy = calib[cam].px_to_table(u, v) if calib[cam].H is not None else None
        b = {'u': round(u), 'v': round(v), 'area': int(st[k, cv2.CC_STAT_AREA]),
             'box': [int(st[k, cv2.CC_STAT_LEFT]), int(st[k, cv2.CC_STAT_TOP]),
                     int(st[k, cv2.CC_STAT_LEFT] + st[k, cv2.CC_STAT_WIDTH]), int(st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT])]}
        if xy:
            b['x'], b['y'] = round(xy[0], 1), round(xy[1], 1)
        pts = cv2.findNonZero((lab == k).astype(np.uint8))           # 위에서 본 크기 (덩어리 집기: 크기·모양으로 이름 추정)
        if pts is not None and len(pts) >= 5:
            (_, _), (w_, h_), ang_ = cv2.minAreaRect(pts)
            long_px, short_px = max(w_, h_), max(1.0, min(w_, h_))
            b['aspect'] = round(long_px / short_px, 2)
            kk = _cm_per_px(calib[cam], u, v, ang_) if calib[cam].H is not None else None
            if kk:
                b['len_cm'], b['wid_cm'] = round(long_px * kk, 1), round(short_px * kk, 1)
        blobs.append(b)
    return {'ref': True, 'blobs': sorted(blobs, key=lambda b: -b['area'])[:10]}


def match_one_to_one(items, objs, max_cm):
    """가까운 쌍부터 하나씩 짝: 물체 하나는 배치점 하나에만 (예전엔 두 배치점 중간의 물체 하나로 두 자리 모두 '발견')"""
    pairs = sorted((math.hypot(o['x'] - it['x'], o['y'] - it['y']), i, j)
                   for i, it in enumerate(items) for j, o in enumerate(objs))
    used_i, used_j, out = set(), set(), {}
    for d, i, j in pairs:
        if d >= max_cm:
            break
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        out[i] = j
    return out


def mock_mark_seen(objs):
    """관측할 때마다 배치 물체가 보였는지(발견)와 어떤 재질로 봤는지 기록 (배치점과 물체를 1:1 로 짝지음)"""
    cand = [o for o in objs if 'x' in o and not o.get('is_zone')]
    items = MOCK['layout']
    for i, j in match_one_to_one(items, cand, 5.0).items():
        it, o = items[i], cand[j]
        if not it.get('seen'):
            it['seen'], it['seen_cat'], it['seen_name'] = True, o.get('category'), o.get('name')


def mock_registry():
    """시험 2 연습용 물체 목록: {이름: {'category': paper|vinyl|plastic, 'set': 'tune'|'final'}}"""
    return load_json(P('mock_objects.json'), {})


def truth_of(name):
    if name in cfg['classes']:
        return cfg['classes'][name]['category']
    r = mock_registry().get(name)
    return r.get('category') if r else None


def act_start_z(x, y, cc):
    """ACT 시작 높이 (바닥 기준 cm). 시연 [위로] 와 자동 분류 ACT 전환이 같은 값을 씀 → 시연과 실행의 시작 자세가 같음
    반환 (z, 이유): z=None 이면 ACT 를 쓰지 말 것 (물체가 시작 높이에 너무 가깝거나 도달 불가)"""
    ac = cfg['act']
    if ac.get('start_mode', 'fixed') != 'fixed':
        return cc['height'] + cfg['approach_height'], None
    z = float(ac.get('start_z_cm', 16.0))
    h = float(cc.get('height', 0) or 0)
    if h + float(ac.get('start_margin_cm', 2.0)) > z:
        return None, f"물체 높이 {h:.1f}cm 가 ACT 시작 높이 {z:.0f}cm 에 너무 가까움 (더 큰 물체) → 규칙 집기"
    cx, cy = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
    if core.ik_auto(cx, cy, z, cfg['kin'], cfg['limits'])[0] is None:
        return None, f"이 위치({math.hypot(x, y):.0f}cm)에서는 ACT 시작 높이 {z:.0f}cm 에 못 감 → 규칙 집기"
    return z, None


def j4_tilt_sign():
    """4번 서보를 + 로 돌릴 때 그리퍼 끝이 로봇에서 먼 쪽으로 가면 +1, 아니면 -1 (팔 치수 sign 으로)"""
    try:
        return 1.0 if float(cfg['kin']['sign'][3]) > 0 else -1.0
    except Exception:
        return 1.0


def j4_tilt_deg(o):
    """12-11 Y: 누운 종이팩(넓은 면 위)만 4번 서보를 먼 쪽으로 돌릴 각도 (°, 부호 포함). 해당 없으면 0.
    사용자 확인: Pi 조이스틱으로 4번을 2~3번 누른 만큼(이동 step 2° × 2~3 ≈ 4~6°)이면 잡힘 → 기본 5°.
    (예전 W: 거리로 2.6cm 까지 앞으로 → 가로로 놓인 종이팩에서 너무 많이 돌았음)"""
    bg = cfg.get('box_grasp') or {}
    d = float(bg.get('j4_deg', 5))
    if d <= 0 or o.get('name') != 'carton' or o.get('box_face') != 'wide':
        return 0.0
    return j4_tilt_sign() * d


def act_tilt_servos(o, x, y, z):
    """[위로]·ACT 시작 자세에서 누운 종이팩(넓은 면 위)만: 물체 위에 멈춘 뒤 **4번 서보만** j4_tilt_deg 만큼 (1·2·3·5번 그대로).
    반환 (서보 4개, 새 기울기, 돌린 각도) / 해당 없음 (None, None, 0)"""
    off = j4_tilt_deg(o)
    if not off:
        return None, None, 0
    cur = [float(v) for v in arm.cmd[:4]]
    lo, hi = cfg['limits'][3]
    j4 = max(float(lo), min(float(hi), cur[3] + off))
    if abs(j4 - cur[3]) < 0.5:
        return None, None, 0
    sv = cur[:3] + [round(j4, 1)]
    try:
        p1 = float(core.fk(sv, cfg['kin'])[3])
    except Exception:
        p1 = None
    return sv, p1, round(abs(j4 - cur[3]), 1)


_J4_PRIOR = {'t': 0.0, 'v': None}


def j4_prior():
    """12-11 Z: 기록(runs.jsonl)에서 누운 종이팩(넓은 면) 4번 각도·높이 보정 조합별 성공률 → 첫 시도 기본값과 '보통 어느 쪽으로 고치면 됐나'.
    반환 {'deg': 첫 시도 각도, 'dz': 첫 시도 높이 보정, 'dir': +1 먼 쪽 / -1 가까운 쪽, 'n': 기록 수, 'table': [...]} (60초마다 다시 읽음)"""
    if time.time() - _J4_PRIOR['t'] < 60 and _J4_PRIOR['v'] is not None:
        return _J4_PRIOR['v']
    bg = cfg.get('box_grasp') or {}
    d0 = float(bg.get('j4_deg', 5))
    stats, dirs, n = {}, {1: [0, 0], -1: [0, 0]}, 0
    try:
        if os.path.exists(LOG_FILE):
            for line in open(LOG_FILE, encoding='utf-8'):
                if '"j4_applied"' not in line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get('dry_run') or r.get('stage') in ('정지', '건너뜀'):
                    continue
                k = (round(float(r.get('j4_applied') or 0) * 2) / 2, round(float(r.get('j4_dz') or 0) * 2) / 2)
                st = stats.setdefault(k, [0, 0])
                st[0] += 1 if r.get('ok') else 0
                st[1] += 1
                n += 1
                dj = r.get('j4_dir')
                if dj in (1, -1):
                    dirs[dj][0] += 1 if r.get('ok') else 0
                    dirs[dj][1] += 1
    except Exception:
        pass
    best = (d0, 0.0)
    if stats:
        # (성공+1)/(시도+2) — 시도가 적은 조합이 우연히 1/1 로 이기지 않게. 2번 이상 해 본 조합만 후보
        cands = [(v[0] + 1) / (v[1] + 2) for v in stats.values()]
        sc = {k: (v[0] + 1) / (v[1] + 2) for k, v in stats.items() if v[1] >= 2}
        if sc:
            best = max(sc, key=lambda k: (sc[k], -abs(k[0] - d0)))
    dir_ = 1
    if dirs[1][1] + dirs[-1][1] >= 2:
        r1 = (dirs[1][0] + 1) / (dirs[1][1] + 2)
        r2 = (dirs[-1][0] + 1) / (dirs[-1][1] + 2)
        dir_ = 1 if r1 >= r2 else -1
    v = {'deg': float(best[0]), 'dz': float(best[1]), 'dir': dir_, 'n': n,
         'table': sorted([[k[0], k[1], v_[0], v_[1]] for k, v_ in stats.items()], key=lambda t: -t[3])[:8]}
    _J4_PRIOR.update(t=time.time(), v=v)
    return v


def j4_decide(o, prev=None):
    """12-11 Z: 누운 종이팩(넓은 면) 4번 각도(크기, 먼 쪽 +)·집는 높이 보정(cm) 정하기. 해당 없으면 None.
    첫 시도: 기록에서 성공률 가장 높은 조합 (기록 없으면 규칙 값 5°·0cm).
    다시 시도(prev = 지난 시도 각도·높이·실패 증거):
      · 실패 뒤 물체가 로봇에서 멀어짐(≥0.5cm) = 가까운 손가락이 밀었음 = 짧았음 → 4번 + step (먼 쪽)
      · 로봇 쪽으로 끌려옴(≤ -0.5cm) = 먼 손가락이 당겼음 = 길었음 → 4번 − step (가까운 쪽)
      · 제자리인데 내려가다 막힘(손가락이 윗면에 얹힘) → 방향은 기록상 더 잘 된 쪽(없으면 먼 쪽)으로 4번 ± step
      · 제자리 + 끝까지 내려가 닫았는데 빈손 / 들다 떨어뜨림 → 4번 그대로, 높이 − dz_step (더 낮게 = 더 깊이 쥠)
    범위: 4번 j4_min~j4_max°, 높이 보정 dz_min~dz_max cm"""
    bg = cfg.get('box_grasp') or {}
    if float(bg.get('j4_deg', 5)) <= 0 or o.get('name') != 'carton' or o.get('box_face') != 'wide':
        return None
    pr = j4_prior()
    step, dzs = float(bg.get('j4_step', 2)), float(bg.get('j4_dz_step', 0.5))
    lo, hi = float(bg.get('j4_min', -4)), float(bg.get('j4_max', 14))
    zlo, zhi = float(bg.get('j4_dz_min', -1.5)), float(bg.get('j4_dz_max', 1.0))
    if not prev:
        why = (f"기록 {pr['n']}회 중 성공률 가장 높은 조합" if pr['n'] else '기본값')
        return {'deg': max(lo, min(hi, pr['deg'])), 'dz': max(zlo, min(zhi, pr['dz'])), 'dir': 0, 'why': why}
    deg, dz = float(prev.get('deg', pr['deg'])), float(prev.get('dz', 0.0))
    dr, cause = prev.get('dr'), str(prev.get('cause') or '')
    blocked, empty = bool(prev.get('blocked')), bool(prev.get('empty'))
    d_ = 0
    if dr is not None and dr >= 0.5:
        d_, why = 1, f'물체가 로봇에서 {dr:.1f}cm 밀려남 = 짧았음 → 먼 쪽으로 {step:.0f}°'
    elif dr is not None and dr <= -0.5:
        d_, why = -1, f'물체가 로봇 쪽으로 {-dr:.1f}cm 끌려옴 = 길었음 → 가까운 쪽으로 {step:.0f}°'
    elif blocked:
        d_ = pr['dir']
        why = f"내려가다 막힘(손가락이 윗면에 얹힘) → 기록상 더 잘 된 쪽({'먼' if d_ > 0 else '가까운'} 쪽)으로 {step:.0f}°"
    elif empty or '떨어뜨림' in cause:
        dz -= dzs
        why = f'끝까지 내려가 닫았는데 놓침 → 4번 그대로, {dzs:.1f}cm 더 낮게'
    else:
        d_ = pr['dir']
        why = f"원인 불분명 → 기록상 더 잘 된 쪽({'먼' if d_ > 0 else '가까운'} 쪽)으로 {step:.0f}°"
    deg += d_ * step
    return {'deg': max(lo, min(hi, deg)), 'dz': max(zlo, min(zhi, dz)), 'dir': d_, 'why': why}


def est_width_cm(o, cc):
    """손가락 사이에 들어갈 폭 (cm): 위 카메라 '짧은 폭'을 물체 높이만큼 원근 보정"""
    wid = o.get('wid_cm')
    if not wid:
        return None
    h = float(cc.get('height', 0) or 0)
    Hc = cam_height()
    return float(wid) * max(0.3, (Hc - h) / Hc)


def grip_auto_min(o, cc, lying, plan):
    """확실히 쥐기 (grip_auto): 반드시 닫을 최소 각도. 부드러운 물체·컵 벽 잡기는 끝까지(물체별 grip_close),
    그 밖에는 손가락 사이 폭 = 물체 폭 - squeeze_cm(재질별) 이 되는 각도 (공식 URDF 그리퍼 표).
    서 있는 둥근 물체는 지름(diameter_cm)이 있으면 그 값, 없으면 위 카메라로 잰 폭"""
    ga = cfg.get('grip_auto') or {}
    if not ga.get('enabled', True):
        return None
    if o['name'] in (ga.get('full_close_classes') or []) or (plan or {}).get('id') == 'wall':
        return {'servo': float(cc['grip_close']), 'why': '끝까지 (부드러운 물체·컵 벽)'}
    if o.get('grip_w'):
        w = float(o['grip_w'])
        src = '몸통 지름'
    elif not lying and cc.get('round') and cc.get('diameter_cm'):
        w = float(cc['diameter_cm'])
        src = '지름'
    else:
        w = est_width_cm(o, cc)
        src = '잰 폭'
    if not w:
        return None
    sq = float((ga.get('squeeze_cm') or {}).get(category_of(o['name']), 0.8))
    tgt_w = max(0.2, w - sq)
    return {'servo': round(core.grip_servo_for_width(tgt_w), 1), 'width_cm': round(w, 2), 'target_gap_cm': round(tgt_w, 2),
            'why': f'{src} {w:.1f}cm - {sq}cm'}


def box_plan(o, cc, exclude=()):
    """누운 상자(종이팩) 집기 (12-02 순서):
    · 1번째 시도 = 똑바로(flat): 가장 가파른 기울기로 두 손가락이 양 옆면 바깥으로 쏙 내려가 옆면 가운데쯤을 쥠 (box_slant_fit, 여유 ≥ 0 일 때만)
    · 실패 → (초기 자세로 돌아가 다시 본 위치로) 2번째 = 꼬집기(pinch): 그리퍼를 더 기울여 로봇 기준 먼 쪽 손가락은 윗면 먼 모서리 위,
      가까운 쪽 손가락은 가까운 옆면 바깥 → 닫으면 먼 윗모서리와 가까운 옆면을 꼬집듯 쥠 (box_pinch_fit)
    · 그 뒤로는 똑바로 ↔ 꼬집기 번갈아 (같은 방법만 반복하지 않음). 기본 집기(벌림 5.1cm < 폭 5.5cm)로는 바꾸지 않음
    · 그 방법이 기하학적으로 안 되면(예: 먼 곳에서 똑바로는 여유 없음 / 손가락이 좌우로 닫혀 꼬집기 불가) 다른 방법으로
    exclude 안의 'box_…' 개수 = 이 물체(같은 자세)에서 이번 판에 실패한 상자 집기 횟수"""
    if o.get('box_face') not in ('wide', 'narrow') or 'box' in (exclude or ()) or o.get('x') is None:
        return None
    bg = cfg.get('box_grasp') or {}
    if not bg.get('enabled', True):
        return None
    x, y = float(o['x']), float(o['y'])
    if cfg.get('ik_correction'):
        x, y = core.ikcorr_apply(x, y)[:2]
    h = float(cc.get('height', 4.0))
    zg0 = max(float(cc.get('grasp_z', h / 2.0)), grasp_floor(o['name']) or 0.0)
    z_app = h + float(cfg['approach_height'])
    gw = float(o.get('box_grip_w') or o.get('wid_cm') or 4.0)
    opn = float(bg.get('open_servo', 5))     # 상자는 항상 최대로 벌림 (5° = 5.85cm)
    yaw = math.degrees(math.atan2(y, x))
    cd = grip_dir_table(o, x, y)
    cd = cd if cd is not None else yaw + 90
    nf = sum(1 for e in (exclude or ()) if str(e).startswith('box'))
    fits = {}
    f_ = box_slant_fit(x, y, cd, gw, h, opn, z_app, zg0)
    fits['flat'] = f_ if (f_ and not f_.get('relaxed') and f_['slack'] >= float(bg.get('flat_min_slack', 0.05))) else None   # 여유 0.05cm 미만 = 사실상 걸림
    fits['pinch'] = box_pinch_fit(x, y, cd, gw, h, opn, z_app) if bg.get('pinch', True) else None
    # 12-11: 넓은 면 위 = 1번째 시도는 '바닥 잡기'(손목 4번을 먼 쪽으로 기울여 가까운 손가락 끝이 바닥 가까이) → 실패하면 예전 순서
    low_on = o['box_face'] == 'wide' and bg.get('low_first', True)
    low_tried = 'box_low' in [str(e) for e in (exclude or ())]
    fits['low'] = box_low_fit(x, y, cd, gw, h, opn, z_app) if (low_on and not low_tried) else None
    nf_ = sum(1 for e in (exclude or ()) if str(e).startswith('box') and str(e) != 'box_low')   # 바닥 잡기 실패는 똑바로↔꼬집기 순서에서 뺌
    want = 'flat' if nf_ % 2 == 0 else 'pinch'
    other = 'pinch' if want == 'flat' else 'flat'
    mode, why = None, None
    if fits['low']:
        mode = 'low'
    elif fits[want]:
        mode = want
    elif fits[other]:
        mode = other
        why = ('똑바로는 폭 여유가 없음 (손가락이 기울어 두 옆면 바깥으로 못 내려감)' if want == 'flat'
               else '꼬집기 불가 (손가락이 좌우로 닫혀 높이 차이를 못 만듦 또는 그 기울기로 닿지 않음)') + f' → {"똑바로" if mode == "flat" else "꼬집기"}'
    if low_on and not low_tried and mode != 'low':
        why = ('바닥 잡기 계산 불가 (손가락이 좌우로 닫힘·손바닥이 윗면에 닿음·팔이 안 닿음)' + (f' · {why}' if why else ''))
    if mode is None:
        if f_ is None:
            return None
        mode, fit = 'flat', f_           # 둘 다 계산상 빠듯 → 가장 덜 나쁜 똑바로 (예전과 같음, pinch_likely 기록)
        why = '똑바로·꼬집기 모두 계산상 빠듯 → 가장 덜 나쁜 똑바로'
    else:
        fit = fits[mode]
    p, zg, dlt = fit['pitch'], fit['grasp_z'], fit['shift']
    wv = fit['wv']
    chk = {'face': o['box_face'], 'mode': mode, 'attempt': nf + 1, 'grip_w': round(gw, 2), 'height': round(h, 2), 'tilt': round(fit['tilt'], 1),
           'margin_cm': round(fit['slack'], 2), 'both_sides': mode in ('flat', 'low') and fit['slack'] >= 0.0, 'grasp_z': round(zg, 2),
           'shift_cm': round(dlt, 2), 'far_contact': fit['far_contact'], 'near_z': round(fit['near_z'], 2),
           'slant_cm': round(fit.get('slant', 0.0), 2), 'close_dir': round(float(cd) % 180.0, 1), 'pitch': p}
    if why:
        chk['why'] = why
    if fit.get('far_z') is not None:
        chk['far_z'] = round(fit['far_z'], 2)
    if fit.get('relaxed'):
        chk['relaxed'] = True
    if mode == 'flat' and (fit['slack'] < 0.0 or fit.get('relaxed')):
        chk['pinch_likely'] = True
    pid = 'box_' + mode
    out = {'id': pid, 'alts': ['box_flat', 'box_pinch'], 'pitch': p, 'grasp_z': round(zg, 2), 'open': opn, 'box_check': chk}
    if abs(dlt) >= 0.01:
        out['shift_xy'] = [round(dlt * wv[0], 3), round(dlt * wv[1], 3)]
    return out


def box_pinch_fit(x, y, close_dir, gw, h, opn, z_app):
    """12-02 누운 상자 '꼬집기': 그리퍼를 기울이면 (손가락이 로봇 앞뒤로 닫힐 때) 먼 손가락 끝이 가까운 손가락 끝보다 높아짐.
    - 먼 손가락 끝: 윗면 위 0.05~0.45cm, 먼 윗모서리에서 0.1~0.8cm 안쪽 (윗면 먼 모서리에 걸침)
    - 가까운 손가락 끝: 가까운 옆면 바깥 0.1cm↑, 높이 0.4cm ~ (높이 − 0.8cm)
    - 손바닥(손가락 뿌리)은 윗면보다 0.2cm↑ · 수직으로 내려가는 경로 전체가 그 기울기로 풀려야 함
    → 수직으로 내려가는 동안 먼 손가락은 윗면 위에서, 가까운 손가락은 옆면 바깥에서 내려옴 (충돌 없음). 닫으면 대각선으로 꼬집음.
    여유(slack) = 위 세 범위 안에서 위치가 틀려도 되는 거리(cm). 가장 큰 것 (같으면 덜 기울인 것). 반환 dict 또는 None"""
    g, Lf = core.grip_geom(opn)
    yr = math.atan2(y, x)
    rh = np.array([math.cos(yr), math.sin(yr), 0.0])
    cdr = math.radians(close_dir)
    wv = np.array([math.cos(cdr), math.sin(cdr), 0.0])
    if wv @ rh < 0:
        wv = -wv
    if float(wv @ rh) < 0.5:
        return None                          # 손가락이 거의 좌우(접선)로 닫힘 → 기울여도 두 손끝 높이 차이가 안 생김
    cands = []
    for p in np.arange(-87.5, -39.9, 2.5):
        pr = math.radians(p)
        d = np.array([math.cos(pr) * rh[0], math.cos(pr) * rh[1], math.sin(pr)])
        c_ = wv - (wv @ d) * d
        if np.linalg.norm(c_) < 1e-6:
            continue
        c_ = c_ / np.linalg.norm(c_)
        cz, cw = float(c_[2]), float(c_ @ wv)
        if cz < 0.05:
            continue
        for zg in np.arange(0.8, h + 0.81, 0.1):
            far_z, near_z = zg + g / 2 * cz, zg - g / 2 * cz
            if not (h + 0.05 <= far_z <= h + 0.45 and 0.4 <= near_z <= h - 0.8):   # 먼 손끝은 윗면 바로 위 → 닫으면 먼 윗모서리를 눌러 꼬집음
                continue
            roots_z = [far_z - Lf * float(d[2]), near_z - Lf * float(d[2])]
            if min(roots_z) < h + 0.2:
                continue                     # 손바닥이 윗면에 닿음
            fw0, nw0 = g / 2 * cw, -g / 2 * cw
            best_s = None
            for s in np.arange(-1.0, 1.001, 0.02):
                fw, nw = fw0 + s, nw0 + s
                tau = min(fw - (gw / 2 - 0.8), (gw / 2 - 0.1) - fw, (-gw / 2 - 0.1) - nw)
                if best_s is None or tau > best_s[0]:
                    best_s = (tau, float(s), fw, nw)
            if best_s[0] < 0.05:
                continue
            cands.append((round(best_s[0], 2), -abs(90 + p), float(p), float(zg), best_s, far_z, near_z, math.degrees(math.asin(min(1.0, cz)))))
    cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
    for tau, _, p, zg, bs, far_z, near_z, tilt in cands[:60]:
        tx, ty = x + bs[1] * wv[0], y + bs[1] * wv[1]
        if core.ik(tx, ty, zg, cfg['kin'], p, cfg['limits']) is None:
            continue
        path = core.descent_pitches(tx, ty, z_app, zg, p, cfg['kin'], cfg['limits'])
        if not path or abs(path[-1][1] - p) > 1e-6:
            continue
        return {'pitch': p, 'grasp_z': zg, 'shift': bs[1], 'slack': tau, 'tilt': tilt,
                'far_contact': f'윗면 먼 모서리 위 ({gw / 2 - bs[2]:.1f}cm 안쪽)', 'near_z': near_z, 'far_z': far_z,
                'slant': 0.0, 'wv': [float(wv[0]), float(wv[1])]}
    return None


def box_low_fit(x, y, close_dir, gw, h, opn, z_app):
    """12-11 누운 종이팩(넓은 면 위) '바닥 잡기': 손목(4번 서보)을 로봇 기준 먼 쪽으로 기울여 손가락 선을 기울임
    → 가까운 손가락 끝은 바닥 가까이(box_grasp.low_near_z, 0.2~0.7cm), 먼 손가락 끝은 먼 옆면(윗면 engage 아래) 또는 윗면 먼 모서리 위.
    닫으면 가까운 옆면 맨 아래 + 먼 옆면/먼 윗모서리를 대각선으로 쥠 (실제로 바닥까지 내려가 잡아야 잘 잡힘).
    조건: 손가락이 로봇 앞뒤로 닫혀야 함(좌우로 닫히면 기울여도 높이 차이가 안 생김) · 손바닥이 윗면보다 0.2cm 위 ·
    두 손가락의 상자 높이 구간이 옆면 바깥(여유 ≥ low_min_slack) · 그 기울기로 수직 하강 경로가 풀림.
    고르는 순서: 가까운 손끝이 가장 낮은 것(0.1cm 단위) → 여유가 큰 것 → 덜 기울인 것. 반환 box_slant_fit 과 같은 형식 또는 None"""
    bg = cfg.get('box_grasp') or {}
    g, Lf = core.grip_geom(opn)
    yr = math.atan2(y, x)
    rh = np.array([math.cos(yr), math.sin(yr), 0.0])
    cdr = math.radians(close_dir)
    wv = np.array([math.cos(cdr), math.sin(cdr), 0.0])
    if wv @ rh < 0:
        wv = -wv
    if float(wv @ rh) < 0.5:
        return None
    nz_lo, nz_hi = [float(v) for v in (bg.get('low_near_z') or [0.2, 0.7])]
    engage = float(bg.get('engage_cm', 0.5))
    min_slack = float(bg.get('low_min_slack', 0.05))
    cands = []
    for p in np.arange(-89.0, -44.9, 1.0):
        pr = math.radians(p)
        d = np.array([math.cos(pr) * rh[0], math.cos(pr) * rh[1], math.sin(pr)])
        c = wv - (wv @ d) * d
        if np.linalg.norm(c) < 1e-6:
            continue
        c = c / np.linalg.norm(c)
        if c[2] < 0:
            c = -c
        for zg in np.arange(0.4, h + 0.01, 0.05):
            T = np.array([x, y, zg])
            far, near = T + (g / 2.0) * c, T - (g / 2.0) * c
            if not (nz_lo <= near[2] <= nz_hi):
                continue
            far_side = far[2] <= h - engage
            far_top = h + 0.05 <= far[2] <= h + 0.45
            if not (far_side or far_top):
                continue
            palm_z = zg - Lf * d[2] - (g / 2.0) * abs(c[2])
            if palm_z < h + 0.2:
                continue
            ss = np.linspace(0.0, Lf, 33)
            wf_pts = [(float((q - np.array([x, y, 0.0])) @ wv), float(q[2])) for q in (far - s_ * d for s_ in ss) if -0.05 <= q[2] <= h + 0.05]
            wn_pts = [(float((q - np.array([x, y, 0.0])) @ wv), float(q[2])) for q in (near - s_ * d for s_ in ss) if -0.05 <= q[2] <= h + 0.05]
            if not wn_pts:
                continue
            wn = max(t[0] for t in wn_pts)                  # 가까운 손가락에서 상자 쪽으로 가장 들어온 점
            N0 = -gw / 2.0 - wn
            if far_side:
                if not wf_pts:
                    continue
                wf = min(t[0] for t in wf_pts)
                F0 = wf - gw / 2.0
                dl = max(-1.0, min(1.0, (N0 - F0) / 2.0))
                slack = min(F0 + dl, N0 - dl)
                fc = f'먼 옆면 {far[2]:.1f}cm'
            else:
                fwt = float((far - np.array([x, y, 0.0])) @ wv)  # 먼 손끝: 윗면 먼 모서리에서 0.1~0.8cm 안쪽
                best_ = None
                for s_ in np.arange(-1.0, 1.001, 0.02):
                    tau = min(fwt + s_ - (gw / 2 - 0.8), (gw / 2 - 0.1) - (fwt + s_), N0 - s_)
                    if best_ is None or tau > best_[0]:
                        best_ = (tau, float(s_))
                slack, dl = best_
                fc = f'윗면 먼 모서리 위 ({far[2]:.1f}cm)'
            if slack < min_slack:
                continue
            cands.append((round(float(near[2]), 1), -round(float(slack), 2), abs(90 + p), dict(
                pitch=float(p), grasp_z=float(zg), shift=float(dl), slack=float(slack),
                tilt=math.degrees(math.asin(min(1.0, abs(float(c[2]))))), far_contact=fc, near_z=float(near[2]),
                far_z=float(far[2]), slant=0.0, wv=[float(wv[0]), float(wv[1])])))
    cands.sort(key=lambda t: (t[0], t[1], t[2]))
    for *_k, cd_ in cands[:80]:
        tx, ty = x + cd_['shift'] * wv[0], y + cd_['shift'] * wv[1]
        if core.ik(tx, ty, cd_['grasp_z'], cfg['kin'], cd_['pitch'], cfg['limits']) is None:
            continue
        path = core.descent_pitches(tx, ty, z_app, cd_['grasp_z'], cd_['pitch'], cfg['kin'], cfg['limits'])
        if not path or abs(path[-1][1] - cd_['pitch']) > 1e-6:
            continue
        return cd_
    return None


def box_slant_fit(x, y, close_dir, gw, h, opn, z_app, zg0=None, relax=False):
    """12-01 누운 상자: 기울어진 손가락(5축 팔)을 3차원으로 계산해 집는 높이·바깥쪽 이동량을 고름.
    - 그리퍼가 −90°가 아니면 손가락은 아래·바깥으로 기울어 있음 → 상자 폭이 로봇 쪽을 향하면(긴 변이 로봇을 가로지름)
      먼 손가락은 위로 갈수록 상자 쪽으로 들어옴(윗모서리에 걸림), 가까운 손가락은 끝이 가장 안쪽.
    - 높이 zg 마다 가장 가파른 기울기에서: 먼 손가락의 상자 높이 구간 중 가장 안쪽 점, 가까운 손가락의 가장 안쪽 점(끝)으로
      두 쪽 여유를 구하고, 중심을 바깥으로 옮겨(shift) 두 여유를 같게. 여유(한쪽)가 가장 큰 높이를 고름.
    - 결과: 먼 손가락은 윗모서리, 가까운 손가락은 끝이 옆면 가운데쯤에 닿아 쥠 (닿는 선이 무게중심 위 → 들면 매달려 안정)
    반환 {pitch, grasp_z, shift(바깥 +, cm), slack(한쪽 여유 cm), tilt, far_contact, near_z, slant, wv} 또는 None"""
    g, Lf = core.grip_geom(opn)
    yr = math.atan2(y, x)
    rh = np.array([math.cos(yr), math.sin(yr), 0.0])
    cdr = math.radians(close_dir)
    wv = np.array([math.cos(cdr), math.sin(cdr), 0.0])
    if wv @ rh < 0:
        wv = -wv                                            # 상자 폭 방향, 로봇에서 멀어지는 쪽이 +
    zmin = max(0.6, (grasp_floor('carton') or 0.0))
    engage = float((cfg.get('box_grasp') or {}).get('engage_cm', 0.5))
    zs = sorted({round(v, 2) for v in np.arange(zmin, h - 0.29, 0.1)} | ({round(float(zg0), 2)} if zg0 else set()))
    best = None
    cands_ = []
    for zg in zs:
        p = core.steepest_descent_pitch(x, y, z_app, zg, cfg['kin'], cfg['limits'])
        if p is None:
            continue
        pr = math.radians(p)
        d = np.array([math.cos(pr) * rh[0], math.cos(pr) * rh[1], math.sin(pr)])
        c = wv - (wv @ d) * d
        if np.linalg.norm(c) < 1e-6:
            continue
        c = c / np.linalg.norm(c)
        T = np.array([x, y, zg])
        tips = {'far': T + (g / 2.0) * c, 'near': T - (g / 2.0) * c}
        if not relax:
            if min(tips['far'][2], tips['near'][2]) < 0.3:
                continue                                     # 낮은 손가락 끝이 테이블에 닿음
            if max(tips['far'][2], tips['near'][2]) > h - engage:
                continue                                     # 높은 손가락 끝이 옆면에 engage cm 이상 걸려야 (아니면 윗면을 쓸고 지나감)
            palm_z = zg - Lf * d[2] - (g / 2.0) * abs(c[2])  # 손가락 뿌리(손바닥) 가장 낮은 곳
            if palm_z < h + 0.2:
                continue                                     # 손바닥이 상자 윗면에 닿음
        ss = np.linspace(0.0, Lf, 33)
        ws = {}
        for k_, tp in tips.items():
            pts = [tp - s_ * d for s_ in ss]
            inr = [(float((q - np.array([x, y, 0.0])) @ wv), float(q[2])) for q in pts if -0.05 <= q[2] <= h + 0.05]
            ws[k_] = inr
        if not ws['far'] or not ws['near']:
            continue
        wf, zf = min(ws['far'], key=lambda t: t[0])          # 먼 손가락에서 상자 쪽으로 가장 들어온 점
        wn, zn = max(ws['near'], key=lambda t: t[0])         # 가까운 손가락에서 상자 쪽으로 가장 들어온 점
        F0, N0 = wf - gw / 2.0, -gw / 2.0 - wn
        dl = max(-1.0, min(1.0, (N0 - F0) / 2.0))            # 바깥(+)으로 옮겨 두 쪽 여유를 같게
        slack = min(F0 + dl, N0 - dl)
        tilt = math.degrees(math.asin(min(1.0, abs(c[2]))))
        near_z = float(tips['near'][2])
        far_top = zf >= h - 0.06
        cand = {'pitch': p, 'grasp_z': float(zg), 'shift': float(dl), 'slack': float(slack), 'tilt': tilt,
                'far_contact': '윗모서리' if far_top else f'옆면 {zf:.1f}cm', 'near_z': near_z,
                'slant': float(wf - (float((tips['far'] - np.array([x, y, 0.0])) @ wv))), 'wv': [float(wv[0]), float(wv[1])]}
        key = (round(slack, 2), -abs(near_z - h / 2.0))
        cands_.append(cand)
        if best is None or key > best[0]:
            best = (key, cand)
    bgl_ = cfg.get('box_grasp') or {}
    if best is not None and bgl_.get('prefer_low', True):
        # 12-11: 실제로 해 보니 누운 종이팩은 바닥 쪽으로 최대한 내려가 잡아야 잘 잡힘 → 여유가 최고보다 low_tol cm 이내로만 작은
        #   높이들 중 가장 낮은 것 (테이블·손바닥 검사는 위에서 이미 통과한 것만). 예전: 여유 최대 + 높이 절반에 가까운 것
        tol_ = float(bgl_.get('low_tol_cm', 0.15))
        top_ = best[1]['slack']
        thr_ = max(top_ - tol_, min(top_, float(bgl_.get('flat_min_slack', 0.05))))   # 낮추다가 여유가 '사실상 걸림'(0.05cm 미만)이 되면 안 됨
        low_ = [c_ for c_ in cands_ if c_['slack'] >= thr_]
        if low_:
            best = (best[0], min(low_, key=lambda c_: c_['grasp_z']))
    if best is None and not relax:
        r_ = box_slant_fit(x, y, close_dir, gw, h, opn, z_app, zg0, relax=True)   # 조건을 다 만족하는 높이가 없음 → 가장 덜 나쁜 것
        if r_:
            r_['relaxed'] = True
        return r_
    return best[1] if best else None


def cup_tilt_plan(o, cc, lying, exclude=()):
    """요플레 비스듬히 잡기 (tilt_grasp.cup_inverted, 11-30 2차): 입구가 위인 선 컵(벽 잡기)만 빼고
    뒤집힘·누움·자세 애매 모두 선 야쿠르트처럼 비스듬히. 손끝은 쥐는 점 위 수직선으로 내려가고,
    손바닥이 컵에 안 닿는 기울기 중 관절 여유가 가장 큰 것. 손가락 방향은 그대로(누운 컵 = 컵 축에 수직, 나머지 = 접선).
    반환 계획 dict 또는 None"""
    tg = cfg.get('tilt_grasp') or {}
    if not (tg.get('enabled', True) and tg.get('cup_inverted', True)) or 'tilt' in (exclude or ()):
        return None
    if o.get('name') not in ((cfg.get('grasp_rules') or {}).get('wall_classes') or ['yogurt_cup']) or o.get('x') is None:
        return None
    kind = (o.get('cup') or {}).get('kind')
    lie = bool(lying or o.get('lying_cup') or o.get('lying'))
    unsure = bool(o.get('pose_unsure'))
    if not (lie or unsure) and kind == 'upright':
        return None                                   # 입구가 위인 것이 확실한 선 컵(정방향)만 → 벽 잡기
    # 12-01: 섰는데 정·역방향을 못 정한 컵(kind 없음)도 비스듬히 — 예전엔 벽 잡기로 가서, 실제로 뒤집힌 컵이면
    #        한 손가락을 막힌 바닥 위로 넣으려다 부딪힘. 비스듬히는 몸통을 옆-옆으로 쥐어 두 경우 모두 맞음
    lc_ = cfg.get('lying_cup') or {}
    g_ = cup_geom(o.get('name'))
    opn = float(lc_.get('open_servo', 10))
    x, y = float(o['x']), float(o['y'])
    if lie and not unsure:
        body = float((o.get('cup_lie') or {}).get('body_cm') or g_['rim'])
        h = round(g_['flange'] / 2.0 + body / 2.0, 2)                     # 쥐는 점에서 컵 윗면 높이 = 축 높이(테두리 반) + 몸통 반지름
        z_pref = float(cc.get('grasp_z', g_['flange'] / 2.0))             # 몸통 가운데 (가장 넓은 곳)
        dia = g_['flange']
        sh = o.get('grasp_shift')
        if sh:
            x, y = x + float(sh[0]), y + float(sh[1])                     # 실제로 쥐는 점 (입구 테두리에서 바닥 쪽)
        why = 'lying'
    else:
        h = g_['h']
        z_pref = max(1.5, h - float(lc_.get('inv_depth_cm', 1.6)))       # 뒤집힘·애매: 몸통 위쪽 (입구 위 컵이어도 몸통)
        dia = g_['rim']
        why = 'unsure' if unsure else ('inverted' if kind == 'inverted' else 'kind_unknown')
    cx, cy = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
    tp = core.tilt_plan(cx, cy, cfg, h, dia, z_pref, h + float(cfg['approach_height']), opn, cfg['kin'], cfg['limits'],
                        grasp_floor(o['name']) or 0.0, place_check=place_pitch_check(o))
    if not tp:
        return None
    if lie and not unsure and tp['grasp_z'] > z_pref + 0.5 + 1e-6:
        # 누운 컵: 손가락(열면 약 3.2cm)이 짧아 비스듬히 하면 손바닥이 컵 위에 닿지 않는 높이가 몸통 위쪽뿐
        #   → 몸통 가운데를 못 쥐면 비스듬히 안 함 (원래 누운 컵 옆-옆 계획이 더 나음)
        return None
    nxt = 'base' if unsure or lie else 'inv_body'
    return {'id': 'tilt', 'alts': ['tilt', nxt, 'base'] if nxt != 'base' else ['tilt', 'base'], 'pitch': tp['pitch'],
            'grasp_z': tp['grasp_z'], 'tilt': tp, 'open': opn, 'cup': why, **({'from': 'pose_unsure'} if unsure else {})}


def grasp_plan(o, cc, lying, exclude=(), open_servo=None):
    """자세·크기별 규칙 집기 계획 (물체별 치수 없이 카메라로 잰 폭·높이 + 로봇 상수만).
    id: wall(넓은 원형 = 입구가 위인 컵 → 그리퍼 중심을 벽 위로, 한 손가락은 안·한 손가락은 밖)
        tall(서 있는 키 큰 원형 = 선 야쿠르트 → 손가락 길이만큼만 내려가 위쪽을 잡음, 손바닥이 병 위에 안 닿게)
        wide(넓은 상자 = 넓은 면이 위인 종이팩 → 그리퍼를 최대로 열기)
        base(예전 그대로). 실패하면 exclude 로 다음 시도는 다른 계획 (wall→base, tall→base, wide→base)"""
    gr = cfg.get('grasp_rules') or {}
    plan = {'id': 'base', 'alts': ['base']}
    if not gr.get('enabled', True):
        return plan
    bp = box_plan(o, cc, exclude)
    if bp:
        return bp
    tp_cup = cup_tilt_plan(o, cc, lying, exclude)
    if tp_cup:
        return tp_cup
    if o.get('pose_unsure'):
        # 자세 애매 (11-28): 자세에 맞춘 계획(선 병 비스듬히·컵 벽·뒤집힌 컵 몸통 등)을 쓰지 않고 기본 규칙(위에서 수직)으로
        return {'id': 'base', 'alts': ['base'], 'from': 'pose_unsure'}
    h = float(cc.get('height', 0) or 0)
    Hc = cam_height()
    wid = o.get('wid_cm')
    # 위 카메라 '짧은 폭'은 높이 h 인 윗면을 Hc/(Hc-h) 배 크게 봄 → 실제 폭
    est = float(wid) * max(0.3, (Hc - h) / Hc) if wid else None
    round_ = cc.get('round', True) and not lying
    tg = cfg.get('tilt_grasp') or {}
    if (round_ and tg.get('enabled', True) and o.get('name') in (tg.get('classes') or []) and 'tilt' not in (exclude or ())
            and o.get('x') is not None):
        # 선 야쿠르트 전용 (wall·tall 보다 먼저): 몸통 높이에서, 경로 전체 관절 여유·손바닥 간격으로 기울기 선택
        cx, cy = (core.ikcorr_apply(o['x'], o['y'])[:2] if cfg.get('ik_correction') else (o['x'], o['y']))
        tp = core.tilt_plan(cx, cy, cfg, h, float(cc.get('diameter_cm', 3.8)), float(cc.get('grasp_z', h / 2)),
                            h + float(cfg['approach_height']), open_servo if open_servo is not None else cfg['gripper_open'],
                            cfg['kin'], cfg['limits'], grasp_floor(o['name']) or 0.0, place_check=place_pitch_check(o))
        if tp:
            return {'id': 'tilt', 'alts': ['tilt', 'tall', 'base'], 'pitch': tp['pitch'], 'grasp_z': tp['grasp_z'], 'tilt': tp}
    W = core.open_width_cm(cfg) - float(gr.get('margin_cm', 0.6))
    inv_cup = round_ and (o.get('cup') or {}).get('kind') == 'inverted'
    if inv_cup and 'inv_body' not in (exclude or ()):
        # 뒤집힌 요플레: 위쪽(바닥 쪽) 몸통을 옆-옆으로 (사각 테두리는 테이블 위, 손끝이 안 닿게)
        lc_ = cfg.get('lying_cup') or {}
        return {'id': 'inv_body', 'alts': ['inv_body', 'wall', 'base'], 'grasp_z': round(max(1.5, h - float(lc_.get('inv_depth_cm', 1.6))), 2),
                'open': float(lc_.get('open_servo', 10))}
    if round_ and est and est > W and h >= 3.0 and o.get('name') in (gr.get('wall_classes') or ['yogurt_cup']):
        plan = {'id': 'wall', 'alts': ['wall', 'base'], 'est_w': round(est, 1),
                'perp': round((-1 if o.get('y', 0) > 0 else 1) * wall_offset_cm(cc, est), 2),   # 12-09: 실제 컵 치수 우선
                'grasp_z': round(max(1.0, h - float(gr.get('wall_depth_cm', 1.5))), 2)}
    elif round_ and h >= float(gr.get('tall_cm', 6.0)):
        z = max(float(cc.get('grasp_z', 0)), h - (core.finger_len_cm(cfg, open_servo) - 0.5))
        plan = {'id': 'tall', 'alts': ['tall', 'base'], 'grasp_z': round(z, 2)}
    elif not round_ and est and est > W and gr.get('open_max') is not None:
        plan = {'id': 'wide', 'alts': ['wide', 'base'], 'est_w': round(est, 1), 'open': float(gr['open_max'])}
    if plan['id'] in (exclude or ()):
        plan = {'id': 'base', 'alts': plan['alts'], 'from': plan['id'], 'est_w': plan.get('est_w')}
    return plan


def plan_shift(plan, o, x, y, cc):
    """계획의 옆 방향 이동 (cm, 로봇 좌표) — 손목 보정 뒤에 더함. 물체별 finger_offset_cm 이 있으면 그게 우선"""
    if plan.get('shift_xy'):                     # 12-01 누운 상자: 기울어진 손가락 때문에 중심을 바깥쪽으로 (box_slant_fit)
        return float(plan['shift_xy'][0]), float(plan['shift_xy'][1])
    if not plan.get('perp'):
        return 0.0, 0.0
    ua, up, _ = core.object_frame(x, y, None, True)
    return plan['perp'] * up[0], plan['perp'] * up[1]


def place_pitch_check(o):
    """12-01: 비스듬히 쥔 물체를 같은 기울기로 놓을 수 있나 — 그 재질 색종이(가르친 위치 우선)에서 놓는 높이에 IK 가 풀리는지.
    반환 check(pitch, grasp_z) 또는 None (색종이 모름·기울기 유지 끔)"""
    if not (cfg.get('tilt_grasp') or {}).get('keep_pitch', True) or cfg.get('drop_mode', 'zone') != 'zone':
        return None
    cat = o.get('category')
    zt = zone_taught(cat)
    z = zt or ZONES.get(cat)
    if not z:
        return None
    zx, zy = float(z['x']), float(z['y'])
    if cfg.get('ik_correction') and not zt:
        zx, zy = core.ikcorr_apply(zx, zy)[:2]
    dh, dmin = float(cfg.get('drop_height_cm', 2.0)), float(cfg.get('drop_min_tip_cm', 2.0))

    def check(p, zg):
        zd = max(dh + float(zg), dmin)
        return all(core.ik(zx, zy, z_, cfg['kin'], p, cfg['limits']) is not None for z_ in (zd, zd + 2.0))
    return check


def stand_pick_pitch(o, x, y, gz):
    """12-08 선 병·컵: 쥐는 자리와 색종이에서 모두 같은 기울기로 갈 수 있는 기울기 (수직 -90° 에 가장 가까운 것). 없으면 None"""
    chk_ = place_pitch_check(o)
    if chk_ is None:
        return None
    cx_, cy_ = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
    for p_ in [-90.0 + 5.0 * i_ for i_ in range(13)]:
        if (core.ik(cx_, cy_, float(gz), cfg['kin'], p_, cfg['limits']) is not None
                and core.ik(cx_, cy_, float(gz) + 3.0, cfg['kin'], p_, cfg['limits']) is not None and chk_(p_, float(gz))):
            return p_
    return None


def zcorr_dz(x, y, mode='yakult'):
    """12-08 높이 보정표: (x,y) 에서 실제 손끝이 목표보다 몇 cm 높은지 (+ = 높게 잡힘 → 그만큼 낮춤). 표가 비면 None
    mode: 'yakult' = 선 야쿠르트 집는 높이·기울기로 잰 점 / 'general' = 공통 (손끝 2cm, 자동 기울기) — 다른 모든 물체"""
    zt = cfg.get('zcorr_table') or {}
    pts = [p for p in (zt.get('points') or []) if p.get('dz') is not None and p.get('mode', 'yakult') == mode]
    if not zt.get('enabled', True) or not pts:
        return None
    ws, acc = 0.0, 0.0
    for p in pts:
        d2 = (float(p['x']) - x) ** 2 + (float(p['y']) - y) ** 2
        if d2 < 0.25:
            return float(p['dz'])
        w = 1.0 / d2
        ws += w
        acc += w * float(p['dz'])
    return acc / ws


def wall_offset_cm(cc, est):
    """12-09 요플레 벽 잡기: 컵 중심에서 중앙 쪽 벽까지 옮길 거리(cm).
    예전엔 위 카메라 폭(est)/2 → 좌우 끝에서는 옆면까지 보여 폭이 넓게(최대 9cm) 재져서 벽을 지나 중앙 쪽으로 치우침.
    task1(우리 물체)이고 실제 컵 치수(classes.yogurt_cup.cup_geom.flange)가 있으면 그 반지름을 씀. task2·치수 없음은 예전 그대로"""
    mx = float(cfg.get('finger_offset_max_cm', 6.0))
    if (cfg.get('grasp_rules') or {}).get('wall_use_geom', True) and not (cc or {}).get('task2'):
        fl = ((cc or {}).get('cup_geom') or {}).get('flange')
        if fl:
            return min(float(fl) / 2.0, mx)
    return min(float(est) / 2.0, mx)


def grasp_floor(name):
    """집을 때 그리퍼 끝 최소 높이 (grasp_min_z_cm). 제외 목록 물체는 None"""
    if name in (cfg.get('grasp_min_z_skip') or []):
        return None
    v = cfg.get('grasp_min_z_cm')
    return None if v is None else float(v)


def grip_dir_table(o, x=None, y=None):
    """손가락이 닫히는 방향 (테이블 각도°, 0~180) — grasp_wrist 와 같은 규칙. 화면 핑크 선 = 실제로 닫는 방향.
    둥근 물체(서 있음) = 로봇 기준 접선 방향 / 그 밖 = 긴 축에 수직 (비닐류는 가장 짧은 폭 방향, 누운 컵은 컵 축에 수직)"""
    x = o.get('x') if x is None else x
    y = o.get('y') if y is None else y
    if x is None or y is None:
        return None
    rnd = class_cfg(o['name']).get('round', True) and not o.get('lying') and not o.get('chord')
    if rnd or o.get('axis_table') is None:
        return round((math.degrees(math.atan2(y, x)) + 90.0) % 180.0, 1)
    return round((float(o['axis_table']) + 90.0) % 180.0, 1)


def grasp_wrist(x, y, o, cc, z_grasp, pitch=None):
    """집는 높이에서의 손목 각도: 베이스가 실제로 향하는 방향(보정표 적용 좌표) + 그 높이 그리퍼 기울기 보정"""
    cx, cy = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
    pg = pitch
    if pg is None or core.ik(cx, cy, z_grasp, cfg['kin'], pg, cfg['limits']) is None:
        _, pg = core.ik_auto(cx, cy, z_grasp, cfg['kin'], cfg['limits'])
    yaw = math.degrees(math.atan2(cy, cx))
    rnd = cc.get('round', True) and not o.get('chord')    # 비닐류는 가장 짧은 폭 방향으로 (둥근 물체 취급 안 함)
    return wrap_wrist(core.wrist_angle(yaw, o.get('axis_table'), cfg['kin'], rnd, pg)), pg


def upright_plan(o, cc, lying, x, y):
    """누운 병 세워서 놓기 (upright_place.enabled, 실험). 그리퍼를 비스듬히 해서 병을 쥐고, 공중에서 손목을 돌리고
    기울기를 바꿔 병을 똑바로 세운 채 색종이에 내려놓음 (core.upright2_plan). 목 방향을 마스크로 알아야 함 (neck_table).
    병 위치에서 바로 안 되면(가깝거나 밑면이 로봇 쪽) '중간 자리'(stage_r)에 밑면이 바깥을 향하게 눕혀 놓고 다시 쥠.
    반환 계획 dict 또는 None (= 평소처럼 눕혀 놓음)"""
    up = cfg.get('upright_place') or {}
    if not up.get('enabled') or not lying or o.get('name') not in (up.get('classes') or []):
        return None
    if o.get('pose_unsure'):
        return None
    if o.get('neck_table') is None:
        # 12-08: 목 방향을 몰라도 세움 (뒤집혀 서도 됨 — 거꾸로 선 야쿠르트도 그대로 인정) → 병 축 두 방향 다 계산해 되는 쪽
        if not up.get('neck_unknown_ok', True) or o.get('axis_table') is None:
            return None
        best_ = None
        for b_ in (float(o['axis_table']), float(o['axis_table']) + 180.0):
            r_ = upright_plan({**o, 'neck_table': b_ - 180.0, 'neck_guess': True}, cc, lying, x, y)
            if r_ and (best_ is None or r_.get('score', 0) > best_.get('score', 0)):
                best_ = dict(r_, neck_table_guess=b_ - 180.0)
        if best_:
            best_['neck_guess'] = True
        return best_
    zone = zone_taught(o['category']) or ZONES.get(o['category'])
    if not zone:
        return None
    L = float(class_cfg(o['name']).get('height', 7.5))
    R = float(class_cfg(o['name']).get('diameter_cm', 3.8)) / 2.0
    corr = lambda px, py: (core.ikcorr_apply(px, py)[:2] if cfg.get('ik_correction') else (px, py))
    zx, zy = (zone['x'], zone['y']) if zone.get('taught') else corr(zone['x'], zone['y'])
    bx, by = corr(x, y)
    base = o['neck_table'] + 180.0
    k, lim = cfg['kin'], cfg['limits']
    tt_ = float(up.get('tilt_tol', 15.0))      # 12-08: 8° → 15° (그리퍼만 돌려 세워도 충분히 섬)
    pl = core.upright2_plan(bx, by, base, zx, zy, cfg, k, lim, L=L, R=R, z_floor=grasp_floor(o['name']) or 0.0, tilt_tol=tt_)
    if pl:
        return {**pl, 'mode': 'direct', 'zone_xy': [zone['x'], zone['y']]}
    if not up.get('stage', True):
        return None
    rss = [float(up.get('stage_r', 23.5)), float(up.get('stage_r', 23.5)) + 1.5]   # 시뮬: 중간 자리 23.5cm → 색종이 20cm 이상, 25cm → 18cm 이상
    others = [(v.get('x'), v.get('y')) for v in ZONES.values() if v.get('x') is not None]
    others += [(q.get('x'), q.get('y')) for q in (vision.objects or []) if q.get('x') is not None and q is not o]
    best = None
    for rs, yd in ((r_, y_) for r_ in rss for y_ in range(-60, 61, 5)):
        sx, sy = rs * math.cos(math.radians(yd)), rs * math.sin(math.radians(yd))
        if not in_work_area(sx, sy) or any(math.hypot(sx - a_, sy - b_) < 7.0 for a_, b_ in others if a_ is not None):
            continue
        p2 = core.upright2_plan(sx, sy, float(yd), zx, zy, cfg, k, lim, L=L, R=R, z_floor=grasp_floor(o['name']) or 0.0, tilt_tol=tt_)
        if p2 and (best is None or p2['score'] > best[0]['score']):
            best = (p2, sx, sy, yd)
    if not best:
        return None
    p2, sx, sy, yd = best
    return {**p2, 'mode': 'stage', 'stage_xy': [round(sx, 1), round(sy, 1)], 'stage_yaw': yd, 'zone_xy': [zone['x'], zone['y']]}


UPRIGHT_ST = {}          # 화면 표시용 '세워 놓기 가능?' 계산 결과 (자리·목 방향·색종이 위치가 같으면 다시 계산 안 함)


def _upright_key(o):
    zone = zone_taught(o.get('category')) or ZONES.get(o.get('category')) or {}
    nk = o.get('neck') or {}
    return (o.get('name'), round(float(o.get('x', 0)) * 2) / 2, round(float(o.get('y', 0)) * 2) / 2,
            None if o.get('neck_table') is None else round(o['neck_table'] / 5) * 5, bool(nk.get('ok')),
            None if zone.get('x') is None else (round(zone['x'], 1), round(zone['y'], 1)),
            bool((cfg.get('upright_place') or {}).get('enabled')))


def upright_status(o, failed_plan=False):
    """누운 야쿠르트를 지금 놓으면 세워지나? (자동 분류와 같은 upright_plan 으로 계산) → {'mode', 'msg'}"""
    up = cfg.get('upright_place') or {}
    nk = o.get('neck') or {}
    if not up.get('enabled'):
        return {'mode': 'off', 'msg': '세워 놓기 꺼짐 → 눕혀 놓음'}
    if nk.get('gripped'):
        return {'mode': 'unsure', 'msg': '그리퍼가 병을 가림 → 목 방향을 믿지 않음 (관측 자세에서 다시 봄)'}
    if o.get('pose_unsure'):
        return {'mode': 'unsure', 'msg': '선 병인지 누운 병인지 애매 → 집으러 가서 손목 카메라로 확인 (누운 병이면 그때 세움)'}
    if nk.get('touching'):
        return {'mode': 'unsure', 'msg': '다른 물체와 붙어 있어 모양이 잘림 → 목 방향을 믿지 않음 (눕혀 놓음)'}
    if nk.get('split'):
        return {'mode': 'unsure', 'msg': f"인식 투표에서 목 방향이 장마다 다름 ({nk.get('votes')}) → 눕혀 놓음"}
    if nk.get('hole_veto'):
        return {'mode': 'unsure', 'msg': '반대쪽 끝에 입구 구멍처럼 어두운 부분 → 목 방향을 믿지 않음 → 눕혀 놓음'}
    if not nk.get('ok'):
        return {'mode': 'unsure', 'msg': f"목 방향 불확실 (폭 차이 {nk.get('taper', 0) * 100:.0f}% < {nk.get('min', 0.12) * 100:.0f}%) → 눕혀 놓음"}
    zone = zone_taught(o['category']) or ZONES.get(o['category'])
    if not zone:
        return {'mode': 'no_zone', 'msg': '색종이 위치 모름 → 눕혀 놓음'}
    cc = dict(class_cfg(o['name']))
    pl = None if failed_plan else upright_plan(o, cc, True, o['x'], o['y'])   # 자동 분류 중엔 이미 계산한 결과(실패)를 씀
    rz = math.hypot(zone['x'], zone['y'])
    if not pl:
        return {'mode': 'none', 'msg': f"세울 수 있는 자세 없음 (색종이 {rz:.0f}cm · 중간 자리도 없음) → 눕혀 놓음"}
    if pl['mode'] == 'direct':
        return {'mode': 'direct', 'msg': f"바로 세움 (기울기 {pl['tilt']}°)"}
    return {'mode': 'stage', 'msg': f"중간 자리 {tuple(pl['stage_xy'])} 에 눕혔다 다시 쥐고 세움"}


def _upright_worker():
    while True:
        time.sleep(0.7)
        try:
            with vision.lock:
                objs = [o for o in vision.objects if o.get('neck') and o.get('x') is not None and not o.get('in_zone')]
            for o in objs:
                kk = _upright_key(o)
                if kk not in UPRIGHT_ST:
                    if len(UPRIGHT_ST) > 200:
                        UPRIGHT_ST.clear()
                    UPRIGHT_ST[kk] = upright_status(o)
        except Exception as e:                          # 표시용 — 실패해도 자동 분류에는 영향 없음
            print('[세워 놓기 표시]', e)


def wrap_wrist(w):
    """손목(5번) 각도를 서보 범위 안으로: 그리퍼는 180° 돌려도 같은 방향으로 잡으니 실제 180°(= 서보 180×배율°)씩 옮겨 봄.
    범위 밖 값을 그대로 보내면 서보가 끝에서 잘려 방향이 틀어짐 (예: 손목 배율·오프셋 때문에 -10° → 0° 로 잘림)"""
    lo, hi = cfg['limits'][4]
    if lo <= w <= hi:
        return w
    half = 180.0 * abs(float(cfg['kin'].get('wrist_rot_scale', 1.0)) or 1.0)
    cands = [w + k * half for k in (-2, -1, 1, 2) if lo <= w + k * half <= hi]
    if not cands:
        return max(lo, min(hi, w))
    n = wrist_neutral()
    return min(cands, key=lambda c: abs(c - n))


def reach_ok(x, y, cc):
    """실제 집기와 같은 도달 검사 (보정표 적용 좌표, 접근 높이 + 집는 높이) — 모의 배치와 후보 선택이 함께 씀"""
    cx, cy = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
    za = core.reach_z(cx, cy, cc['height'] + cfg['approach_height'], cc['height'] + 2.0, cfg['kin'], cfg['limits'])
    zg = core.ik_auto(cx, cy, cc.get('grasp_z', 1.5), cfg['kin'], cfg['limits'])[0]
    return za is not None and zg is not None


def gen_layout(n, names, seed=None):
    """23cm 호 안 무작위 배치: 팔이 닿고, 서로 7cm 이상, 색종이 구역에서 8cm 이상 떨어지게"""
    import random
    rnd = random.Random(seed)
    R = min(23.0, cfg['workspace_radius'])
    out, tries = [], 0
    pool = list(names)
    rnd.shuffle(pool)
    while len(out) < n and tries < 4000:
        tries += 1
        r, ang = rnd.uniform(max(12.0, cfg['workspace_min_r']), R), rnd.uniform(-75, 75)
        x, y = r * math.cos(math.radians(ang)), r * math.sin(math.radians(ang))
        if any(math.hypot(x - o['x'], y - o['y']) < 7 for o in out):
            continue
        if any(math.hypot(x - z['x'], y - z['y']) < 8 for z in ZONES.values()):
            continue
        name = pool[len(out) % len(pool)]
        cc = class_cfg(name)
        if not reach_ok(x, y, cc):           # 예전엔 접근 높이만 검사 → 실제 후보 선택(집는 높이 포함)에서 빠지는 배치가 생김
            continue
        out.append({'i': len(out), 'name': name, 'x': round(x, 1), 'y': round(y, 1), 'angle': rnd.randint(0, 179),
                    'truth': truth_of(name)})
    return out


PLACE_KO = {'bin': '색종이에 놓기', 'back': '제자리에 내려놓기', 'hold': '들었다 내려놓기'}


class AutoCal:
    """자동 위치 보정: 그리퍼 위 ArUco 마커를 위 카메라로 보며
    (1) 격자 측정 → 오차 보정표 자동 입력 + 팔 치수·offset 자동 맞춤
    (2) 테이블 높이 측정 (천천히 내려가다 닿는 높이 = 충돌 감지 원리) → d1 보정
    (3) 반복 정확도 시험 (같은 점을 여러 방향에서 → 백래시 보정 효과 확인)"""
    FILE = None

    def __init__(self):
        self.running, self.kind, self.phase = False, None, '대기'
        self.progress = [0, 0]
        self.stop_evt = threading.Event()
        self.result = load_json(P('autocal.json'), {})

    def status(self):
        return {'running': self.running, 'kind': self.kind, 'phase': self.phase, 'progress': self.progress,
                'result': {k: v for k, v in self.result.items() if k != 'samples'},
                'samples': self.result.get('samples', [])[-60:]}

    def _start(self, kind, fn):
        with START_LOCK:
            if self.running:
                return '이미 실행 중이에요'
            b = busy_reason(('autocal',))
            if b:
                return b
            if not arm.enabled or not arm.torque:
                return '모터 활성화가 필요해요'
            if calib['top'].H is None:
                return '위 카메라 좌표 보정(기준점)이 먼저 필요해요'
            self.stop_evt.clear()
            self.running, self.kind = True, kind

        def run():
            try:
                fn()
            except Exception as e:
                self.phase = f'오류: {e}'
            finally:
                try:
                    # 정지·비상 정지면 복귀하지 않음. 복귀가 끝난 뒤에야 running=False → 복귀 중 새 작업이 시작되지 않음
                    if not self.stop_evt.is_set() and cfg['home_pose'] in poses():
                        arm.move_and_wait(poses()[cfg['home_pose']], cfg['move_ms'], self.stop_evt)
                except Exception:
                    pass
                self.running = False
        threading.Thread(target=run, daemon=True).start()
        return f'{kind} 시작'

    def stop(self):
        self.stop_evt.set()
        return '정지 요청'

    # ---- 마커 측정
    def measure(self, z_marker, tries=8, sv=None):
        """마커 위치 측정: '새' 화면(프레임 번호·픽셀 서명이 다른 화면)마다 1번만 셈.
        예전엔 멈춘 화면 한 장이 측정 3회로 집계됐음 → 이제 min_frames 장의 서로 다른 화면 + 흩어짐 검사"""
        ac = cfg['aruco']
        mid = ac.get('id', 0)
        need = int(ac.get('min_frames', 2))
        found, seen = [], set()
        cam = cams['top']
        for _ in range(tries):
            if cam.is_fallback():
                break
            f, seq, _ts = cam.get_seq()
            if f is not None:
                sig = seq if (cam.sim and not cfg.get('vote', {}).get('sig_check_sim')) else \
                    hash(cv2.resize(f, (80, 60), interpolation=cv2.INTER_NEAREST).tobytes())
                if (seq, sig) not in seen and seq not in {s for s, _ in seen} and sig not in {g for _, g in seen}:
                    seen.add((seq, sig))
                    if sv is not None:
                        mf = marker_find(calib['top'].undistort(f), sv)     # 12-07 마커 상자(캡)면 보이는 면으로
                        if mf:
                            found.append((mf['mx'], mf['my'], mf['u'], mf['v']))
                    else:
                        d = core.aruco_detect(calib['top'].undistort(f), mid)
                        if d:
                            xy = table_xy_at_height('top', d['u'], d['v'], z_marker)
                            if xy:
                                found.append((xy[0], xy[1], d['u'], d['v']))
            if len(found) >= max(3, need):
                break
            time.sleep(0.12)
        if not found:
            return None
        arr = np.array(found)
        m = np.median(arr, axis=0)
        spread = float(np.max(np.hypot(arr[:, 0] - m[0], arr[:, 1] - m[1]))) if len(found) > 1 else 0.0
        valid = len(found) >= need and spread <= float(ac.get('max_spread_cm', 1.0))
        why = None if valid else (f'새 화면 {len(found)}/{need}장 (카메라 멈춤?)' if len(found) < need
                                  else f'화면마다 위치가 {spread:.1f}cm 흩어짐')
        return {'mx': float(m[0]), 'my': float(m[1]), 'u': float(m[2]), 'v': float(m[3]), 'n': len(found),
                'spread': round(spread, 2), 'valid': valid, 'why': why}

    def _goto_raw(self, x, y, z, grip=None):
        """보정 없이(오차 보정표 미적용) 순수 IK 로 이동 → 원래 오차를 그대로 잼.
        11-30: 가장 세운 기울기(0.5° 단위) → 마커 면이 카메라를 더 똑바로 봄"""
        if cfg['aruco'].get('steep', True):
            sv, p = core.steepest_pitch(x, y, z, cfg['kin'], cfg['limits'])
        else:
            sv, p = core.ik_auto(x, y, z, cfg['kin'], cfg['limits'])
        if sv is None:
            return None
        if not backlash_move(sv + [wrist_neutral(), cfg['gripper_open'] if grip is None else grip],
                             cfg['move_ms'], self.stop_evt):
            return None                    # 이동 거절·정지 → 그 자리에서 잰 값은 쓰지 않음
        return sv

    def _marker_px(self, x, y, z):
        """그 자세에서 마커가 위 카메라 화면 어디에 보일지 (px) — 화면 밖이면 None"""
        sv = (core.steepest_pitch(x, y, z, cfg['kin'], cfg['limits'])[0] if cfg['aruco'].get('steep', True)
              else core.ik_auto(x, y, z, cfg['kin'], cfg['limits'])[0])
        if sv is None:
            return None, None
        mx, my, mz = core.marker_point(sv, cfg['kin'], float(cfg['aruco'].get('dz_cm', 5.0)), marker_off())
        f = cams['top'].get()
        wh = (f.shape[1], f.shape[0]) if f is not None else (640, 480)
        q = proj_px(calib['top'], mx, my, mz, wh) if calib['top'].H is not None else None
        return sv, (None if q is None else (float(q[0]), float(q[1]), wh))

    def grid_points(self, with_skipped=False):
        c = cfg['aruco']
        n = int(c.get('grid', 5))
        mg = float(c.get('view_margin_px', 25))
        pts, skipped = [], []
        for z in c.get('heights', [3.0, 7.0]):
            for r in np.linspace(c.get('r_min', 12), c.get('r_max', 23), n):
                for ang in np.linspace(-c.get('ang', 55), c.get('ang', 55), n):
                    x, y = r * math.cos(math.radians(ang)), r * math.sin(math.radians(ang))
                    sv, q = self._marker_px(x, y, z)
                    if sv is None:
                        continue
                    if q is not None:
                        u, v, (w_, h_) = q
                        if not (mg <= u <= w_ - mg and mg <= v <= h_ - mg):
                            skipped.append((round(x, 1), round(y, 1), z))   # 11-30: 마커가 위 카메라 화면 밖·가장자리 → 측정 안 함
                            continue
                    pts.append((round(x, 1), round(y, 1), z))
        return (pts, skipped) if with_skipped else pts

    def run_corners(self):
        """11-30 미리 확인: 격자의 네 구석 + 가운데 (낮은 층)에서만 마커를 찾아봄 → 격자 측정 전에 위치·크기 문제를 바로 앎"""
        pts, skipped = self.grid_points(with_skipped=True)
        low = [p for p in pts if p[2] == min(q[2] for q in pts)] if pts else []
        if not low:
            self.phase = '확인할 점이 없어요 (모두 화면 밖이거나 팔이 안 닿음)'
            return
        def pick(f):
            return min(low, key=f)
        sel = [pick(lambda p: -p[1] - p[0] * 0.01), pick(lambda p: p[1] - p[0] * 0.01),          # 왼쪽 먼/오른쪽 먼
               pick(lambda p: -p[1] + p[0] * 0.01), pick(lambda p: p[1] + p[0] * 0.01),          # 왼쪽 가까운/오른쪽 가까운
               pick(lambda p: abs(p[1]) + abs(p[0] - 17))]
        sel = list(dict.fromkeys(sel))
        dz = float(cfg['aruco'].get('dz_cm', 5.0))
        out = []
        self.progress = [0, len(sel)]
        for i, (x, y, z) in enumerate(sel):
            if self.stop_evt.is_set():
                break
            self.phase = f'구석 확인 {i + 1}/{len(sel)} ({x}, {y})'
            sv = self._goto_raw(x, y, z)
            if sv is None:
                out.append({'x': x, 'y': y, 'ok': False, 'why': '이동 실패'})
                continue
            time.sleep(cfg['aruco'].get('settle_s', 1.0))
            px, py, pz = core.marker_point(sv, cfg['kin'], dz, marker_off())
            f = cams['top'].get()
            d = marker_find(calib['top'].undistort(f), sv) if f is not None else None
            out.append({'x': x, 'y': y, 'ok': bool(d), 'side_px': round(d['side_px'], 1) if d else None,
                        'mode': d.get('mode') if d else None})
            self.progress = [i + 1, len(sel)]
        nok = sum(o['ok'] for o in out)
        small = [o for o in out if o['ok'] and o['side_px'] < 22]
        self.result = {**{k: v for k, v in self.result.items() if k != 'corners'}, 'corners': out}
        self.phase = (f"구석 확인: {nok}/{len(out)}곳 인식 · 화면 밖이라 뺀 점 {len(skipped)}곳 · "
                      + ' / '.join(f"({o['x']},{o['y']}) {'✓ ' + str(o['side_px']) + 'px' if o['ok'] else '✗'}" for o in out)
                      + (' — 22px 미만이 있으면 50mm 마커 권장' if small else '')
                      + ('' if nok == len(out) else ' — ✗ 자리: 리본·선이 가리는지, 반사, 마커 수평 확인'))
        state_msg(self.phase)

    def run_grid(self):
        dz = float(cfg['aruco'].get('dz_cm', 5.0))
        pts = self.grid_points()
        self.progress = [0, len(pts)]
        samples = []
        for i, (x, y, z) in enumerate(pts):
            if self.stop_evt.is_set():
                break
            self.phase = f'격자 측정 {i + 1}/{len(pts)} ({x}, {y}, z {z})'
            sv = self._goto_raw(x, y, z)
            if sv is None:
                continue
            time.sleep(cfg['aruco'].get('settle_s', 1.0))
            px, py, pz = core.marker_point(sv, cfg['kin'], dz, marker_off())
            m = self.measure(pz, sv=sv)
            self.progress = [i + 1, len(pts)]
            if m is None:
                samples.append({'tx': x, 'ty': y, 'z': z, 'servos': sv, 'found': False})
                continue
            ex, ey = round(m['mx'] - px, 2), round(m['my'] - py, 2)
            s_ = {'tx': x, 'ty': y, 'z': z, 'servos': sv, **m, 'ex': ex, 'ey': ey}
            if not m['valid']:
                s_.update(found=False, reject=m['why'])
            elif math.hypot(ex, ey) > float(cfg['aruco'].get('max_err_cm', 5.0)):
                s_.update(found=False, reject=f'이상치 (오차 {math.hypot(ex, ey):.1f}cm)')
            else:
                s_['found'] = True
            samples.append(s_)
            self.result = {'kind': 'grid', 'samples': samples, 'kin': cfg['kin'], 'dz': dz, 'complete': False}   # 진행 중
        ok = [s for s in samples if s.get('found')]
        e = [math.hypot(s['ex'], s['ey']) for s in ok]
        self.result = {'kind': 'grid', 'when': datetime.now().strftime('%m-%d %H:%M'), 'samples': samples,
                       'complete': not self.stop_evt.is_set() and len(samples) == len(pts),
                       'kin': json.loads(json.dumps(cfg['kin'])), 'dz': dz, 'mount': marker_off(), 'found': len(ok), 'total': len(samples),
                       'mean_cm': round(float(np.mean(e)), 2) if e else None,
                       'max_cm': round(float(np.max(e)), 2) if e else None}
        save_json(P('autocal.json'), self.result)
        rej = [s for s in samples if s.get('reject')]
        self.result['rejected'] = len(rej)
        save_json(P('autocal.json'), self.result)
        self.phase = (f"격자 측정 끝: 유효 {len(ok)}/{len(samples)}곳, 평균 오차 {self.result['mean_cm']}cm"
                      + (f" · 제외 {len(rej)}곳 (같은 화면·흩어짐·이상치)" if rej else '')
                      if ok else '유효한 측정이 없어요 — 마커가 위 카메라에 보이는지·카메라가 멈추지 않았는지 확인')
        state_msg(self.phase)

    def apply_table(self, low_only=True):
        """격자 결과 → 역기구학 오차 보정표 (집는 높이에 가까운 낮은 층만 기본 사용)"""
        ac = cfg['aruco']
        rk = self.result.get('kin') or {}
        def _diff(k):
            try:
                return not np.allclose(np.asarray(rk[k], float), np.asarray(cfg['kin'].get(k, 0), float), atol=1e-6)
            except Exception:
                return rk[k] != cfg['kin'].get(k)
        diff = [k for k in ('d1', 'a2', 'a3', 'a4', 'offset') if k in rk and _diff(k)]
        if self.result.get('kin_stale') or diff:
            # 팔 치수가 바뀐 뒤의 옛 격자 → 그 오차는 지금 치수 기준이 아님 (예전엔 옛 격자 4점이 그대로 다시 저장됨)
            return (f"이 격자는 예전 팔 치수로 잰 거예요 ({', '.join(diff) or '팔 치수 적용 후'} 바뀜) — 적용 안 함. "
                    '지금 치수로 격자 측정을 다시 하세요')
        if self.result.get('kind') == 'grid' and self.result.get('complete') is False:
            return '중단된 격자 측정이에요 (정지·비상 정지) — 진단용으로만 남기고 보정표는 그대로 둠. 다시 측정하세요'
        S = [s for s in self.result.get('samples', []) if s.get('found') and s.get('valid', True)
             and math.hypot(s['ex'], s['ey']) <= float(ac.get('max_err_cm', 5.0))]
        if not S:
            return '유효한 격자 측정이 없어요 — 기존 보정표 그대로'
        if low_only:
            zmin = min(s['z'] for s in S)
            S = [s for s in S if s['z'] == zmin]
        if len(S) > 3:                       # 나머지와 크게 다른 점(중앙값에서 3cm 이상) 한 번 더 제외
            mx, my = np.median([s['ex'] for s in S]), np.median([s['ey'] for s in S])
            S = [s for s in S if math.hypot(s['ex'] - mx, s['ey'] - my) <= 3.0]
        need = int(ac.get('min_points', 4))
        if len(S) < need:
            # 예전엔 점 1개(오차 25cm)로도 기존 자동 보정표를 통째로 교체 → 이제 유지
            return f'유효한 점이 {len(S)}개뿐이에요 ({need}개 이상 필요) — 기존 자동 보정표를 그대로 둠'
        pts = [p for p in core.ikcorr_points() if p.get('src') != 'auto']
        for s in S:
            pts.append({'x': s['tx'], 'y': s['ty'], 'ex': s['ex'], 'ey': s['ey'], 'src': 'auto'})
        save_json(core.IKCORR_FILE, pts)
        cfg.update({'ik_correction': True})
        return f'보정표에 자동 측정점 {len(S)}개 적용 (직접 입력한 점은 유지)'

    def fit(self):
        S = [s for s in self.result.get('samples', []) if s.get('found')]
        if len(S) < 8:
            return None, '마커를 찾은 측정점이 8개 이상 필요해요'
        f = core.fit_kinematics([{'servos': s['servos'], 'mx': s['mx'], 'my': s['my']} for s in S],
                                self.result.get('kin', cfg['kin']), self.result.get('dz', 5.0),
                                off=self.result.get('mount') or marker_off())
        self.result['fit'] = {k: v for k, v in f.items() if k != 'kin'}
        self.result['fit_kin'] = f['kin']
        save_json(P('autocal.json'), self.result)
        return f, f"팔 치수 맞춤: 오차 {f['before_rms']} → {f['after_rms']}cm"

    def apply_fit(self):
        k = self.result.get('fit_kin')
        if not k:
            return '먼저 팔 치수 맞춤을 계산하세요'
        cfg.update({'kin': {kk: k[kk] for kk in ('a2', 'a3', 'a4', 'offset')}})
        pts = [p for p in core.ikcorr_points() if p.get('src') != 'auto']
        save_json(core.IKCORR_FILE, pts)        # 치수가 바뀌었으니 예전 자동 측정점은 무효
        self.result['kin_stale'] = True         # 이 결과의 격자도 무효 → 다시 측정해야 보정표에 들어감
        save_json(P('autocal.json'), self.result)
        return '팔 치수 적용 (예전 자동 보정점 삭제) → 격자 측정을 한 번 더 하면 남은 오차가 보정표로 들어가요'

    # ---- 테이블 높이 (닿는 높이)
    def run_probe(self):
        pc = cfg['probe']
        res = []
        pts = pc.get('points', [[16, 0]])
        self.progress = [0, len(pts)]
        closed = max(cfg['classes'].values(), key=lambda c: c.get('grip_close', 0)).get('grip_close', 160)
        for i, (x, y) in enumerate(pts):
            if self.stop_evt.is_set():
                break
            self.phase = f'테이블 높이 측정 {i + 1}/{len(pts)} ({x}, {y})'
            sv = self._goto_raw(x, y, pc.get('start_z', 4.0), grip=closed)
            if sv is None:
                res.append({'x': x, 'y': y, 'contact_z': None, 'err': '도달 불가'})
                continue
            time.sleep(0.4)
            z, hits, contact = pc.get('start_z', 4.0), 0, None
            while z > pc.get('min_z', -1.5) and not self.stop_evt.is_set():
                z -= pc.get('step_cm', 0.25)
                s2, _ = core.ik_auto(x, y, z, cfg['kin'], cfg['limits'])
                if s2 is None:
                    break
                arm.move_and_wait(s2 + [wrist_neutral(), closed], 250, self.stop_evt, settle=0.15)
                if arm.sim:
                    continue
                act = [arm.read(k) for k in (2, 3, 4)]
                lag = max([abs(s2[k - 1] - v) for k, v in zip((2, 3, 4), act) if v is not None] or [0])
                hits = hits + 1 if lag > pc.get('lag', 6) else 0
                if hits >= 2:
                    contact = round(z + pc.get('step_cm', 0.25), 2)
                    break
            self._goto_raw(x, y, pc.get('start_z', 4.0), grip=closed)
            res.append({'x': x, 'y': y, 'contact_z': contact})
            self.progress = [i + 1, len(pts)]
        cz = [r['contact_z'] for r in res if r.get('contact_z') is not None]
        out = {'points': res, 'when': datetime.now().strftime('%m-%d %H:%M')}
        if cz:
            mean = float(np.mean(cz))
            out.update(mean_z=round(mean, 2), spread=round(float(np.ptp(cz)), 2),
                       d1_now=cfg['kin']['d1'], d1_suggest=round(cfg['kin']['d1'] - mean, 2))
        self.result['probe'] = out
        save_json(P('autocal.json'), self.result)
        self.phase = (f"테이블 높이: 평균 {out['mean_z']}cm 에서 닿음 (곳마다 차이 {out['spread']}cm) → d1 제안 {out['d1_suggest']}"
                      if cz else '닿는 순간을 감지 못했어요 (probe.lag 를 낮추거나 시뮬 모드인지 확인)')
        state_msg(self.phase)

    # ---- 반복 정확도 (백래시 보정 켬/끔 비교)
    def run_repeat(self, n=6):
        x, y, z = 16.0, 0.0, 6.0
        dz = float(cfg['aruco'].get('dz_cm', 5.0))
        out = {}
        bd0 = cfg.get('anti_backlash_deg', 3.0)
        try:
            for label, bd in (('보정 끔', 0.0), ('보정 켬', bd0 or 3.0)):
                cfg.data['anti_backlash_deg'] = bd
                ms = []
                for k in range(n):
                    if self.stop_evt.is_set():
                        break
                    self.phase = f'반복 정확도 ({label}) {k + 1}/{n}'
                    side = 25 if k % 2 == 0 else -25           # 왼쪽·오른쪽에서 번갈아 접근
                    self._goto_raw(x * math.cos(math.radians(side)), x * math.sin(math.radians(side)), z)
                    sv = self._goto_raw(x, y, z)
                    time.sleep(cfg['aruco'].get('settle_s', 1.0))
                    m = self.measure(core.marker_point(sv, cfg['kin'], dz, marker_off())[2], sv=sv) if sv else None
                    if m:
                        ms.append((m['mx'], m['my']))
                if ms:
                    a_ = np.array(ms)
                    c_ = a_.mean(0)
                    out[label] = {'n': len(ms), 'spread_max': round(float(np.max(np.linalg.norm(a_ - c_, axis=1))) * 2, 2),
                                  'std': round(float(np.sqrt(((a_ - c_) ** 2).sum(1).mean())), 2)}
        finally:
            cfg.data['anti_backlash_deg'] = bd0
        self.result['repeat'] = {'when': datetime.now().strftime('%m-%d %H:%M'), **out}
        save_json(P('autocal.json'), self.result)
        self.phase = '반복 정확도: ' + ' / '.join(f"{k} 흩어짐 {v['spread_max']}cm" for k, v in out.items())
        state_msg(self.phase)


def backlash_move(target, ms, stop=None):
    """베이스 서보(1번)는 항상 각도가 커지는 방향으로 도착: 줄어드는 쪽이면 목표보다 조금 더 가서 되돌아옴
    (취미용 서보는 기어 틈 때문에 도착 방향에 따라 멈추는 위치가 달라짐)"""
    bd = float(cfg.get('anti_backlash_deg', 3.0) or 0)
    t = list(target)
    if bd > 0 and t[0] < arm.cmd[0] - 0.5:
        pre = list(t)
        pre[0] = max(cfg['limits'][0][0], t[0] - bd)
        if not arm.move_and_wait(pre, max(250, int(ms * 0.8)), stop, settle=0.05):
            return False
        return arm.move_and_wait(t, 300, stop)
    return arm.move_and_wait(t, ms, stop)


def cap_on():
    return bool((cfg['aruco'].get('cap') or {}).get('enabled'))


def marker_find(img_und, sv):
    """12-07 그리퍼 마커 찾기: 마커 상자(캡)면 보이는 면 중 가장 크게 보이는 면 → 윗면 중심 위치로 바꿔서.
    꺼져 있으면 예전처럼 마커 한 장. 반환 {mx, my, u, v, side_px, face, id} 또는 None"""
    ac = cfg['aruco']
    dz = float(ac.get('dz_cm', 5.0))
    top = core.marker_point(sv, cfg['kin'], dz, marker_off())
    if not cap_on():
        d = core.aruco_detect(img_und, ac.get('id', 0))
        if not d:
            return None
        xy = table_xy_at_height('top', d['u'], d['v'], top[2])
        return None if not xy else {'mx': xy[0], 'my': xy[1], 'u': d['u'], 'v': d['v'], 'side_px': d['side_px'], 'face': 'top', 'id': ac.get('id', 0)}
    ids = core.cap_ids(ac)
    inv = {v: k for k, v in ids.items()}
    fc_cm = float((ac.get('cap') or {}).get('face_mm', 44)) / 10.0
    best = None
    for d in core.aruco_detect_all(img_und, list(ids.values())):
        f = inv[d['id']]
        fp = top if f == 'top' else core.cap_point(sv, cfg['kin'], dz, marker_off(), f, fc_cm)
        xy = table_xy_at_height('top', d['u'], d['v'], fp[2])
        if not xy:
            continue
        sc = d['side_px'] * (1.15 if f == 'top' else 1.0)
        if best is None or sc > best[0]:
            best = (sc, {'mx': xy[0] - (fp[0] - top[0]), 'my': xy[1] - (fp[1] - top[1]), 'u': d['u'], 'v': d['v'],
                         'side_px': d['side_px'], 'face': f, 'id': d['id']})
    return best[1] if best else None


def table_xy_at_height(cam, u, v, h):
    """위 카메라 픽셀(보정 화면) → 높이 h(cm) 에 있는 점의 테이블 x, y (원근 보정)"""
    p = calib[cam].px_to_table(u, v)
    if p is None:
        return None
    f = cams[cam].get()
    cxy = calib[cam].camera_xy((f.shape[1], f.shape[0])) if f is not None else None
    Hc = cam_height()
    if cxy is None or Hc <= h:
        return p
    return (cxy[0] + (p[0] - cxy[0]) * (Hc - h) / Hc, cxy[1] + (p[1] - cxy[1]) * (Hc - h) / Hc)


def act_guard(cmd):
    """ACT 출력 안전장치: 그리퍼 끝이 테이블 아래로 가거나 작업 반경을 크게 벗어나는 명령은 막음"""
    try:
        x, y, z, _ = core.fk(cmd[:4], cfg['kin'])
    except Exception:
        return False                   # 계산 못 하면 막음 (예전엔 통과)
    if not all(math.isfinite(v) for v in (x, y, z)):
        return False
    return z >= cfg['act'].get('min_z_cm', 0.0) and math.hypot(x, y) <= cfg['workspace_radius'] + 5


def class_success():
    """지난 실험 기록 → 물체별 (성공 확률 추정, 평균 시간). 기록이 적으면 중간값(0.5)에 가깝게"""
    # 성공 = 자동 분류(색종이에 놓기) 시도 중 '최종 판정'이 맞는 구역인 것. 위 카메라 확인이 있으면 그걸로:
    #   맞는 구역 → 성공 / 다른 구역·원래 자리에 남음 → 실패 / 확인 없음 → 시도 기록의 ok
    # 단독 집기 시험(들었다 내려놓기·제자리)은 '색종이 배치' 성공이 아니라서 따로 (lift_test) — 예전엔 둘을 합쳐 0.75 같은 값이 나옴
    recs, last_by_aid = [], {}
    if os.path.exists(LOG_FILE):
        for line in open(LOG_FILE, encoding='utf-8'):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get('dry_run'):
                continue
            if r.get('event') == '시도':
                if str(r.get('stage', '')).startswith('도달'):
                    continue
                r['_final'] = None
                recs.append(r)
                if r.get('aid') is not None:
                    last_by_aid[r['aid']] = r
            elif r.get('confirm') and r.get('aid') is not None and r['aid'] in last_by_aid:
                t = last_by_aid[r['aid']]
                if r['confirm'] == 'zone':
                    t['_final'] = (r.get('placed_zone') or t.get('category')) == t.get('category')
                elif r['confirm'] in ('wrong', 'left'):
                    t['_final'] = False
    d, lt = {}, {}
    for r in recs:
        if r.get('mode') == 'test' or r.get('place') in ('back', 'hold'):
            a = lt.setdefault(r.get('obj'), [0, 0])
            a[0] += 1
            a[1] += 1 if r.get('t_lift') is not None or r.get('ok') else 0
            continue
        ok_ = r['_final'] if r['_final'] is not None else bool(r.get('ok'))
        a = d.setdefault(r.get('obj'), [0, 0, 0.0])
        a[0] += 1
        a[1] += 1 if ok_ else 0
        a[2] += r.get('sec', 0) or 0
    out = {k: {'p': (v[1] + 1) / (v[0] + 2), 'sec': v[2] / v[0] if v[0] else 30.0, 'n': v[0]} for k, v in d.items()}
    for k, v in lt.items():
        out.setdefault(k, {'p': 0.5, 'sec': 30.0, 'n': 0})['lift_test'] = {'n': v[0], 'ok': v[1]}
    return out


def grip_width_cm(o, cc):
    """집기 전 '너무 넓어 못 집음' 검사에 쓰는 실제로 쥘 폭 (11-30). None = 검사 안 함.
    예전: 위 카메라 마스크의 짧은 폭 그대로 → 키 큰 물체는 원근으로 크게 보이고(높이 h 면 Hc/(Hc-h) 배),
    요플레는 사각 테두리(6.8cm)까지 재서 항상 6cm 넘음 → 선 요플레·종이공까지 '집을 수 없어 제외'"""
    if o.get('name') in ((cfg.get('grasp_rules') or {}).get('wall_classes') or ['yogurt_cup']):
        return None                                   # 요플레: 자세마다 쥐는 곳이 따로 있음 (입구 위 = 벽, 뒤집힘·누움 = 몸통)
    if core.object_kind(o.get('name', ''), cc) in ('soft', 'flat'):
        return None                                   # 구겨진 종이·비닐·과자봉지: 눌러 쥠
    if o.get('grip_w'):
        return float(o['grip_w'])
    wid = o.get('wid_cm')
    if not wid:
        return None
    h = float(cc.get('height', 0) or 0)
    Hc = cam_height()
    return round(float(wid) * max(0.3, (Hc - h) / Hc), 1)    # 윗면이 카메라에 가까워 크게 보인 만큼 줄임 (grasp_plan 과 같은 식)


def retry_budget(left, untried_n, avg_first, margin, est_retry):
    """재시도 예산 = 남은 시간 − 끝 여유 − 미시도 물체 수 × 첫 시도 평균 시간.
    예) 105초 남음, 미시도 2개, 첫 시도 각 40초, 여유 10초 → 15초. 이 물체 재시도 예상이 그보다 길면 안 해 본 물체 먼저"""
    b = left - margin - untried_n * avg_first
    return b, (untried_n > 0 and b < est_retry)


def rank_candidates(cands, objs, stats=None, deferred=()):
    """집기 순서 = 팔이 닿는 물체만, 인식 신뢰도 높은 물체 먼저 (같으면 성공 확률·시간·거리 점수).
    미룬 물체는 맨 뒤. '집는 순서 지정'(pick_order)을 켜면 그 목록이 우선"""
    stats = stats or {}
    order, dropped = [], []
    for o in cands:
        cc = dict(class_cfg(o['name']))
        if o.get('eff_height') is not None:          # 누운 물체: 집기와 같은 높이로 도달 검사
            cc['height'] = o['eff_height']
            cc['grasp_z'] = o.get('eff_grasp_z', cc.get('grasp_z'))
        wid, gmax = grip_width_cm(o, cc), cfg.get('gripper_max_open_cm', 6.0)
        box_ok_ = bool(o.get('box_face')) and (cfg.get('box_grasp') or {}).get('enabled', True)   # 12-07: 상자는 상자 전용 집기(똑바로·꼬집기)로 폭이 넓어도 잡음
        nodrop_ = not cfg.get('rank_drop', False)   # 12-08 기본: 폭·도달로 후보에서 빼지 않음 (거리 관계없이 일단 시도)
        if wid and wid > gmax and o.get('category') != 'vinyl' and not cc.get('soft') and not box_ok_ and not nodrop_:
            dropped.append((o, f"짧은 폭 {wid}cm > 그리퍼 최대 {gmax}cm — 집을 수 없어 제외 (부드러우면 classes.soft=true)"))
            continue
        if not nodrop_ and not reach_ok(o['x'], o['y'], cc):
            dropped.append((o, f"팔이 닿지 않아 제외 (로봇에서 {o.get('r', 0):.1f}cm)"))
            continue
        others = [p for p in objs if p is not o and 'x' in p and not p.get('is_zone')]
        gap = min([math.hypot(p['x'] - o['x'], p['y'] - o['y']) for p in others] or [30.0])
        st = stats.get(o['name'], {'p': 0.5, 'sec': 30.0})
        o['p_success'] = round(st['p'], 2)
        o['score'] = round(0.3 * o.get('conf', 0.5) + 0.8 * st['p'] - st['sec'] / 300
                           - 0.02 * o.get('r', 15) + min(0.3, 0.03 * gap)
                           - (10 if o.get('tid', o['name']) in deferred else 0)
                           - (0.25 if not is_known(o['name']) else 0)           # 처음 보는 물체는 아는 물체 뒤에
                           - (0.5 if o.get('resort') else 0), 3)                 # 틀린 색종이 재분류는 아직 안 옮긴 물체 다음
        order.append(o)
    # 순서 (11-28): 인식 신뢰도가 높은 물체부터 — 확실한 것을 먼저 옮기면 남은 물체는 소거법으로 이름이 더 잘 정해짐.
    # 미룬 물체·틀린 색종이 재분류·처음 보는 물체는 뒤로. 신뢰도가 거의 같으면(0.02 단위) 위 점수(성공률·시간·거리) 순
    order.sort(key=lambda o: (o.get('tid', o['name']) in deferred, bool(o.get('resort')), not is_known(o['name']),
                              -round(float(o.get('conf', 0.5)) / 0.02), -o['score']))
    po = cfg.get('pick_order') or {}
    if po.get('enabled') and po.get('order'):
        # 집는 순서 지정: 목록 순서(이름 또는 재질) → 같은 칸 안에서는 위 점수 순. 미룬 물체는 여전히 맨 뒤.
        # 목록의 물체가 지금 안 보이면 다음 칸으로 넘어가고, 다음 관측에서 보이면 그때 순서대로
        lst = list(po['order'])

        def _k(o):
            n = lst.index(o['name']) if o['name'] in lst else (lst.index(o.get('category')) if o.get('category') in lst else len(lst))
            return (o.get('tid', o['name']) in deferred, n)
        order.sort(key=_k)
        for o in order:
            o['order_rank'] = _k(o)[1]
    order = block_first_order(order, deferred)
    return {'order': order, 'dropped': dropped}


def _blocks(h, l, bf):
    """12-09 C: 높은 물체 h 가 낮은 물체 l 을 집을 때 걸리나 — 바로 옆(중심 거리 near_cm) 또는 로봇→l 직선 옆 path_cm 안(l 보다 로봇 쪽)"""
    if h.get('x') is None or l.get('x') is None:
        return None
    d = math.hypot(h['x'] - l['x'], h['y'] - l['y'])
    if d <= float(bf.get('near_cm', 5.0)):
        return f"바로 옆 {d:.1f}cm"
    rl = math.hypot(l['x'], l['y'])
    if rl < 1e-6:
        return None
    t = (h['x'] * l['x'] + h['y'] * l['y']) / (rl * rl)          # 로봇(0,0)→l 직선 위 위치 (0 = 로봇, 1 = l)
    if 0.0 < t < 1.0:
        lat = abs(h['x'] * l['y'] - h['y'] * l['x']) / rl
        if lat <= float(bf.get('path_cm', 4.0)):
            return f"팔이 지나가는 길 (직선 옆 {lat:.1f}cm)"
    return None


def block_first_order(order, deferred=()):
    """12-09 C '가로막는 높은 물체 먼저': 낮은 물체(비닐·과자봉지·종이공)를 집으러 내려가다 옆이나 길 위의 높은 물체(야쿠르트·요플레·종이팩)를
    쳐서 팔이 흔들리거나 물체가 날아가는 것 방지 → 그 높은 물체를 먼저. 떨어져 있으면 원래 순서(신뢰도 우선) 그대로.
    높은 물체가 이미 미뤄졌으면(실패) 규칙을 풀고 낮은 물체를 집음 (끝없이 기다리지 않게)"""
    bf = cfg.get('block_first') or {}
    if not bf.get('enabled', True) or len(order) < 2:
        return order
    tall_c = set(bf.get('tall_classes') or ['yakult', 'yogurt_cup', 'carton'])
    low_c = set(bf.get('low_classes') or ['vinyl_bag', 'snack_wrapper', 'paper_ball'])
    mh = float(bf.get('min_tall_h', 3.0))

    def tall(o):
        h_ = o.get('eff_height')
        if h_ is None:
            h_ = class_cfg(o['name']).get('height', 0)
        return o['name'] in tall_c and float(h_ or 0) >= mh and o.get('tid', o['name']) not in deferred

    out = list(order)
    for _ in range(len(out)):
        moved = False
        for i, l_ in enumerate(out):
            if l_['name'] not in low_c:
                continue
            bl = [(h_, _blocks(h_, l_, bf)) for h_ in out[i + 1:] if tall(h_)]
            bl = [(h_, w_) for h_, w_ in bl if w_]
            if bl:
                for h_, w_ in bl:
                    out.remove(h_)
                    h_['block_first'] = {'before': l_['name'], 'why': w_}
                out[i:i] = [h_ for h_, _ in bl]
                moved = True
                break
        if not moved:
            break
    return out


def run_stats():
    """runs.jsonl 의 '시도' 기록 → 방식별·물체별 성공률"""
    rows = []
    if os.path.exists(LOG_FILE):
        for line in open(LOG_FILE, encoding='utf-8'):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get('event') == '시도' and not r.get('dry_run'):
                rows.append(r)
    def agg(key):
        out = {}
        for r in rows:
            k = key(r)
            a = out.setdefault(k, {'n': 0, 'ok': 0, 'sec': 0.0, 'fail': {}})
            a['n'] += 1
            a['sec'] += r.get('sec', 0)
            if r.get('ok'):
                a['ok'] += 1
            else:
                a['fail'][r.get('stage', '?')] = a['fail'].get(r.get('stage', '?'), 0) + 1
        return [{'key': k, 'n': v['n'], 'ok': v['ok'], 'rate': round(100 * v['ok'] / v['n'], 1),
                 'ci': core.wilson(v['ok'], v['n']),
                 'avg_sec': round(v['sec'] / v['n'], 1), 'fail': v['fail']} for k, v in sorted(out.items())]
    causes = {}
    if os.path.exists(LOG_FILE):
        for line in open(LOG_FILE, encoding='utf-8'):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get('cause') and not r.get('dry_run'):
                c = r['cause'].split(' (')[0]
                causes[c] = causes.get(c, 0) + 1
    return {'total': len(rows), 'by_cause': causes, 'by_method': agg(lambda r: r.get('method', '?')),
            'by_object': agg(lambda r: f"{r.get('obj')} · {r.get('method', '?')}")}


auto = AutoSorter()
autocal = AutoCal()
vision = Vision()


class TransitObs(threading.Thread):
    """12-08 옮기는 동안 관측: 집은 물체를 들어 올린 뒤부터 다음 관측 직전까지(옮기기·놓기·돌아오기) 위 카메라로 주기적으로 인식 →
    초기 자세에서는 팔·그리퍼에 가려지는 물체도 '기억'(위치·이름·몇 번 봤나).
    - 집는 순간(내려가기·닫기)에는 안 봄 (서보 읽기 반응이 늦어지지 않게)
    - 들고 있는 물체(공중 → 테이블 엉뚱한 자리로 보임)·그리퍼 근처·색종이 안·알려진 색종이 자리는 기억 안 함
    - 메인 인식은 그대로. ncnn 켜면 옮기는 동안만 NCNN 인식기를 따로 씀 (없으면 PyTorch, 간격 넓게)"""
    DEF = {"mode": "off", "enabled": False, "ncnn": False, "interval_pt": 1.2, "interval_ncnn": 0.5, "min_seen": 2,
           "merge_cm": 3.0, "arm_clear_cm": 7.0, "max_age_s": 150, "conf_scale": 0.9}

    def __init__(self):
        super().__init__(daemon=True)
        self.evt = threading.Event()
        self.busy = threading.Lock()
        self.mem = []
        self.det_ncnn = None
        self.ncnn_err = ''
        self.fmt = 'pt'
        self.stats = {'frames': 0, 'ms': 0.0, 'kept': 0, 'skipped_arm': 0}
        self.err = ''
        self.start()

    def conf(self):
        c = {**self.DEF, **(cfg.get('transit_obs') or {})}
        m = str(c.get('mode') or ('ncnn' if c.get('ncnn') and c.get('enabled') else 'pytorch' if c.get('enabled') else 'off'))
        c['mode'], c['enabled'], c['ncnn'] = m, m != 'off', m == 'ncnn'      # 12-08: 끔 / pytorch / ncnn 하나로 고름
        return c

    def reset(self):
        with self.busy:
            self.mem = []
            self.stats = {'frames': 0, 'ms': 0.0, 'kept': 0, 'skipped_arm': 0}
            self.err = ''
            self.ncnn_err = ''          # 판마다 NCNN 다시 시도 (그 사이 변환했을 수 있음)

    def detector_for(self, c):
        if c.get('ncnn'):
            if self.det_ncnn is None and not self.ncnn_err:
                try:
                    d_ = core.Detector(cfg, sim=args.sim, fmt='ncnn')
                    if d_.model is None:
                        self.ncnn_err = d_.error or 'NCNN 모델을 못 불러옴'
                    else:
                        self.det_ncnn = d_
                except Exception as e:
                    self.ncnn_err = f'NCNN 불러오기 실패: {e}'
            if self.det_ncnn is not None:
                return self.det_ncnn, 'ncnn'
        return detector, 'pt'

    def preload(self):
        _, self.fmt = self.detector_for(self.conf())     # ncnn 켜져 있으면 판 시작 때 미리 불러옴 (옮기는 중 처음 불러오며 CPU 몰리지 않게)
        return self.fmt

    def stop_and_wait(self, timeout=1.5):
        """관측 끝 (메인 관측·집기 시작 전): PyTorch 는 메인과 같은 모델이라 지금 하던 1장이 끝날 때까지 잠깐 기다림.
        NCNN 은 따로 된 모델이라 기다리지 않음 (하던 1장은 기억에만 들어감)"""
        self.evt.clear()
        if self.fmt == 'ncnn' and self.det_ncnn is not None:
            return
        if self.busy.acquire(timeout=timeout):
            self.busy.release()

    def forget(self, x, y, r=4.0):
        self.mem = [e for e in self.mem if math.hypot(e['x'] - x, e['y'] - y) > r]

    @staticmethod
    def dominant(e):
        return max(e['names'].items(), key=lambda kv: (kv[1], e['best_by'][kv[0]].get('conf', 0)))[0]

    def _arm_points(self):
        """그리퍼 끝(명령·실측)과 그 점의 위 카메라 투영(공중에 든 물체가 테이블에 보이는 자리)"""
        pts = []
        H = cam_height()
        cal = calib[cfg['detect_camera']]
        try:
            f_ = cams[cfg['detect_camera']].get()
            cam_xy = cal.camera_xy((f_.shape[1], f_.shape[0])) if f_ is not None else None
        except Exception:
            cam_xy = None
        svs = [list(arm.cmd)]
        if arm.actual and all(v is not None for v in arm.actual[:4]) and time.time() - arm.actual_ts < 1.0:
            svs.append([float(v) for v in arm.actual[:4]] + list(arm.cmd[4:]))
        for sv in svs:
            try:
                gx, gy, gz, _ = core.fk(sv, cfg['kin'])
            except Exception:
                continue
            p = (gx, gy)
            if cam_xy is not None and H > gz + 5:
                k = H / (H - max(0.0, gz))
                p = (cam_xy[0] + (gx - cam_xy[0]) * k, cam_xy[1] + (gy - cam_xy[1]) * k)
            pts.append(((gx, gy), p))
        return pts

    @staticmethod
    def _seg_dist(px, py, a, b):
        ax, ay = a
        bx, by = b
        dx, dy = bx - ax, by - ay
        L = dx * dx + dy * dy
        t = 0.0 if L < 1e-9 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L))
        return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

    @staticmethod
    def _near_known_zone(x, y):
        for cat, z in list(ZONES.items()) + [(k, v) for k, v in ((cfg.get('zone_teach') or {}).get('points') or {}).items()]:
            try:
                r = max(float(z.get('len_cm') or 0), float(z.get('wid_cm') or 0)) / 2 + 2.0 if z.get('len_cm') else 8.0
                if math.hypot(x - float(z['x']), y - float(z['y'])) < r:
                    return True
            except (TypeError, ValueError, KeyError):
                continue
        return False

    def _observe(self, det, c):
        t0 = time.time()
        objs, _ = vision.analyze_transit(det)
        self.stats['frames'] += 1
        self.stats['ms'] = round((time.time() - t0) * 1000, 0)
        arm_pts = self._arm_points()
        rc = float(c['arm_clear_cm'])
        now = time.time()
        for o in objs:
            if o.get('is_zone') or o.get('in_zone') or 'x' not in o or o.get('zone_edge'):
                continue
            if any(self._seg_dist(o['x'], o['y'], g, p) < rc for g, p in arm_pts):
                self.stats['skipped_arm'] += 1
                continue
            if self._near_known_zone(o['x'], o['y']):
                continue
            e = min(self.mem, key=lambda e_: math.hypot(e_['x'] - o['x'], e_['y'] - o['y']), default=None)
            if e is None or math.hypot(e['x'] - o['x'], e['y'] - o['y']) > float(c['merge_cm']):
                e = {'x': o['x'], 'y': o['y'], 'n': 0, 'names': {}, 'best_by': {}, 't0': now}
                self.mem.append(e)
            e['n'] += 1
            e['t'] = now
            e['x'] += (o['x'] - e['x']) / e['n']
            e['y'] += (o['y'] - e['y']) / e['n']
            e['names'][o['name']] = e['names'].get(o['name'], 0) + 1
            b_ = e['best_by'].get(o['name'])
            if b_ is None or o.get('conf', 0) >= b_.get('conf', 0):
                e['best_by'][o['name']] = {k: v for k, v in o.items() if k not in ('tid',)}
            self.stats['kept'] += 1

    def run(self):
        last = 0.0
        while True:
            try:
                c = self.conf()
                if not (c['enabled'] and self.evt.is_set() and auto.running and not auto.dry_run):
                    time.sleep(0.1)
                    continue
                det, fmt = self.detector_for(c)
                self.fmt = fmt
                iv = float(c['interval_ncnn'] if fmt == 'ncnn' else c['interval_pt'])
                if time.time() - last < iv:
                    time.sleep(0.05)
                    continue
                last = time.time()
                with self.busy:
                    if self.evt.is_set():
                        self._observe(det, c)
            except Exception as e:
                self.err = f'옮기는 동안 관측 오류: {e}'
                time.sleep(0.5)

    def target(self, objs, bad_spots):
        """초기 자세에서 후보가 없을 때: 2번 이상 본 기억 물체 중 지금 화면에 안 보이는 것 (한 자리 1번만)"""
        c = self.conf()
        if not c['enabled']:
            return None, None
        now = time.time()
        vis = [o for o in objs if 'x' in o]
        for e in sorted(self.mem, key=lambda e_: -e_['n']):
            if e['n'] < int(c['min_seen']) or e.get('used') or now - e.get('t', 0) > float(c['max_age_s']):
                continue
            if any(math.hypot(o['x'] - e['x'], o['y'] - e['y']) < 4.0 for o in vis):
                continue                    # 지금도 보이는 자리 (가려진 게 아님 · 색종이 안 등) → 메인 판단을 따름
            if any(math.hypot(e['x'] - fx, e['y'] - fy) < 3.0 for fx, fy in bad_spots):
                continue
            nm = self.dominant(e)
            o = dict(e['best_by'][nm])
            o.update({'x': round(e['x'], 1), 'y': round(e['y'], 1), 'from_memory': True, 'pickable': True})
            e['used'] = True
            return o, e
        return None, None

    def crosscheck(self, objs):
        """초기 자세에서 본 물체 이름(재질)이 옮기는 동안 여러 번 본 이름(재질)과 다르면 '애매' 표시 → LLM 에 물어봄"""
        c = self.conf()
        out = []
        if not c['enabled']:
            return out
        for o in objs:
            if o.get('is_zone') or o.get('in_zone') or 'x' not in o:
                continue
            e = min(self.mem, key=lambda e_: math.hypot(e_['x'] - o['x'], e_['y'] - o['y']), default=None)
            if e is None or e['n'] < int(c['min_seen']) or math.hypot(e['x'] - o['x'], e['y'] - o['y']) > float(c['merge_cm']):
                continue
            nm = self.dominant(e)
            if nm != o['name'] and category_of(nm) != o.get('category'):
                o['name_unsure'] = True
                o['transit_name'] = nm
                out.append((o, nm, e))
        return out

    def status(self):
        c = self.conf()
        return {'mode': c['mode'], 'enabled': c['enabled'], 'ncnn': c.get('ncnn'), 'fmt': 'ncnn' if (c['ncnn'] and self.det_ncnn is not None) else 'pt', 'ncnn_err': self.ncnn_err, 'err': self.err,
                'n_mem': len(self.mem), 'mem': [{'x': round(e['x'], 1), 'y': round(e['y'], 1), 'n': e['n'], 'names': e['names'],
                                                 'used': bool(e.get('used'))} for e in self.mem[:12]], **self.stats}


TRANSIT = TransitObs()
vision.start()
threading.Thread(target=_upright_worker, daemon=True).start()
recorder = core.Recorder()
ik_recorder = core.Recorder()                 # 12-11 X: 집기 시도 자동 기록 (ACT 시연 형식, ik_episodes/)
ik_recorder.root = 'ik_episodes'
ik_recorder.stop_wait_s = 15                  # 사진 쓰기 마무리를 오래 기다리지 않음 (남으면 뒤에서 마저 저장)
JOINT_LOG_DIR = os.path.expanduser('~/recycle_project/data/joint_logs')
os.makedirs(JOINT_LOG_DIR, exist_ok=True)
jointlog = core.JointLogger(JOINT_LOG_DIR)
core.set_jpeg_quality(cfg.get('jpeg_quality', 90))
def _joy_busy():
    try:
        return bool(busy_reason(('rec',)))
    except Exception:
        return True                       # 아직 준비 안 됨(시작 직후)·확인 실패 → 움직이지 않음


pijoy = core.PiJoystick(cfg, arm, busy=_joy_busy)   # 12-08: 자동 분류뿐 아니라 보정·ACT·다른 팔 동작 중에도 막음
INPUT = {'src': cfg.get('input_src', 'pi') if cfg.get('input_src', 'pi') in ('off', 'browser', 'pi') else 'pi'}   # 12-08 기본 Pi 조이스틱
pijoy.active = INPUT['src'] == 'pi'
from collections import deque
LOG = deque(maxlen=200)
REC_OPT = {'auto_init': True, 'auto_return': True, 'pending': False}
MSG = {'text': ''}


def state_msg(t):
    MSG['text'] = f"{datetime.now().strftime('%H:%M:%S')} {t}"
    try:
        LOG.append(MSG['text'])
    except NameError:
        pass


# ============================================================================= 웹 서버
app = Flask(__name__, static_folder='static')


# ---- 12-08 변경 되돌리기: 설정·보정값을 바꾸는 요청마다 '바꾸기 전' 파일을 자동 저장 → 버튼 한 번으로 그 전으로
UNDO_FILES = ['config.json', 'calib_top.json', 'calib_wrist.json', 'poses.json', 'ik_corr.json', 'grasp_offsets.json',
              'grasp_variants.json', 'pose_clf_yakult.npz', 'pose_clf_yogurt_cup.npz']
UNDO_SKIP = ('/api/undo', '/api/snapshot', '/api/jog', '/api/servo', '/api/gripper', '/api/torque', '/api/estop', '/api/stop',
             '/api/auto/skip', '/api/pad', '/api/joy', '/api/record', '/api/photo', '/api/demo', '/api/llm/test', '/api/llm/bench',
             '/api/posedata/shot', '/api/posedata/delete', '/api/preflight', '/api/buzzer', '/api/jitter')
UNDO_KEEP = ('/api/placecal/start', '/api/autocal/start')   # 끝난 뒤 바뀌는 것 → 항상 남김
UNDO_MAX = 40
UNDO_LABEL = {'/api/rules/set': '규칙 변경', '/api/config': '설정 변경', '/api/rules/exam': '시험 모드', '/api/placecal/start': '놓고 보기 보정',
              '/api/zcorr/add': '높이 보정표 저장', '/api/zcorr/set': '높이 보정표 켜기/비우기', '/api/zcorr/del': '높이 보정표 삭제',
              '/api/ikcorr/add': '오차 보정표 점 추가', '/api/ikcorr/delete': '오차 보정표 점 삭제', '/api/ikcorr/clear': '오차 보정표 모두 삭제',
              '/api/grip_tune/set': '그리퍼 닫기 조절', '/api/dims/set': '물체 치수', '/api/dims/mode': '물체 치수 켜기/과제',
              '/api/llm/set': 'LLM 설정', '/api/posedata/train': '자세 분류기 학습', '/api/posedata/set': '자세 분류기 적용',
              '/api/zone_teach': '색종이 위치 가르치기', '/api/zone_teach/delete': '가르친 위치 삭제', '/api/corr_live/set': '위치 보정 실시간',
              '/api/autocal/start': '마커 격자 측정', '/api/calib/point': '기준점 추가', '/api/calib/point_delete': '기준점 삭제',
              '/api/calib/board_compute': '렌즈 보정 계산', '/api/calib/compute_h': '좌표 변환 계산', '/api/calib/clear_intrinsics': '렌즈 보정 삭제',
              '/api/calib/drift_fix': '밀림 보정 적용', '/api/calib/board_reset': '렌즈 사진 초기화', '/api/pose/save': '자세 저장', '/api/pose/delete': '자세 삭제',
              '/api/center_frac/fit': '물체 중심 높이 보정', '/api/placecal/undo': '놓고 보기 되돌리기'}


def _undo_dir(*a):
    return P('undo', *a)


def _undo_hash(path):
    try:
        return file_sha256(path) if os.path.exists(path) else None
    except Exception:
        return None


def undo_point(label, force=False):
    """지금 파일들을 되돌리기 지점으로 저장. 반환: (폴더 이름, 해시 dict)"""
    import shutil
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_') + f'{int(time.time() * 1000) % 1000:03d}'
    d = _undo_dir(stamp)
    os.makedirs(d, exist_ok=True)
    hs = {}
    for f in UNDO_FILES:
        hs[f] = _undo_hash(P(f))
        if hs[f] is not None:
            shutil.copy2(P(f), os.path.join(d, f))
    save_json(os.path.join(d, 'undo.json'), {'label': label, 'when': datetime.now().strftime('%m-%d %H:%M:%S'), 'hash': hs,
                                            'force': bool(force)})
    return stamp, hs


def undo_list():
    d = _undo_dir()
    if not os.path.isdir(d):
        return []
    out = []
    for n in sorted(os.listdir(d), reverse=True):
        m = load_json(os.path.join(d, n, 'undo.json'), None)
        if m and m.get('changed') is not None or (m and m.get('force')):
            out.append({'id': n, 'label': m.get('label'), 'when': m.get('when'), 'changed': m.get('changed') or []})
    return out


def _undo_trim():
    import shutil
    d = _undo_dir()
    if not os.path.isdir(d):
        return
    ns = sorted(os.listdir(d))
    for n in ns[:-UNDO_MAX]:
        shutil.rmtree(os.path.join(d, n), ignore_errors=True)


@app.before_request
def _undo_before():
    if request.method != 'POST' or not request.path.startswith('/api/') or request.path.startswith(UNDO_SKIP):
        return None
    if not cfg.get('undo_enabled', True):
        return None
    try:
        b_ = request.get_json(silent=True) or {}
        lab = UNDO_LABEL.get(request.path, request.path.replace('/api/', ''))
        brief = ', '.join(f'{k}={v}' for k, v in list(b_.items())[:3] if not isinstance(v, (dict, list)) or len(str(v)) < 40) if isinstance(b_, dict) else ''
        flask_g.undo = undo_point(lab + (f' ({brief[:60]})' if brief else ''), force=request.path in UNDO_KEEP)
    except Exception:
        flask_g.undo = None
    return None


@app.after_request
def _undo_after(resp):
    u = getattr(flask_g, 'undo', None)
    if not u:
        return resp
    import shutil
    stamp, hs = u
    d = _undo_dir(stamp)
    try:
        changed = [f for f in UNDO_FILES if _undo_hash(P(f)) != hs.get(f)]
        m = load_json(os.path.join(d, 'undo.json'), {})
        if not changed and not m.get('force'):
            shutil.rmtree(d, ignore_errors=True)          # 아무것도 안 바뀐 요청(이동·시험 등) → 지점 안 남김
        else:
            m['changed'] = changed
            save_json(os.path.join(d, 'undo.json'), m)
            _undo_trim()
    except Exception:
        pass
    return resp


RUN_LOCK_KEYS = ('max_speed_dps', 'kin', 'limits', 'anti_backlash_deg', 'mismatch_deg', 'mismatch_speed_dps')


@app.before_request
def _run_lock():
    """12-08 급발진 방지: 자동 분류·보정이 실행 중일 때는 최대 속도·팔 치수·관절 범위를 바꾸지 못하게 (실행 중인 판에 바로 반영되므로)"""
    if request.method != 'POST' or request.path not in ('/api/rules/set', '/api/config'):
        return None
    try:
        if not (auto.running or autocal.running or getattr(placecal, 'running', False)):
            return None
        b_ = request.get_json(silent=True) or {}
        keys = [str(b_.get('path', '')).split('.')[0]] if request.path == '/api/rules/set' else list(b_.keys()) if isinstance(b_, dict) else []
        hit = [k for k in keys if k in RUN_LOCK_KEYS]
    except Exception:
        return None
    if hit:
        return jsonify({'ok': False, 'busy': True, 'msg': f"실행 중에는 {', '.join(hit)} 을(를) 바꿀 수 없어요 (팔이 갑자기 빨라지거나 튈 수 있음) — 정지한 뒤 바꾸세요"}), 409
    return None


@app.get('/api/undo')
def api_undo():
    return jsonify({'items': undo_list()})


@app.post('/api/undo/restore')
def api_undo_restore():
    """그 변경 '전'으로 되돌림. 되돌리기 전 지금 상태도 지점으로 남김 (되돌린 것을 다시 되돌릴 수 있게)"""
    import shutil
    if auto.running or getattr(placecal, 'running', False) or getattr(autocal, 'running', False):
        return jsonify({'ok': False, 'msg': '자동 분류·보정이 실행 중이에요 — 멈춘 뒤 되돌리세요'})
    items = undo_list()
    uid = str(body().get('id') or (items[0]['id'] if items else ''))
    d = _undo_dir(os.path.basename(uid))
    m = load_json(os.path.join(d, 'undo.json'), None)
    if not uid or m is None:
        return jsonify({'ok': False, 'msg': '되돌릴 변경이 없어요'})
    cur, _ = undo_point(f"되돌리기 직전 상태 ('{m.get('label')}' 되돌림)", force=True)
    m_cur = load_json(_undo_dir(cur, 'undo.json'), {})
    m_cur['changed'] = list(UNDO_FILES)
    save_json(_undo_dir(cur, 'undo.json'), m_cur)
    n = 0
    for f in UNDO_FILES:
        src = os.path.join(d, f)
        if os.path.exists(src):
            shutil.copy2(src, P(f))
            n += 1
        elif m.get('hash', {}).get(f) is None and os.path.exists(P(f)):
            os.remove(P(f))                             # 그때는 없던 파일(보정표·학습 모델 등) → 지움 (= 그때 상태)
    reload_all()
    POSE_MODELS.clear() if 'POSE_MODELS' in globals() else None
    _CAMH['t'] = 0.0
    _undo_trim()
    return jsonify({'ok': True, 'msg': f"'{m.get('label')}' ({m.get('when')}) 적용 전으로 되돌림 — 파일 {n}개. 이 되돌리기도 다시 되돌릴 수 있어요"})


@app.errorhandler(KeyError)
@app.errorhandler(ValueError)
@app.errorhandler(TypeError)
def _bad_input(e):
    """12-08: 버튼 입력값이 비었거나 형식이 틀린 요청 → 500 오류 화면 대신 알아볼 수 있는 메시지 (서버는 계속 동작)"""
    if not request.path.startswith('/api/'):
        raise e
    return jsonify({'ok': False, 'msg': f'입력값이 비었거나 형식이 틀렸어요 ({type(e).__name__}: {e})'}), 400


@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')


def mjpeg(cam, overlay, undist):
    while True:
        f = cams[cam].get()
        if f is None:
            time.sleep(0.2)
            continue
        if undist:
            f = calib[cam].undistort(f)
        if overlay and cam == cfg['detect_camera']:
            with vision.lock:
                objs = list(vision.objects)
            f = draw_overlay(f, cam, objs)
        elif overlay:                      # 인식 카메라가 아닌 쪽(손목)도 화면을 보고 있으면 박스 표시
            vision.viewed[cam] = time.time()
            with vision.lock:
                objs = list(vision.extra.get(cam, []))
            f = draw_overlay(f, cam, objs)
        ok, jpg = cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg.tobytes() + b'\r\n'
        time.sleep(0.1)


@app.route('/stream/<cam>')
def stream(cam):
    return Response(mjpeg(cam, request.args.get('overlay', '1') == '1', request.args.get('undist', '1') == '1'),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/snapshot/<cam>')
def snapshot(cam):
    f = cams[cam].get()
    if f is None:
        return 'no frame', 503
    if request.args.get('undist', '1') == '1':
        f = calib[cam].undistort(f)
    return Response(cv2.imencode('.jpg', f)[1].tobytes(), mimetype='image/jpeg')


@app.route('/api/state')
def api_state():
    with vision.lock:
        objs = [{k: v for k, v in o.items() if k != 'box'} for o in vision.objects]
    for o in objs:
        if o.get('neck') and o.get('x') is not None:
            o['upright_st'] = UPRIGHT_ST.get(_upright_key(o))
    try:
        tip = core.fk(arm.cmd[:4], cfg['kin'])
    except Exception:
        tip = None
    return jsonify({
        'sim': args.sim or arm.sim, 'cmd': [round(a, 1) for a in arm.cmd],
        'tip': None if tip is None else [round(v, 1) for v in tip],
        'poses': poses(), 'objects': objs, 'detect_ms': round(vision.ms),
        'detect_camera': cfg['detect_camera'],
        'autocal': {'running': autocal.running, 'phase': autocal.phase, 'progress': autocal.progress},
        'zones': {k: {**v, 'age': round(time.time() - v.get('ts', 0))} for k, v in ZONES.items()},
        'exam_mode': bool(cfg.get('exam_mode')), 'cycle_pose': cfg.get('cycle_pose', 'home'),
        'release': {'drop_height_cm': cfg.get('drop_height_cm', 2.0), 'lift_cm': (cfg.get('release') or {}).get('lift_cm', 4.0)},
        'zone_teach': (cfg.get('zone_teach') or {}), 'pick_order': cfg.get('pick_order') or {},
        'model_fmt': getattr(detector, 'fmt', 'pt'),
        'drop_mode': cfg.get('drop_mode', 'zone'), 'exam_set': exam_set_name(), 'task': cfg.get('task', 'task1'), 'dims_on': dims_active(), 'exam_n': exam_n(), 'exam_quota': custom_quota(), 'show_arc': cfg.get('show_arc', True), 'work_mode': (cfg.get('work_area') or {}).get('mode', 'mat'), 'mat_set': mat_poly_cm() is not None, 'drift': vision.drift, 'cam_lock': list(cfg.get('cam_lock', {}).keys()),
        'extra_det': {k: {'n': len(v), 'ms': round(vision.extra_ms.get(k, 0))} for k, v in vision.extra.items()},
        'calib': {k: c.status() for k, c in calib.items()},
        'cam_h': {'cm': round(cam_height(), 1), 'src': _CAMH.get('src'), 'cfg': cfg.get('camera_height_cm')},
        'errors': [e for e in [arm.error, cams['wrist'].error, cams['top'].error, detector.error]
                   + [f'{k} 카메라: {c.bad}' for k, c in calib.items() if c.bad]
                   + ([f"위 카메라가 좌표 보정 때보다 {vision.drift['px']}px 밀렸어요 — 카메라 고정 확인 후 기준점 다시 찍기 "
                       "(일부러 옮긴 게 아니면 캘리브레이션 탭에서 확인)"]
                      if (vision.drift.get('px') or 0) > cfg.get('drift_px_warn', 8) else []) if e],
        'sources': {'wrist': cams['wrist'].source, 'top': cams['top'].source},
        'model_names': detector.names,
        'auto': {'running': auto.running, 'phase': auto.phase, 'mode': auto.mode, 'target': auto.target, 'done': auto.done,
                 'remaining': auto.remaining_by_material() if auto.running else None,
                 'confirmed': len(getattr(auto, '_done_list', []) or []) if auto.running and auto.mode == 'auto' else None,
                 'target_n': auto.exam_target_n() if auto.running and auto.mode == 'auto' else None,
                 'attempts': auto.attempts, 'elapsed': round(time.time() - auto.t_start, 1) if auto.running else None,
                 'limit': auto.limit() if auto.running and auto.mode == 'auto' else None,
                 'set_name': exam_set_name() if auto.running and auto.mode == 'auto' and not auto.mock else None,
                 'task': getattr(auto, 'task', cfg.get('task', 'task1')) if auto.running else cfg.get('task', 'task1'),
                 'history': auto.history[-30:], 'dry_run': auto.dry_run,
                 'phase_times': auto.phase_summary() if auto.running else None},
        'recorder': {'running': recorder.running, 'n': recorder.n,
                     'episode': os.path.basename(recorder.ep_dir) if recorder.ep_dir else None,
                     'sec': round(time.time() - recorder.t0, 1) if recorder.running and getattr(recorder, 't0', None) else None,
                     'act_sec': round(cfg['act']['steps'] / max(1, cfg['act']['hz']), 1), 'saving': recorder.saving(),
                     'act_start': ({'mode': cfg['act'].get('start_mode', 'fixed'), 'z': cfg['act'].get('start_z_cm')})},
        'episodes': core.list_episodes()[-20:],
        'act_models': sorted(os.path.basename(p) for p in glob.glob(P('models', '*.onnx'))),
        'jointlog': jointlog.status(), 'jointlogs': jointlog.list(),
        'conf': cfg['conf'],
        'wrist_align': cfg['wrist_align'], 'ik_correction': cfg.get('ik_correction'),
        'ikcorr': core.ikcorr_points(),
        'init': {'name': cfg['init_pose'], 'saved': cfg['init_pose'] in poses(),
                 'on_start': bool(cfg.get('move_to_init_on_start')),
                 'after_auto': bool(cfg.get('return_to_init_after_auto'))},
        'motor': {'enabled': arm.enabled, 'torque': arm.torque},
        'arm_health': arm.health(), 'jog_step': cfg.get('jog_step', 2.0),
        'cams_status': {k: c.status() for k, c in cams.items()},
        'input': INPUT['src'], 'pijoy': pijoy.status(), 'slow_note': arm.slow_note,
        'catching_up': round(max(0.0, arm.slow_until - time.time()), 1), 'transit': TRANSIT.status(),
        'rec': {'phase': recorder.phase, 'pending': REC_OPT['pending'], 'auto_init': REC_OPT['auto_init'],
                'auto_return': REC_OPT['auto_return'], 'hz': cfg.get('record_hz', 0),
                'fps': round(recorder.n / max(0.1, time.time() - recorder.t0), 1) if recorder.running else None,
                'writer': {'queue': core.WRITER.q.qsize(), 'dropped': core.WRITER.dropped}},
        'ep_counts': ep_counts(),
        'log': list(LOG)[-40:],
        'msg': MSG['text']})


def ep_counts():
    out = {'by_dest': {}, 'by_obj': {}}
    for e in core.list_episodes():
        if e.get('success') is not True:
            continue
        d = e.get('dest') or '-'
        out['by_dest'][d] = out['by_dest'].get(d, 0) + 1
        k = f"{e.get('object')}·{e.get('task') or 'grasp'}"
        out['by_obj'][k] = out['by_obj'].get(k, 0) + 1
    return out


def body():
    return request.get_json(force=True, silent=True) or {}


def guard():
    """팔을 움직이는 버튼 공통 검사: 자동 분류·모의 시험·자동 보정·ACT 시험·다른 보조 동작 중이면 거절
    (시연 녹화 중에는 손 조작이 필요해서 허용)"""
    r = busy_reason(('rec',))
    if r:
        return jsonify({'ok': False, 'busy': True, 'msg': f'{r} — 팔을 움직이는 버튼은 끝난 뒤에 눌러 주세요 (정지 먼저)'}), 409
    if not arm.enabled:
        return jsonify({'ok': False, 'msg': '모터 정지 상태예요 — 위쪽 [모터 활성화]를 먼저 누르세요'}), 409
    if not arm.torque:
        return jsonify({'ok': False, 'msg': '토크 해제(손 시연) 중이에요 — 토크를 켜야 명령으로 움직여요'}), 409
    return None


def arm_op(what):
    """몇 초 동안 팔을 움직이는 보조 버튼: 검사와 '사용 중' 표시를 시작 잠금 안에서 한 번에 →
    그 사이 자동 분류·다른 버튼이 끼어들지 못함 (예: 자동 분류 중 '닫고 빈 그리퍼 기준 저장' → 그리퍼 170° 닫힘 방지)"""
    def deco(f):
        @functools.wraps(f)
        def w(*a_, **k_):
            with START_LOCK:
                g = guard()
                if g:
                    return g
                MANUAL.update(what=what, tid=threading.get_ident())
            try:
                return f(*a_, **k_)
            finally:
                MANUAL.update(what=None, tid=None)
        return w
    return deco


@app.post('/api/jog')
def api_jog():
    g = guard()
    if g:
        return g
    if INPUT['src'] != 'browser':
        return jsonify({'ok': False, 'msg': '조이스틱 입력이 브라우저로 설정돼 있지 않아요'}), 409
    b = body()
    d = b.get('deltas', [0] * 6)
    if b.get('unit'):      # 브라우저가 방향(-1/0/1)만 보내면 서버의 이동 step 으로 환산
        d = [float(v) * float(cfg.get('jog_step', 2.0)) for v in d]
        if len(d) > 5:
            d[5] *= float(cfg.get('grip_jog_mult', 3.0))     # 12-11: 그리퍼만 더 빠르게 (규칙 탭 '그리퍼 조작 속도 배수')
    r_ = arm.jog(d, int(b.get('ms', 200)))
    if r_ == 'catching_up':
        return jsonify({'ok': False, 'msg': '실제 자세로 천천히 맞추는 중 — 끝나면 다시 움직여요', 'cmd': arm.cmd})
    return jsonify({'ok': True, 'cmd': arm.cmd})


# ---- 모터 / 토크 / 입력 / 이동 step
@app.post('/api/camera/reopen')
def api_cam_reopen():
    out = []
    for k in ([body().get('cam')] if body().get('cam') in cams else list(cams)):
        if args.sim:
            continue
        ok = cams[k].reopen()
        out.append(f"{k}: {'연결됨 ' + cams[k].source if ok else cams[k].error}")
    msg = ' / '.join(out) or '시뮬 모드'
    state_msg(msg)
    return jsonify({'ok': True, 'msg': msg})


@app.post('/api/motor')
def api_motor():
    on = bool(body().get('on'))
    if on and not arm.torque:
        return jsonify({'ok': False, 'msg': '토크 해제 중이에요 — 먼저 토크를 켜세요'})
    arm.set_enabled(on)
    state_msg('모터 활성화 · 조작 가능' if on else '모터 정지 · 추가 이동 명령 차단')
    return jsonify({'ok': True})


@app.post('/api/torque')
def api_torque():
    on = bool(body().get('on'))
    if not on and auto.running:
        return jsonify({'ok': False, 'msg': '자동 분류 중에는 토크를 풀 수 없어요'})
    ok, err = arm.set_torque(on)
    if ok:
        state_msg('토크 켜짐 (현재 자세 유지)' if on else '토크 해제 — 팔을 손으로 받치고 움직이세요. 녹화하면 실측 각도가 저장돼요')
    return jsonify({'ok': ok, 'msg': err or ('토크 켜짐' if on else '토크 해제')})


@app.post('/api/input')
def api_input():
    src = body().get('src', 'browser')
    if src not in ('off', 'browser', 'pi'):
        return jsonify({'ok': False, 'msg': 'off / browser / pi 중 하나'})
    INPUT['src'] = src
    pijoy.active = src == 'pi'
    pijoy.rearm()                     # 켤 때마다 '가운데로 돌아온 축'만 받음 (쏠린 축·눌린 버튼으로 바로 움직이지 않게)
    state_msg({'off': '조이스틱 입력 끔', 'browser': '입력: 브라우저 게임패드', 'pi': '입력: Pi 에 꽂은 조이스틱'}[src])
    return jsonify({'ok': True})


@app.post('/api/jog_step')
def api_jog_step():
    cfg.update({'jog_step': max(0.5, min(10.0, float(body().get('step', 2))))})
    return jsonify({'ok': True, 'msg': f"이동 step {cfg['jog_step']}°"})


@app.post('/api/arm/read')
def api_arm_read():
    vals = arm.read_all()
    return jsonify({'ok': True, 'actual': vals, 'msg': f'실측: {vals}'})


@app.post('/api/servo')
def api_servo():
    g = guard()
    if g:
        return g
    b = body()
    arm.write(int(b['id']), float(b['angle']), int(b.get('ms', 400)))
    return jsonify({'ok': True, 'cmd': arm.cmd})


@app.post('/api/pose/save')
def api_pose_save():
    b = body()
    name = b.get('name', '').strip()
    if not name:
        return jsonify({'ok': False, 'msg': '자세 이름을 입력하세요'})
    ps = poses()
    ps[name] = [round(a, 1) for a in arm.cmd]
    save_json(POSES, ps)
    state_msg(f'자세 저장: {name}')
    return jsonify({'ok': True, 'poses': ps})


@app.post('/api/pose/delete')
def api_pose_delete():
    ps = poses()
    ps.pop(body().get('name'), None)
    save_json(POSES, ps)
    return jsonify({'ok': True, 'poses': ps})


@app.post('/api/pose/go')
def api_pose_go():
    g = guard()
    if g:
        return g
    name = body().get('name')
    if name not in poses():
        return jsonify({'ok': False, 'msg': f'{name} 자세가 없어요'})
    arm.write6(poses()[name], int(body().get('ms', 1500)))
    return jsonify({'ok': True})


@app.post('/api/init/save')
def api_init_save():
    ps = poses()
    ps[cfg['init_pose']] = [round(a, 1) for a in arm.cmd]
    save_json(POSES, ps)
    state_msg(f"초기 자세 저장: {ps[cfg['init_pose']]}")
    return jsonify({'ok': True, 'msg': f"초기 자세({cfg['init_pose']}) 저장: {ps[cfg['init_pose']]}"})


@app.post('/api/init/go')
def api_init_go():
    g = guard()
    if g:
        return g
    name = cfg['init_pose']
    if name not in poses():
        return jsonify({'ok': False, 'msg': '초기 자세가 아직 저장 안 됐어요 (수동 조작 탭에서 저장)'})
    arm.write6(poses()[name], int(body().get('ms', 2000)))
    return jsonify({'ok': True, 'msg': '초기 자세로 이동'})


@app.post('/api/pick_order')
def api_pick_order():
    b = body()
    po = dict(cfg.get('pick_order') or {})
    if 'enabled' in b:
        po['enabled'] = bool(b['enabled'])
    if 'order' in b:
        ok_ = set(cfg['classes']) | set(CAT_KO)
        po['order'] = [str(v) for v in (b.get('order') or []) if str(v) in ok_]
    cfg.update({'pick_order': po})
    return jsonify({'ok': True, 'msg': ('순서 지정 켬: ' if po.get('enabled') else '순서 지정 끔 (점수 순): ') + ' → '.join(po.get('order') or []),
                    'pick_order': po})


@app.post('/api/model/ncnn')
def api_model_ncnn():
    """NCNN 변환 (Pi 에서 한 번, 1~3분) 또는 사용 켜기/끄기"""
    b = body()
    if b.get('export'):
        if MODEL_JOB.get('running'):
            return jsonify({'ok': False, 'msg': '변환 중이에요'})

        def run():
            MODEL_JOB.update(running=True, msg='NCNN 변환 중… (1~3분)')
            try:
                MODEL_JOB['msg'] = core.export_ncnn(cfg)
            except Exception as e:
                MODEL_JOB['msg'] = f'❌ 변환 실패: {e}'
            finally:
                MODEL_JOB['running'] = False
        threading.Thread(target=run, daemon=True).start()
        return jsonify({'ok': True, 'msg': 'NCNN 변환 시작 (1~3분) — 끝나면 규칙 탭 → 인식 → \'옮기는 동안 관측에 NCNN 사용\'을 켜세요'})
    if 'enabled' in b:      # 12-08: 메인 인식 NCNN 전환은 없앰 (메인은 항상 PyTorch)
        return jsonify({'ok': False, 'msg': '메인 인식은 항상 PyTorch(best.pt)예요. NCNN 은 옮기는 동안 관측에만 (규칙 탭)'})
    return jsonify({'ok': True, 'job': MODEL_JOB, 'fmt': getattr(detector, 'fmt', 'pt'), 'ncnn_dir': core.ncnn_dir(cfg),
                    'exists': os.path.isdir(core.ncnn_dir(cfg))})


MODEL_JOB = {'running': False, 'msg': ''}


# ---- 규칙 탭
@app.get('/api/rules')
def api_rules():
    return jsonify(rules_state())


@app.post('/api/rules/set')
def api_rules_set():
    b = body()
    path, v = b.get('path'), b.get('value')
    item = next((r for r in RULES if r[1] == path), None)
    if not item:
        return jsonify({'ok': False, 'msg': f'모르는 규칙: {path}'})
    kind = item[3]
    try:
        if kind == 'bool':
            v = bool(v)
        elif kind == 'num':
            v = float(v)
            if v.is_integer() and path in ('zone_edge_retry', 'empty_recheck.max', 'max_retries', 'time_per_object_s', 'defer_after_fails', 'move_ms'):
                v = int(v)
        elif kind.startswith('select:') and v not in kind[7:].split(','):
            return jsonify({'ok': False, 'msg': f'{v} 는 고를 수 없는 값'})
    except (TypeError, ValueError):
        return jsonify({'ok': False, 'msg': '값 형식이 틀려요'})
    cfg_set_path(path, v)
    return jsonify({'ok': True, 'msg': f"{item[2]} = {v}", **rules_state()})


@app.post('/api/rules/preset')
def api_rules_preset():
    msg = rules_preset(body().get('name', ''))
    return jsonify({'ok': True, 'msg': msg, **rules_state()})


# ---- 팔로 구역 위치 가르치기
def _tip_raw():
    """지금 그리퍼 끝 위치 (보정표 적용 전 = 팔 자신의 좌표). 토크 해제(손으로 움직임) 중이면 실제 각도를 읽음"""
    sv = list(arm.cmd[:4])
    if not arm.sim and (not arm.torque or not arm.enabled):
        rd = [arm.read(k) for k in (1, 2, 3, 4)]
        if all(v is not None for v in rd):
            sv = rd
    x, y, z, p = core.fk(sv, cfg['kin'])
    return x, y, z, p, sv


@app.post('/api/zone_teach')
def api_zone_teach():
    cat = body().get('cat')
    if cat not in CAT_KO:
        return jsonify({'ok': False, 'msg': '재질(paper/vinyl/plastic)을 고르세요'})
    x, y, z, p, sv = _tip_raw()
    zt = dict(cfg.get('zone_teach') or {})
    pts = dict(zt.get('points') or {})
    pts[cat] = {'x': round(x, 2), 'y': round(y, 2), 'z': round(z, 1), 'servos': [round(v, 1) for v in sv], 'ts': time.time(),
                'when': datetime.now().strftime('%m-%d %H:%M')}
    with core.json_lock(cfg.path):                 # update 는 합치기만 → points 를 통째로 바꿔 저장
        cfg.data['zone_teach'] = {**zt, 'points': pts}
        cfg.save()
    cam_z = ZONES.get(cat)
    diff = (f" · 카메라 위치와 {math.hypot(cam_z['x'] - x, cam_z['y'] - y):.1f}cm 차이" if cam_z else '')
    return jsonify({'ok': True, 'msg': f"{CAT_KO[cat]} 구역 위치 저장 ({x:.1f}, {y:.1f}) — 그리퍼 끝 높이 {z:.1f}cm{diff}",
                    'points': pts})


@app.post('/api/zone_teach/delete')
def api_zone_teach_delete():
    cat = body().get('cat')
    zt = dict(cfg.get('zone_teach') or {})
    pts = {k: v for k, v in (zt.get('points') or {}).items() if k != cat and cat != 'all'}
    with core.json_lock(cfg.path):
        cfg.data['zone_teach'] = {**zt, 'points': pts}
        cfg.save()
    return jsonify({'ok': True, 'msg': '가르친 위치 삭제' + (' (전체)' if cat == 'all' else f' ({CAT_KO.get(cat, cat)})'), 'points': pts})


@app.post('/api/zone_teach/go')
def api_zone_teach_go():
    g = guard()
    if g:
        return g
    cat = body().get('cat')
    p = ((cfg.get('zone_teach') or {}).get('points') or {}).get(cat)
    if not p:
        return jsonify({'ok': False, 'msg': '저장된 위치가 없어요'})
    z = float(body().get('z', 6.0))
    sv, _ = core.ik_auto(p['x'], p['y'], z, cfg['kin'], cfg['limits'])
    if sv is None:
        return jsonify({'ok': False, 'msg': '그 높이에 팔이 안 닿아요'})
    w = core.wrist_angle(math.degrees(math.atan2(p['y'], p['x'])), None, cfg['kin'], True)
    arm.write6(sv + [w, arm.cmd[5]], 1500)
    return jsonify({'ok': True, 'msg': f"{CAT_KO.get(cat, cat)} 가르친 위치 위 {z:.0f}cm 로 이동 (보정표 없이)"})


@app.post('/api/gripper')
def api_gripper():
    g = guard()
    if g:
        return g
    b = body()
    ang = cfg['gripper_open'] if b.get('action') == 'open' else float(b.get('angle', 150))
    arm.write(6, ang, 400)
    return jsonify({'ok': True})


@app.post('/api/estop')
def api_estop():
    auto.stop()
    autocal.stop()                     # 자동 보정(격자·접촉 측정)도 취소 — 예전엔 비상 정지가 보정 작업을 안 멈춤
    try:
        placecal.stop_evt.set()        # 12-08: 놓고 보기 보정도 취소
    except NameError:
        pass
    if ACT_TEST.get('running'):
        auto.stop_evt.set()
    arm.set_enabled(False)
    if recorder.running:
        recorder.stop(False)
    if jointlog.running:
        jointlog.stop()
    state_msg('비상 정지')
    return jsonify({'ok': True})


# ---- 캘리브레이션
@app.post('/api/calib/board_capture')
def api_board_capture():
    cam = body().get('cam', 'top')
    f = cams[cam].get()
    if f is None:
        return jsonify({'ok': False, 'msg': '카메라 프레임 없음'})
    ok, n = calib[cam].add_board_frame(f)
    return jsonify({'ok': ok, 'n': n, 'msg': f'체커보드 인식 {"성공" if ok else "실패"} (누적 {n}장)'})


def obj_snapshot(o):
    return {k: o.get(k) for k in ('name', 'x', 'y', 'axis_table', 'len_cm', 'wid_cm', 'conf', 'r', 'category', 'lying', 'aspect', 'size_rule', 'one_each', 'mat_votes', 'blob')
            if o.get(k) is not None}


def wrist_fresh_frame():
    """ACT 입력용: (손목 화면, 키). 키 = 프레임 번호 + 픽셀 서명 → 멈춘 카메라의 같은 화면을 '새 화면'으로 세지 않게"""
    if cams['wrist'].is_fallback():        # 재연결 중 합성 화면 = 실물 새 화면 아님
        return None, None
    f, seq, ts = cams['wrist'].get_seq()
    if f is None:
        return None, None
    sig = None if (cams['wrist'].sim and not cfg.get('vote', {}).get('sig_check_sim')) else \
        hash(cv2.resize(f, (80, 60), interpolation=cv2.INTER_NEAREST).tobytes())
    return f, (seq if sig is None else sig)


def frame_light(img):
    """밝기(0~255)와 색 평균 (B, G, R)"""
    if img is None:
        return None
    s = cv2.resize(img, (80, 60))
    return {'mean': round(float(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).mean()), 1),
            'bgr': [round(float(v), 1) for v in s.reshape(-1, 3).mean(0)]}


def wrist_light_ref(obj=None):
    """시연 때 손목 카메라 밝기 평균 (그 물체 시연 우선, 없으면 전체)"""
    root = P('episodes')
    vals, all_ = [], []
    if os.path.isdir(root):
        for n in os.listdir(root):
            m = load_json(os.path.join(root, n, 'meta.json'), {})
            L = (m.get('camera') or {}).get('wrist_light')
            if not L:
                continue
            all_.append(L['mean'])
            if obj and m.get('object') == obj:
                vals.append(L['mean'])
    v = vals or all_
    return {'mean': round(float(np.mean(v)), 1), 'n': len(v), 'same_obj': bool(vals)} if v else None


def light_check(obj=None):
    cur = frame_light(cams['wrist'].get())
    ref = wrist_light_ref(obj)
    if not cur or not ref:
        return {'ok': None, 'cur': cur, 'ref': ref, 'msg': '비교할 시연 밝기 기록 없음' if cur else '손목 카메라 없음'}
    d = round(cur['mean'] - ref['mean'], 1)
    ok = abs(d) <= cfg['act'].get('light_warn', 25)
    return {'ok': ok, 'cur': cur, 'ref': ref, 'diff': d,
            'msg': f"손목 밝기 지금 {cur['mean']} / 시연 평균 {ref['mean']} (차이 {d:+})" + ('' if ok else ' → 조명·노출이 시연 때와 달라요')}


def record_start_info(obj, task):
    """녹화 시작 때 meta.json 에 남길 정보: 물체 시작 위치·방향, 주변 물체, 카메라 상태, 조작 설정"""
    info = {'start_joints': [round(v, 1) for v in arm.cmd]}
    src, so, scene = '없음', None, []
    # 집기 시연은 팔이 물체 위에 있어 위 카메라가 가려짐 → [위로] 를 누를 때 본 물체 정보 사용
    if TEACH.get('obj') and TEACH.get('name') == obj and time.time() - TEACH.get('t', 0) < 300:
        so, scene, src = TEACH['obj'], TEACH.get('scene', []), '위로 버튼 때 인식'
    else:
        with vision.lock:
            objs = [p for p in vision.objects if 'x' in p and not p.get('is_zone')]
            age = time.time() - vision.ts
        same = [p for p in objs if p['name'] == obj]
        if same and age < 10:
            so = obj_snapshot(max(same, key=lambda p: p.get('conf', 0)))
            scene = [obj_snapshot(p) for p in objs if p['name'] != obj]
            src = '녹화 시작 때 인식'
    if so:
        info['start_obj'] = {**so, 'source': src}
    info['scene'] = scene
    d = vision.drift or {}
    info['camera'] = {'lock': {k: cfg.get('cam_lock', {}).get(k) for k in cams},
                      'locked': [k for k in cams if cfg.get('cam_lock', {}).get(k)],
                      'top_calibrated': calib['top'].H is not None, 'drift_px': d.get('px'),
                      'sources': {k: c.source for k, c in cams.items()},
                      'wrist_light': frame_light(cams['wrist'].get())}
    info['control'] = {'input': INPUT['src'], 'jog_step': cfg.get('jog_step'), 'torque_off': not arm.torque}
    return info


def save_ref_image(cam):
    f = cams[cam].get()
    if f is None:
        return False
    return save_image(P(f'calib_ref_{cam}.png'), cv2.cvtColor(calib[cam].undistort(f), cv2.COLOR_BGR2GRAY))


@app.post('/api/calib/ref_save')
def api_ref_save():
    cam = body().get('cam', cfg['detect_camera'])
    ok = save_ref_image(cam)
    vision._check_drift(force=True)
    return jsonify({'ok': ok, 'msg': '지금 화면을 기준 사진으로 저장했어요' if ok else '카메라 영상 없음'})


@app.post('/api/calib/drift')
def api_drift():
    d = vision._check_drift(force=True)
    msg = d.get('msg') or (f"기준 사진 대비 {d['px']}px 이동, {d.get('rot', 0)}° 회전"
                           + (' → 기준점 다시 확인 필요' if d['px'] > cfg.get('drift_px_warn', 8) else ' (정상)'))
    return jsonify({**d, 'ok': True, 'msg': msg})


@app.post('/api/camera/lock')
def api_cam_lock():
    b = body()
    cam = b.get('cam', 'top')
    lock = bool(b.get('lock', True))
    if cam not in cams:
        return jsonify({'ok': False, 'msg': '모르는 카메라'})
    r = cams[cam].request_lock(lock)
    cams[cam].lock_failed = r.get('failed') if lock else None      # 자체 점검에 '고정 실패' 표시
    if r.get('ok'):
        cl = dict(cfg.get('cam_lock', {}))
        if lock and r.get('values') is not None:
            cl[cam] = r['values']
        elif not lock:
            cl.pop(cam, None)
        cfg.data['cam_lock'] = cl
        cfg.save()
    state_msg(f"{cam} 카메라: {r.get('msg')}")
    return jsonify({'ok': r.get('ok', False), 'msg': f"{cam}: {r.get('msg')}"})


# ---- 시험 전 자체 점검
@app.get('/api/preflight')
def api_preflight():
    R = []

    def add(name, status, detail, fix=''):
        R.append({'name': name, 'status': status, 'detail': detail, 'fix': fix})
    for k, c in cams.items():
        st = c.status()
        add(f'{"위" if k == "top" else "손목"} 카메라', 'ok' if st['ok'] and not st['sim'] and st['fps'] >= 5 else 'fail',
            f"{st['source']} {st['fps']}fps" + (' (시뮬)' if st['sim'] else ''), '📷 카메라 다시 연결 / 케이블 확인')
        lf = getattr(c, 'lock_failed', None)
        add(f'{"위" if k == "top" else "손목"} 카메라 노출 고정', 'warn' if lf or not cfg.get('cam_lock', {}).get(k) else 'ok',
            (f"고정 실패: {', '.join(lf)} (드라이버 거부)" if lf else
             '고정됨' if cfg.get('cam_lock', {}).get(k) else '자동 노출 (조명 바뀌면 인식이 흔들릴 수 있음)'),
            '캘리브레이션 탭 → 지금 값으로 고정 / 거부되면 조명을 일정하게')
    ct = calib['top']
    add('위 카메라 렌즈 보정', 'fail' if ct.bad else 'ok' if ct.K is not None else 'warn',
        ct.bad or ('완료' if ct.K is not None else '안 함 (가장자리 좌표 오차↑)'), '캘리브레이션 1단계')
    he = ct.h_err or {}
    me = he.get('mean_cm')
    add('좌표 기준점', 'fail' if ct.H is None else 'warn' if me is None or me > 0.7 or len(ct.points) < 6 else 'ok',
        '없음' if ct.H is None else (f"평균 오차 {me:.2f}cm" if me is not None else '오차 기록 없음') + f", 점 {len(ct.points)}개",
        '캘리브레이션 2단계 (6개 이상, 가까운 곳 포함)')
    d = vision._check_drift(force=True)
    add('위 카메라 밀림', 'ok' if d.get('px') is not None and d['px'] <= cfg.get('drift_px_warn', 8) else
        'warn' if d.get('px') is None else 'fail', d.get('msg') or f"{d['px']}px", '거치대 확인 → 밀림 보정 또는 기준점 다시')
    hs = arm.health()
    st = hs['stats']
    rate = st['fails'] / max(1, st['reads'])
    add('로봇팔 연결', 'fail' if arm.sim else 'ok' if rate < 0.02 else 'warn',
        '시뮬 모드' if arm.sim else f"측정 실패율 {rate * 100:.1f}%", '전원·I2C 케이블 확인')
    add('모터', 'ok' if arm.enabled and arm.torque else 'fail', '활성' if arm.enabled and arm.torque else '정지 또는 토크 해제', '맨 위 모터 활성화')
    ps = poses()
    add('관측 자세 (home)', 'ok' if cfg['home_pose'] in ps else 'fail', '저장됨' if cfg['home_pose'] in ps else '없음',
        '수동 조작 탭에서 위 카메라를 가리지 않는 자세로 저장')
    for cat in ('paper', 'vinyl', 'plastic'):
        z = ZONES.get(cat)
        if z:
            ok = core.reach_z(z['x'], z['y'], cfg.get('carry_height_cm', 15), 3.0, cfg['kin'], cfg['limits']) is not None
            age = time.time() - z.get('ts', 0)
            add(f'{CAT_KO[cat]} 구역', 'ok' if ok and age < 600 else 'warn',
                f"({z['x']}, {z['y']}) {int(age // 60)}분 전에 봄" + ('' if ok else ' · 팔이 안 닿음'),
                '색종이를 로봇 쪽으로 당기기' if not ok else '실시간 탭에서 구역이 보이는지 확인')
        else:
            pn = cfg['drop_pose'].get(cat)
            add(f'{CAT_KO[cat]} 구역', 'warn' if pn in ps else 'fail',
                '구역 못 봄' + (' (저장 자세로 대신)' if pn in ps else ''), '색종이를 위 카메라에 보이게 놓기')
    names = set((detector.names or {}).values()) if isinstance(detector.names, dict) else set(detector.names or [])
    miss = [c for c in cfg['classes'] if c not in names]
    add('인식 모델', 'fail' if detector.error or not names else 'warn' if miss else 'ok',
        detector.error or (f"클래스 {len(names)}개" + (f" · 없는 이름: {', '.join(miss)}" if miss else '')),
        '설정 탭 model_path / classes 이름 확인')
    for c in cfg['act']['enabled_classes']:
        add(f'ACT 모델 {c}', 'ok' if core.find_act_policy(c) else 'fail', '있음' if core.find_act_policy(c) else '없음',
            'ACT 시연 탭에서 업로드하거나 act.enabled_classes 에서 빼기')
    if cfg['open_vocab'].get('enabled'):
        ov = detector.ov
        ok = ov.load()
        add('예비 인식기 (처음 보는 물체)', 'ok' if ok else 'fail', f"{cfg['open_vocab']['model']}" + ('' if ok else f' · {ov.error}'),
            '인터넷 연결된 상태에서 한 번 \'예비 인식 시험\' (가중치·프롬프트 저장) 또는 open_vocab.enabled=false')
    else:
        add('예비 인식기 (처음 보는 물체)', 'warn', '꺼짐 — 학습 안 한 물체는 못 찾을 수 있음', '실시간 탭 처음 보는 물체 카드에서 시험 후 켜기')
    if cfg['act']['enabled_classes']:
        lc = light_check()
        add('손목 카메라 밝기 (시연 대비)', 'ok' if lc['ok'] else 'warn', lc['msg'], '조명 위치·밝기를 시연 때처럼 / 노출 고정')
        st = core.ACT_STATS
        if st.get('real_hz') is not None:
            add('ACT 실행 속도 (마지막)', 'ok' if st.get('ok') else 'warn', f"{st['real_hz']}Hz / 목표 {st['target_hz']}Hz, 추론 {st.get('infer_ms')}ms",
                'ACT 시연 탭 추론 속도 측정 → query_every 조정')
    rcv = getattr(cfg, 'recovered', None)
    if rcv:
        add('설정 파일 (config.json)', 'fail' if not rcv.get('from') else 'warn',
            f"{rcv['when']} 깨진 파일 발견 → 원본 보존 {os.path.basename(rcv.get('broken_copy') or '-')}, "
            f"복구: {os.path.basename(os.path.dirname(rcv['from'])) + '/' if rcv.get('from') and 'snapshots' in rcv['from'] else ''}"
            f"{os.path.basename(rcv['from']) if rcv.get('from') else '기본값 (팀 입력값 확인 필요!)'}",
            '설정 탭에서 팔 치수·물체 높이 확인 → 맞으면 새 백업')
    else:
        add('설정 파일 (config.json)', 'ok', '정상으로 읽힘')
    hs_ = core.system_health()
    if hs_.get('throttled') is not None:
        add('Pi 전원 (저전압·스로틀)', 'fail' if hs_['now_bad'] else 'warn' if hs_['past_bad'] else 'ok',
            f"{hs_['throttled']}" + (f" · {', '.join(hs_['flags'])}" if hs_['flags'] else ' · 문제 없음')
            + (f" · 5V 입력 {hs_['ext5v']}V" if hs_.get('ext5v') else ''),
            'Pi 5 정품(5V 5A) 전원, 짧고 굵은 케이블 / 팔 12V 어댑터와 분리')
    else:
        add('Pi 전원 (저전압·스로틀)', 'warn', hs_.get('err', '확인 못 함'), 'Pi 에서 vcgencmd get_throttled 확인')
    if hs_.get('temp_c') is not None:
        add('Pi 온도', 'ok' if hs_['temp_c'] < 70 else 'warn' if hs_['temp_c'] < 80 else 'fail', f"{hs_['temp_c']}°C",
            '쿨링 팬·방열판 확인 (80°C 이상이면 느려짐)')
    if JITTER:
        if JITTER.get('unread'):
            add('서보 떨림 (마지막 시험)', 'fail', f"측정 불가 — 관절 {JITTER['unread']} 값을 못 읽음 ({JITTER['when']})",
                '서보 케이블·I2C 확인 후 떨림 시험 다시')
        else:
            add('서보 떨림 (마지막 시험)', 'ok' if JITTER['ok'] else 'warn', f"최대 {JITTER['worst']}° ({JITTER['when']})",
                '전원 어댑터(12V 5A)·케이블 확인')
    else:
        add('서보 떨림', 'warn', '아직 시험 안 함', '이 카드의 [떨림 시험] (5초, 팔 안 움직임)')
    big = [(i + 1, round(v, 1)) for i, v in enumerate(cfg['kin']['offset'][:4]) if abs(v) > 5]
    add('서보 기준 각도 (offset)', 'warn' if big else 'ok',
        ('5° 넘는 관절: ' + ', '.join(f'{i}번 {v:+}°' for i, v in big)) if big else '모두 5° 이내',
        'Yahboom 기준 각도 저장: 모두 90° → 토크 해제 → 손으로 바르게 → Arm_serial_servo_write_offset_switch(id) → 자동 위치 보정 다시. 10° 넘으면 서보 혼을 다시 끼우기')
    if cfg['grasp_verify'].get('wrist') and str(cfg['grasp_verify'].get('mode', 'off')).lower() != 'off':   # 12-08: 집기 확인 끔이면 안 봄
        ref = os.path.exists(P('wrist_empty_ref.png'))
        add('집기 확인 (빈 그리퍼 기준 사진)', 'ok' if ref else 'warn', '저장됨' if ref else '없음 — 손목 카메라 확인은 인식만 사용',
            '실시간·자동 탭 → 집기 확인 카드 → 빈 그리퍼 기준 저장')
    k = cfg['kin']
    default = (k['d1'], k['a2'], k['a3'], k['a4']) == (10.5, 8.3, 8.3, 17.0)
    # 12-08: 팔 치수는 기본값이 정상 (위치는 놓고 보기 보정·높이는 높이 보정표가 맞춤). 기본값과 다르면 의도한 변경인지 확인
    #   (예전엔 '기본값 그대로'를 경고해서 마커 팔 치수 맞춤을 하게 했고, 그게 d1 을 1.9cm 틀어지게 했음)
    add('팔 치수', 'ok' if default else 'warn', '기본값 (d1 10.5 · a2 8.3 · a3 8.3 · a4 17)' if default else
        f"기본값과 다름: d1 {k['d1']}, a2 {k['a2']:.1f}, a3 {k['a3']:.1f}, a4 {k['a4']:.1f}",
        '기본값과 다르면 의도한 변경인지 확인 (마커 팔 치수 맞춤·테이블 높이 적용은 막혀 있음)')
    pts_ = core.ikcorr_points()
    npl = sum(1 for p_ in pts_ if p_.get('src') == 'place')
    add('위치 보정표 (놓고 보기)', 'ok' if npl >= 8 and cfg.get('ik_correction') else 'warn',
        f"놓고 보기 {npl}점 · 전체 {len(pts_)}점" + ('' if cfg.get('ik_correction') else ' (꺼짐)'),
        '위치 보정 탭 → 놓고 보기 보정 (2회)')
    zp_ = [p_ for p_ in ((cfg.get('zcorr_table') or {}).get('points') or [])]
    add('높이 보정표', 'ok' if len(zp_) >= 6 else 'warn',
        f"선 야쿠르트 {sum(1 for p_ in zp_ if p_.get('mode', 'yakult') == 'yakult')}곳 · 공통 {sum(1 for p_ in zp_ if p_.get('mode') == 'general')}곳",
        '규칙 탭 → 높이 보정표 (자로 손끝 높이 재기)')
    ch_ = cam_height()
    add('위 카메라 높이', 'ok' if _CAMH.get('src') == 'calib' else 'warn',
        f"{ch_:.1f}cm " + ('(렌즈 보정+기준점으로 계산)' if _CAMH.get('src') == 'calib' else '(설정값 — 계산 안 됨)'),
        '캘리브레이션 탭 1단계 렌즈 보정 + 2단계 기준점 (키 큰 물체 위치·자세 판정에 씀)')
    if (cfg.get('wrist_align') or {}).get('enabled'):
        add('손목 미세 보정', 'ok' if cfg['wrist_align'].get('J') else 'warn', '설정됨' if cfg['wrist_align'].get('J') else '켜져 있는데 이동량(J) 측정 안 함',
            '위치 보정 탭 고급 → 손목 카메라 미세 보정')
    import shutil
    free = shutil.disk_usage(P()).free / 1e9
    add('저장 공간', 'ok' if free > 1 else 'warn', f'{free:.1f}GB 남음', '오래된 기록 정리')
    et_ = cfg.get('exam_time') or {}
    add('시간 제한', 'ok' if et_.get('enabled', True) and abs(float(et_.get('small', 180)) - 180) < 1 and abs(float(et_.get('full', 360)) - 360) < 1 else 'warn',
        f"small {et_.get('small', 180)}초 · full {et_.get('full', 360)}초" if et_.get('enabled', True) else f"{cfg['time_limit_s']}초 (세트별 끔)",
        '설정 exam_time = small 180 · full 360')
    lc_ = LA.conf_of(cfg)
    if lc_['enabled']:
        if lc_['backend'] == 'api':
            okk = bool(os.environ.get('ANTHROPIC_API_KEY'))
            add('LLM 재질 보조', 'ok' if okk else 'fail', 'API 방식 · ' + ('키 있음' if okk else 'ANTHROPIC_API_KEY 없음'), '환경 변수 설정 후 다시 실행 (키는 코드·설정에 넣지 않기)')
        else:
            exe = shutil.which(lc_['claude_bin']) or (lc_['claude_bin'] if os.path.isfile(lc_['claude_bin']) else None) \
                or (os.path.expanduser('~/.local/bin/claude') if os.path.isfile(os.path.expanduser('~/.local/bin/claude')) else None)
            add('LLM 재질 보조', 'ok' if exe else 'fail', f"claude -p · {exe or '명령 없음'} (인터넷 필요)",
                'Claude Code 설치·로그인 → 시험 준비 탭 [한 번 묻기]로 확인')
    else:
        add('LLM 재질 보조', 'ok', '꺼짐 (우리 모델 + 소거법만)')
    n = {s: sum(r['status'] == s for r in R) for s in ('ok', 'warn', 'fail')}
    return jsonify({'items': R, 'count': n, 'when': datetime.now().strftime('%H:%M:%S')})


# ---- 설정 백업과 복원
SNAP_FILES = ['config.json', 'calib_top.json', 'calib_wrist.json', 'calib_ref_top.png', 'calib_ref_wrist.png', 'poses.json',
              'ik_corr.json', 'grasp_offsets.json', 'grasp_variants.json', 'zones_seen.json', 'autocal.json',
              'wrist_empty_ref.png', 'mock_objects.json', 'mock_ab.json', 'zone_check.json', 'grasp_verify.jsonl',
              'table_empty_ref.png']


def _detect_model_path():
    p = os.path.expanduser(cfg.get('model_path', ''))
    return p if p and os.path.isfile(p) else None


def snapshot_save(name, with_models=False):
    import shutil
    safe = ''.join(ch for ch in name if ch.isalnum() or ch in '-_ 가-힣').strip().replace(' ', '_') or 'snap'
    d = P('snapshots', datetime.now().strftime('%Y%m%d_%H%M%S_') + safe)
    os.makedirs(d, exist_ok=True)
    n, listed = 0, []
    for f in SNAP_FILES:
        if os.path.exists(P(f)):
            shutil.copy2(P(f), os.path.join(d, f))
            n += 1
            listed.append(f)
    if with_models and os.path.isdir(P('models')):
        shutil.copytree(P('models'), os.path.join(d, 'models'))
    elif os.path.isdir(P('models')):                 # 모델은 안 넣어도 예비 인식 문장 임베딩(작음)은 넣음 → 오프라인 복원
        ovw = os.path.basename(cfg['open_vocab'].get('model', '')) if cfg['open_vocab'].get('enabled') else None
        for f in os.listdir(P('models')):
            if f.startswith('ov_prompts') or (ovw and f == ovw and os.path.getsize(P('models', f)) < 300e6):
                os.makedirs(os.path.join(d, 'models'), exist_ok=True)
                shutil.copy2(P('models', f), os.path.join(d, 'models', f))
    ext = {}
    mp = _detect_model_path()                       # 검출 모델(best.pt 등)은 폴더 밖에 있어도 항상 넣음
    if mp and os.path.getsize(mp) < 300e6:
        os.makedirs(os.path.join(d, 'ext'), exist_ok=True)
        shutil.copy2(mp, os.path.join(d, 'ext', os.path.basename(mp)))
        ext[mp] = 'ext/' + os.path.basename(mp)
    save_json(os.path.join(d, 'snap.json'), {'name': name, 'files': n, 'models': with_models, 'ext': ext,
                                              'list': listed, 'checked': list(SNAP_FILES),
                                              'when': datetime.now().strftime('%Y-%m-%d %H:%M')})
    return os.path.basename(d)


def file_sha256(path, chunk=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b_ in iter(lambda: f.read(chunk), b''):
            h.update(b_)
    return h.hexdigest()


def reload_all():
    """파일에서 설정·보정값 다시 읽기 (복원 후) — 메모리에 남아 있던 자동 보정 결과·A/B 설정도 파일 값으로"""
    old_model = cfg.get('model_path')
    cfg._ov = None                                  # A/B 임시 설정이 남아 있으면 버림 (복원한 설정이 기준)
    cfg.__init__()
    core.migrate_material_rules(cfg)              # 옛 백업을 복원해도 팀 규칙 유지
    for k in list(calib):
        calib[k] = core.Calib(k, cfg)
    ZONES.clear()
    ZONES.update(load_json(P('zones_seen.json'), {}))
    autocal.result = load_json(P('autocal.json'), {})
    MOCK['ab'].clear()
    MOCK['ab'].update({'on': False, 'A': {}, 'B': {}, 'next': 'A', 'names': {'A': 'A', 'B': 'B'}})
    MOCK['ab'].update({k: v for k, v in load_json(P('mock_ab.json'), {}).items() if k in ('on', 'A', 'B', 'next', 'names')})
    MOCK['running_ab'] = None
    if cfg.get('model_path') != old_model:
        detector.load()


@app.get('/api/snapshots')
def api_snapshots():
    root = P('snapshots')
    out = []
    if os.path.isdir(root):
        for n in sorted(os.listdir(root), reverse=True):
            m = load_json(os.path.join(root, n, 'snap.json'), {})
            out.append({'dir': n, **m})
    return jsonify(out)


@app.post('/api/snapshot/save')
def api_snapshot_save():
    b = body()
    n = snapshot_save(b.get('name') or '수동 저장', bool(b.get('models')))
    state_msg(f'설정 백업: {n}')
    return jsonify({'ok': True, 'msg': f'백업 저장: {n}'})


@app.post('/api/snapshot/restore')
def api_snapshot_restore():
    import shutil
    b_ = busy_reason()
    if b_:
        return jsonify({'ok': False, 'msg': f'{b_} — 실행 중에는 복원할 수 없어요'})
    d = P('snapshots', os.path.basename(body().get('dir', '')))
    if not os.path.isdir(d):
        return jsonify({'ok': False, 'msg': '백업이 없어요'})
    before = snapshot_save('복원 전 자동 백업', with_models=True)     # ACT 모델까지 → 되돌리기 가능
    removed = []
    checked = set(load_json(os.path.join(d, 'snap.json'), {}).get('checked') or [])   # 옛 백업(목록 없음)은 치우지 않음
    for f in SNAP_FILES:
        if os.path.exists(os.path.join(d, f)):
            shutil.copy2(os.path.join(d, f), P(f))
        elif f != 'config.json' and f in checked and os.path.exists(P(f)):
            # 백업 당시 없던 파일(예: 그 뒤에 만든 자동 보정표)은 치움 → 복원 뒤 상태 = 백업 당시 상태 (지금 것은 '복원 전 자동 백업'에 있음)
            os.remove(P(f))
            removed.append(f)
    notes = []
    smeta = load_json(os.path.join(d, 'snap.json'), {})
    if os.path.isdir(os.path.join(d, 'models')):
        if smeta.get('models'):
            # 전체 모델 백업 → models/ 를 백업 내용으로 '교체' (예전엔 합쳐서 백업에 없던 모델이 남음). 실패하면 원래 폴더로
            old_m = P('models') + '.restore_old'
            shutil.rmtree(old_m, ignore_errors=True)
            if os.path.isdir(P('models')):
                os.replace(P('models'), old_m)
            try:
                shutil.copytree(os.path.join(d, 'models'), P('models'))
                shutil.rmtree(old_m, ignore_errors=True)
                notes.append('모델 폴더: 백업 내용으로 교체 (전체 복원)')
            except Exception as e:
                shutil.rmtree(P('models'), ignore_errors=True)
                if os.path.isdir(old_m):
                    os.replace(old_m, P('models'))
                notes.append(f'⚠ 모델 폴더 교체 실패 → 원래대로: {e}')
        else:
            shutil.copytree(os.path.join(d, 'models'), P('models'), dirs_exist_ok=True)
            notes.append('모델: 백업에 든 파일만 덮어씀 (부분 적용 — 백업에 ACT 모델 없음, 지금 Pi 모델 유지)')
    for orig, rel in (load_json(os.path.join(d, 'snap.json'), {}).get('ext') or {}).items():
        srcf = os.path.join(d, rel)
        if not os.path.exists(srcf):
            continue
        try:
            # 크기가 아니라 내용(해시)으로 비교 — 예전엔 크기만 같으면 다른 모델이어도 복원을 건너뜀
            if not os.path.exists(orig) or file_sha256(orig) != file_sha256(srcf):
                os.makedirs(os.path.dirname(orig), exist_ok=True)
                shutil.copy2(srcf, orig)
                notes.append(f'검출 모델 복원: {orig}')
        except Exception:                          # 원래 자리에 못 쓰면 models/ 에 두고 경로를 바꿈
            os.makedirs(P('models'), exist_ok=True)
            dst = P('models', os.path.basename(orig))
            shutil.copy2(srcf, dst)
            c_ = load_json(P('config.json'), {})
            c_['model_path'] = dst
            save_json(P('config.json'), c_)
            notes.append(f'검출 모델을 {dst} 로 복원 (원래 자리 쓰기 불가)')
    reload_all()
    detector.load()
    if removed:
        notes.append(f"백업에 없던 파일 치움: {', '.join(removed)}")
    msg = f'복원 완료: {os.path.basename(d)} (복원 전 상태는 {before} 로 백업)' + (' · ' + ' · '.join(notes) if notes else '')
    state_msg(msg)
    return jsonify({'ok': True, 'msg': msg})


def fresh_wrist_pair(timeout=1.5):
    """리허설용: 손목 화면 2장을 받아 서로 다른 '새 화면'인지 → (화면, 상태 'ok'|'stale'|'none')"""
    f1, k1 = wrist_fresh_frame()
    if f1 is None:
        return None, 'none'
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(0.08)
        f2, k2 = wrist_fresh_frame()
        if f2 is not None and k2 != k1:
            return f2, 'ok'
    return f1, 'stale'


def _act_infer_once(onnx, meta, label, add):
    f, st = fresh_wrist_pair()
    if st == 'none':
        add(label, 'fail', '손목 화면이 없어요 (검은 화면으로 통과시키지 않음)', '손목 카메라 다시 연결')
        return
    if st == 'stale':
        add(label, 'fail', '손목 화면이 멈춰 있어요 (1.5초 동안 같은 화면)', '손목 카메라 다시 연결')
        return
    try:
        pol = core.ActPolicy(onnx, meta)
        t0 = time.time()
        out = pol.infer(f, np.array(arm.cmd, np.float32))
        add(label, 'ok', f"{(time.time() - t0) * 1000:.0f}ms · 새 손목 화면 · 출력 {np.asarray(out).shape}")
    except Exception as e:
        add(label, 'fail', f'추론 실패: {e}', '모델·메타 파일 버전 확인')


# ---- 오프라인 리허설: 백업을 다른 폴더에 풀어 읽히는지 + 네트워크 없이 검출·빈손 판정·ACT 추론 1회씩
@app.post('/api/rehearsal')
def api_rehearsal():
    import tempfile, socket
    R = []

    def add(name, status, detail, fix=''):
        R.append({'name': name, 'status': status, 'detail': detail, 'fix': fix})
    root = P('snapshots')
    dirs = sorted(os.listdir(root)) if os.path.isdir(root) else []
    want = os.path.basename(body().get('dir', '') or '')
    manual = [d_ for d_ in dirs if '자동_백업' not in d_]          # 복원 전 자동 백업은 빼고 가장 최근 것
    snap = want if want in dirs else ((manual or dirs)[-1] if dirs else None)
    # 1. 백업 내용
    if not snap:
        add('백업', 'fail', '백업이 없어요', '설정 탭 → 지금 상태 백업')
    else:
        d = os.path.join(root, snap)
        meta = load_json(os.path.join(d, 'snap.json'), {})
        # 백업이 의도한 설정 그대로 검사 (지금 Pi 설정으로 바꿔 끼우지 않음)
        snap_cfg = load_json(os.path.join(d, 'config.json'), None)
        if not isinstance(snap_cfg, dict):
            snap_cfg = {}
        sc = lambda k, dflt: (snap_cfg.get(k) if isinstance(snap_cfg.get(k), dict) else dflt)
        need = ['config.json', 'calib_top.json', 'poses.json']
        if sc('grasp_verify', cfg['grasp_verify']).get('wrist'):
            need.append('wrist_empty_ref.png')
        miss = [f for f in need if not os.path.exists(os.path.join(d, f))]
        add('백업 파일', 'fail' if miss else 'ok', f"{snap}: " + (f"없음 {', '.join(miss)}" if miss else f"{meta.get('files')}개 파일"),
            '필요한 걸 만든 뒤 다시 백업 (빈 그리퍼 기준 사진 등)')
        ext = meta.get('ext') or {}
        add('검출 모델 포함', 'ok' if ext else 'fail', ', '.join(os.path.basename(k) for k in ext) or '없음',
            '설정 model_path 가 실제 파일을 가리키는지 확인 후 다시 백업')
        # 백업 설정에서 켜 둔 ACT 물체 기준: 백업에서 꺼짐(빈 목록)이면 ACT 검사 안 함, 켜져 있으면 지금 Pi 가 꺼져 있어도 검사
        # (설정에 act 항목 자체가 없는 아주 옛 백업만 지금 설정을 씀)
        if isinstance(snap_cfg.get('act'), dict) and 'enabled_classes' in snap_cfg['act']:
            acts = list(snap_cfg['act']['enabled_classes'] or [])
        else:
            acts = list(cfg['act']['enabled_classes'])
        add('백업 설정 기준', 'ok', f"ACT {', '.join(acts) if acts else '꺼짐'} · 예비 인식기 {'켬' if sc('open_vocab', {}).get('enabled') else '끔'}"
            + f" · 빈 그리퍼 확인 {'켬' if sc('grasp_verify', {}).get('wrist') else '끔'}")
        if acts:
            have = os.path.isdir(os.path.join(d, 'models')) and meta.get('models')
            add('ACT 모델 포함', 'ok' if have else 'warn', 'models/ 포함' if have else '백업에 ACT 모델 없음 (Pi 에만 있음)',
                '백업할 때 [ACT 모델도] 체크')
        # 2. 다른 폴더에 풀어서 읽어 보기
        tmp = tempfile.mkdtemp(prefix='rehearsal_')
        try:
            shutil.copytree(d, os.path.join(tmp, 'snap'))
            bad = []
            for f in os.listdir(os.path.join(tmp, 'snap')):
                if f.endswith('.json'):
                    try:
                        json.load(open(os.path.join(tmp, 'snap', f), encoding='utf-8'))
                    except Exception:
                        bad.append(f)
            add('다른 폴더에 복원해 읽기', 'fail' if bad else 'ok', f'깨진 파일: {bad}' if bad else 'JSON 모두 읽힘')
            # 백업 안의 ACT 모델(ONNX·메타)로 새 손목 화면 1장 추론 → 시험 전날 만든 백업만으로 복구되는지
            for cls in acts:
                md = os.path.join(tmp, 'snap', 'models')
                pair = None
                for nm in (f'act_{cls}', 'act_default'):
                    o_, m_ = os.path.join(md, nm + '.onnx'), os.path.join(md, nm + '_meta.json')
                    if os.path.exists(o_) and os.path.exists(m_):
                        pair = (o_, m_)
                        break
                if pair:
                    _act_infer_once(pair[0], pair[1], f'ACT 추론 1회 — 백업 모델 ({cls})', add)
                else:
                    found = core.find_act_policy(cls)
                    if found:
                        _act_infer_once(found[0], found[1], f'ACT 추론 1회 — 지금 Pi 모델 ({cls})', add)
                        R[-1]['status'] = 'warn' if R[-1]['status'] == 'ok' else R[-1]['status']
                        R[-1]['detail'] += ' · 백업에 이 모델이 없어요'
                        R[-1]['fix'] = '백업할 때 [ACT 모델도] 체크'
                    else:
                        add(f'ACT 추론 1회 ({cls})', 'fail', '백업에도 Pi 에도 모델 없음', 'ACT 시연 탭에서 업로드 후 백업')
            ovc = sc('open_vocab', {})
            if ovc.get('enabled'):
                # 백업 안의 가중치·문장 임베딩만으로, 네트워크 없이 따로 로드 (지금 검출기의 예비 모델이 아니라)
                ov2 = core.OpenVocab({'open_vocab': {**cfg['open_vocab'], **ovc}})
                ok2 = ov2.load(models_dir=os.path.join(tmp, 'snap', 'models'), offline=True)
                add('예비 인식기 — 백업만으로 오프라인 로드', 'ok' if ok2 else 'fail', 'OK' if ok2 else ov2.error,
                    '인터넷 연결 상태에서 [예비 인식 시험] 한 번 (가중치·임베딩 저장) → 다시 백업')
            if ext:
                mp_ = os.path.join(tmp, 'snap', list(ext.values())[0])
                try:
                    from ultralytics import YOLO
                    m_ = YOLO(mp_)
                    f_ = cams['top'].get()
                    r_ = m_.predict(f_ if f_ is not None else np.zeros((480, 640, 3), np.uint8), verbose=False)[0]
                    add('복원한 검출 모델로 인식', 'ok', f'{len(r_.boxes)}개 검출 (복사본으로)')
                except ImportError:
                    add('복원한 검출 모델로 인식', 'warn', 'ultralytics 없음 (시뮬 환경)')
                except Exception as e:
                    add('복원한 검출 모델로 인식', 'fail', f'로드 실패: {e}', '모델 파일이 깨졌거나 버전 불일치')
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    # 3. 네트워크
    online = False
    try:
        s = socket.create_connection(('8.8.8.8', 53), timeout=1.0)
        s.close()
        online = True
    except Exception:
        pass
    add('네트워크', 'warn' if online else 'ok', '연결됨 — 진짜 오프라인 시험은 Wi-Fi·랜선을 끄고 한 번 더' if online else '끊김 (오프라인 리허설 중)')
    # 4. 지금 시스템으로 1회씩
    f = cams['top'].get()
    if f is None:
        add('위 카메라 검출 1회', 'fail', '화면 없음', '카메라 다시 연결')
    else:
        t0 = time.time()
        ds = detector.detect(calib['top'].undistort(f), cam='top')
        add('위 카메라 검출 1회', 'fail' if detector.error and not arm.sim else 'ok',
            f'{len(ds)}개, {(time.time() - t0) * 1000:.0f}ms' + (f' · {detector.error}' if detector.error else ''))
    wv = auto.wrist_check()
    add('손목 빈손 판정 1회 (그리퍼 비우고)', 'ok' if wv['verdict'] == 'empty' else 'warn',
        f"{wv['verdict']}" + (f" (차이 {wv.get('score')})" if wv.get('score') is not None else '') + (f" · {wv.get('why')}" if wv.get('why') else ''),
        '빈 그리퍼 기준 사진을 시험장에서 다시 저장')
    if not snap:                       # 백업이 없으면 지금 Pi 모델로라도 (새 손목 화면 필수)
        for cls in cfg['act']['enabled_classes']:
            found = core.find_act_policy(cls)
            if found:
                _act_infer_once(found[0], found[1], f'ACT 추론 1회 — 지금 Pi 모델 ({cls})', add)
            else:
                add(f'ACT 추론 1회 ({cls})', 'fail', '모델 없음', 'ACT 시연 탭에서 업로드')
    if cfg['open_vocab'].get('enabled'):
        ov = detector.ov
        ov.key = None
        ok = ov.load()
        emb_bad = getattr(ov, 'emb_error', None)
        add('예비 인식기 — 지금 Pi (온라인 1회 성공 여부)', 'ok' if ok and not emb_bad else 'warn' if ok else 'fail',
            ('OK' if ok else ov.error) + (f' · ⚠ 문장 임베딩 저장 실패: {emb_bad} → 오프라인 복구 불가' if emb_bad else ''),
            '인터넷 연결 상태에서 [예비 인식 시험] 한 번 → models/ov_prompts.npz 생성 후 다시 백업')
    n = {s_: sum(r['status'] == s_ for r in R) for s_ in ('ok', 'warn', 'fail')}
    return jsonify({'items': R, 'count': n, 'snap': snap, 'online': online, 'when': datetime.now().strftime('%H:%M:%S')})


@app.post('/api/snapshot/delete')
def api_snapshot_delete():
    import shutil
    d = P('snapshots', os.path.basename(body().get('dir', '')))
    shutil.rmtree(d, ignore_errors=True)
    return jsonify({'ok': True, 'msg': '백업 삭제'})


@app.get('/download/snapshot/<name>.zip')
def dl_snapshot(name):
    import zipfile
    d = P('snapshots', os.path.basename(name))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(d):
            for f in files:
                z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), d))
    buf.seek(0)
    return send_file(buf, mimetype='application/zip', as_attachment=True, download_name=f'{name}.zip')


@app.post('/api/snapshot/upload')
def api_snapshot_upload():
    import zipfile
    f = request.files.get('file')
    if not f:
        return jsonify({'ok': False, 'msg': 'zip 파일이 필요해요'})
    d = P('snapshots', datetime.now().strftime('%Y%m%d_%H%M%S_') + '업로드')
    os.makedirs(d, exist_ok=True)
    with zipfile.ZipFile(f.stream) as z:
        for m in z.namelist():
            if '..' in m or m.startswith('/'):
                continue
            z.extract(m, d)
    if not os.path.exists(os.path.join(d, 'snap.json')):
        save_json(os.path.join(d, 'snap.json'), {'name': '업로드', 'when': datetime.now().strftime('%Y-%m-%d %H:%M')})
    return jsonify({'ok': True, 'msg': f'백업 업로드: {os.path.basename(d)} → 목록에서 복원하세요'})


# ---- 카메라 밀림 보정
@app.post('/api/calib/drift_fix')
def api_drift_fix():
    ok, msg = vision.fix_drift(force=True)
    state_msg(msg)
    return jsonify({'ok': ok, 'msg': msg})


# ---- 자동 위치 보정
@app.post('/api/autocal/start')
def api_autocal_start():
    kind = body().get('kind', 'grid')
    fn = {'grid': autocal.run_grid, 'probe': autocal.run_probe, 'repeat': autocal.run_repeat, 'corners': autocal.run_corners}.get(kind)
    if fn is None:
        return jsonify({'ok': False, 'msg': '모르는 작업'})
    msg = autocal._start({'grid': '격자 측정', 'probe': '테이블 높이 측정', 'repeat': '반복 정확도 시험', 'corners': '구석 확인'}[kind], fn)
    state_msg(msg)
    return jsonify({'ok': '시작' in msg, 'msg': msg})


@app.post('/api/autocal/stop')
def api_autocal_stop():
    return jsonify({'ok': True, 'msg': autocal.stop()})


@app.get('/api/autocal')
def api_autocal():
    return jsonify(autocal.status())


@app.post('/api/autocal/apply_table')
def api_autocal_apply_table():
    if (cfg.get('marker_cal') or {}).get('block_apply', True) and not body().get('force'):
        return jsonify({'ok': False, 'msg': '마커 격자 → 보정표 적용은 막음 (12-08: 작은 마커 측정이 불안정 — 놓고 보기 보정 점을 덮어씀). 위치는 [놓고 보기 보정]을 쓰세요'})
    msg = autocal.apply_table(bool(body().get('low_only', True)))
    state_msg(msg)
    return jsonify({'ok': msg.startswith('보정표에'), 'msg': msg})


@app.post('/api/autocal/fit')
def api_autocal_fit():
    f, msg = autocal.fit()
    return jsonify({'ok': f is not None, 'msg': msg, 'fit': autocal.result.get('fit')})


@app.post('/api/autocal/apply_fit')
def api_autocal_apply_fit():
    if (cfg.get('marker_cal') or {}).get('block_apply', True) and not body().get('force'):
        return jsonify({'ok': False, 'msg': '마커 팔 치수 맞춤은 적용 막음 (12-08: 작은 마커를 정면에서 봐 측정이 불안정 → 오히려 나빠짐). '
                                           '위치는 [놓고 보기 보정], 높이는 [높이 보정표]를 쓰세요'})
    msg = autocal.apply_fit()
    state_msg(msg)
    return jsonify({'ok': msg.startswith('팔 치수 적용'), 'msg': msg})


@app.post('/api/autocal/apply_d1')
def api_autocal_apply_d1():
    if (cfg.get('marker_cal') or {}).get('block_apply', True) and not body().get('force'):
        return jsonify({'ok': False, 'msg': '테이블 높이(d1) 적용은 막음 (12-08: 서보가 늦게 따라오는 것을 닿음으로 잘못 봐 1.9cm 틀어졌던 문제). '
                                           '높이는 [높이 보정표]에서 자로 재서 맞추세요'})
    p = autocal.result.get('probe', {})
    if p.get('d1_suggest') is None:
        return jsonify({'ok': False, 'msg': '테이블 높이 측정 결과가 없어요'})
    cfg.update({'kin': {'d1': p['d1_suggest']}})
    state_msg(f"d1 = {p['d1_suggest']} 적용")
    return jsonify({'ok': True, 'msg': f"d1 {p['d1_now']} → {p['d1_suggest']} 적용"})


PLACE_PTS = [(10, 12), (10, -12), (13, 0), (14, 16), (14, -16), (17, 8), (17, -8), (20, 16), (20, -16), (21, 0), (23, 9), (23, -9)]


class PlaceCal:
    """12-08 놓고 보기 보정: 팔이 물체 하나를 정해진 자리마다 내려놓고 위 카메라로 실제 놓인 위치를 잼 →
    '명령 자리 vs 실제 자리' 차이를 보정표(ik_corr, src=place)로. 1차는 보정 없이, 2차는 1차 보정을 켠 채 남은 차이를 더함"""

    def __init__(self):
        self.running = False
        self.stop_evt = threading.Event()
        self.state = {'phase': '대기', 'log': [], 'samples': [], 'done': 0, 'total': 0}

    def log(self, t):
        self.state['log'] = (self.state['log'] + [time.strftime('%H:%M:%S ') + t])[-60:]

    def start(self, name, pts, passes):
        if self.running:
            return False, '이미 실행 중'
        self.stop_evt.clear()
        self.running = True
        self.state = {'phase': '시작', 'log': [], 'samples': [], 'done': 0, 'total': len(pts) * passes, 'name': name,
                      'pts': pts, 'passes': passes, 't0': time.time()}
        threading.Thread(target=self._run, args=(name, pts, passes), daemon=True).start()
        return True, f'놓고 보기 보정 시작 — {name}, {len(pts)}곳 × {passes}회'

    def _find(self, name, near=None, tries=3):
        best = []
        for _ in range(tries):
            objs, _ = vision.analyze_voted()
            c = [o for o in objs if o.get('name') == name and 'x' in o and not o.get('is_zone') and not o.get('in_zone')]
            if near is not None:
                c = [o for o in c if math.hypot(o['x'] - near[0], o['y'] - near[1]) <= 8.0]
            if c:
                best.append(max(c, key=lambda o: float(o.get('conf', 0))))
            if near is None and best:
                break
        if not best:
            return None
        if near is None:
            return best[0]
        o = dict(best[-1])
        o['x'] = float(np.median([b['x'] for b in best]))
        o['y'] = float(np.median([b['y'] for b in best]))
        return o

    def _run(self, name, pts, passes):
        ik_before = bool(cfg.get('ik_correction'))
        table_before = core.ikcorr_points()
        save_json(P('ik_corr_before_place.json'), table_before)
        keep = [p for p in table_before if p.get('src') not in ('auto', 'place')]   # 직접 입력한 점은 유지
        bias_before = list(cfg.get('ikcorr_bias') or [0.0, 0.0])
        cfg.data['ikcorr_bias'] = [0.0, 0.0]            # 보정표 전체 이동은 0 으로 (놓고 보기가 전부 다시 잼)
        auto.dry_run = False
        auto.stop_evt.clear()
        auto.abort_evt.clear()
        cur = []                                        # 지금 보정표의 놓고 보기 점 [{x,y,ex,ey}]
        try:
            for ps in range(passes):
                save_json(core.IKCORR_FILE, keep + [dict(p_, src='place') for p_ in cur])
                cfg.data['ik_correction'] = bool(cur) or bool(keep)
                self.log(f'{ps + 1}차 시작 — 보정표 {"켬 (" + str(len(cur)) + "점)" if cur else "끔 (원래 오차 측정)"}')
                new = []
                for T in pts:
                    if self.stop_evt.is_set():
                        raise RuntimeError('정지')
                    self.state['phase'] = f'{ps + 1}차 ({T[0]}, {T[1]}) — 물체 찾기'
                    auto.go_pose(cycle_pose_name())
                    time.sleep(0.6)
                    o = self._find(name)
                    if o is None:
                        self.log(f'{name} 를 못 찾음 → 중단 (판 위에 그 물체 하나만 두세요)')
                        raise RuntimeError('물체 없음')
                    self.state['phase'] = f'{ps + 1}차 ({T[0]}, {T[1]}) — 집어서 놓기'
                    rec = auto.pick_one(o, 'point', {'target': [float(T[0]), float(T[1])]})
                    if not rec.get('released'):
                        self.log(f"({T[0]}, {T[1]}) 놓기 실패 ({rec.get('stage')}) → 건너뜀")
                        self.state['done'] += 1
                        continue
                    auto.go_pose(cycle_pose_name())
                    time.sleep(0.8)
                    m = self._find(name, near=T)
                    self.state['done'] += 1
                    if m is None:
                        self.log(f'({T[0]}, {T[1]}) 놓은 물체를 못 찾음 (굴러감?) → 건너뜀')
                        continue
                    rx, ry = m['x'] - T[0], m['y'] - T[1]
                    ox, oy = 0.0, 0.0
                    if cur:
                        cfg.data['ik_correction'] = True
                        _, _, ox, oy = core.ikcorr_apply(float(T[0]), float(T[1]))
                    ex, ey = ox + rx, oy + ry
                    s_ = {'pass': ps + 1, 'tx': T[0], 'ty': T[1], 'mx': round(m['x'], 2), 'my': round(m['y'], 2),
                          'rx': round(rx, 2), 'ry': round(ry, 2), 'ex': round(ex, 2), 'ey': round(ey, 2), 'err': round(math.hypot(rx, ry), 2)}
                    self.state['samples'].append(s_)
                    self.log(f"{ps + 1}차 ({T[0]}, {T[1]}) → 실제 ({m['x']:.1f}, {m['y']:.1f}) 차이 {s_['err']}cm")
                    if math.hypot(ex, ey) <= float(cfg.get('ikcorr_max_cm', 5.0)):
                        new.append({'x': float(T[0]), 'y': float(T[1]), 'ex': round(ex, 2), 'ey': round(ey, 2)})
                if len(new) >= 4:
                    cur = new
                else:
                    self.log(f'{ps + 1}차 유효한 점 {len(new)}개뿐 → 이 차수 결과는 안 씀')
            if cur:
                save_json(core.IKCORR_FILE, keep + [dict(p_, src='place') for p_ in cur])
                cfg.update({'ik_correction': True})
                errs = [s_['err'] for s_ in self.state['samples'] if s_['pass'] == passes]
                self.log(f"끝 — 보정표에 놓고 보기 점 {len(cur)}개 적용" + (f" · 마지막 차수 평균 차이 {np.mean(errs):.2f}cm" if errs else ''))
                self.state['phase'] = '끝 (적용됨)'
            else:
                raise RuntimeError('유효한 점 부족')
        except Exception as e:
            save_json(core.IKCORR_FILE, table_before)       # 실패·정지 → 원래 보정표로
            cfg.data['ik_correction'] = ik_before
            cfg.data['ikcorr_bias'] = bias_before
            cfg.save()
            self.log(f'중단: {e} → 원래 보정표로 되돌림')
            self.state['phase'] = f'중단 ({e})'
        finally:
            self.running = False
            try:
                auto.go_pose(cycle_pose_name())
            except Exception:
                pass


placecal = PlaceCal()


@app.post('/api/placecal/start')
def api_placecal_start():
    g = guard()
    if g:
        return g
    b = body()
    name = str(b.get('name') or 'yogurt_cup')
    passes = max(1, min(3, int(b.get('passes', 2))))
    pts = [tuple(p) for p in (b.get('points') or PLACE_PTS)]
    ok, msg = placecal.start(name, pts, passes)
    return jsonify({'ok': ok, 'msg': msg})


@app.post('/api/placecal/stop')
def api_placecal_stop():
    placecal.stop_evt.set()
    auto.stop_evt.set()
    return jsonify({'ok': True, 'msg': '놓고 보기 보정 정지 요청'})


@app.post('/api/placecal/undo')
def api_placecal_undo():
    if placecal.running:
        return jsonify({'ok': False, 'msg': '실행 중이에요'})
    b_ = load_json(P('ik_corr_before_place.json'), None)
    if b_ is None:
        return jsonify({'ok': False, 'msg': '되돌릴 보정표가 없어요'})
    save_json(core.IKCORR_FILE, b_)
    return jsonify({'ok': True, 'msg': f'놓고 보기 전 보정표로 되돌림 ({len(b_)}점)'})


@app.get('/api/placecal')
def api_placecal():
    st = dict(placecal.state)
    return jsonify({'running': placecal.running, **st, 'default_pts': PLACE_PTS,
                    'table': [p for p in core.ikcorr_points() if p.get('src') == 'place']})


WRIST_CAL = {}     # 손목 방향 시험: 그리퍼를 한 자리에 세우고, 위 카메라 화면에 '닫혀야 하는 방향' 핑크 선을 그림


@app.post('/api/wrist_cal')
def api_wrist_cal():
    """손목(5번) 방향 맞추기 (11-30). 핑크 선(계산한 손가락 방향)과 실제 그리퍼가 다를 때:
    test=tan  → (15, 0, 8)에서 손가락이 좌우(로봇 기준 옆, 테이블 90°)로 닫히게
    test=diag → 같은 자리에서 손가락이 45° 대각선으로 닫히게
    adj=+90/-90/+5/-5 → 손목 offset 조정 후 같은 시험 다시 / adj=flip → 회전 방향(sign) 반대로 후 다시"""
    b = body()
    if auto.running:
        return jsonify({'ok': False, 'msg': '자동 실행 중에는 못 해요'})
    k = cfg['kin']
    adj = b.get('adj')
    if adj:
        sc = float(k.get('wrist_rot_scale', 1.0))
        if adj == 'flip':
            cfg.update({'kin': {'wrist_rot_sign': -int(k.get('wrist_rot_sign', 1) or 1)}})
        else:
            cfg.update({'kin': {'wrist_rot_offset': round(float(k.get('wrist_rot_offset', 0)) + float(adj) * sc, 1)}})
    test = b.get('test') or WRIST_CAL.get('test') or 'tan'
    x, y, z = float(b.get('x', 15.0)), float(b.get('y', 0.0)), float(b.get('z', 8.0))
    d = 90.0 if test == 'tan' else 45.0                       # 손가락이 닫히는 방향 (테이블 각도)
    sv, pg = core.ik_auto(x, y, z, cfg['kin'], cfg['limits'])
    if sv is None:
        return jsonify({'ok': False, 'msg': f'({x}, {y}, {z}) 에 팔이 안 닿아요'})
    yaw = math.degrees(math.atan2(y, x))
    w = wrap_wrist(core.wrist_angle(yaw, d - 90.0, cfg['kin'], False, pg))
    WRIST_CAL.update(x=x, y=y, z=z, dir=d, test=test, until=time.time() + 180, wrist=round(w, 1))
    g = int(b.get('grip', WRIST_CAL.get('grip', cfg['gripper_open'])))     # 닫기 버튼: 손가락 끝이 모여 방향이 잘 보임
    WRIST_CAL['grip'] = g
    ok, _ = auto.go_xyz(x, y, z, w, g, 1200)
    kk = cfg['kin']
    msg = (f"손목 시험({'좌우' if test == 'tan' else '45° 대각선'}): 손목 서보 {w:.0f}° · 기울기 {pg:.0f}° · "
           f"현재 offset {kk.get('wrist_rot_offset', 0)} · sign {kk.get('wrist_rot_sign', 1)} — 화면 핑크 선과 손가락 닫히는 방향 비교")
    return jsonify({'ok': bool(ok), 'msg': msg if ok else '이동 실패 (모터 켜져 있는지 확인) · ' + msg})


@app.post('/api/wrist_cal/off')
def api_wrist_cal_off():
    WRIST_CAL.clear()
    return jsonify({'ok': True, 'msg': '손목 시험 선 끔'})


@app.post('/api/autocal/marker_check')
def api_marker_check():
    f = cams['top'].get()
    sv = [float(v) for v in arm.cmd[:4]]
    d = marker_find(calib['top'].undistort(f), sv) if f is not None else None
    if not d:
        return jsonify({'ok': False, 'msg': ('마커 상자의 어느 면도' if cap_on() else f"마커(ID {cfg['aruco'].get('id', 0)})가") + ' 위 카메라에 안 보여요'})
    px, py, pz = core.marker_point(sv, cfg['kin'], float(cfg['aruco'].get('dz_cm', 5.0)), marker_off())
    xy = (d['mx'], d['my'])
    return jsonify({'ok': True, 'msg': (f"[{d['face']} 면 ID {d['id']}] " if cap_on() else '') + f"마커 인식: 화면 ({d['u']:.0f}, {d['v']:.0f}), 한 변 {d['side_px']:.0f}px → 테이블 "
                    f"({xy[0]:.1f}, {xy[1]:.1f}) / 팔이 생각하는 위치 ({px:.1f}, {py:.1f}) → 차이 {math.hypot(xy[0] - px, xy[1] - py):.1f}cm"})


# ---- 12-01 마커 부착 어긋남 재기: 테이블 표적(ID 1 + 십자)으로 '손끝 실제 위치'를 알고, 그때 그리퍼 마커를 잼
#      → 마커 중심이 그리퍼 축에서 [앞, 왼쪽] 몇 cm 벗어났는지. 팔 오차는 안 섞임 (손끝을 사람이 십자에 직접 맞추니까)
MOUNT = {'target': None, 'pos': None, 'meas': []}


def _mount_state(msg='', ok=True):
    ms = MOUNT['meas']
    av = None
    if ms:
        aa, bb = [m['a'] for m in ms], [m['b'] for m in ms]
        av = {'a': round(float(np.mean(aa)), 2), 'b': round(float(np.mean(bb)), 2),
              'spread': round(float(max(max(aa) - min(aa), max(bb) - min(bb))), 2) if len(ms) > 1 else 0.0}
    return jsonify({'ok': ok, 'msg': msg, 'target': MOUNT['target'], 'pos': MOUNT['pos'], 'meas': ms, 'avg': av,
                    'mount': marker_off()})


def _mount_busy():
    if auto.running or autocal.running:
        return '자동 실행·자동 보정 중에는 못 해요'
    if not arm.enabled or not arm.torque:
        return '모터 활성화가 필요해요'
    if calib['top'].H is None:
        return '위 카메라 좌표 보정(기준점)이 먼저 필요해요'
    return None


def _mount_move(x, y, z):
    sv, p = core.steepest_pitch(x, y, z, cfg['kin'], cfg['limits'])
    if sv is None:
        return None
    grip = int((cfg.get('grip_full') or {}).get('servo', 180))       # 손가락 끝을 모아 한 점으로 (맞추기 쉬움)
    if not backlash_move(sv + [wrist_neutral(), grip], 700):
        return None
    MOUNT['pos'] = [round(x, 2), round(y, 2), round(z, 2)]
    return p


@app.get('/api/mount')
def api_mount():
    return _mount_state()


@app.post('/api/mount/target')
def api_mount_target():
    """1) 팔을 치운 상태(초기 자세)에서 위 카메라로 표적 마커(ID 1)를 보고 십자 위치를 계산"""
    b = body()
    ac = cfg['aruco']
    if 'x' in b and 'y' in b:                       # 시험용: 십자 위치 직접 지정
        MOUNT['target'] = [float(b['x']), float(b['y'])]
        return _mount_state(f"표적 십자 ({b['x']}, {b['y']}) 직접 지정")
    if calib['top'].H is None:
        return _mount_state('위 카메라 좌표 보정(기준점)이 먼저 필요해요', False)
    tid = int(ac.get('target_id', 1))
    if tid == int(ac.get('id', 0)):
        return _mount_state('표적 마커 ID 와 그리퍼 마커 ID 가 같아요 (표적은 1, 그리퍼는 0)', False)
    f = cams['top'].get()
    d = core.aruco_detect(calib['top'].undistort(f), tid) if f is not None else None
    if not d:
        return _mount_state(f'표적 마커(ID {tid})가 위 카메라에 안 보여요 — 팔을 초기 자세로 치우고, 종이가 화면 안에 평평하게 있는지 확인', False)
    th = float(ac.get('target_h_cm', 0.0))
    cs = [table_xy_at_height('top', u, v, th) for u, v in d['corners']]
    if any(c is None for c in cs):
        return _mount_state('표적 꼭짓점을 테이블 좌표로 못 바꿨어요', False)
    cs = np.array(cs, float)
    ctr = cs.mean(axis=0)
    xv = (cs[1] - cs[0]) + (cs[2] - cs[3])            # 마커의 '오른쪽' 방향 (인쇄한 종이 기준)
    xv = xv / (np.linalg.norm(xv) + 1e-9)
    side = float(np.mean([np.linalg.norm(cs[k] - cs[(k + 1) % 4]) for k in range(4)]))
    want = float(ac.get('target_mm', 40)) / 10.0
    cross = ctr + xv * float(ac.get('target_cross_mm', 55)) / 10.0
    MOUNT['target'] = [round(float(cross[0]), 2), round(float(cross[1]), 2)]
    if core.steepest_pitch(cross[0], cross[1], th + float(ac.get('mount_z_cm', 1.0)), cfg['kin'], cfg['limits'])[0] is None:
        return _mount_state(f'십자 ({cross[0]:.1f}, {cross[1]:.1f}) 에 팔이 안 닿아요 — 종이를 로봇 쪽(12~20cm)으로 옮겨요', False)
    warn = ''
    if abs(side - want) / want > 0.1:
        warn = f' ⚠ 마커 한 변이 {side:.2f}cm 로 보여요 (인쇄 {want:.1f}cm) — 100% 크기로 인쇄됐는지, 좌표 보정이 맞는지 확인'
    return _mount_state(f'표적 찾음 (높이 {th:.1f}cm): 마커 ({ctr[0]:.1f}, {ctr[1]:.1f}), 한 변 {side:.2f}cm → 십자 ({cross[0]:.1f}, {cross[1]:.1f}){warn}')


@app.post('/api/mount/go')
def api_mount_go():
    """2) 손가락을 모은 채 십자 위 (기본 1cm) 로 이동 — 위에서 내려옴"""
    bz = _mount_busy()
    if bz:
        return _mount_state(bz, False)
    if not MOUNT['target']:
        return _mount_state('먼저 [① 표적 찾기]', False)
    x, y = MOUNT['target']
    th = float(cfg['aruco'].get('target_h_cm', 0.0))
    z = th + float(cfg['aruco'].get('mount_z_cm', 1.0))
    if _mount_move(x, y, th + 6.0) is None or _mount_move(x, y, z) is None:
        return _mount_state('이동 실패 (팔이 안 닿거나 모터 꺼짐)', False)
    return _mount_state(f'십자 위 {z - th:.1f}cm 로 왔어요 — 모은 손끝이 십자 가운데 바로 위에 오게 [미세 이동]으로 맞추세요')


@app.post('/api/mount/jog')
def api_mount_jog():
    """3) 미세 이동: fwd(+ 로봇에서 멀어짐) / left(+ 로봇이 바라보는 방향 기준 왼쪽) / up(+ 위) cm"""
    bz = _mount_busy()
    if bz:
        return _mount_state(bz, False)
    if not MOUNT['pos']:
        return _mount_state('먼저 [② 표적 위로]', False)
    b = body()
    x, y, z = MOUNT['pos']
    yaw = math.atan2(y, x)
    f_, l_, u_ = float(b.get('fwd', 0)), float(b.get('left', 0)), float(b.get('up', 0))
    nx, ny = x + f_ * math.cos(yaw) - l_ * math.sin(yaw), y + f_ * math.sin(yaw) + l_ * math.cos(yaw)
    nz = max(float(cfg['aruco'].get('target_h_cm', 0.0)) + 0.2, z + u_)
    tx, ty = MOUNT['target']
    if math.hypot(nx - tx, ny - ty) > 4.0:
        return _mount_state('십자에서 4cm 넘게 옮길 수 없어요 — 표적을 다시 찾거나 좌표 보정을 확인', False)
    if _mount_move(nx, ny, nz) is None:
        return _mount_state('이동 실패', False)
    dx, dy = nx - tx, ny - ty
    return _mount_state(f'명령 위치 ({nx:.2f}, {ny:.2f}, z {nz:.1f}) · 십자에서 {math.hypot(dx, dy) * 10:.0f}mm 옮김')


@app.post('/api/mount/measure')
def api_mount_measure():
    """4) 손끝이 십자에 맞은 상태에서 그리퍼 마커를 재서 어긋남 계산 (여러 번·여러 자리 평균)"""
    bz = _mount_busy()
    if bz:
        return _mount_state(bz, False)
    if not MOUNT['pos'] or not MOUNT['target']:
        return _mount_state('먼저 ①·② 를 하고 손끝을 십자에 맞추세요', False)
    time.sleep(0.4)
    sv = [float(v) for v in arm.cmd[:5]]
    dz = float(cfg['aruco'].get('dz_cm', 5.0))
    pz = core.marker_point(sv, cfg['kin'], dz, marker_off())[2]
    m = autocal.measure(pz, sv=sv)
    if not m or not m.get('valid'):
        return _mount_state('그리퍼 마커(ID %d)를 못 쟀어요: %s' % (cfg['aruco'].get('id', 0), (m or {}).get('why') or '안 보임'), False)
    a_, b_, p_ = core.mount_solve(MOUNT['target'], (m['mx'], m['my']), sv, cfg['kin'], dz)
    tx, ty = MOUNT['target']
    px_, py_ = MOUNT['pos'][:2]
    rec = {'a': round(a_, 2), 'b': round(b_, 2), 'pitch': round(p_, 1), 'target': [tx, ty],
           'arm_err_mm': round(math.hypot(px_ - tx, py_ - ty) * 10, 1), 'n': m.get('n'),
           't': datetime.now().strftime('%H:%M:%S')}
    if math.hypot(a_, b_) > 1.5:
        return _mount_state(f'어긋남이 {math.hypot(a_, b_) * 10:.0f}mm 로 너무 커요 — dz 가 맞는지, 손끝이 십자에 맞았는지, '
                            f'마커가 그리퍼 축 근처에 붙었는지 확인 (기록 안 함)', False)
    MOUNT['meas'].append(rec)
    return _mount_state(f"이번 측정: 앞 {a_ * 10:+.1f}mm · 왼쪽 {b_ * 10:+.1f}mm (기울기 {p_:.0f}°) · "
                        f"이 자리 팔 오차 {rec['arm_err_mm']}mm — {len(MOUNT['meas'])}번 측정함")


@app.post('/api/mount/apply')
def api_mount_apply():
    ms = MOUNT['meas']
    if not ms:
        return _mount_state('측정이 없어요', False)
    a_, b_ = float(np.mean([m['a'] for m in ms])), float(np.mean([m['b'] for m in ms]))
    cfg.update({'aruco': {'mount_cm': [round(a_, 2), round(b_, 2)]}})
    msg = (f'마커 어긋남 적용: 앞 {a_ * 10:+.1f}mm · 왼쪽 {b_ * 10:+.1f}mm ({len(ms)}번 평균) — '
           f'이전에 만든 격자 측정·보정표가 있으면 다시 하세요')
    state_msg(msg)
    return _mount_state(msg)


@app.post('/api/mount/clear')
def api_mount_clear():
    MOUNT['meas'] = []
    if body().get('zero'):
        cfg.update({'aruco': {'mount_cm': [0.0, 0.0]}})
        return _mount_state('측정 기록 지움 + 어긋남 0 으로 (마커를 다시 붙였을 때)')
    return _mount_state('측정 기록 지움')


@app.get('/download/aruco_target.pdf')
def dl_target():
    path = P('aruco_target.pdf')
    ac = cfg['aruco']
    core.make_target_sheet(path, int(ac.get('target_id', 1)), int(ac.get('target_mm', 40)), int(ac.get('target_cross_mm', 55)))
    return send_file(path, as_attachment=True, download_name='aruco_target_id1.pdf')


# ---- 12-01 5차: 규칙 탭 '그리퍼 닫기 조절' · '위치 보정 실시간'
@app.get('/api/grip_tune')
def api_grip_tune():
    rows = []
    names = [n for n in GRIP_POSES if n in cfg['classes']]
    gt = cfg.get('grip_tune') or {}
    rows.append({'key': '*', 'label': '모든 물체 공통', 'level': 0,
                 'close': (gt.get('close') or {}).get('*'), 'squeeze': (gt.get('squeeze') or {}).get('*')})
    for n in names:
        dc, ds = grip_default(n, None)
        rows.append({'key': n, 'label': n, 'level': 1, 'close': (gt.get('close') or {}).get(n), 'squeeze': (gt.get('squeeze') or {}).get(n)})
        for pk, pl in GRIP_POSES[n]:
            rows.append({'key': f'{n}.{pk}', 'label': pl, 'level': 2,
                         'close': (gt.get('close') or {}).get(f'{n}.{pk}'), 'squeeze': (gt.get('squeeze') or {}).get(f'{n}.{pk}')})
    for r in rows:
        n_, _, p_ = r['key'].partition('.')
        if n_ == '*':
            continue
        dc, ds = grip_default(n_, p_ or None)
        ec, es, src = grip_tuned(n_, p_ or None)
        r['default'] = {'close': dc, 'squeeze': ds}
        r['effective'] = {'close': ec if ec is not None else dc, 'squeeze': es if es is not None else ds, 'from': src}
        r['gap_cm'] = round(core.grip_geom(r['effective']['close'])[0], 2)
    return jsonify({'rows': rows})


@app.post('/api/grip_tune/set')
def api_grip_tune_set():
    b = body()
    key, fld, v = str(b.get('key', '')), b.get('field'), b.get('value')
    if fld not in ('close', 'squeeze') or not key:
        return jsonify({'ok': False, 'msg': '잘못된 요청'})
    if v in (None, ''):
        v = None
    else:
        v = float(v)
        lo, hi = (100.0, 180.0) if fld == 'close' else (0.0, 40.0)
        if not lo <= v <= hi:
            return jsonify({'ok': False, 'msg': f'{lo:.0f}~{hi:.0f} 사이로'})
    gt = json.loads(json.dumps(cfg.get('grip_tune') or {'close': {}, 'squeeze': {}}))
    gt.setdefault(fld, {})
    if v is None:
        gt[fld].pop(key, None)
    else:
        gt[fld][key] = v
    with core.json_lock(cfg.path):            # 통째로 바꿈 (update 는 합치기라 지운 값이 안 지워짐)
        cfg.data['grip_tune'] = gt
        cfg.save()
    return api_grip_tune()


@app.get('/api/corr_live')
def api_corr_live():
    pts = [p for p in core.ikcorr_points() if math.hypot(p['ex'], p['ey']) <= 5.0]
    mags = [math.hypot(p['ex'], p['ey']) for p in pts]
    q = request.args
    probe = None
    if q.get('x') not in (None, '') and q.get('y') not in (None, ''):
        px_, py_ = float(q['x']), float(q['y'])
        sx_, sy_ = (core.ikcorr_apply(px_, py_)[:2] if cfg.get('ik_correction') else (px_, py_))
        probe = {'x': px_, 'y': py_, 'sent': [round(sx_, 2), round(sy_, 2)], 'shift_mm': [round((sx_ - px_) * 10, 1), round((sy_ - py_) * 10, 1)]}
    return jsonify({'on': bool(cfg.get('ik_correction')), 'n': len(pts),
                    'mean_mm': round(float(np.mean(mags)) * 10, 1) if mags else None, 'max_mm': round(max(mags) * 10, 1) if mags else None,
                    'points': [{'x': p['x'], 'y': p['y'], 'ex': p['ex'], 'ey': p['ey'], 'src': p.get('src')} for p in pts],
                    'bias_mm': [round(float(v) * 10, 1) for v in (cfg.get('ikcorr_bias') or [0, 0])],
                    'mount_mm': [round(v * 10, 1) for v in marker_off()], 'last': dict(LAST_CORR) or None, 'probe': probe,
                    'marker_servo': bool((cfg.get('marker_servo') or {}).get('enabled', True))})


@app.post('/api/corr_live/set')
def api_corr_live_set():
    b = body()
    msg = []
    if 'on' in b:
        cfg.update({'ik_correction': bool(b['on'])}); msg.append('보정표 ' + ('켬' if b['on'] else '끔'))
    if 'bias_mm' in b:
        bx, by = [float(v) / 10.0 for v in b['bias_mm']]
        if max(abs(bx), abs(by)) > 3.0:
            return jsonify({'ok': False, 'msg': '전체 이동은 ±30mm 안으로'})
        cfg.update({'ikcorr_bias': [round(bx, 2), round(by, 2)]}); msg.append(f'전체 이동 앞 {bx*10:+.1f} · 왼 {by*10:+.1f}mm')
    if 'mount_mm' in b:
        ma, mb = [float(v) / 10.0 for v in b['mount_mm']]
        if math.hypot(ma, mb) > 1.5:
            return jsonify({'ok': False, 'msg': '마커 어긋남은 15mm 안으로'})
        cfg.update({'aruco': {'mount_cm': [round(ma, 2), round(mb, 2)]}}); msg.append(f'마커 어긋남 앞 {ma*10:+.1f} · 왼 {mb*10:+.1f}mm')
    r = api_corr_live().get_json()
    r.update(ok=True, msg=' · '.join(msg))
    return jsonify(r)


# ---- 12-02 경우의 수 지도 (실제 시험용): 물체 × 자세 × 9칸 성공률·시간
@app.get('/api/exam_stats')
def api_exam_stats():
    q = request.args
    mode = q.get('mode', 'exam')                  # exam = 실제+모의 / all = 집기 시험 포함 / test
    modes = {'exam': ('auto', 'mock'), 'all': ('auto', 'mock', 'test'), 'test': ('test',)}.get(mode, ('auto', 'mock'))
    L = [e for e in exam_stats_load() if e.get('mode') in modes]
    combos = []
    names = [n for n in EXAM_POSES if n in cfg['classes']]
    tried = weak_n = 0
    for n in names:
        for pk, pl in EXAM_POSES[n]:
            cells = []
            for k in range(9):
                es = [e for e in L if e.get('obj') == n and e.get('pose') == pk and e.get('cell') == k]
                ok_ = sum(1 for e in es if stat_ok(e))
                secs = [float(e.get('sec') or 0) for e in es]
                cells.append({'n': len(es), 'k': ok_, 'sec': round(float(np.mean(secs)), 1) if secs else None})
                if es:
                    tried += 1
                    if ok_ / len(es) < 0.6:
                        weak_n += 1
            tot = [e for e in L if e.get('obj') == n and e.get('pose') == pk]
            combos.append({'obj': n, 'cat': category_of(n), 'pose': pk, 'pose_ko': pl, 'cells': cells, 'n': len(tot),
                           'k': sum(1 for e in tot if stat_ok(e)),
                           'sec': round(float(np.mean([float(e.get('sec') or 0) for e in tot])), 1) if tot else None})
    total = len(combos) * 9
    # 예상 시험 시간: 물체 하나 = 평균 시도 시간 ÷ 성공률 (재시도 포함) + 관측·이동 여유 6초
    per = {}
    for cb in combos:
        if cb['n']:
            p = max(0.2, cb['k'] / cb['n'])
            per.setdefault(cb['obj'], []).append(cb['sec'] / p + 6.0)
    per_obj = {k: round(float(np.mean(v)), 1) for k, v in per.items()}
    mat = {}
    for n, t in per_obj.items():
        mat.setdefault(category_of(n), []).append(t)
    est_small = round(sum(max(v) for v in mat.values()), 0) if len(mat) == 3 else None    # 재질마다 가장 느린 물체가 나와도
    est_full = round(sum(per_obj.values()), 0) if len(per_obj) == len(names) else None
    todo = []
    for cb in combos:
        for k, cl in enumerate(cb['cells']):
            if cl['n'] == 0:
                todo.append({'obj': cb['obj'], 'pose': cb['pose'], 'pose_ko': cb['pose_ko'], 'cell': k, 'cell_ko': cell_ko(k), 'why': '안 해 봄', 'pri': 1})
            elif cl['k'] / cl['n'] < 0.6:
                todo.append({'obj': cb['obj'], 'pose': cb['pose'], 'pose_ko': cb['pose_ko'], 'cell': k, 'cell_ko': cell_ko(k),
                             'why': f"성공 {cl['k']}/{cl['n']}", 'pri': 0})
    todo.sort(key=lambda t: (t['pri'], t['obj']))
    run = getattr(auto, 'run_id', None)
    cur = [dict(e, cell_ko=cell_ko(e['cell']), pose_ko=dict(EXAM_POSES.get(e.get('obj'), [])).get(e.get('pose'), e.get('pose')))
           for e in exam_stats_load() if run and e.get('run') == run]
    et = cfg.get('exam_time') or {}
    return jsonify({'combos': combos, 'tried': tried, 'total': total, 'weak': weak_n, 'n': len(L), 'todo': todo[:40], 'todo_n': len(todo),
                    'per_obj': per_obj, 'est': {'small': est_small, 'full': est_full},
                    'limit': {'small': et.get('small', 180), 'full': et.get('full', 360)},
                    'cells': {'r': (cfg.get('exam_cells') or {}).get('r', [15, 20]), 'a': (cfg.get('exam_cells') or {}).get('a', 20),
                              'labels': [cell_ko(k) for k in range(9)]},
                    'current': cur, 'run': run, 'running': auto.running})


@app.post('/api/exam_stats/clear')
def api_exam_stats_clear():
    with EXAM_STATS_LOCK:
        L = exam_stats_load()
        if L:
            save_json(P('exam_stats_backup_%s.json' % datetime.now().strftime('%m%d_%H%M%S')), L)
        save_json(P('exam_stats.json'), [])
    return jsonify({'ok': True, 'msg': f'연습 기록 {len(L)}개 지움 (백업 파일로 보관)'})


# ---- 12-02 LLM 재질 보조: 설정 · 한 번 묻기 · 벤치마크 (정답률 · 응답 시간)
LLM_BENCH = {'running': False, 'done': 0, 'total': 0, 'rows': [], 'calls': [], 'msg': '', 'started': None}


def _scene_now():
    """지금 위 카메라로 장면 하나 (물체 목록 + 사진). 시험 중이면 None"""
    if auto.running:
        return None, None, '시험·집기가 돌고 있어요 — 끝난 뒤에'
    objs, img = vision.analyze_voted()
    img = getattr(vision, 'last_img', None) if img is None else img
    items = [o for o in objs if not o.get('is_zone') and 'x' in o and 'u' in o and not o.get('in_zone')]
    if img is None or not items:
        return None, None, '위 카메라 화면이나 인식된 물체가 없어요'
    its = [{'id': k + 1, 'u': float(o['u']), 'v': float(o['v']), 'x': o['x'], 'y': o['y'], 'guess': o['name'],
            'model_cat': o.get('category') or category_of(o['name']), 'conf': round(float(o.get('conf', 0)), 2),
            'known': is_known(o['name']), 'h_persp': o.get('h_persp')} for k, o in enumerate(items[:8])]
    return its, img, ''


POSE_STORE = PC.Store(P('pose_data'))
POSE_MODELS = {}


def pose_model(obj):
    if obj not in POSE_MODELS:
        try:
            POSE_MODELS[obj] = PC.load_model(P(f'pose_clf_{obj}.npz'))
        except Exception:
            POSE_MODELS[obj] = None
    return POSE_MODELS[obj]


def pose_feats(ci, cm, kinds=('hand', 'emb')):
    out = {}
    if 'hand' in kinds:
        out['hand'] = PC.hand_feat(ci, cm, cv2)
    if 'emb' in kinds:
        out['emb'] = PC.embed_feat(ci, getattr(detector, 'model', None))
    return out


def pose_clf_predict(obj, img, poly, cal):
    m = pose_model(obj)
    if m is None or float(m.get('acc', 0)) < float((cfg.get('pose_clf') or {}).get('min_acc', 0.85)):
        return None
    cr = PC.crop(img, poly, cal, cv2)
    if cr is None:
        return None
    return PC.predict(m, pose_feats(cr[0], cr[1], (m['kind'],)))


@app.get('/api/posedata')
def api_posedata():
    pcf = cfg.get('pose_clf') or {}
    items = POSE_STORE.items()
    models = {}
    for obj in PC.LABELS:
        m = pose_model(obj)
        models[obj] = None if m is None else {k: m.get(k) for k in ('kind', 'acc', 'per', 'labels', 'when')}
    return jsonify({'enabled': bool(pcf.get('enabled', False)), 'min_conf': pcf.get('min_conf', 0.7), 'min_acc': pcf.get('min_acc', 0.85),
                    'labels': [[k, v] for k, v in PC.ALL.items()], 'counts': POSE_STORE.counts(),
                    'items': items[-400:], 'models': models, 'last': POSE_LAST})


POSE_LAST = {}


@app.post('/api/posedata/shot')
def api_posedata_shot():
    """지금 위 카메라 화면에서 그 물체(야쿠르트/요플레)를 찾아 자세 라벨로 저장. 같은 물체가 여러 개면 모두 같은 라벨로"""
    lab = str(body().get('label', ''))
    if lab not in PC.ALL:
        return jsonify({'ok': False, 'msg': '자세를 고르세요'})
    obj = PC.obj_of(lab)
    raw = cams['top'].get()
    if raw is None:
        return jsonify({'ok': False, 'msg': '위 카메라 화면이 없어요'})
    cal = calib['top']
    img = cal.undistort(raw)
    dets = [d for d in detector.detect(img, cam='top') if d.get('name') == obj and d.get('poly') is not None]
    if not dets:
        return jsonify({'ok': False, 'msg': f'화면에서 {obj} 를 못 찾았어요 (인식 문턱·가림 확인)'})
    saved = []
    for d in dets:
        cr = PC.crop(img, d['poly'], cal, cv2)
        if cr is None:
            continue
        f = POSE_STORE.add(lab, cr[0], cr[1], pose_feats(cr[0], cr[1]), cv2)
        saved.append(f)
    POSE_LAST.clear()
    POSE_LAST.update(label=lab, files=saved, t=time.time())
    n = POSE_STORE.counts()[lab]
    return jsonify({'ok': bool(saved), 'msg': f"{PC.ALL[lab]} {len(saved)}장 저장 (이 자세 모두 {n}장)"
                    + (' — 같은 물체가 여러 개라 모두 같은 자세로 저장했어요. 다르면 지우세요' if len(saved) > 1 else '')})


@app.post('/api/posedata/delete')
def api_posedata_delete():
    b = body()
    return jsonify({'ok': POSE_STORE.delete(str(b.get('label', '')), str(b.get('file', '')))})


@app.get('/posedata/img/<label>/<fname>')
def posedata_img(label, fname):
    if label not in PC.ALL:
        return ('', 404)
    return send_from_directory(os.path.join(P('pose_data'), label), os.path.basename(fname))


@app.post('/api/posedata/train')
def api_posedata_train():
    out = {}
    for obj in PC.LABELS:
        res, model = PC.train(POSE_STORE, obj, int((cfg.get('pose_clf') or {}).get('min_per', 5)))
        if model is not None:
            PC.save_model(P(f'pose_clf_{obj}.npz'), model)
            POSE_MODELS[obj] = model
        res.pop('Z', None)
        out[obj] = res
    msg = ' · '.join(f"{'야쿠르트' if o_ == 'yakult' else '요플레'}: " + (f"정확도 {r_['acc'] * 100:.0f}% ({r_['n']}장, {r_['kind']})" if r_.get('ok') else r_.get('msg', ''))
                     for o_, r_ in out.items())
    return jsonify({'ok': True, 'msg': '학습 끝 — ' + msg, 'results': out})


@app.post('/api/posedata/set')
def api_posedata_set():
    b = body()
    with core.json_lock(cfg.path):
        pc_ = cfg.data.setdefault('pose_clf', {})
        for k in ('enabled', 'min_conf', 'min_acc'):
            if k in b:
                pc_[k] = bool(b[k]) if k == 'enabled' else float(b[k])
        cfg.save()
    return jsonify({'ok': True, 'msg': '자세 분류기 ' + ('적용 켬' if (cfg.get('pose_clf') or {}).get('enabled') else '적용 끔')})


@app.get('/api/llm')
def api_llm():
    c = LA.conf_of(cfg)
    L = []
    try:
        with open(P('llm_log.jsonl'), encoding='utf-8') as f:
            L = [json.loads(s) for s in f.readlines()[-30:] if s.strip()]
    except FileNotFoundError:
        pass
    exe = shutil.which(c['claude_bin']) or (c['claude_bin'] if os.path.isfile(c['claude_bin']) else None) \
        or (os.path.expanduser('~/.local/bin/claude') if os.path.isfile(os.path.expanduser('~/.local/bin/claude')) else None)
    return jsonify({'cfg': c, 'claude_found': exe, 'api_key': bool(os.environ.get('ANTHROPIC_API_KEY')),
                    'log': L[::-1], 'run': {'id': LLM.run, 'calls': LLM.calls, 'busy': LLM.busy(), 'labels': LLM.labels[-10:]},
                    'bench': {k: v for k, v in LLM_BENCH.items() if k != 'calls'}, 'scenes': len(_bench_list())})


@app.post('/api/llm/set')
def api_llm_set():
    b = body()
    c = dict(LA.conf_of(cfg))
    num = {'timeout_s': (3, 120), 'max_calls': (0, 5), 'conf_below': (0, 1), 'min_conf': (0, 1), 'match_cm': (0.5, 10), 'wait_s': (0, 60)}
    for k, v in b.items():
        if k in num:
            try:
                v = float(v)
            except Exception:
                return jsonify({'ok': False, 'msg': f'{k} 숫자가 아님'}), 400
            lo, hi = num[k]
            if not lo <= v <= hi:
                return jsonify({'ok': False, 'msg': f'{k} 는 {lo}~{hi}'}), 400
            c[k] = int(v) if k == 'max_calls' else v
        elif k == 'backend' and v in ('claude_code', 'api'):
            c[k] = v
        elif k in ('claude_bin', 'model', 'api_model') and isinstance(v, str) and len(v) < 200:
            c[k] = v.strip()
        elif k in ('enabled', 'task1', 'task2'):
            c[k] = bool(v)
        elif k == 'modes' and isinstance(v, list):
            c[k] = [m for m in v if m in ('auto', 'mock', 'test')]
    cfg.update({'llm_assist': c})
    return jsonify({'ok': True, 'msg': 'LLM 설정 저장', 'cfg': c})


@app.post('/api/llm/test')
def api_llm_test():
    """지금 화면의 물체 전부를 한 번 물어봄 (설치·로그인·응답 시간 확인용 — 시험에는 영향 없음)"""
    its, img, why = _scene_now()
    if its is None:
        return jsonify({'ok': False, 'msg': why}), 400
    r = LA.ask(cfg, img, its, P('llm'), cv2, tag='test')
    llm_log_write(r, its, None, 'test')
    rows = [{'id': it['id'], 'name': it['guess'], 'model': it['model_cat'], 'conf': it['conf'], **(r['answers'].get(it['id']) or {})} for it in its]
    msg = (f"답 {r['sec']}초 — " + ' · '.join(f"#{x['id']} {x['name']}: {x.get('material', '?')}" + (f" {x['height_cm']}cm" if x.get('height_cm') is not None else '')
                                         for x in rows)) if r['ok'] \
        else f"실패 ({r['kind']}, {r['sec']}초): {r['error']}"
    return jsonify({'ok': r['ok'], 'msg': msg, 'rows': rows, 'sec': r['sec'], 'kind': r['kind'], 'image': r['image']})


def _bench_list():
    d = P('llm_bench')
    if not os.path.isdir(d):
        return []
    out = []
    for k in sorted(os.listdir(d)):
        m = load_json(os.path.join(d, k, 'meta.json'), None)
        if m:
            out.append(m)
    return out


@app.get('/api/llm/bench')
def api_llm_bench():
    return jsonify({'scenes': _bench_list(), 'bench': LLM_BENCH})


@app.post('/api/llm/bench/save')
def api_llm_bench_save():
    """지금 화면을 벤치마크 장면으로 저장 (정답 재질은 처음엔 우리 모델 판단 → 표에서 고쳐 주세요)"""
    its, img, why = _scene_now()
    if its is None:
        return jsonify({'ok': False, 'msg': why}), 400
    sid = datetime.now().strftime('s%m%d_%H%M%S')
    d = P('llm_bench', sid)
    os.makedirs(d, exist_ok=True)
    cv2.imwrite(os.path.join(d, 'scene.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    meta = {'id': sid, 'when': datetime.now().strftime('%m-%d %H:%M:%S'), 'items': its,
            'truth': {str(it['id']): it['model_cat'] for it in its}, 'checked': False}
    save_json(os.path.join(d, 'meta.json'), meta)
    return jsonify({'ok': True, 'msg': f"장면 {sid} 저장 ({len(its)}개) — 아래 표에서 정답 재질을 확인·수정하세요", 'scene': meta})


@app.post('/api/llm/bench/truth')
def api_llm_bench_truth():
    b = body()
    p = P('llm_bench', os.path.basename(str(b.get('id', ''))), 'meta.json')
    m = load_json(p, None)
    if not m:
        return jsonify({'ok': False, 'msg': '장면 없음'}), 404
    t = b.get('truth') or {}
    for k, v in t.items():
        if v in LA.MATS:
            m['truth'][str(k)] = v
        elif str(k).startswith('h_'):                 # 12-07 task2: 실제 높이(cm) — 비우면 지움
            try:
                fv = float(v)
                if 0.3 <= fv <= 40:
                    m['truth'][str(k)] = round(fv, 1)
            except (TypeError, ValueError):
                m['truth'].pop(str(k), None)
    m['checked'] = True
    save_json(p, m)
    return jsonify({'ok': True, 'msg': '정답 저장'})


@app.post('/api/llm/bench/delete')
def api_llm_bench_delete():
    sid = os.path.basename(str(body().get('id', '')))
    d = P('llm_bench', sid)
    if sid and os.path.isdir(d):
        shutil.rmtree(d)
        return jsonify({'ok': True, 'msg': f'장면 {sid} 지움'})
    return jsonify({'ok': False, 'msg': '장면 없음'}), 404


def bench_summary(rows, calls):
    n = len(rows)
    secs = [c_['sec'] for c_ in calls if c_.get('sec') is not None]
    okc = [c_ for c_ in calls if c_.get('ok')]
    unk = [r for r in rows if not r.get('known', True)]
    lowc = [r for r in rows if r.get('known', True) and (r.get('mconf') or 1) < float(LA.conf_of(cfg)['conf_below'])]
    acc = lambda L, k: round(100.0 * sum(1 for r in L if r[k]) / len(L), 1) if L else None
    # 실제 시험처럼: LLM 답(확신도 ≥ min_conf)을 '처음 보는·자신 없는 물체'에만 쓴 결과
    mc = float(LA.conf_of(cfg)['min_conf'])
    comb = []
    for r in rows:
        use = (not r.get('known', True) or (r.get('mconf') or 1) < float(LA.conf_of(cfg)['conf_below'])) \
            and r.get('llm') in LA.MATS and (r.get('conf') or 0) >= mc
        comb.append({'ok': (r['llm'] if use else r['model']) == r['truth']})
    def herr(key):
        e_ = [abs(float(r[key]) - float(r['h_truth'])) for r in rows if r.get(key) is not None and r.get('h_truth') is not None]
        return {'n': len(e_), 'mean': round(float(np.mean(e_)), 1) if e_ else None, 'max': round(max(e_), 1) if e_ else None}
    hb = [r for r in rows if r.get('h_truth') is not None]
    under = sum(1 for r in hb if max([v for v in (r.get('h_llm'), r.get('h_persp')) if v is not None] or [0]) + 3.0 < float(r['h_truth']))
    return {'h_llm': herr('h_llm'), 'h_persp': herr('h_persp'), 'h_n': len(hb), 'h_under': under,
            'objects': n, 'calls': len(calls), 'ok_calls': len(okc),
            'fail': {k: sum(1 for c_ in calls if c_.get('kind') == k) for k in ('timeout', 'bad_json', 'error')},
            'llm_acc': acc(rows, 'llm_ok'), 'model_acc': acc(rows, 'model_ok'),
            'combined_acc': round(100.0 * sum(1 for x in comb if x['ok']) / len(comb), 1) if comb else None,
            'unknown_llm_acc': acc(unk, 'llm_ok'), 'unknown_model_acc': acc(unk, 'model_ok'), 'unknown_n': len(unk),
            'lowconf_n': len(lowc),
            'sec_avg': round(float(np.mean(secs)), 2) if secs else None, 'sec_max': round(max(secs), 2) if secs else None,
            'sec_min': round(min(secs), 2) if secs else None}


@app.post('/api/llm/bench/run')
def api_llm_bench_run():
    if LLM_BENCH['running']:
        return jsonify({'ok': False, 'msg': '벤치마크가 이미 돌고 있어요'}), 409
    if auto.running:
        return jsonify({'ok': False, 'msg': '시험·집기가 돌고 있어요 — 끝난 뒤에'}), 409
    scenes = _bench_list()
    if not scenes:
        return jsonify({'ok': False, 'msg': '저장된 장면이 없어요 — [지금 화면 저장]부터'}), 400
    rep = max(1, min(5, int(body().get('repeat', 1))))
    LLM_BENCH.update({'running': True, 'done': 0, 'total': len(scenes) * rep, 'rows': [], 'calls': [], 'started': time.time(),
                      'msg': '벤치마크 중…', 'summary': None, 'backend': LA.conf_of(cfg)['backend']})

    def work():
        try:
            for k in range(rep):
                for m in scenes:
                    img = cv2.imread(P('llm_bench', m['id'], 'scene.jpg'))
                    if img is None:
                        LLM_BENCH['done'] += 1
                        continue
                    r = LA.ask(cfg, img, m['items'], P('llm'), cv2, tag='bench')
                    llm_log_write(r, [dict(it, truth=m['truth'].get(str(it['id']))) for it in m['items']], None, 'bench')
                    LLM_BENCH['calls'].append({'scene': m['id'], 'sec': r['sec'], 'ok': r['ok'], 'kind': r['kind'], 'error': r['error']})
                    for row in LA.bench_score(r['answers'], m['items'], m['truth']):
                        it = next(i for i in m['items'] if i['id'] == row['id'])
                        LLM_BENCH['rows'].append(dict(row, scene=m['id'], rep=k + 1, known=it.get('known', True), mconf=it.get('conf'),
                                                      sec=r['sec'], call_ok=r['ok']))
                    LLM_BENCH['done'] += 1
                    LLM_BENCH['summary'] = bench_summary(LLM_BENCH['rows'], LLM_BENCH['calls'])
        except Exception as e:
            LLM_BENCH['msg'] = f'벤치마크 오류: {e}'
        finally:
            s = bench_summary(LLM_BENCH['rows'], LLM_BENCH['calls'])
            LLM_BENCH['summary'] = s
            LLM_BENCH['running'] = False
            if not LLM_BENCH['msg'].startswith('벤치마크 오류'):
                LLM_BENCH['msg'] = (f"끝 — LLM 정답률 {s['llm_acc']}% · 우리 모델 {s['model_acc']}% · 함께 쓰면 {s['combined_acc']}% · "
                                    f"응답 평균 {s['sec_avg']}초 / 최대 {s['sec_max']}초 · 실패 {sum(s['fail'].values())}번")
            save_json(P('llm_bench_last.json'), {k: v for k, v in LLM_BENCH.items()})
    threading.Thread(target=work, daemon=True).start()
    return jsonify({'ok': True, 'msg': f'벤치마크 시작 — 장면 {len(scenes)}개 × {rep}번'})


# ---- 12-07 물체 치수 (직접 잰 값) — 규칙 탭. 자세별 높이·쥐는 폭·집는 높이를 이 값으로 계산
DIM_FIELDS = {
    'yakult': [('height', '높이', 7.5, 3, 15), ('diameter_cm', '지름', 3.8, 2, 7)],
    'yogurt_cup': [('cup_geom.h', '높이', 5.5, 3, 10), ('cup_geom.flange', '위 사각 테두리 한 변', 6.8, 4, 10),
                   ('cup_geom.rim', '입구 쪽 몸통 지름', 5.5, 3, 9), ('cup_geom.bot', '바닥 지름', 4.9, 2, 9)],
    'carton': [('box_dims.L', '긴 변', 9.6, 5, 15), ('box_dims.W', '폭 (넓은 면의 짧은 변)', 5.5, 3, 8), ('box_dims.D', '두께', 4.0, 2, 7)],
    'paper_ball': [('height', '지름 (대략)', 3.5, 1, 8)],
    'vinyl_bag': [('height', '두께 (대략)', 3.0, 0.3, 6)],
    'snack_wrapper': [('height', '두께 (대략)', 1.0, 0.2, 4)],
}
DIM_NOTE = {'paper_ball': '구겨진 모양이 매번 달라서 카메라로 그 자리에서 잼 — 이 값은 원근 보정에만 조금 씀',
            'vinyl_bag': '얇아서 바닥 가까이(집는 높이 하한)에서 바로 쥠 — 이 값은 원근 보정에만 조금 씀',
            'snack_wrapper': '얇아서 바닥 가까이(집는 높이 하한)에서 바로 쥠 — 이 값은 원근 보정에만 조금 씀'}


def _dget(d, path):
    for k in path.split('.'):
        d = (d or {}).get(k) if isinstance(d, dict) else None
    return d


def dims_poses(name):
    """지금 치수로 계산한 자세별 [자세, 높이, 쥐는 폭, 집는 높이(손가락 가운데 높이), 메모]"""
    cc0 = class_cfg(name)
    out = []
    try:
        if name == 'carton' and cc0.get('box_dims'):
            for f, lab in (('standing', '세움'), ('wide', '누움 · 넓은 면 위'), ('narrow', '누움 · 좁은 면 위')):
                _, pc = pose_of(name, 1.0, f)
                out.append([lab, pc['height'], pc.get('box_grip_w'), pc['grasp_z'],
                            '그리퍼 최대 5.85cm 로 벌림' if f != 'standing' else ''])
        elif name == 'yakult':
            _, ps = pose_of(name, 1.0)
            d_ = float(cc0.get('diameter_cm', 3.8))
            _, pl = pose_of(name, max(1.8, float(cc0.get('height', 7.5)) / d_))   # 실제 비율로 (위 카메라에선 원근 때문에 달라짐)
            out.append(['선 병', ps['height'], d_, ps['grasp_z'], ''])
            out.append(['누운 병', pl['height'], d_, pl['grasp_z'],
                        '잰 지름으로' if cc0.get('dims_applied') and cc0.get('lying_height') else '위 카메라 비율로 추정 (지름을 재면 정확)'])
        elif name == 'yogurt_cup':
            g = cup_geom(name)
            _, ps = pose_of(name, 1.0)
            pl = lying_cup_pc(name)
            out.append(['선 컵 (입구 위·뒤집힘)', g['h'], g['flange'], ps['grasp_z'], '테두리가 그리퍼 최대보다 크면 몸통을 쥠' if g['flange'] > 5.85 else ''])
            out.append(['누운 컵', pl['height'], round(max(g['rim'], g['bot']), 2), pl['grasp_z'], '몸통 가장 넓은 곳'])
        else:
            out.append(['아무 자세', cc0.get('height'), '카메라로 잼', cc0.get('grasp_z'), DIM_NOTE.get(name, '')])
    except Exception as e:
        out.append(['계산 오류', None, None, None, str(e)[:80]])
    return [[p, None if hh is None else round(float(hh), 2), w if isinstance(w, str) or w is None else round(float(w), 2),
             None if z is None else round(float(z), 2), n] for p, hh, w, z, n in out]


def carton_margins():
    """누운 종이팩 넓은 면: 거리별 '똑바로' 여유와 '꼬집기' 가능 여부 (손가락이 앞뒤로 닫히는 방향 = 더 어려운 쪽)"""
    cc = class_cfg('carton')
    bd = cc.get('box_dims') or {}
    try:
        gw, hh = float(bd['W']), float(bd['D'])
    except Exception:
        return []
    bg = cfg.get('box_grasp') or {}
    opn = float(bg.get('open_servo', 5))
    rows = []
    for r in (14, 17, 20, 23):
        row = {'r': r}
        for key, cd in (('radial', 0.0), ('tangent', 90.0)):
            f = box_slant_fit(float(r), 0.0, cd, gw, hh, opn, hh + float(cfg['approach_height']), hh / 2)
            p = box_pinch_fit(float(r), 0.0, cd, gw, hh, opn, hh + float(cfg['approach_height']))
            row[key] = {'flat': None if f is None or f.get('relaxed') else round(f['slack'], 2), 'pinch': None if p is None else round(p['slack'], 2)}
        rows.append(row)
    return rows


@app.get('/api/dims')
def api_dims():
    """잰 값(없으면 기본값)과 그 값으로 계산한 자세별 표 (미리보기 — 실제 적용은 켜짐 + task1 일 때만)"""
    od = cfg.get('obj_dims') or {}
    vals_all, when = od.get('values') or {}, od.get('when') or {}
    objs = []
    _DIMS_FORCE['on'] = True
    try:
        for n, fl in DIM_FIELDS.items():
            if n not in cfg['classes']:
                continue
            base = cfg['classes'][n]
            mv = vals_all.get(n) or {}
            objs.append({'name': n, 'note': DIM_NOTE.get(n, ''), 'when': when.get(n),
                         'fields': [{'key': k, 'label': lab, 'value': mv.get(k, _dget(base, k) if _dget(base, k) is not None else
                                                                          (base.get('height') if k == 'cup_geom.h' else dflt)),
                                     'default': _dget(base, k) if _dget(base, k) is not None else dflt, 'min': lo, 'max': hi,
                                     'measured': k in mv} for k, lab, dflt, lo, hi in fl],
                         'poses': dims_poses(n)})
        carton = carton_margins()
    finally:
        _DIMS_FORCE['on'] = False
    return jsonify({'objects': objs, 'carton': carton, 'enabled': bool(od.get('enabled', False)), 'task': cfg.get('task', 'task1'),
                    'active': dims_active(), 'grip_max_cm': round(core.grip_geom(float((cfg.get('box_grasp') or {}).get('open_servo', 5)))[0], 2)})


@app.post('/api/dims/mode')
def api_dims_mode():
    """켜기/끄기 · 과제(task1/task2)"""
    b = body()
    od = dict(cfg.get('obj_dims') or {})
    up = {}
    if 'enabled' in b:
        od['enabled'] = bool(b['enabled'])
        up['obj_dims'] = {'enabled': od['enabled']}
    if b.get('task') in ('task1', 'task2'):
        up['task'] = b['task']
    if not up:
        return jsonify({'ok': False, 'msg': '바꿀 것이 없어요'}), 400
    cfg.update(up)
    st = '적용 중' if dims_active() else ('꺼짐' if not (cfg.get('obj_dims') or {}).get('enabled') else 'task2 라 적용 안 함')
    return jsonify({'ok': True, 'msg': f"물체 치수: {st} · 과제 {cfg.get('task', 'task1')}", 'active': dims_active()})


@app.post('/api/dims/set')
def api_dims_set():
    """잰 값 저장 (obj_dims.values) — 기본 설정(classes)은 그대로. 적용은 켜짐 + task1 일 때만"""
    b = body()
    n = b.get('name')
    if n not in DIM_FIELDS or n not in cfg['classes']:
        return jsonify({'ok': False, 'msg': '물체 이름이 틀림'}), 400
    vals = b.get('values') or {}
    cur = dict(((cfg.get('obj_dims') or {}).get('values') or {}).get(n) or {})
    new = {}
    for k, lab, dflt, lo, hi in DIM_FIELDS[n]:
        if k not in vals or vals[k] in ('', None):
            continue
        try:
            v = round(float(vals[k]), 2)
        except (TypeError, ValueError):
            return jsonify({'ok': False, 'msg': f'{lab}: 숫자가 아님'}), 400
        if not lo <= v <= hi:
            return jsonify({'ok': False, 'msg': f'{lab}: {lo}~{hi} cm 사이로'}), 400
        new[k] = v
    if not new:
        return jsonify({'ok': False, 'msg': '바꾼 값이 없어요'}), 400
    m = dict(cur, **new)
    if n == 'carton':
        base = cfg['classes'][n].get('box_dims') or {}
        L_, W_, D_ = (float(m.get(f'box_dims.{k_}', base.get(k_, 0))) for k_ in ('L', 'W', 'D'))
        if not (L_ >= W_ >= D_):
            return jsonify({'ok': False, 'msg': '긴 변 ≥ 폭 ≥ 두께 순서로 적어 주세요'}), 400
    with core.json_lock(cfg.path):            # classes 는 건드리지 않고 obj_dims 만
        od = cfg.data.setdefault('obj_dims', {'enabled': False, 'values': {}, 'when': {}})
        od.setdefault('values', {})[n] = m
        od.setdefault('when', {})[n] = datetime.now().strftime('%m-%d %H:%M')
        cfg.save()
    _DIMS_FORCE['on'] = True
    try:
        poses = dims_poses(n)
    finally:
        _DIMS_FORCE['on'] = False
    st = '적용 중' if dims_active() else '저장만 됨 (켜기 + task1 일 때 적용)'
    return jsonify({'ok': True, 'msg': f'{n} 치수 저장 — {st}', 'poses': poses})


@app.post('/api/dims/clear')
def api_dims_clear():
    n = body().get('name')
    with core.json_lock(cfg.path):
        od = cfg.data.setdefault('obj_dims', {'enabled': False, 'values': {}, 'when': {}})
        (od.setdefault('values', {})).pop(n, None)
        (od.setdefault('when', {})).pop(n, None)
        cfg.save()
    return jsonify({'ok': True, 'msg': f'{n} 잰 값 지움 → 기본값'})


def coverage_layout(n, seed=None):
    """12-02 '안 해 본 경우'를 먼저 채우는 연습 배치: 아직 기록이 없거나 약한 (물체, 자세, 칸)을 골라 그 칸 안에 자리를 잡음"""
    import random
    rnd = random.Random(seed)
    js = api_exam_stats().get_json()
    todo = list(js['todo'])
    rnd.shuffle(todo)
    todo.sort(key=lambda t: t['pri'])
    ec = cfg.get('exam_cells') or {}
    rb, ab = (ec.get('r') or [15.0, 20.0]), float(ec.get('a', 20.0))
    R = min(23.0, cfg['workspace_radius'])
    r_rng = [(max(12.0, cfg['workspace_min_r']), rb[0]), (rb[0], rb[1]), (rb[1], R)]
    a_rng = [(ab, 70.0), (-ab, ab), (-70.0, -ab)]
    out, used = [], set()
    for t in todo:
        if len(out) >= n:
            break
        if t['obj'] in used and len(used) < len(EXAM_POSES):
            continue
        r0, r1 = r_rng[t['cell'] // 3]
        a0, a1 = a_rng[t['cell'] % 3]
        for _ in range(300):
            r, ang = rnd.uniform(r0 + 0.3, r1 - 0.3), rnd.uniform(a0 + 2, a1 - 2)
            x, y = r * math.cos(math.radians(ang)), r * math.sin(math.radians(ang))
            if any(math.hypot(x - o['x'], y - o['y']) < 7 for o in out) or any(math.hypot(x - z['x'], y - z['y']) < 8 for z in ZONES.values()):
                continue
            if not reach_ok(x, y, class_cfg(t['obj'])):
                continue
            out.append({'i': len(out), 'name': t['obj'], 'x': round(x, 1), 'y': round(y, 1), 'angle': rnd.randint(0, 179),
                        'truth': truth_of(t['obj']), 'pose_hint': t['pose_ko'], 'cell_ko': t['cell_ko'], 'why': t['why']})
            used.add(t['obj'])
            break
    return out


@app.get('/download/aruco_cap.pdf')
def dl_cap():
    ac = cfg['aruco']
    cp = ac.get('cap') or {}
    fm = int(request.args.get('face', cp.get('face_mm', 44)))
    mm_ = int(request.args.get('marker', cp.get('marker_mm', max(20, fm - 10))))
    path = P('aruco_cap.pdf')
    core.make_cap_sheet(path, core.cap_ids(ac), fm, mm_)
    return send_file(path, as_attachment=True, download_name=f'aruco_marker_cap_{fm}mm.pdf')


@app.get('/download/aruco_marker.pdf')
def dl_marker():
    path = P('aruco_marker.pdf')
    core.make_marker_sheet(path, cfg['aruco'].get('id', 0))
    return send_file(path, as_attachment=True, download_name=f"aruco_marker_id{cfg['aruco'].get('id', 0)}.pdf")


@app.get('/api/variants')
def api_variants():
    st = core.variant_stats()
    out = {}
    for cls, cc in cfg['classes'].items():
        kind = core.object_kind(cls, cc)
        vs = cc.get('variants') or core.KIND_VARIANTS[kind]
        out[cls] = {'kind': kind, 'rows': [{'id': v, 'label': core.VARIANTS[v]['label'],
                                             'ok': st.get(cls, {}).get(v, [0, 0])[0],
                                             'fail': st.get(cls, {}).get(v, [0, 0])[1]} for v in vs if v in core.VARIANTS]}
    return jsonify({'classes': out, 'stats': class_success()})


@app.post('/api/variants/reset')
def api_variants_reset():
    save_json(core.VARIANT_FILE, {})
    return jsonify({'ok': True, 'msg': '집기 방식 통계 초기화'})


@app.get('/api/failures')
def api_failures():
    root = P('failures')
    out = []
    if os.path.isdir(root):
        for n in sorted(os.listdir(root), reverse=True)[:40]:
            info = load_json(os.path.join(root, n, 'info.json'), {})
            files = sorted(f for f in os.listdir(os.path.join(root, n)) if f.endswith('.jpg'))
            out.append({'name': n, 'obj': info.get('obj'), 'stage': info.get('stage'), 'cause': info.get('cause'),
                        'method': info.get('method'), 'retry_mode': info.get('retry_mode'),
                        'grip': info.get('grip'), 'files': files})
    return jsonify(out)


@app.route('/failures/<name>/<fname>')
def failure_file(name, fname):
    return send_from_directory(P('failures', name), fname)


@app.post('/api/failures/clear')
def api_failures_clear():
    import shutil
    shutil.rmtree(P('failures'), ignore_errors=True)
    return jsonify({'ok': True, 'msg': '실패 사진 기록 삭제'})


# ---- 모의 시험
@app.post('/api/mock/new')
def api_mock_new():
    if auto.running and auto.mock:
        return jsonify({'ok': False, 'msg': '모의 시험 중에는 배치를 바꿀 수 없어요'})
    b = body()
    src = b.get('source', 'classes')         # classes(학습 6개) / tune·final(시험 2 연습 목록) / mix
    reg = mock_registry()
    seed = b.get('seed')
    if seed in (None, ''):
        seed = int(time.time()) % 100000
    if b.get('names'):
        names = [n.strip() for n in (b['names'] if isinstance(b['names'], list) else str(b['names']).split(',')) if n.strip()]
        b.setdefault('n', len(names))           # 직접 고른 물체는 그 수만큼 (같은 이름을 두 번 쓰면 2개)
    elif src == 'small':                         # small 세트: 재질별 1개 무작위 (seed 로 재현)
        import random
        rnd_ = random.Random(int(seed))
        names = []
        for m in ('paper', 'vinyl', 'plastic'):
            cs = [c for c in cfg['classes'] if category_of(c) == m]
            if cs:
                names.append(rnd_.choice(cs))
        b['n'] = len(names)
    elif src == 'coverage':                      # 12-02: 경우의 수 지도에서 안 해 본·약한 (물체, 자세, 칸)부터
        lay = coverage_layout(int(b.get('n', 3)), int(seed))
        if not lay:
            return jsonify({'ok': False, 'msg': '채울 경우가 없어요 — 모든 경우를 해 봤고 성공률 60% 이상'})
        MOCK['layout'] = lay
        MOCK['id'] = datetime.now().strftime('mock_%m%d_%H%M%S')
        MOCK['show'] = True
        MOCK['set'], MOCK['seed'] = src, int(seed)
        MOCK['layout_id'] = MOCK['id']
        return jsonify({'ok': True, 'msg': f"빈 칸 채우기 배치 {len(lay)}개 — 분홍 원 자리에 표의 '자세'대로 놓으세요", 'layout': lay})
    elif src in ('tune', 'final'):
        names = [k for k, v in reg.items() if v.get('set', 'tune') == src]
    elif src == 'mix':
        names = list(cfg['classes'].keys()) + [k for k, v in reg.items() if v.get('set', 'tune') == 'tune']
    else:
        names = list(cfg['classes'].keys())
    if not names:
        return jsonify({'ok': False, 'msg': f"'{src}' 목록이 비어 있어요 — 연습 물체 목록에 먼저 넣으세요"})
    n = int(b.get('n', len(names)))
    MOCK['layout'] = gen_layout(n, names, int(seed))
    MOCK['id'] = datetime.now().strftime('mock_%m%d_%H%M%S')
    MOCK['show'] = True
    MOCK['set'], MOCK['seed'] = src, int(seed)
    MOCK['layout_id'] = MOCK['id']
    need = [it['name'] for it in MOCK['layout'] if not it.get('truth')]
    msg = f"새 배치 {len(MOCK['layout'])}개 (seed {seed}) — 위 카메라 화면의 분홍 원에 맞춰 물체를 놓으세요 (선 = 긴 축 방향)"
    if need:
        msg += f" · 정답 구역을 정해 주세요: {', '.join(need)}"
    if len(MOCK['layout']) < n:
        msg += f' (팔이 닿는 자리가 부족해 {len(MOCK["layout"])}개만)'
    return jsonify({'ok': True, 'msg': msg, 'layout': MOCK['layout']})


@app.post('/api/mock/check')
def api_mock_check():
    with vision.lock:
        objs = [o for o in vision.objects if 'x' in o and not o.get('is_zone')]
    ok = 0
    for it in MOCK['layout']:            # 처음 보는 물체는 인식 이름이 다를 수 있어 위치로만 확인
        m = [o for o in objs if math.hypot(o['x'] - it['x'], o['y'] - it['y']) < 4]
        it['placed'] = bool(m)
        ok += bool(m)
    return jsonify({'ok': True, 'msg': f"배치 확인: {ok}/{len(MOCK['layout'])}개가 제자리에 있어요"
                    + ('' if ok == len(MOCK['layout']) else ' (초록 = 맞음, 분홍 = 아직)'), 'layout': MOCK['layout']})


@app.post('/api/mock/start')
def api_mock_start():
    with START_LOCK:                     # 확인·상태 변경·시작을 한 덩어리로 (동시에 두 번 눌러도 하나만)
        return _api_mock_start()


def _api_mock_start():
    b_ = busy_reason()
    if b_:                               # 상태(발견 기록·A/B)를 바꾸기 전에 먼저 거절 → 진행 중인 판이 지워지지 않음
        return jsonify({'ok': False, 'msg': f'{b_} — 끝난 뒤 시작하세요'})
    if not MOCK['layout']:
        return jsonify({'ok': False, 'msg': '먼저 새 배치를 만드세요'})
    need = [f"{it['i']}:{it['name']}" for it in MOCK['layout'] if not it.get('truth')]
    if need:
        return jsonify({'ok': False, 'msg': f"정답 구역이 없는 물체가 있어요: {', '.join(need)} — 배치 표에서 색을 눌러 정해 주세요"})
    for it in MOCK['layout']:
        for k in ('seen', 'seen_cat', 'seen_name'):
            it.pop(k, None)
    ab = MOCK['ab']
    MOCK['running_ab'] = None
    if ab.get('on'):
        lab = ab.get('next', 'A')
        over = ab.get(lab) or {}
        MOCK['running_ab'] = {'label': lab, 'name': ab['names'].get(lab, lab), 'restore': _pick_paths(cfg.data, over)}
        if over:
            cfg.apply_overlay(over, MOCK['running_ab']['restore'])     # 메모리에만 (설정 파일은 그대로)
    MOCK.setdefault('layout_id', MOCK.get('id'))
    for c_ in cams.values():                 # 멈춤 시험 예약이 남아 있으면 모의 시험 점수에 섞이지 않게 지움
        c_.freeze_next, c_.freeze_until = 0, 0
    # 판마다 새 실행 번호 (배치 번호 layout_id 와 따로) → 같은 배치 다시 하기·A/B 에서 판별 기록·사진 폴더가 겹치지 않음
    MOCK['id'] = 'run_' + datetime.now().strftime('%m%d_%H%M%S_') + f'{int(time.time() * 1000) % 1000:03d}'
    auto.mock = True                     # 첫 관측부터 '발견' 기록
    msg = auto.start(False, False)
    if '시작' not in msg:
        auto.mock = False
        mock_ab_restore()
    if '시작' in msg:
        MOCK['show'] = False
        if MOCK['running_ab']:
            msg_ab = f" · 설정 {MOCK['running_ab']['label']} ({MOCK['running_ab']['name']})"
        else:
            msg_ab = ''
        msg = f"모의 시험 시작 (제한 {auto.limit():.0f}초){msg_ab} — 끝나면 자동 채점"
    return jsonify({'ok': '시작' in msg, 'msg': msg})


@app.get('/api/mock/review')
def api_mock_review():
    """판독 화면: 그 판의 물체별 시도 사진 (집기 전 / 들어 올린 직후 / 놓은 뒤)"""
    rid = request.args.get('id') or MOCK.get('last_run') or (MOCK.get('last') or {}).get('id')
    if not rid:
        return jsonify({'ok': False, 'msg': '판독할 판이 없어요'})
    run = load_json(P('mock_runs', os.path.basename(rid), 'run.json'), None)
    if not run:
        return jsonify({'ok': False, 'msg': '저장된 판이 없어요'})
    res = mock_score(run=run)
    rd = P('mock_runs', os.path.basename(rid))
    lim = float((run.get('meta') or {}).get('limit') or cfg['time_limit_s'])
    by_aid = {h.get('aid'): h for h in run.get('history', []) if h.get('event') == '시도' and h.get('aid') is not None}
    pics = lambda aid: {k: (f'/mock_runs/{rid}/aid{aid}_{k}.jpg' if aid and os.path.exists(os.path.join(rd, f'aid{aid}_{k}.jpg')) else None)
                        for k in ('pre', 'lift', 'post')}
    for r in res['rows']:
        # 시도마다 시각·결과·사진 → 판독 화면에서 고를 수 있음. 기본 = 360초 안에 시작한 마지막 시도 (예전엔 무조건 마지막 시도)
        att = []
        for aid in (r.get('aids') or []):
            h = by_aid.get(aid, {})
            ts = h.get('t_start')
            att.append({'aid': aid, 't_start': ts, 't_release': h.get('t_release'), 'stage': h.get('stage'),
                        'in_time': ts is None or (isinstance(ts, (int, float)) and ts <= lim), 'imgs': pics(aid)})
        r['attempts'] = att
        pick = [x for x in att if x['in_time']] or att
        r['sel'] = pick[-1]['aid'] if pick else None
        r['imgs'] = pick[-1]['imgs'] if pick else pics(None)
    runs = []
    if os.path.exists(P('mock_results.jsonl')):
        for line in open(P('mock_results.jsonl'), encoding='utf-8'):
            try:
                h = json.loads(line)
                runs.append({'id': h.get('id'), 'when': h.get('when'), 'ab': h.get('ab'), 'correct': h.get('correct'), 'max': h.get('max')})
            except Exception:
                pass
    return jsonify({'ok': True, 'id': rid, 'result': res, 'runs': runs[-15:][::-1]})


@app.get('/mock_runs/<rid>/<f>')
def mock_run_file(rid, f):
    return send_from_directory(P('mock_runs', os.path.basename(rid)), os.path.basename(f))


@app.post('/api/mock/judge')
def api_mock_judge():
    """사람 판정: result = zone(+zone=paper|vinyl|plastic) / dropped / empty / clear(판정 지우기) → 그 판 다시 채점"""
    b = body()
    rid = b.get('id') or MOCK.get('last_run')
    rp = P('mock_runs', os.path.basename(rid or ''), 'run.json')
    run = load_json(rp, None)
    if not run:
        return jsonify({'ok': False, 'msg': '저장된 판이 없어요'})
    res_ = b.get('result')
    if res_ not in ('zone', 'dropped', 'empty', 'clear') or (res_ == 'zone' and b.get('zone') not in ('paper', 'vinyl', 'plastic')):
        return jsonify({'ok': False, 'msg': 'result: zone(+zone) / dropped / empty / clear'})
    for it in run['layout']:
        if it['i'] == int(b.get('i', -1)):
            if res_ == 'clear':
                it.pop('judge', None)
            else:
                it['judge'] = {'result': res_, 'zone': b.get('zone'), 'when': datetime.now().strftime('%H:%M:%S')}
            save_json(rp, run)
            r = mock_rescore(rid)
            return jsonify({'ok': True, 'msg': f"판정 저장 → 확인 정답 {r['correct']}/{r['max']} · 미확인 {r['unconfirmed']} · 완주 {r['complete']}"})
    return jsonify({'ok': False, 'msg': '그 번호의 물체가 없어요'})


@app.post('/api/mock/repeat')
def api_mock_repeat():
    if auto.running and auto.mock:
        return jsonify({'ok': False, 'msg': '모의 시험 중이에요'})
    """같은 배치 다시: 위치·정답은 그대로, 결과 표시만 지움 → 물체를 다시 분홍 원에 놓고 시작 (A/B 를 같은 배치로 비교)"""
    if not MOCK['layout']:
        return jsonify({'ok': False, 'msg': '다시 할 배치가 없어요'})
    for it in MOCK['layout']:
        for k in ('seen', 'seen_cat', 'seen_name', 'placed'):
            it.pop(k, None)
    MOCK['show'] = True
    nxt = MOCK['ab']['next'] if MOCK['ab'].get('on') else None
    return jsonify({'ok': True, 'msg': f"같은 배치 다시 (seed {MOCK.get('seed')}) — 물체를 분홍 원에 다시 놓으세요"
                    + (f' · 다음 판 = 설정 {nxt}' if nxt else '')})


@app.post('/api/mock/ab')
def api_mock_ab():
    """A/B 설정: 각 판 시작 때 그 설정을 잠깐 적용하고 끝나면 원래대로. 예) A = {"act": {"enabled_classes": []}} (전부 규칙),
    B = {"act": {"enabled_classes": ["yakult"]}} (검증된 한 물체만 ACT)"""
    b = body()
    ab = MOCK['ab']
    for lab in ('A', 'B'):
        if lab in b:
            if not isinstance(b[lab], dict):
                return jsonify({'ok': False, 'msg': f'{lab} 는 설정 JSON 객체여야 해요'})
            ab[lab] = b[lab]
    for lab in ('A', 'B'):
        if b.get(f'name_{lab}'):
            ab['names'][lab] = str(b[f'name_{lab}'])[:30]
    if 'on' in b:
        ab['on'] = bool(b['on'])
    if b.get('next') in ('A', 'B'):
        ab['next'] = b['next']
    save_json(P('mock_ab.json'), {k: v for k, v in ab.items()})
    return jsonify({'ok': True, 'msg': f"A/B {'켬' if ab['on'] else '끔'} · 다음 판 = {ab['next']} ({ab['names'][ab['next']]})"})


@app.post('/api/mock/truth')
def api_mock_truth():
    if auto.running and auto.mock:
        return jsonify({'ok': False, 'msg': '모의 시험 중에는 정답을 바꿀 수 없어요'})
    b = body()
    cat = b.get('category')
    if cat not in ('paper', 'vinyl', 'plastic'):
        return jsonify({'ok': False, 'msg': '재질은 paper / vinyl / plastic'})
    for it in MOCK['layout']:
        if it['i'] == int(b.get('i', -1)):
            it['truth'] = cat
            if b.get('remember') and it['name'] not in cfg['classes']:      # 연습 물체 목록에도 저장
                reg = mock_registry()
                reg.setdefault(it['name'], {'set': MOCK.get('set') if MOCK.get('set') in ('tune', 'final') else 'tune'})
                reg[it['name']]['category'] = cat
                save_json(P('mock_objects.json'), reg)
            return jsonify({'ok': True, 'msg': f"{it['i']}:{it['name']} 정답 = {CAT_KO[cat]}"})
    return jsonify({'ok': False, 'msg': '그 번호의 물체가 없어요'})


@app.get('/api/mock/registry')
def api_mock_registry_get():
    return jsonify(mock_registry())


@app.post('/api/mock/registry')
def api_mock_registry():
    reg = body().get('registry')
    if not isinstance(reg, dict):
        return jsonify({'ok': False, 'msg': '형식: {"종이컵": {"category": "paper", "set": "tune"}, ...}'})
    bad = [k for k, v in reg.items() if not isinstance(v, dict) or v.get('category') not in ('paper', 'vinyl', 'plastic')
           or v.get('set', 'tune') not in ('tune', 'final')]
    if bad:
        return jsonify({'ok': False, 'msg': f"category 는 paper/vinyl/plastic, set 은 tune/final: {', '.join(bad)}"})
    save_json(P('mock_objects.json'), reg)
    nt = sum(v.get('set', 'tune') == 'tune' for v in reg.values())
    return jsonify({'ok': True, 'msg': f'연습 물체 목록 저장: 튜닝용 {nt}개 · 최종 평가용 {len(reg) - nt}개'})


@app.post('/api/mock/show')
def api_mock_show():
    MOCK['show'] = bool(body().get('show', not MOCK['show']))
    return jsonify({'ok': True, 'msg': '배치 표시 ' + ('켬' if MOCK['show'] else '끔')})


@app.get('/api/mock')
def api_mock():
    hist = []
    if os.path.exists(P('mock_results.jsonl')):
        for line in open(P('mock_results.jsonl'), encoding='utf-8'):
            try:
                hist.append(json.loads(line))
            except Exception:
                pass
    k = sum(h.get('correct', 0) for h in hist)
    n = sum(h.get('max', 0) for h in hist)
    lo, hi = core.wilson(k, n)
    groups = {}
    for h in hist:                      # 설정별 (ensemble 켬/끔 · 예비 인식기) 비교
        g = f"ensemble {'켬' if (h.get('act') or {}).get('ensemble', True) else '끔'}" + (' · 예비인식' if h.get('open_vocab') else '')
        gg = groups.setdefault(g, {'k': 0, 'n': 0, 'runs': 0})
        gg['k'] += h.get('correct', 0)
        gg['n'] += h.get('max', 0)
        gg['runs'] += 1
    for g in groups.values():
        g['rate'] = round(100 * g['k'] / g['n'], 1) if g['n'] else None
        g['ci'] = core.wilson(g['k'], g['n'])
    gl = list(groups.values())
    overlap = None
    if len(gl) >= 2 and all(g['ci'][0] is not None for g in gl):
        a_, b_ = sorted(gl, key=lambda g: -g['rate'])[:2]
        overlap = a_['ci'][0] <= b_['ci'][1]      # 구간이 겹치면 '아직 차이 단정 못 함'
    pt = {}
    for h in hist:
        for kk, v in (h.get('phase_times') or {}).items():
            pt[kk] = pt.get(kk, 0) + v['sec']
    nrun = sum(1 for h in hist if h.get('phase_times')) or 1
    return jsonify({'layout': MOCK['layout'], 'show': MOCK['show'], 'last': MOCK['last'], 'history': hist[-20:],
                    'overall': {'k': k, 'n': n, 'rate': round(100 * k / n, 1) if n else None, 'ci': [lo, hi]},
                    'ab': {k_: v for k_, v in MOCK['ab'].items()}, 'ab_summary': ab_summary(hist), 'seed': MOCK.get('seed'),
                    'groups': groups, 'groups_overlap': overlap,
                    'phase_avg': {kk: round(v / nrun, 1) for kk, v in sorted(pt.items(), key=lambda kv: -kv[1])},
                    'running': auto.running and auto.mock,
                    'left': round(auto.limit() - (time.time() - auto.t_start)) if auto.running and auto.mock else None})


# ---- 색종이 중심 실측 비교 (카메라 좌표 오차를 팔 IK 오차와 분리)
@app.get('/api/zone_check')
def api_zone_check_get():
    return jsonify({'zones': {k: {'x': v['x'], 'y': v['y'], 'age_s': round(time.time() - v.get('ts', 0))} for k, v in ZONES.items()},
                    'last': load_json(P('zone_check.json'), None)})


@app.post('/api/zone_check')
def api_zone_check():
    """자로 잰 색종이 중심 (x 앞, y 왼쪽, 로봇 베이스 축 기준 cm) vs 대시보드가 계산한 중심.
    색종이는 높이가 0이라 이 차이 = 순수 카메라 좌표 오차. 팔 IK 오차는 이 값을 뺀 나머지"""
    meas = body().get('measured') or {}
    rows, errs = [], []
    for cat, m in meas.items():
        z = ZONES.get(cat)
        try:
            mx, my = float(m[0]), float(m[1])
        except Exception:
            continue
        if not z:
            rows.append({'cat': cat, 'measured': [mx, my], 'msg': '대시보드가 이 구역을 아직 못 봤어요'})
            continue
        ex, ey = round(z['x'] - mx, 2), round(z['y'] - my, 2)
        e = round(math.hypot(ex, ey), 2)
        errs.append((ex, ey, e))
        rows.append({'cat': cat, 'measured': [mx, my], 'dash': [z['x'], z['y']], 'ex': ex, 'ey': ey, 'err': e})
    res = {'rows': rows, 'when': datetime.now().strftime('%m-%d %H:%M')}
    if errs:
        res['mean_err'] = round(float(np.mean([e[2] for e in errs])), 2)
        res['bias'] = [round(float(np.mean([e[0] for e in errs])), 2), round(float(np.mean([e[1] for e in errs])), 2)]
    save_json(P('zone_check.json'), res)
    msg = (f"카메라 좌표 오차: 평균 {res['mean_err']}cm, 한쪽으로 치우침 (x {res['bias'][0]:+}, y {res['bias'][1]:+})"
           + (' → 1cm 넘으면 캘리브레이션 2단계(기준점) 다시' if res['mean_err'] > 1 else ' ✅')) if errs else '비교할 구역이 없어요'
    return jsonify({'ok': bool(errs), 'msg': msg, **res})


# ---- ④ 전원·떨림
JITTER = {}


@app.post('/api/arm/jitter')
@arm_op('떨림 시험')
def api_arm_jitter():
    """지금 자세로 가만히 두고 5초 동안 관절값을 읽어 흔들림(최대-최소) 측정. 전원이 약하면 크게 흔들려요"""
    if not arm.enabled or not arm.torque:
        return jsonify({'ok': False, 'msg': '모터 활성(토크 켬) 상태에서 해 주세요'})
    if auto.running or autocal.running:
        return jsonify({'ok': False, 'msg': '실행 중에는 못 해요'})
    sec = float(body().get('sec', 5))
    vals = {i: [] for i in range(1, 6)}
    arm.fast_read += 1
    try:
        t0 = time.time()
        while time.time() - t0 < sec:
            for i in range(1, 6):
                v = arm.read(i)
                if v is not None:
                    vals[i].append(v)
            time.sleep(0.05)
    finally:
        arm.fast_read -= 1
    ptp = {i: (round(float(np.ptp(v)), 1) if len(v) > 2 else None) for i, v in vals.items()}
    fails = sum(1 for i in vals if len(vals[i]) < 3)
    worst = max([v for v in ptp.values() if v is not None] or [0])
    warn = cfg.get('jitter_warn_deg', 2.0)
    if fails:
        # 측정값이 없는 관절이 있으면 '0°·통과'가 아니라 실패 (예전엔 서보를 하나도 못 읽어도 통과)
        bad = [i for i in vals if len(vals[i]) < 3]
        JITTER.update(ptp=ptp, worst=None, ok=False, when=datetime.now().strftime('%H:%M:%S'), sim=arm.sim,
                      unread=bad)
        msg = f"❌ 떨림 시험 실패: 관절 {', '.join(map(str, bad))} 값을 읽지 못함 (5초 동안 3번 미만) → 서보 케이블·I2C 확인"
        state_msg(msg)
        return jsonify({'ok': False, 'msg': msg, **JITTER})
    JITTER.update(ptp=ptp, worst=worst, ok=worst <= warn, when=datetime.now().strftime('%H:%M:%S'), sim=arm.sim, unread=[])
    msg = (f"떨림 시험: 가장 큰 흔들림 {worst}° (관절별 " + ', '.join(f'{i}:{v}' for i, v in ptp.items()) + ")"
           + (' ✅' if worst <= warn else f' ⚠ {warn}° 초과 → 12V 5A 어댑터·전원 케이블·접촉 확인, 다른 기기와 전원 나눠 쓰지 않기'))
    if arm.sim:
        msg += ' (시뮬)'
    state_msg(msg)
    return jsonify({'ok': True, 'msg': msg, **JITTER})


@app.post('/api/beep')
def api_beep():
    beep(body().get('kind', 'test'))
    return jsonify({'ok': True, 'msg': '부저 시험' + (' (시뮬: 소리 없음)' if arm.sim else '')})


@app.post('/api/cam/freeze')
def api_cam_freeze():
    """[카메라 멈춤 시험] 케이블을 뽑지 않고 '새 화면이 안 찍히는' 상황을 흉내 냄 (마지막 화면·시각은 그대로 남음)
    mode: 'now' = 지금부터 sec 초 / 'next' = 다음 집기 확인(원래 자리·손목)이 시작될 때 sec 초 / 'off' = 해제
    모의 시험 중에는 거절 (점수가 시험용 흉내로 섞이지 않게). 최대 10초, 시간이 지나면 저절로 풀림"""
    b = body()
    cam = b.get('cam', cfg['detect_camera'])
    if cam not in cams:
        return jsonify({'ok': False, 'msg': '모르는 카메라'})
    mode = b.get('mode', 'next')
    c_ = cams[cam]
    if mode == 'off':
        c_.freeze_until, c_.freeze_next = 0, 0
        return jsonify({'ok': True, 'msg': f'{cam} 카메라 멈춤 해제'})
    if auto.running and auto.mock:
        return jsonify({'ok': False, 'msg': '모의 시험 중에는 멈춤 시험을 켤 수 없어요 (점수에 섞임)'}), 409
    sec = max(0.5, min(10.0, float(b.get('sec', 4))))
    if mode == 'now':
        c_.freeze_until = time.time() + sec
        msg = f'{cam} 카메라 {sec:.0f}초 동안 새 화면 멈춤 (마지막 화면은 남음)'
    else:
        c_.freeze_next = sec
        msg = f'{cam} 카메라: 다음 집기 확인이 시작될 때 {sec:.0f}초 멈춤 예약 → 빈손으로 [한 개 집기] 를 해 보세요. 로그에 "확인 불가/새로 안 찍힘" 이 나와야 정상'
    state_msg(msg)
    return jsonify({'ok': True, 'msg': msg})


@app.post('/api/table_ref')
def api_table_ref():
    """빈 테이블 기준 사진: 물체를 모두 치우고(색종이는 그대로) 관측 자세에서 저장 → '남은 물체 없음' 때 비교"""
    with START_LOCK:
        r = busy_reason()
        if r:
            return jsonify({'ok': False, 'busy': True, 'msg': f'{r} — 끝난 뒤 저장해 주세요'}), 409
    cam = cfg['detect_camera']
    f = cams[cam].get()
    if f is None or cams[cam].is_fallback():
        return jsonify({'ok': False, 'msg': '위 카메라 화면이 없어요'})
    if not save_image(P('table_empty_ref.png'), cv2.cvtColor(calib[cam].undistort(f), cv2.COLOR_BGR2GRAY)):
        return jsonify({'ok': False, 'msg': '❌ 빈 테이블 사진 저장 실패'})
    return jsonify({'ok': True, 'msg': '빈 테이블 기준 사진 저장 (물체를 치운 상태여야 해요) — 후보가 없을 때 이것과 비교해요'})


@app.get('/api/table_changes')
def api_table_changes():
    with vision.lock:
        objs = list(vision.objects)
    return jsonify(table_changes(objs))


# ---- ② 집기 확인 / ③ 투표
@app.post('/api/verify/ref')
def api_verify_ref():
    """빈 그리퍼 기준 사진: 그리퍼를 닫고(아무것도 안 쥔 채) 손목 카메라 화면 저장"""
    b = body()
    if b.get('close'):
        return _verify_ref_close()
    with START_LOCK:
        r = busy_reason()                 # 닫지 않아도 자동 분류 중이면 그 화면(물체 쥔 손)이 기준이 되면 안 됨
        if r:
            return jsonify({'ok': False, 'busy': True, 'msg': f'{r} — 끝난 뒤 저장해 주세요'}), 409
    return _verify_ref_save()


@arm_op('빈 그리퍼 기준 저장(그리퍼 닫기)')
def _verify_ref_close():
    closed = max(cfg['classes'].values(), key=lambda c: c.get('grip_close', 0)).get('grip_close', 150)
    arm.write(6, closed, 500)
    time.sleep(1.0)
    return _verify_ref_save()


def _verify_ref_save():
    f = cams['wrist'].get()
    if f is None or cams['wrist'].is_fallback():
        return jsonify({'ok': False, 'msg': '손목 카메라 화면이 없어요'})
    if not save_image(P('wrist_empty_ref.png'), f):
        return jsonify({'ok': False, 'msg': '❌ 기준 사진 저장 실패 (디스크 공간·폴더 권한 확인) — 이전 기준 사진은 그대로예요'})
    return jsonify({'ok': True, 'msg': '빈 그리퍼 기준 사진 저장 — 이제 물체를 쥐고 [지금 확인] 으로 점수 차이를 보세요'})


@app.post('/api/verify/check')
def api_verify_check():
    r = auto.wrist_check()
    KO = {'holding': '쥐고 있음', 'empty': '비어 있음', 'unsure': '애매', 'unknown': '모름'}
    msg = f"손목 확인: {KO.get(r['verdict'], r['verdict'])}" + (f" (차이 점수 {r['score']}, 기준 {cfg['grasp_verify'].get('diff_thr')})" if r.get('score') is not None else '') \
        + (f" · 인식 {r['det']['name']} {r['det']['conf']}" if r.get('det') else '') + (f" · {r['why']}" if r.get('why') else '')
    return jsonify({'ok': True, 'msg': msg, **r})


@app.get('/download/wrist_roi.jpg')
def dl_wrist_roi():
    """손목 화면 + 확인 영역(roi) 표시"""
    f = cams['wrist'].get()
    if f is None:
        return 'no frame', 404
    f = f.copy()
    h, w = f.shape[:2]
    x1, y1, x2, y2 = [int(round(v * s)) for v, s in zip(cfg['grasp_verify'].get('roi', [0.3, 0.45, 0.7, 1.0]), (w, h, w, h))]
    cv2.rectangle(f, (x1, y1), (x2 - 1, y2 - 1), (0, 255, 255), 2)
    ok, buf = cv2.imencode('.jpg', f)
    return Response(buf.tobytes(), mimetype='image/jpeg')


@app.get('/api/verify/stats')
def api_verify_stats():
    rows = []
    if os.path.exists(P('grasp_verify.jsonl')):
        for line in open(P('grasp_verify.jsonl'), encoding='utf-8'):
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    # 기준 점수 추천은 '사람이 확인한' 표본만 (자동 판정으로 붙인 라벨은 판정 자체를 따라가서 순환) — 옛 기록은 자동으로 봄
    human = [r for r in rows if r.get('by') == 'human']
    hold = [r['score'] for r in human if r['label'] == 'holding']
    empt = [r['score'] for r in human if r['label'] == 'empty']
    a_hold = [r['score'] for r in rows if r.get('by') != 'human' and r['label'] == 'holding']
    a_empt = [r['score'] for r in rows if r.get('by') != 'human' and r['label'] == 'empty']
    sug, why, errs = None, None, None
    if len(hold) >= 3 and len(empt) >= 3:
        if float(np.median(empt)) >= float(np.median(hold)):
            # 방향이 반대 (빈손 점수가 더 큼) → 기준 사진·확인 영역이 잘못됨. 숫자를 추천하면 판정이 뒤집힘
            why = (f'빈손 점수(중앙 {np.median(empt):.1f})가 쥔 점수(중앙 {np.median(hold):.1f})보다 커요 → 판별 방향이 반대. '
                   '그리퍼를 비우고 [빈 그리퍼 기준 저장]을 다시, 확인 영역(roi)을 손가락 사이로 다시 잡으세요')
        else:
            lo, hi = float(np.percentile(empt, 90)), float(np.percentile(hold, 10))
            thr = round((lo + hi) / 2, 1)
            errs = sum(1 for s in empt if s >= thr) + sum(1 for s in hold if s < thr)
            if lo >= hi:
                why = f'빈손·쥔 점수가 겹쳐요 (이 기준이면 {errs}건 오판) → 기준 사진·roi 재설정 후 다시 모으기'
            else:
                sug = thr
    # 서보만 썼다면 실패로 버렸을 성공 (말랑한 물체) 수
    saved = sum(1 for r in rows if r['label'] == 'holding' and r.get('lag_ok') is False)
    st = lambda v: {'n': len(v), 'mean': round(float(np.mean(v)), 1) if v else None,
                    'min': round(float(np.min(v)), 1) if v else None, 'max': round(float(np.max(v)), 1) if v else None}
    return jsonify({'n': len(rows), 'holding': st(hold), 'empty': st(empt), 'auto': {'holding': st(a_hold), 'empty': st(a_empt)},
                    'suggest_thr': sug, 'no_suggest_why': why, 'errors_at_thr': errs,
                    'thr': cfg['grasp_verify'].get('diff_thr'), 'saved_by_camera': saved,
                    'ref': os.path.exists(P('wrist_empty_ref.png')), 'recent': rows[-15:]})


@app.post('/api/verify/label')
def api_verify_label():
    """사람 확인 표본: 지금 그리퍼가 '빈손'인지 '쥐고 있음'인지 사람이 보고 누름 → 손목 점수와 함께 기록 (기준 점수 추천에 씀)"""
    lab = body().get('label')
    if lab not in ('empty', 'holding'):
        return jsonify({'ok': False, 'msg': 'label: empty / holding'})
    r = auto.wrist_check()
    if r.get('score') is None:
        return jsonify({'ok': False, 'msg': f"손목 점수를 못 구했어요 ({r.get('why') or r.get('verdict')})"})
    with open(P('grasp_verify.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps({'t': time.time(), 'obj': body().get('obj'), 'score': r['score'], 'det': bool(r.get('det')),
                            'lag_ok': None, 'label': lab, 'by': 'human'}, ensure_ascii=False) + '\n')
    return jsonify({'ok': True, 'msg': f"사람 확인 표본 저장: {'빈손' if lab == 'empty' else '쥐고 있음'} · 점수 {r['score']}"})


@app.post('/api/vote/test')
def api_vote_test():
    raw, _ = vision.analyze()
    voted, _ = vision.analyze_voted()
    rn = [o['name'] for o in raw if 'x' in o and not o.get('is_zone')]
    vn = [f"{o['name']}({o.get('votes')})" for o in voted if 'x' in o and not o.get('is_zone')]
    vi = vision.vote_info
    return jsonify({'ok': True, 'msg': f"한 장: {len(rn)}개 / 투표 후: {len(vn)}개 (걸러낸 것 {vi.get('dropped', 0)}개) — " + ', '.join(vn),
                    'raw': rn, 'voted': vn})


@app.post('/api/auto/skip')
def api_auto_skip():
    msg = auto.skip()
    state_msg(msg)
    return jsonify({'ok': True, 'msg': msg})


@app.post('/api/calib/board_compute')
def api_board_compute():
    b = body()
    cam = b.get('cam', 'top')
    try:
        r = calib[cam].compute_intrinsics(b.get('model', 'fisheye'))
        return jsonify({'ok': True, 'msg': f"왜곡 보정 완료 ({r['model']}, 재투영 오차 {r['rms']:.2f}px). 기준점을 다시 찍어주세요.", **r})
    except Exception as e:
        return jsonify({'ok': False, 'msg': str(e)})


@app.post('/api/calib/board_reset')
def api_board_reset():
    cam = body().get('cam', 'top')
    calib[cam].board_frames = []
    return jsonify({'ok': True})


@app.post('/api/calib/clear_intrinsics')
def api_clear_intr():
    cam = body().get('cam', 'top')
    c = calib[cam]
    c.K = c.D = None
    c._maps = None
    c.H, c.points = None, []
    c.save()
    return jsonify({'ok': True})


@app.post('/api/calib/point')
def api_point():
    b = body()
    cam = b.get('cam', 'top')
    calib[cam].add_point(b['u'], b['v'], b['x'], b['y'])
    return jsonify({'ok': True, 'points': calib[cam].points})


@app.post('/api/calib/point_delete')
def api_point_delete():
    b = body()
    cam = b.get('cam', 'top')
    i = int(b.get('index', -1))
    if 0 <= i < len(calib[cam].points):
        calib[cam].points.pop(i)
        calib[cam].save()
    return jsonify({'ok': True, 'points': calib[cam].points})


@app.post('/api/calib/compute_h')
def api_compute_h():
    cam = body().get('cam', 'top')
    try:
        e = calib[cam].compute_h()
        saved = save_ref_image(cam)
        return jsonify({'ok': True, 'msg': f"좌표 변환 완료: 평균 오차 {e['mean_cm']:.2f}cm, 최대 {e['max_cm']:.2f}cm"
                        + (' · 카메라 밀림 검사용 기준 사진 저장' if saved else ''), **e})
    except Exception as ex:
        return jsonify({'ok': False, 'msg': str(ex)})


@app.get('/api/calib/px2table')
def api_px2table():
    cam = request.args.get('cam', 'top')
    xy = calib[cam].px_to_table(float(request.args['u']), float(request.args['v']))
    return jsonify({'ok': xy is not None, 'xy': xy})


# ---- 역기구학
@app.post('/api/ik')
def api_ik():
    b = body()
    x, y, z = float(b['x']), float(b['y']), float(b['z'])
    if b.get('correct') and cfg.get('ik_correction'):
        x, y, _, _ = core.ikcorr_apply(x, y)
    pitch = b.get('pitch')
    if pitch in (None, '', 'auto'):
        servos, pitch = core.ik_auto(x, y, z, cfg['kin'], cfg['limits'])
    else:
        servos = core.ik(x, y, z, cfg['kin'], float(pitch), cfg['limits'])
    if servos is None:
        return jsonify({'ok': False, 'msg': '도달할 수 없는 위치예요 (링크 길이·관절 범위 확인)'})
    chk = core.fk(servos, cfg['kin'])
    res = {'ok': True, 'servos': [round(s, 1) for s in servos], 'pitch': pitch,
           'fk_check': [round(v, 2) for v in chk]}
    if b.get('move'):
        g = guard()
        if g:
            return g
        arm.write6(servos + [float(b.get('wrist', arm.cmd[4])), arm.cmd[5]], int(b.get('ms', 1500)))
        res['msg'] = '이동 명령 보냄'
    return jsonify(res)


@app.get('/api/kin/urdf')
def api_urdf():
    """Pi 안의 Yahboom URDF 에서 관절 위치(origin xyz)를 읽어 링크 길이 추정에 사용"""
    import xml.etree.ElementTree as ET
    files = []
    for pat in ['~/colcon_ws/src/**/*.urdf', '~/colcon_ws/src/**/*.urdf.xacro', '~/colcon_ws/src/**/*.xacro',
                '~/dofbot_ws/src/**/*.urdf', '~/Dofbot/**/*.urdf']:
        files += glob.glob(os.path.expanduser(pat), recursive=True)
    files = [f for f in dict.fromkeys(files) if 'dofbot' in f.lower() or 'arm' in f.lower()][:5]
    out = []
    for f in files:
        try:
            root = ET.parse(f).getroot()
            joints = []
            for j in root.iter('joint'):
                o = j.find('origin')
                xyz = [float(v) * 100 for v in o.get('xyz', '0 0 0').split()] if o is not None else [0, 0, 0]
                joints.append({'name': j.get('name'), 'type': j.get('type'),
                               'parent': j.find('parent').get('link') if j.find('parent') is not None else '',
                               'child': j.find('child').get('link') if j.find('child') is not None else '',
                               'xyz_cm': [round(v, 2) for v in xyz],
                               'len_cm': round(math.sqrt(sum(v * v for v in xyz)), 2)})
            out.append({'file': f, 'joints': joints})
        except Exception as e:
            out.append({'file': f, 'error': str(e)})
    return jsonify({'ok': bool(out), 'files': out,
                    'msg': '' if out else 'URDF 파일을 찾지 못했어요 (~/colcon_ws/src 확인). 자로 직접 재주세요.'})


ZPROBE = {}
ZC_SUGGEST = [(10, 12), (10, -12), (14, 0), (14, 16), (14, -16), (18, 8), (18, -8), (20, 18), (20, -18), (23, 0), (23, 12), (23, -12)]


def zc_name():
    return ((cfg.get('zcorr_table') or {}).get('classes') or ['yakult'])[0]


@app.get('/api/zcorr')
def api_zcorr():
    zt = cfg.get('zcorr_table') or {}
    return jsonify({'enabled': zt.get('enabled', True), 'name': zc_name(), 'points': zt.get('points') or [],
                    'suggest': ZC_SUGGEST, 'probe': ZPROBE or None})


@app.post('/api/zcorr/probe')
@arm_op('높이 보정: 집는 높이로 내려가기')
def api_zcorr_probe():
    """선 야쿠르트를 실제로 집을 때와 같은 높이·기울기로 그 자리에 내려가 멈춤 (닫지 않음) → 자로 손끝 높이를 재서 저장"""
    g = guard()
    if g:
        return g
    b = body()
    try:
        x, y = float(b['x']), float(b['y'])
    except Exception:
        return jsonify({'ok': False, 'msg': 'x, y 를 숫자로 넣어 주세요'})
    mode = 'general' if str(b.get('mode', 'yakult')) == 'general' else 'yakult'
    nm = zc_name()
    cc = dict(class_cfg(nm))
    if mode == 'general':
        gz = float((cfg.get('zcorr_table') or {}).get('general_z', 2.0))
        cc['height'] = 3.0
        pitch = None
    else:
        gz = float(cc['grasp_z'])
        gf = grasp_floor(nm)
        if gf is not None:
            gz = max(gz, gf)
        o_ = {'name': nm, 'category': category_of(nm), 'x': x, 'y': y}
        pitch = stand_pick_pitch(o_, x, y, gz)
    auto.dry_run = False
    auto.stop_evt.clear()
    auto.abort_evt.clear()
    z_app = float(cc['height']) + float(cfg['approach_height'])
    cx, cy = (core.ikcorr_apply(x, y)[:2] if cfg.get('ik_correction') else (x, y))
    za = core.reach_z(cx, cy, z_app, gz, cfg['kin'], cfg['limits']) or z_app
    ok, _ = auto.go_xyz(x, y, za, wrist_neutral(), cfg['gripper_open'], 1200, pitch=pitch)
    if not ok:
        return jsonify({'ok': False, 'msg': '그 자리 위로 이동 실패 (도달 불가 또는 모터 정지)'})
    r = auto.line(x, y, za, gz, wrist_neutral(), cfg['gripper_open'], 1500, steps=5, pitch=pitch, collide=False)
    ZPROBE.clear()
    ZPROBE.update(x=x, y=y, target=round(gz, 2), pitch=pitch, za=round(za, 1), t=time.time(), mode=mode)
    return jsonify({'ok': r is True, 'msg': f"({x:g}, {y:g}) 에 내려옴 — 손끝 목표 {gz:.1f}cm (기울기 {pitch if pitch is not None else '자동'}°). "
                                          f"테이블에서 손끝(가장 낮은 곳)까지 자로 재서 넣고 [저장]"})


@app.post('/api/zcorr/up')
@arm_op('높이 보정: 올리기')
def api_zcorr_up():
    g = guard()
    if g:
        return g
    if not ZPROBE:
        return jsonify({'ok': False, 'msg': '내려간 자리가 없어요'})
    auto.line(ZPROBE['x'], ZPROBE['y'], ZPROBE['target'], ZPROBE['za'], wrist_neutral(), cfg['gripper_open'], 900, steps=3,
              pitch=ZPROBE.get('pitch'), collide=False)
    return jsonify({'ok': True, 'msg': '올림'})


@app.post('/api/zcorr/add')
def api_zcorr_add():
    b = body()
    if not ZPROBE:
        return jsonify({'ok': False, 'msg': '먼저 [이 자리로 내려가기] 를 누르세요'})
    try:
        m = float(b['measured'])
    except Exception:
        return jsonify({'ok': False, 'msg': '잰 높이(cm)를 숫자로 넣어 주세요'})
    if not (0 <= m <= 15):
        return jsonify({'ok': False, 'msg': '0~15cm 사이로 넣어 주세요'})
    dz = round(m - float(ZPROBE['target']), 2)
    with core.json_lock(cfg.path):
        zt = cfg.data.setdefault('zcorr_table', {'enabled': True, 'classes': ['yakult'], 'points': []})
        md_ = ZPROBE.get('mode', 'yakult')
        pts = [p for p in (zt.get('points') or []) if p.get('mode', 'yakult') != md_
               or math.hypot(float(p['x']) - ZPROBE['x'], float(p['y']) - ZPROBE['y']) > 1.0]
        pts.append({'x': ZPROBE['x'], 'y': ZPROBE['y'], 'target': ZPROBE['target'], 'measured': round(m, 2), 'dz': dz, 'mode': md_,
                    'pitch': ZPROBE.get('pitch'), 'when': datetime.now().strftime('%m-%d %H:%M')})
        zt['points'] = pts
        cfg.save()
    return jsonify({'ok': True, 'msg': f"저장: ({ZPROBE['x']:g}, {ZPROBE['y']:g}) 실제 {m:.1f}cm / 목표 {ZPROBE['target']}cm → "
                                       + (f'{dz:.1f}cm 높게 잡힘 → 그만큼 낮춰 집음' if dz > 0 else f'{-dz:.1f}cm 낮게 잡힘 → 그만큼 올려 집음')})


@app.post('/api/zcorr/del')
def api_zcorr_del():
    i = int(body().get('i', -1))
    with core.json_lock(cfg.path):
        zt = cfg.data.setdefault('zcorr_table', {'enabled': True, 'classes': ['yakult'], 'points': []})
        pts = list(zt.get('points') or [])
        if 0 <= i < len(pts):
            pts.pop(i)
        zt['points'] = pts
        cfg.save()
    return jsonify({'ok': True})


@app.post('/api/zcorr/set')
def api_zcorr_set():
    b = body()
    with core.json_lock(cfg.path):
        zt = cfg.data.setdefault('zcorr_table', {'enabled': True, 'classes': ['yakult'], 'points': []})
        if 'enabled' in b:
            zt['enabled'] = bool(b['enabled'])
        if b.get('clear'):
            zt['points'] = []
        cfg.save()
    return jsonify({'ok': True, 'msg': '높이 보정표 ' + ('비움' if b.get('clear') else ('켜짐' if zt.get('enabled', True) else '꺼짐'))})


@app.post('/api/goto_object')
@arm_op('물체 위로 이동')
def api_goto_object():
    """검출된 물체 바로 위(접근 높이)로 이동 → 손목 미세 보정 → 집기 방향으로 손목 회전.
    자동 분류에서 집기 직전 상태와 같아서 ACT 시연 시작 자세로 써요."""
    g = guard()
    if g:
        return g
    b = body()
    i = int(b.get('index', 0))
    with vision.lock:
        objs = list(vision.objects)
    if i >= len(objs) or 'x' not in objs[i]:
        return jsonify({'ok': False, 'msg': '해당 번호의 물체가 없거나 좌표 보정이 안 됐어요'})
    o = objs[i]
    if o.get('is_zone'):
        return jsonify({'ok': False, 'msg': '색종이 구역은 집는 대상이 아니에요'})
    if time.time() - vision.ts > cfg.get('frame_max_age_s', 3.0):
        return jsonify({'ok': False, 'msg': '인식 결과가 오래됐어요 — 잠시 뒤 다시 누르세요 (팔이 위 카메라를 가리면 인식이 멈춰요)'})
    auto.dry_run = False
    auto.stop_evt.clear()
    auto.abort_evt.clear()
    cc = dict(class_cfg(o['name']))
    if o.get('eff_height') is not None:            # 누운 물체: 실제 집기와 같은 높이 (예전엔 기본 높이로 접근)
        cc['height'] = o['eff_height']
        cc['grasp_z'] = o.get('eff_grasp_z', cc.get('grasp_z'))
    if o.get('lying'):
        cc['round'] = False                        # 누운 병: 실제 집기처럼 손목을 몸통에 수직으로 (둥근 물체 취급 안 함)
    z_app = cc['height'] + cfg['approach_height']
    tx, ty, off = core.grasp_target(cfg, o['name'], o['x'], o['y'], o.get('axis_table'), cc.get('round', True))
    cx, cy = (core.ikcorr_apply(tx, ty)[:2] if cfg.get('ik_correction') else (tx, ty))
    za = core.reach_z(cx, cy, z_app, cc['height'] + 2.0, cfg['kin'], cfg['limits'])
    if za is None or not reach_ok(tx, ty, cc):    # 실제 집기와 같은 도달 검사 (접근 + 집는 높이)
        TEACH.clear()                               # 실패한 위치는 시연 시작 위치로 남기지 않음
        return jsonify({'ok': False, 'msg': f'도달할 수 없는 위치예요 (로봇에서 {math.hypot(tx, ty):.1f}cm)'})
    z_app = za
    act_z = None
    if cfg['act'].get('start_mode', 'fixed') == 'fixed':
        # 시연 시작 자세 = 자동 분류에서 ACT 로 넘어가는 자세 (바닥 기준 고정 높이)
        act_z, why_ = act_start_z(tx, ty, cc)
        if act_z is None:
            TEACH.clear()
            return jsonify({'ok': False, 'msg': why_ + ' — 이 물체·위치는 ACT 시연 대상이 아니에요'})
        z_app = act_z
    ok, pitch = auto.go_xyz(tx, ty, z_app, wrist_neutral(), cfg['gripper_open'], 1500)
    if not ok:
        TEACH.clear()
        return jsonify({'ok': False, 'msg': '이동 실패 — ' + ('도달할 수 없는 위치' if auto.last_go == 'unreachable' else '정지·모터 꺼짐으로 거절')})
    x, y, info = (auto.align(o['name'], tx, ty, z_app) if b.get('align', True)
                  else (tx, ty, {'skipped': True}))
    plan = grasp_plan(o, cc, bool(o.get('lying')))
    sdx, sdy = core.finger_shift(cfg, o['name'], x, y, o.get('axis_table'), cc.get('round', True), bool(o.get('lying')))
    if not (sdx or sdy):
        sdx, sdy = plan_shift(plan, o, x, y, cc)
    x, y = x + sdx, y + sdy                         # 자동 분류와 같은 손가락 위치 (ACT 시연 시작 = 자동 실행 시작)
    gf = grasp_floor(o['name'])
    gz_ = plan.get('grasp_z', cc['grasp_z'])
    wrist, _pg = grasp_wrist(x, y, o, cc, max(gz_, gf) if gf is not None else gz_)     # 자동 집기와 같은 손목 (ACT 시연 시작 = 자동 실행 시작)
    ok2, _ = auto.go_xyz(x, y, z_app, wrist, cfg['gripper_open'], 600)
    pre_ = [float(v) for v in arm.cmd[:4]]
    tsv_, tp_, tt_ = act_tilt_servos(o, x, y, z_app) if ok2 else (None, None, 0)
    fwd_ = None
    if tsv_ is not None:
        try:
            a_, b_ = core.fk(pre_, cfg['kin']), core.fk(tsv_, cfg['kin'])
            fwd_ = (math.hypot(b_[0], b_[1]) - math.hypot(a_[0], a_[1]), b_[2] - a_[2])   # 그리퍼 끝이 앞으로·위로 간 거리
        except Exception:
            pass
        ok2 = backlash_move(tsv_ + [wrist, cfg['gripper_open']], 500, auto.abort_evt)   # 12-11 누운 종이팩: 손목을 먼 쪽으로
    code = auto.arrive_check(arm.cmd) if ok2 else ('aborted' if auto.aborted() else 'blocked')
    if not ok2 or code not in ('ok', 'unknown'):
        TEACH.clear()
        return jsonify({'ok': False, 'msg': f'마지막 손목 이동 실패 ({code}) — 시연 시작 위치로 기록 안 함'})
    # 마지막 이동까지 성공한 뒤에만 시연 시작 위치 확정
    TEACH.update(name=o['name'], x0=o['x'], y0=o['y'], axis=o.get('axis_table'), round=cc.get('round', True),
                 t=time.time(), obj=obj_snapshot(o), eff_height=o.get('eff_height'), lying=bool(o.get('lying')), shift=[sdx, sdy], arrive=code, start_z=round(z_app, 1),
                 start_mode=cfg['act'].get('start_mode', 'fixed'), tilt_deg=tt_,
                 scene=[obj_snapshot(p) for p in objs if p is not o and 'x' in p])
    al = '' if info.get('skipped') else f" · 미세보정 {info['dx']:+.1f},{info['dy']:+.1f}cm (오차 {info['err_px']}px)"
    if tt_:
        al += f" · 누운 종이팩: 4번 서보만 먼 쪽으로 {tt_:.0f}° (그리퍼 기울기 {tp_:.0f}°)" + (
            f" · 그리퍼 끝 앞으로 {fwd_[0]:+.1f}cm, 위로 {fwd_[1]:+.1f}cm" if fwd_ else '')
    if sdx or sdy:
        al += f" · 손가락 위치 이동 {sdx:+.1f},{sdy:+.1f}cm"
    if plan['id'] != 'base':
        al += {'wall': f" · 넓은 원형(폭 {plan.get('est_w')}cm) → 벽 잡기", 'tall': f" · 키 큰 물체 → 위쪽 잡기(높이 {plan.get('grasp_z')}cm)",
               'wide': f" · 넓은 물체(폭 {plan.get('est_w')}cm) → 최대로 열기",
               'tilt': f" · 비스듬히 잡기({plan.get('pitch')}°, 높이 {plan.get('grasp_z')}cm)",
               'box': f" · 누운 상자({(plan.get('box_check') or {}).get('face')}) 기울기 {plan.get('pitch')}° · 손가락 선 {(plan.get('box_check') or {}).get('tilt')}° · 한쪽 여유 {(plan.get('box_check') or {}).get('margin_cm')}cm"
               + {'low': ' · 바닥 잡기', 'flat': ' · 똑바로', 'pinch': ' · 꼬집기'}.get((plan.get('box_check') or {}).get('mode'), '')
               + f" · 가까운 손끝 {(plan.get('box_check') or {}).get('near_z')}cm"}.get('box' if str(plan['id']).startswith('box') else plan['id'], '')
    return jsonify({'ok': True, 'msg': f"{o['name']} 위로 이동 ({x:.1f}, {y:.1f}) 높이 {z_app:.1f}cm"
                    + (' (ACT 시작 높이·바닥 기준)' if act_z is not None else '') + f" pitch {pitch}{al}"
                    + (f" · 누운 물체 높이 {o['eff_height']}cm" if o.get('lying') and o.get('eff_height') is not None else '')
                    + (' · 도착 각도 확인 못 함' if code == 'unknown' else '')})


# ---- 집는 위치 학습
TEACH = {}


@app.get('/api/grasp')
def api_grasp():
    return jsonify({'summary': core.grasp_summary(cfg), 'teach': TEACH, 'cfg': cfg.get('grasp_learn', {}),
                    'classes': list(cfg['classes'].keys())})


@app.post('/api/grasp/teach')
def api_grasp_teach():
    """시연으로 학습: '위로' 로 간 물체를 조이스틱으로 직접 잡은 뒤 → 그때 그리퍼 끝 위치를 성공 위치로 저장"""
    if not TEACH:
        return jsonify({'ok': False, 'msg': '먼저 물체 표에서 [위로] 를 눌러 학습할 물체를 정하세요'})
    ok = bool(body().get('ok', True))
    gx, gy, gz = tip_xyz()
    d = math.hypot(gx - TEACH['x0'], gy - TEACH['y0'])
    if d > cfg['grasp_learn'].get('teach_max_dist_cm', 6.0):
        return jsonify({'ok': False, 'msg': f"그리퍼 끝이 물체에서 {d:.1f}cm 떨어져 있어요 — 물체를 다시 [위로] 하거나 위치를 확인하세요"})
    sdx, sdy = TEACH.get('shift') or core.finger_shift(cfg, TEACH['name'], gx, gy, TEACH['axis'], TEACH['round'], bool(TEACH.get('lying')))
    gx, gy = gx - sdx, gy - sdy                      # 손가락 이동분은 매번 따로 더해지니 학습에서는 빼기
    smp = core.grasp_add(TEACH['name'], TEACH['x0'], TEACH['y0'], gx, gy, TEACH['axis'], TEACH['round'],
                         source='teach', ok=ok)
    msg = f"{TEACH['name']} 집는 위치 {'성공' if ok else '실패'} 학습: 앞뒤 {smp['along']:+.1f}, 좌우 {smp['perp']:+.1f} cm"
    state_msg(msg)
    return jsonify({'ok': True, 'msg': msg})


@app.post('/api/grasp/rule')
def api_grasp_rule():
    b = body()
    cls = b.get('cls')
    if cls not in cfg['classes']:
        return jsonify({'ok': False, 'msg': '모르는 물체'})
    cfg['classes'][cls]['grasp_offset'] = [float(b.get('along', 0)), float(b.get('perp', 0))]
    cfg.save()
    return jsonify({'ok': True, 'msg': f'{cls} 규칙 오프셋 저장'})


@app.post('/api/grasp/delete')
def api_grasp_delete():
    b = body()
    d = core.grasp_data()
    cls = b.get('cls')
    if cls in d:
        if b.get('all'):
            d.pop(cls)
        else:
            i = int(b.get('index', -1))
            if -len(d[cls]) <= i < len(d[cls]):
                d[cls].pop(i)
        save_json(core.GRASP_FILE, d)
    return jsonify({'ok': True, 'msg': f'{cls} 샘플 삭제'})


@app.post('/api/grasp/settings')
def api_grasp_settings():
    cfg.update({'grasp_learn': {k: v for k, v in body().items()
                                if k in ('enabled', 'min_samples', 'learn_from_test', 'learn_from_auto')}})
    return jsonify({'ok': True, 'msg': '집는 위치 학습 설정 저장'})


@app.get('/api/joints')
def api_joints():
    """실시간 관절각도 (가벼운 요청, 화면 상단 관절 바)"""
    try:
        tip = core.fk(arm.cmd[:4], cfg['kin'])
    except Exception:
        tip = None
    return jsonify({'cmd': [round(a, 1) for a in arm.cmd], 'actual': arm.actual,
                    'age': round(time.time() - arm.actual_ts, 1) if arm.actual_ts else None,
                    'tip': None if tip is None else [round(v, 1) for v in tip],
                    'enabled': arm.enabled, 'torque': arm.torque, 'auto': auto.running})


@app.post('/api/test_grasp')
def api_test_grasp():
    b = body()
    msg = auto.start_test(int(b.get('index', 0)), b.get('place', 'back'), b.get('x'), b.get('y'), b.get('name'))
    return jsonify({'ok': msg.startswith('집기 시험:'), 'msg': msg})


# ---- 손목 카메라 미세 보정 설정
def _gripper_px_hint():
    """12-11: 지금 팔 관절로 계산한 손끝(그리퍼)의 위 카메라 화면 위치 (px). 그리퍼로 본 검출이 여기서 멀면 그리퍼가 아님"""
    if not cfg.get('gripper_far_check', True) or args.sim:
        return None
    try:
        x, y, z = tip_xyz()
        c_ = calib[cfg['detect_camera']]
        if c_.H is None:
            return None
        cp = c_.camera_pose()
        if cp is not None:
            cx, cy, Hc = cp[0], cp[1], cp[2]
        else:
            cxy = c_.camera_xy((640, 480))
            if cxy is None:
                return None
            cx, cy, Hc = cxy[0], cxy[1], cam_height()
        zz = max(0.0, float(z) + 3.0)              # 손끝보다 조금 위(그리퍼 몸통 가운데) — 높을수록 화면에서 바깥쪽으로 보임
        if Hc - zz < 5:
            return None
        k_ = Hc / (Hc - zz)                        # 원근: 높이 zz 의 점은 책상 위 (카메라 바로 아래에서) k_ 배 먼 점과 같은 화면 위치
        return c_.table_to_px(cx + (x - cx) * k_, cy + (y - cy) * k_)
    except Exception:
        return None


detector.gripper_hint = _gripper_px_hint


def tip_xyz():
    x, y, z, _ = core.fk(arm.cmd[:4], cfg['kin'])
    if cfg.get('ik_correction'):            # 보정된 명령이라면 원래 목표로 되돌려 계산
        _, _, ex, ey = core.ikcorr_apply(x, y)
        x, y = x + ex, y + ey
    return x, y, z


def wrist_detect_near(target):
    f = cams['wrist'].get()
    if f is None:
        return None
    dets = detector.detect(f, cam='wrist')
    if not dets:
        return None
    hit = pick_wrist_target(dets, None, target)
    return hit[1] if hit else None


@app.post('/api/align/calibrate')
@arm_op('손목 보정 측정')
def api_align_calibrate():
    """팔이 물체 위(접근 자세)에 있을 때: 반지름 방향·옆 방향으로 조금씩 움직여 픽셀 이동량(J) 측정"""
    g = guard()
    if g:
        return g
    wa = cfg['wrist_align']
    step = float(wa['calib_step_cm'])
    tgt = wa['target_px']
    auto.dry_run = False
    auto.stop_evt.clear()
    x, y, z = tip_xyz()
    yaw = math.atan2(y, x)
    pts = []
    for dr, dt in [(0, 0), (step, 0), (0, step)]:
        xx = x + dr * math.cos(yaw) - dt * math.sin(yaw)
        yy = y + dr * math.sin(yaw) + dt * math.cos(yaw)
        ok, _ = auto.go_xyz(xx, yy, z, wrist_neutral(), arm.cmd[5], 800)
        if not ok:
            return jsonify({'ok': False, 'msg': '보정 이동 위치에 도달할 수 없어요'})
        time.sleep(0.6)
        p = wrist_detect_near(tgt)
        if p is None:
            auto.go_xyz(x, y, z, wrist_neutral(), arm.cmd[5], 800)
            return jsonify({'ok': False, 'msg': '손목 카메라에서 물체를 못 찾았어요 (물체가 화면 가운데 오게 하고 다시)'})
        pts.append(np.array(p))
    auto.go_xyz(x, y, z, wrist_neutral(), arm.cmd[5], 800)
    J = np.column_stack([(pts[1] - pts[0]) / step, (pts[2] - pts[0]) / step])
    if abs(np.linalg.det(J)) < 1e-3:
        return jsonify({'ok': False, 'msg': f'물체가 거의 안 움직였어요 (J={J.round(2).tolist()}). 보정 간격을 늘려보세요'})
    cfg.update({'wrist_align': {'J': J.round(3).tolist()}})
    return jsonify({'ok': True, 'msg': f'미세 보정 계산 완료: 1cm당 픽셀 이동 J={J.round(1).tolist()}'})


@app.post('/api/align/set_target')
def api_align_target():
    """그리퍼가 물체 정중앙 위에 있을 때 누르기: 그때 손목 화면 속 물체 위치를 목표 픽셀로 저장"""
    p = wrist_detect_near(cfg['wrist_align']['target_px'])
    if p is None:
        return jsonify({'ok': False, 'msg': '손목 카메라에서 물체를 못 찾았어요'})
    cfg.update({'wrist_align': {'target_px': [round(p[0], 1), round(p[1], 1)]}})
    return jsonify({'ok': True, 'msg': f'목표 픽셀 저장: ({p[0]:.0f}, {p[1]:.0f})'})


@app.post('/api/align/test')
@arm_op('손목 보정 시험')
def api_align_test():
    g = guard()
    if g:
        return g
    auto.dry_run = False
    auto.stop_evt.clear()
    x, y, z = tip_xyz()
    f = cams['wrist'].get()
    dets = detector.detect(f, cam='wrist') if f is not None else []
    if not dets:
        return jsonify({'ok': False, 'msg': '손목 카메라에서 물체를 못 찾았어요'})
    name = pick_wrist_target(dets, None, cfg['wrist_align']['target_px'])[0]['name']
    nx, ny, info = auto.align(name, x, y, z)
    if info.get('skipped'):
        return jsonify({'ok': False, 'msg': '미세 보정이 꺼져 있거나 J 계산 전이에요'})
    return jsonify({'ok': True, 'msg': f"미세 보정: {info['iters']}회, 이동 {info['dx']:+.1f},{info['dy']:+.1f}cm, 남은 오차 {info['err_px']}px"
                    + (' (물체 놓침)' if info['lost'] else '')})


# ---- 역기구학 오차 보정표
@app.post('/api/ikcorr/add')
def api_ikcorr_add():
    b = body()
    tx, ty, mx, my = (float(b[k]) for k in ('tx', 'ty', 'mx', 'my'))
    err = math.hypot(mx - tx, my - ty)
    lim = float(cfg.get('ikcorr_max_cm', 5.0))
    if err > lim and not b.get('force'):
        return jsonify({'ok': False, 'msg': f'오차가 {err:.1f}cm 라 저장하지 않았어요 (한계 {lim}cm). '
                        '정상 오차는 1~3cm 예요 — 실제 위치를 로봇 기준(베이스 축 = 0,0 / 정면 +x / 왼쪽 +y)으로 쟀는지, '
                        '링크 길이·sign 이 맞는지 먼저 확인하세요'})
    pts = core.ikcorr_points()
    pts.append({'x': tx, 'y': ty, 'ex': round(mx - tx, 2), 'ey': round(my - ty, 2)})
    save_json(core.IKCORR_FILE, pts)
    return jsonify({'ok': True, 'msg': f'보정점 저장: 목표 ({tx}, {ty}) → 오차 ({mx - tx:+.1f}, {my - ty:+.1f})cm'})


@app.post('/api/ikcorr/delete')
def api_ikcorr_delete():
    i = int(body().get('index', -1))
    pts = core.ikcorr_points()
    if 0 <= i < len(pts):
        pts.pop(i)
        save_json(core.IKCORR_FILE, pts)
    return jsonify({'ok': True})


@app.post('/api/ikcorr/clear')
def api_ikcorr_clear():
    save_json(core.IKCORR_FILE, [])
    return jsonify({'ok': True, 'msg': '보정점 모두 삭제'})


# ---- 실험 기록 / 통계
@app.get('/api/stats')
def api_stats():
    return jsonify(run_stats())


@app.post('/api/stats/reset')
def api_stats_reset():
    if os.path.exists(LOG_FILE):
        os.replace(LOG_FILE, P(f"runs_{datetime.now().strftime('%m%d_%H%M%S')}.jsonl"))
    return jsonify({'ok': True, 'msg': '기록 초기화 (이전 기록은 runs_날짜.jsonl 로 보관)'})


@app.get('/download/runs.csv')
def dl_runs():
    import csv as _csv
    buf = io.StringIO()
    cols = ['when', 'mode', 'obj', 'category', 'method', 'ok', 'stage', 'sec', 'x0', 'y0', 'x', 'y',
            'align_dx', 'align_dy', 'align_err_px', 'place']
    w = _csv.writer(buf)
    w.writerow(cols)
    if os.path.exists(LOG_FILE):
        for line in open(LOG_FILE, encoding='utf-8'):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get('event') != '시도':
                continue
            al = r.get('align') or {}
            r.update(align_dx=al.get('dx'), align_dy=al.get('dy'), align_err_px=al.get('err_px'))
            w.writerow([r.get(c, '') for c in cols])
    return Response('\ufeff' + buf.getvalue(), mimetype='text/csv',
                    headers={'Content-Disposition': f"attachment; filename=runs_{datetime.now().strftime('%m%d_%H%M')}.csv"})


# ---- 자동 분류
@app.post('/api/auto/start')
def api_auto_start():
    b = body()
    msg = auto.start(bool(b.get('dry_run')), bool(b.get('single')))
    ok = msg.startswith('자동 분류 시작')          # 모터 정지·준비 안 됨 등으로 거절되면 ok=False (예전엔 항상 True)
    if not ok:
        state_msg(f'❌ 시작 안 됨: {msg}')
    return jsonify({'ok': ok, 'msg': msg})


@app.post('/api/auto/stop')
def api_auto_stop():
    return jsonify({'ok': True, 'msg': auto.stop()})


# ---- 시연 기록 (ACT)
@app.post('/api/record/start')
def api_rec_start():
    b = body()
    with START_LOCK:
        if recorder.running or REC_OPT['pending']:
            return jsonify({'ok': False, 'msg': '이미 녹화 중이거나 시작 준비 중'})
        b_ = busy_reason(('rec',))
        if b_:
            return jsonify({'ok': False, 'msg': b_})
        REC_OPT['pending'] = True        # 스레드가 뜨기 전에 표시 → 두 번째 요청은 바로 거절
    obj = b.get('object', 'unknown')
    task = b.get('task', 'grasp')
    dest = b.get('dest') or category_of(obj)
    hz = float(b.get('hz', cfg.get('record_hz', 0)) or 0)
    save_top = bool(b.get('save_top', True))
    fmt = 'video' if b.get('format') == 'video' else 'jpg'
    codec = 'mp4v' if b.get('codec') == 'mp4v' else 'MJPG'
    REC_OPT['auto_init'] = bool(b.get('auto_init', REC_OPT['auto_init']))
    REC_OPT['auto_return'] = bool(b.get('auto_return', REC_OPT['auto_return']))
    if arm.torque and not arm.enabled:
        REC_OPT['pending'] = False
        return jsonify({'ok': False, 'msg': '모터 정지 상태예요 — 모터 활성화 또는 토크 해제(손 시연) 후 녹화하세요'})
    go_init = REC_OPT['auto_init'] and task == 'full' and arm.torque and cfg['init_pose'] in poses()

    def run():
        REC_OPT['pending'] = True
        try:
            if go_init:
                state_msg('초기 자세로 이동 중… (조이스틱을 건드리면 취소)')
                if not arm.move_and_wait(poses()[cfg['init_pose']], 2000, auto.stop_evt, cancel_on_jog=True):
                    state_msg('자동 이동 취소됨 (조이스틱 입력/정지) — 녹화 시작 안 함')
                    return
            info = record_start_info(obj, task)
            state_msg(recorder.start(cams, arm, obj, hz, task=task, dest=dest, save_top=save_top,
                                     extra=info, fmt=fmt, codec=codec)
                      + (f" · 시작 위치 ({info['start_obj']['x']}, {info['start_obj']['y']})" if info.get('start_obj')
                         else ' · 시작 위치 모름 (먼저 [위로] 를 누르면 기록돼요)'))
        finally:
            REC_OPT['pending'] = False
    threading.Thread(target=run, daemon=True).start()
    return jsonify({'ok': True, 'msg': '초기 자세로 이동 후 녹화 시작' if go_init else '녹화 시작'})


@app.post('/api/record/stop')
def api_rec_stop():
    ok = bool(body().get('success', True))
    if not recorder.running:
        return jsonify({'ok': False, 'msg': '녹화 중이 아니에요'})
    task = recorder.meta.get('task')
    sec_ = round(time.time() - recorder.t0, 1) if getattr(recorder, 't0', None) else None
    msg = recorder.stop(ok)
    act_s = cfg['act']['steps'] / max(1, cfg['act']['hz'])
    if sec_ is not None and task in (None, 'grasp'):
        if sec_ > act_s:
            need = int(math.ceil(sec_ * cfg['act']['hz'] / 10.0) * 10)
            msg += (f" · ⚠ 시연 {sec_}초 > ACT 실행 {act_s:.0f}초 ({cfg['act']['steps']}스텝) — 실행 때 쥐는 도중에 끊겨요. "
                    f"시연을 더 짧게 하거나 설정 act.steps 를 {need} 이상으로")
        else:
            msg += f" · 시연 {sec_}초 (ACT 실행 {act_s:.0f}초 안 ✅)"
    try:
        q = core.episode_qa(recorder.ep_dir, cfg)
        m = load_json(os.path.join(recorder.ep_dir, 'meta.json'), {})
        m['qa'] = q
        save_json(os.path.join(recorder.ep_dir, 'meta.json'), m)
        if q['issues']:
            msg += ' · 검사: ' + ' / '.join(q['issues'][:3])
        else:
            msg += ' · 검사 통과 ✅'
    except Exception as e:
        msg += f' · 검사 오류 {e}'
    state_msg(msg)
    if ok and REC_OPT['auto_return'] and task == 'full' and arm.enabled and arm.torque and cfg['init_pose'] in poses():
        arm.write6(poses()[cfg['init_pose']], 2000)
        msg += ' → 초기 자세로 복귀'
    return jsonify({'ok': True, 'msg': msg})


@app.post('/api/record/discard')
def api_rec_discard():
    msg = recorder.discard()
    state_msg(msg)
    return jsonify({'ok': True, 'msg': msg})


@app.post('/api/record/phase')
def api_rec_phase():
    return jsonify({'ok': True, 'msg': recorder.set_phase(body().get('phase', ''))})


@app.post('/api/record/delete')
def api_rec_delete():
    name = os.path.basename(body().get('name', ''))
    d = P('episodes', name)
    if name.startswith('ep_') and os.path.isdir(d):
        shutil.rmtree(d)
    return jsonify({'ok': True})


@app.get('/download/episodes.zip')
def dl_episodes():
    """시연 묶음 내려받기: 메모리(BytesIO) 대신 임시 파일에 써서 보냄 → 시연이 쌓여도 Pi 메모리를 ZIP 크기만큼 쓰지 않음.
    녹화·저장 중인 회차는 빼고, 시작 시점의 파일 목록으로 고정 (내려받는 중 새로 생긴 파일이 섞이지 않게)"""
    import tempfile
    only_ok = request.args.get('success_only', '1') == '1'
    with_top = request.args.get('with_top', '1') == '1'
    busy_ep = recorder.ep_dir if (recorder.running or recorder.saving()) else None
    files, skipped = [], []
    for d in sorted(glob.glob(P('episodes', 'ep_*'))):
        m = load_json(os.path.join(d, 'meta.json'), {})
        if busy_ep and os.path.abspath(d) == os.path.abspath(busy_ep) or m.get('saving'):
            skipped.append(os.path.basename(d))
            continue
        if only_ok and m.get('success') is not True:
            continue
        for root, _, fs in os.walk(d):
            if not with_top and os.path.basename(root) == 'top':
                continue
            for f in fs:
                if not with_top and f.startswith('top.'):
                    continue
                full = os.path.join(root, f)
                files.append((full, os.path.relpath(full, P('episodes'))))
    need = sum(os.path.getsize(f) for f, _ in files if os.path.exists(f))
    tmpd = P('tmp')
    os.makedirs(tmpd, exist_ok=True)
    free = shutil.disk_usage(tmpd).free
    if need * 1.05 + 50e6 > free:
        return jsonify({'ok': False, 'msg': f'저장 공간 부족: 묶음 {need / 1e6:.0f}MB, 남은 공간 {free / 1e6:.0f}MB — 오래된 시연을 지우거나 [성공만]으로'}), 507
    fd, tmp = tempfile.mkstemp(prefix='episodes_', suffix='.zip', dir=tmpd)
    os.close(fd)
    n = 0
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:
        for full, rel in files:
            if os.path.exists(full):
                z.write(full, rel)
                n += 1
    def stream():                          # 조금씩 읽어 보내고, 다 보내거나 끊기면 임시 파일 삭제
        try:
            with open(tmp, 'rb') as fh:
                while True:
                    ch = fh.read(1 << 20)
                    if not ch:
                        break
                    yield ch
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    hdr = {'Content-Disposition': f"attachment; filename=episodes_{datetime.now().strftime('%m%d_%H%M')}.zip",
           'Content-Length': str(os.path.getsize(tmp)), 'X-Files': str(n)}
    if skipped:
        hdr['X-Skipped'] = ','.join(skipped)[:200]
    for old_ in glob.glob(os.path.join(tmpd, 'episodes_*.zip')):     # 지난번에 끊겨 남은 임시 파일 정리 (1시간 지난 것)
        if old_ != tmp and time.time() - os.path.getmtime(old_) > 3600:
            try:
                os.remove(old_)
            except OSError:
                pass
    return Response(stream(), mimetype='application/zip', headers=hdr)


def _replace(src, dst):
    os.replace(src, dst)


@app.post('/api/act/upload')
def api_act_upload():
    """policy.onnx + policy_meta.json 업로드 → models/act_<이름>.onnx"""
    import re as _re
    name = _re.sub(r'[^A-Za-z0-9_\-]', '_', request.form.get('name', 'default').strip() or 'default')
    os.makedirs(P('models'), exist_ok=True)
    fo, fm = request.files.get('onnx'), request.files.get('meta')
    if not fo or not fm:
        return jsonify({'ok': False, 'msg': 'onnx 와 meta 파일 둘 다 필요해요'})
    # 두 파일을 임시 이름으로 받고 → 읽기·테스트 추론까지 통과하면 한 쌍으로 교체
    # (예전엔 두 번째 파일 저장이 실패하면 새 ONNX + 옛 메타가 섞임)
    stamp = time.strftime('%H%M%S') + f'_{os.getpid()}'
    to, tm = P('models', f'.up_{name}_{stamp}.onnx'), P('models', f'.up_{name}_{stamp}_meta.json')
    fin_o, fin_m = P('models', f'act_{name}.onnx'), P('models', f'act_{name}_meta.json')
    try:
        fo.save(to)
        fm.save(tm)
        pol = core.ActPolicy(to, tm)
        out = np.asarray(pol.infer(np.zeros((pol.H, pol.W, 3), np.uint8), np.array(arm.cmd, np.float32)))
        if out.ndim != 2 or out.shape[0] != pol.K or out.shape[1] != 6 or not np.all(np.isfinite(out)):
            raise ValueError(f'출력 형상·값 이상 {out.shape}')
    except Exception as e:
        for f in (to, tm):
            if os.path.exists(f):
                os.remove(f)
        return jsonify({'ok': False, 'msg': f'❌ 모델 검증 실패 — 기존 act_{name} 그대로: {e}'})
    # 한 쌍 교체: 이전 파일은 .prev 로 복사해 두고, 교체 중 어디서든 실패하면 '새로 생긴 최종 파일은 지우고 이전 것은 되돌림'
    # (예전엔 처음 올리는 모델이면 되돌릴 이전 파일이 없어 ONNX 만 최종 경로에 남음)
    had = {dst_: os.path.exists(dst_) for dst_ in (fin_o, fin_m)}
    try:
        for dst_ in (fin_o, fin_m):
            if had[dst_]:
                shutil.copy2(dst_, dst_ + '.prev')
        for src_, dst_ in ((to, fin_o), (tm, fin_m)):
            _replace(src_, dst_)
    except Exception as e:
        for dst_ in (fin_o, fin_m):
            try:
                if had[dst_]:
                    shutil.copy2(dst_ + '.prev', dst_)       # 이전 정상 한 쌍으로
                elif os.path.exists(dst_):
                    os.remove(dst_)                           # 처음 올리던 것 → 반쪽 파일 지움
            except Exception:
                pass
        for f in (to, tm):
            if os.path.exists(f):
                os.remove(f)
        return jsonify({'ok': False, 'msg': f"❌ 교체 실패 — {'이전 모델로 되돌림' if any(had.values()) else '새 모델 파일 모두 지움 (반쪽 모델 없음)'}: {e}"})
    return jsonify({'ok': True, 'msg': f'act_{name} 저장 완료 (검증 추론 통과 · 출력 {out.shape}) · 이전 모델은 .prev 로 보관'})


@app.post('/api/act/test')
def api_act_test():
    """현재 자세에서 ACT 집기만 실행해 보기"""
    g = guard()
    if g:
        return g
    name = body().get('name', 'default')
    found = core.find_act_policy(name)
    if not found:
        return jsonify({'ok': False, 'msg': f'act_{name} 모델이 없어요'})
    with START_LOCK:                     # 두 번 눌러도 첫 실행 하나만
        b_ = busy_reason()
        if b_:
            return jsonify({'ok': False, 'msg': b_})
        ACT_TEST['running'] = True
    stop = auto.stop_evt
    stop.clear()

    def run():
        try:
            pol = core.ActPolicy(*found)
            state_msg(f'ACT 실행: {os.path.basename(found[0])}')
            r = core.run_act(pol, wrist_fresh_frame, arm, cfg['act'], stop, guard=act_guard)
            state_msg('ACT 실행 끝' + (f" — 무효: {core.ACT_STATS.get('why')}" if r == 'invalid' else ''))
        except Exception as e:
            state_msg(f'ACT 오류: {e}')
        finally:
            ACT_TEST['running'] = False
    threading.Thread(target=run, daemon=True).start()
    return jsonify({'ok': True, 'msg': 'ACT 실행 시작 (비상 정지로 중단)'})


# ---- 데이터 수집
def photo_counts():
    out = {}
    if os.path.isdir(DATA_DIR):
        for cls in sorted(os.listdir(DATA_DIR)):
            p = os.path.join(DATA_DIR, cls)
            if not os.path.isdir(p):
                continue
            out[cls] = {c: len([x for x in os.listdir(os.path.join(p, c)) if x.endswith('.jpg')])
                        if os.path.isdir(os.path.join(p, c)) else 0 for c in ('top', 'wrist')}
    return out


@app.post('/api/photo')
def api_photo():
    """사진 저장: cam = top / wrist / both. 같은 순간의 관절값도 json 으로 함께 저장"""
    b = body()
    cam, cls = b.get('cam', 'top'), (b.get('cls') or 'mixed').strip()
    targets = ['top', 'wrist'] if cam == 'both' else [cam]
    ts = datetime.now().strftime('%m%d_%H%M%S_%f')[:-3]
    saved, write_fail = [], []
    for c in targets:
        f = cams[c].get()
        if f is None:
            continue
        if b.get('undist', True):
            f = calib[c].undistort(f)
        d = os.path.join(DATA_DIR, cls, c)
        os.makedirs(d, exist_ok=True)
        if save_image(os.path.join(d, f'{cls}_{c}_{ts}.jpg'), f):
            saved.append(c)
        else:
            write_fail.append(c)
    if not saved:
        return jsonify({'ok': False, 'msg': f'❌ 사진 저장 실패 ({", ".join(write_fail)}) — 디스크 공간·권한 확인' if write_fail else '카메라 프레임 없음'})
    save_json(os.path.join(DATA_DIR, cls, f'{cls}_joints_{ts}.json'),
              {'object': cls, 'cams': saved, 'joints': [round(a, 1) for a in arm.cmd]})
    cnt = photo_counts().get(cls, {})
    return jsonify({'ok': True, 'msg': f"저장: {cls} ({', '.join(saved)}) · top {cnt.get('top', 0)}장 / wrist {cnt.get('wrist', 0)}장"
                    + (f" · ⚠ {', '.join(write_fail)} 저장 실패" if write_fail else '')})


@app.get('/api/photo_counts')
def api_photo_counts():
    return jsonify(photo_counts())


# ----------------------------------------------------------------------------- YOLO 학습용 데이터셋 내보내기 (Roboflow 업로드용)
DSX = {'running': False, 'msg': '', 'summary': None, 'stop': False}


def dataset_items(src, cam, include_raw=False, every=1):
    """(묶음 이름, 사진 경로) 목록. 묶음 = 연속 기록 한 번 / 사진은 물체·10분 단위 → 묶음째로 train/valid 를 나눔"""
    cams_ = ['top', 'wrist'] if cam == 'both' else [cam]
    items, skipped_raw = [], 0
    if src in ('logs', 'both'):
        for d in sorted(glob.glob(os.path.join(JOINT_LOG_DIR, 'log_*'))):
            m = load_json(os.path.join(d, 'meta.json'), {})
            for c in cams_:
                fs = sorted(glob.glob(os.path.join(d, c, '*.jpg')))
                if not fs:
                    continue
                if not m.get('undistort') and not include_raw:
                    skipped_raw += 1          # 예전 기록(원본=왜곡 화면) → 인식 화면과 달라서 기본 제외
                    continue
                items += [(f'{os.path.basename(d)}_{c}', p) for p in fs[::max(1, every)]]
    if src in ('photos', 'both') and os.path.isdir(DATA_DIR):
        for cls in sorted(os.listdir(DATA_DIR)):
            for c in cams_:
                for p in sorted(glob.glob(os.path.join(DATA_DIR, cls, c, '*.jpg'))):
                    b = os.path.basename(p)               # <cls>_<cam>_MMDD_HHMMSS_mmm.jpg
                    try:
                        ts = b[:-4].split('_')
                        key = ts[-3] + '_' + ts[-2][:3]   # 날짜 + 시·10분
                    except Exception:
                        key = 'x'
                    items.append((f'photo_{cls}_{c}_{key}', p))
    return items, skipped_raw


def _dsx_job(b):
    try:
        items, skipped_raw = dataset_items(b.get('src', 'both'), b.get('cam', 'top'),
                                           bool(b.get('include_raw')), int(b.get('every', 1) or 1))
        if not items:
            DSX['msg'] = '내보낼 사진이 없어요' + (f' (왜곡 보정 없이 찍은 기록 {skipped_raw}개는 뺐어요)' if skipped_raw else '')
            return
        names = dict(detector.names or {})
        pre = bool(b.get('prelabel', True)) and detector.model is not None and bool(names)
        conf = float(b.get('conf', 0.35))

        def predict(img):
            with detector.lock:
                return detector._detect(img, conf)
        if not names:
            names = {i: n for i, n in enumerate(list(cfg['classes']) + list(cfg.get('zones', {})) + ['gripper'])}
        out = P('yolo_export')

        def prog(m):
            DSX['msg'] = m
        summ = core.build_yolo_dataset(items, out, {int(k): v for k, v in names.items()}, predict if pre else None,
                                       int(b.get('dedupe_bits', 6)), (0.7, 0.2, 0.1), int(b.get('seed', 0)),
                                       progress=prog, stop=lambda: DSX['stop'])
        if not summ.get('ok'):
            DSX['msg'] = summ.get('msg', '실패')
            return
        summ['skipped_raw_logs'] = skipped_raw
        DSX['msg'] = 'zip 만드는 중…'
        zp = P('yolo_export.zip')
        with zipfile.ZipFile(zp + '.tmp', 'w', zipfile.ZIP_STORED) as z:
            for root, _, files in os.walk(out):
                for f in files:
                    full = os.path.join(root, f)
                    z.write(full, os.path.relpath(full, out))
        os.replace(zp + '.tmp', zp)
        DSX['summary'] = summ
        sg = summ['split_images']
        DSX['msg'] = (f"완료: {summ['images']}장 (중복 {summ['duplicates_removed']}장 제거) · 묶음 {summ['groups']}개 → "
                      f"train {sg['train']} / valid {sg['valid']} / test {sg['test']}"
                      + (f" · 사전 라벨 {sum(summ['prelabel_instances'].values())}개, 검출 없는 사진 {summ['no_prediction_images']}장" if pre else ' · 라벨 없이')
                      + (f" · ⚠ 왜곡 보정 없는 예전 기록 {skipped_raw}개 제외" if skipped_raw else '')
                      + (' · ⚠ 묶음이 3개 미만이라 검증·시험 분할이 부족해요 — 배치를 바꿔 녹화를 여러 번 하세요' if summ['groups'] < 3 else ''))
    except Exception as e:
        DSX['msg'] = f'오류: {e}'
    finally:
        DSX['running'] = False


@app.post('/api/dataset/export')
def api_dataset_export():
    b = body()
    if DSX['running']:
        return jsonify({'ok': False, 'msg': '이미 내보내는 중'})
    DSX.update(running=True, stop=False, summary=None, msg='시작')
    threading.Thread(target=_dsx_job, args=(b,), daemon=True).start()
    return jsonify({'ok': True, 'msg': '데이터셋 내보내기 시작 (사전 라벨은 Pi 에서 1장에 0.3~1초)'})


@app.post('/api/dataset/stop')
def api_dataset_stop():
    DSX['stop'] = True
    return jsonify({'ok': True, 'msg': '중단 요청'})


@app.get('/api/dataset/status')
def api_dataset_status():
    return jsonify({'running': DSX['running'], 'msg': DSX['msg'], 'summary': DSX['summary'],
                    'ready': os.path.exists(P('yolo_export.zip')) and not DSX['running']})


@app.get('/download/yolo_dataset.zip')
def dl_yolo_dataset():
    zp = P('yolo_export.zip')
    if not os.path.exists(zp) or DSX['running']:
        return '아직 내보낸 데이터셋이 없어요', 404
    return send_file(zp, as_attachment=True, download_name=f"yolo_dataset_{datetime.now().strftime('%m%d_%H%M')}.zip")


@app.get('/download/photos.zip')
def dl_photos():
    cam = request.args.get('cam', 'all')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as z:
        for root, _, files in os.walk(DATA_DIR):
            for f in files:
                if not f.endswith('.jpg'):
                    continue
                full = os.path.join(root, f)
                rel = os.path.relpath(full, DATA_DIR)
                if cam != 'all' and f'/{cam}/' not in '/' + rel:
                    continue
                z.write(full, rel)
    buf.seek(0)
    return send_file(buf, mimetype='application/zip', as_attachment=True,
                     download_name=f"photos_{cam}_{datetime.now().strftime('%m%d_%H%M')}.zip")


# ---- 관절값 주기 기록
@app.post('/api/jointlog/start')
def api_jointlog_start():
    b = body()
    hz = float(b.get('hz', 10) or 0)
    hz = 0 if hz <= 0 else max(0.5, min(30.0, hz))     # 0 = 카메라 최대 속도(새 프레임마다)
    save_cams = [c for c in b.get('cams', []) if c in cams]
    fmt = 'video' if b.get('format') == 'video' else 'jpg'
    und = bool(b.get('undistort', True))       # 기본: 인식과 같은 '왜곡 편' 화면으로 저장 (YOLO 학습 사진과 실행 화면을 맞춤)
    return jsonify({'ok': True, 'msg': jointlog.start(arm, cams, hz, save_cams, bool(b.get('read_actual')),
                                                       (b.get('label') or '').strip().replace(' ', '_'),
                                                       fmt=fmt, codec='mp4v' if b.get('codec') == 'mp4v' else 'MJPG',
                                                       transform=(lambda c, im: calib[c].undistort(im)) if und else None,
                                                       undistort=und)
                    + (' · 왜곡 편 화면' if und else ' · 원본 화면')})


@app.post('/api/extract_frames')
def api_extract_frames():
    """영상으로 저장한 에피소드·기록을 프레임 이미지로 쪼개기 (손목 → frames/, 위 → top/)"""
    b = body()
    kind = b.get('kind', 'episodes')
    root = P('episodes') if kind == 'episodes' else JOINT_LOG_DIR
    names = [b['name']] if b.get('name') else sorted(os.listdir(root)) if os.path.isdir(root) else []
    done, frames, partial = 0, 0, []
    for n in names:
        d = os.path.join(root, n)
        if not os.path.isdir(d):
            continue
        for cam in ('wrist', 'top'):
            out = ('frames' if cam == 'wrist' else 'top') if kind == 'episodes' else cam
            if core.frames_complete(d, out, cam):
                continue                       # 완전히 뽑힌 것만 건너뜀 (예전엔 사진 한 장만 있어도 건너뜀)
            k = core.video_to_frames(d, cam, out)
            if k > 0:
                frames += k
                done += 1
            elif k < 0:
                partial.append(f'{n}/{cam} ({-k}장까지)')
    msg = (f'{done}개 영상 → 프레임 {frames}장' if done else '쪼갤 영상이 없어요 (이미 쪼갰거나 이미지로 저장됨)') \
        + (f" · ⚠ 덜 뽑힘 {', '.join(partial[:5])} — 저장 공간 확보 후 다시 누르면 빠진 것만 채움 (그 전에는 원본 영상으로 학습)" if partial else '')
    state_msg(msg)
    return jsonify({'ok': True, 'msg': msg})


@app.get('/api/episodes/map')
def api_episodes_map():
    """시연 위치 분포: 에피소드별 시작 물체 위치·방향·성공 여부"""
    out = []
    root = P('episodes')
    if os.path.isdir(root):
        for n in sorted(os.listdir(root)):
            m = load_json(os.path.join(root, n, 'meta.json'), {})
            so = m.get('start_obj')
            if not so:
                continue
            out.append({'name': n, 'object': m.get('object'), 'task': m.get('task', 'grasp'), 'success': m.get('success'),
                        'x': so.get('x'), 'y': so.get('y'), 'axis': so.get('axis_table')})
    res = []           # 실제 실행 결과 (자동 분류 '시도' 기록): 어디서 성공/실패했나
    if os.path.exists(LOG_FILE):
        for line in open(LOG_FILE, encoding='utf-8'):
            try:
                h = json.loads(line)
            except Exception:
                continue
            if h.get('event') == '시도' and h.get('x0') is not None:
                res.append({'x': h['x0'], 'y': h['y0'], 'ok': bool(h.get('ok')), 'method': h.get('method'),
                            'object': h.get('obj'), 'stage': h.get('stage')})
    return jsonify({'points': out, 'outcomes': res[-300:], 'radius': cfg['workspace_radius'], 'min_r': cfg['workspace_min_r'],
                    'zones': {k: {'x': v['x'], 'y': v['y']} for k, v in ZONES.items()}})


@app.get('/api/episodes/qa')
def api_episodes_qa():
    """모든 시연 자동 검사 (meta.json 에 저장된 결과, 없거나 redo=1 이면 새로)"""
    redo = request.args.get('redo') == '1'
    root = P('episodes')
    out = []
    if os.path.isdir(root):
        for n in sorted(os.listdir(root)):
            d = os.path.join(root, n)
            mp = os.path.join(d, 'meta.json')
            m = load_json(mp, None)
            if m is None:
                continue
            q = m.get('qa')
            if q is None or redo:
                try:
                    q = core.episode_qa(d, cfg)
                    m['qa'] = q
                    save_json(mp, m)
                except Exception as e:
                    q = {'level': 'bad', 'issues': [f'검사 오류 {e}']}
            out.append({'name': n, 'object': m.get('object'), 'task': m.get('task'), 'success': m.get('success'),
                        'checked': bool(m.get('success_checked')), **q})
    n = {k: sum(o['level'] == k for o in out) for k in ('ok', 'warn', 'bad')}
    by_obj = {}
    for o in out:
        b = by_obj.setdefault(o.get('object') or '?', {'total': 0, 'clean': 0, 'checked': 0})
        b['total'] += 1
        b['clean'] += o['level'] != 'bad' and o.get('success') is not False
        b['checked'] += bool(o.get('checked')) and o.get('success') is True
    return jsonify({'episodes': out, 'count': n, 'by_object': by_obj})


def _episode_frame(ep, cam, idx, vid_rows=None, near=2):
    """시연의 idx 줄 화면 (사진 폴더 또는 영상) → (화면, 실제로 쓴 줄 번호). 없으면 (None, None).
    새 형식(줄마다 영상 번호)인데 그 줄이 녹화되지 않았으면 ±near 줄 안의 녹화된 줄을 쓰고, 그것도 없으면 '영상 없음'.
    (예전엔 녹화 안 된 3번 줄을 열면 영상 3번째 프레임 = 다른 줄(5번)의 화면이 나왔음)"""
    sub = 'frames' if cam == 'wrist' else cam
    for d in [0] + [s * k for k in range(1, near + 1) for s in (-1, 1)]:
        p = os.path.join(ep, sub, f'{idx + d:06d}.jpg')
        if os.path.exists(p):
            return cv2.imread(p), idx + d
    vid = next((os.path.join(ep, cam + e) for e in ('.avi', '.mp4') if os.path.exists(os.path.join(ep, cam + e))), None)
    if not vid:
        return None, None
    used = idx
    if vid_rows:                           # 새 형식: 녹화된 줄만 영상 번호가 있음
        used = next((idx + d for d in [0] + [s * k for k in range(1, near + 1) for s in (-1, 1)] if idx + d in vid_rows), None)
        if used is None:
            return None, None
        k = vid_rows[used]
    else:
        k = idx
    cap = cv2.VideoCapture(vid)
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    cap.release()
    return (f, used) if ok else (None, None)


def episode_keymoments(ep):
    """닫히는 순간 = 그리퍼가 (처음→최대) 90% 닫힌 첫 줄, 들어 올린 직후 = 그 뒤 그리퍼 끝이 2cm 올라간 첫 줄(없으면 1초 뒤)"""
    rows = list(csv.DictReader(open(os.path.join(ep, 'joints.csv'))))
    if len(rows) < 5:
        return None
    cmd = np.array([[float(r[f'cmd{i}']) for i in range(1, 7)] for r in rows])
    t = np.array([float(r['t']) for r in rows])
    g = cmd[:, 5]
    g0, gm = g[0], g.max()
    ic = int(np.argmax(g >= g0 + 0.9 * (gm - g0))) if gm - g0 > 3 else len(rows) // 2
    zc = core.fk(list(cmd[ic, :5]), cfg['kin'])[2]
    il = None
    for k in range(ic + 1, len(rows)):
        if core.fk(list(cmd[k, :5]), cfg['kin'])[2] >= zc + 2.0:
            il = k
            break
    if il is None:
        il = int(min(len(rows) - 1, np.searchsorted(t, t[ic] + 1.0)))
    vr = {'wrist': {}, 'top': {}}           # 카메라별 줄 idx → 영상 번호 (프레임이 빠진 시연도 두 카메라가 같은 순간)
    for r in rows:
        for cam in ('wrist', 'top'):
            v = r.get(f'vid_{cam}')
            if v not in (None, '', '-1'):
                vr[cam][int(r['idx'])] = int(v)
    return {'close': int(rows[ic]['idx']), 'lift': int(rows[il]['idx']), 't_close': round(t[ic], 2), 't_lift': round(t[il], 2),
            'grip_close': round(float(g[ic]), 1), 'vid_rows': vr, 'has_top': os.path.isdir(os.path.join(ep, 'top')) or
            any(os.path.exists(os.path.join(ep, 'top' + e)) for e in ('.avi', '.mp4'))}


@app.get('/api/episodes/<name>/keyframes.jpg')
def api_episode_keyframes(name):
    ep = P('episodes', os.path.basename(name))
    km = episode_keymoments(ep) if os.path.isdir(ep) else None
    if not km:
        return 'no data', 404
    tiles = []
    for cam in (['wrist', 'top'] if km['has_top'] else ['wrist']):
        row = []
        for key, label in (('close', '닫힘'), ('lift', '들어올림')):
            f, used = _episode_frame(ep, cam, km[key], km['vid_rows'].get(cam) or None)
            if f is None:
                f = np.zeros((240, 320, 3), np.uint8)
                cv2.putText(f, 'NO VIDEO for this row', (50, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            f = cv2.resize(f, (320, 240))
            cv2.putText(f, f"{cam} {'close' if key == 'close' else 'lift'} t={km['t_' + key]}s"
                        + (f" (row {used}, wanted {km[key]})" if used is not None and used != km[key] else ''), (6, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            row.append(f)
        tiles.append(np.hstack(row))
    img = np.vstack(tiles)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(buf.tobytes(), mimetype='image/jpeg')


@app.post('/api/episodes/label')
def api_episodes_label():
    """닫힘·들어올림 화면을 보고 사람이 성공/실패 표시 → meta.success (학습 노트북은 success=True 만 씀)"""
    b = body()
    ep = P('episodes', os.path.basename(b.get('name', '')))
    mp = os.path.join(ep, 'meta.json')
    m = load_json(mp, None)
    if m is None:
        return jsonify({'ok': False, 'msg': '시연이 없어요'})
    m['success'] = bool(b.get('success'))
    m['success_checked'] = True
    m['checked_when'] = datetime.now().strftime('%m-%d %H:%M')
    try:
        m['qa'] = None
        save_json(mp, m)
        m['qa'] = core.episode_qa(ep, cfg)
    except Exception:
        pass
    save_json(mp, m)
    return jsonify({'ok': True, 'msg': f"{os.path.basename(ep)}: {'성공으로' if m['success'] else '실패로'} 표시"})


@app.post('/api/episodes/drop_bad')
def api_episodes_drop_bad():
    """검사에서 '나쁨'인 시연을 bad_episodes/ 로 옮김 (지우지 않음, 학습에서만 빠짐)"""
    root, dst = P('episodes'), P('bad_episodes')
    os.makedirs(dst, exist_ok=True)
    moved = []
    for n in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        m = load_json(os.path.join(root, n, 'meta.json'), {})
        q = m.get('qa') or {}
        if q.get('level') == 'bad' or m.get('success') is False:
            shutil.move(os.path.join(root, n), os.path.join(dst, n))
            moved.append(n)
    return jsonify({'ok': True, 'msg': f'{len(moved)}개를 bad_episodes/ 로 옮김 (학습 zip 에서 빠짐, 되돌리려면 폴더를 다시 옮기세요)'})


@app.get('/api/act/status')
def api_act_status():
    return jsonify({'stats': core.ACT_STATS, 'light': light_check(request.args.get('obj')),
                    'ensemble': cfg['act'].get('ensemble', True), 'hz': cfg['act'].get('hz', 10),
                    'query_every': cfg['act'].get('query_every', 2)})


@app.post('/api/act/bench')
def api_act_bench():
    """팔을 움직이지 않고 ACT 추론 속도만 측정 (손목 카메라 지금 화면으로 10번)"""
    cls = body().get('cls') or (cfg['act']['enabled_classes'] or [None])[0]
    found = core.find_act_policy(cls) if cls else None
    if not found:
        return jsonify({'ok': False, 'msg': 'ACT 모델이 없어요 (act.enabled_classes 확인)'})
    try:
        pol = core.ActPolicy(*found)
        f = cams['wrist'].get()
        if f is None:
            return jsonify({'ok': False, 'msg': '손목 카메라 화면이 없어요'})
        ms = []
        for i in range(11):
            t0 = time.time()
            pol.infer(f, np.array(arm.cmd, np.float32))
            if i:
                ms.append((time.time() - t0) * 1000)
        m = float(np.mean(ms))
        hz, qe = cfg['act'].get('hz', 10), cfg['act'].get('query_every', 2)
        need = 1000.0 / hz * qe            # 추론 한 번에 쓸 수 있는 시간
        ok = m < 0.7 * need
        return jsonify({'ok': ok, 'ms': round(m, 1), 'need_ms': round(need), 'msg':
                        f"{cls}: 추론 {m:.0f}ms (허용 {need:.0f}ms = {hz}Hz × {qe}스텝마다) → "
                        + ('충분히 빠름 ✅' if ok else '느림 ⚠ → query_every 를 늘리거나 hz 를 낮추고 다시 학습')})
    except Exception as e:
        return jsonify({'ok': False, 'msg': f'측정 오류: {e}'})


def _review_rows():
    p = P('ov_review', 'review.jsonl')
    rows = []
    if os.path.exists(p):
        for line in open(p, encoding='utf-8'):
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    lab = load_json(P('ov_review', 'labels.json'), {})
    for r in rows:
        r['label'] = lab.get(r['file'], r.get('label'))
    return rows


@app.get('/api/ov/review')
def api_ov_review():
    """두 모델이 다르게 본 장면 + 사람이 붙인 정답 → 신뢰도 구간별로 누가 맞았나 → conf(애매 구간 위쪽) 추천"""
    rows = _review_rows()
    bins = [(0.0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)]
    table = []
    for lo, hi in bins:
        rs = [r for r in rows if r.get('ours') and lo <= r['ours']['conf'] < hi and r.get('label')]
        if not rs:
            continue
        table.append({'bin': f'{lo:.1f}~{min(hi, 1.0):.1f}', 'n': len(rs), 'ours': sum(r['label'] == 'ours' for r in rs),
                      'yoloe': sum(r['label'] == 'yoloe' for r in rs), 'none': sum(r['label'] == 'none' for r in rs), 'hi': hi})
    sug = None
    for t in table:                           # 아래 구간부터: 예비 인식기가 과반 맞힌(3장 이상) 가장 높은 구간까지를 '애매'로
        if t['n'] >= 3 and t['yoloe'] > t['n'] / 2:
            sug = round(min(t['hi'], 0.9), 2)
    kinds = {}
    for r in rows:
        kinds[r['kind']] = kinds.get(r['kind'], 0) + 1
    return jsonify({'rows': rows[-60:][::-1], 'n': len(rows), 'labeled': sum(1 for r in rows if r.get('label')),
                    'kinds': kinds, 'live': detector.ov.counts, 'table': table, 'suggest_conf': sug, 'conf': cfg['conf'],
                    'floor': cfg['open_vocab'].get('main_floor', 0.25)})


@app.post('/api/ov/review/label')
def api_ov_review_label():
    b = body()
    if b.get('label') not in ('ours', 'yoloe', 'none', None):
        return jsonify({'ok': False, 'msg': 'label: ours / yoloe / none'})
    p = P('ov_review', 'labels.json')
    lab = load_json(p, {})
    lab[os.path.basename(b.get('file', ''))] = b.get('label')
    save_json(p, lab)
    return jsonify({'ok': True, 'msg': '표시 저장'})


@app.get('/ov_review/<path:f>')
def ov_review_file(f):
    return send_from_directory(P('ov_review'), os.path.basename(f))


@app.get('/api/material_custom')
def api_material_custom():
    return jsonify({'custom': cfg.get('material_custom', []), 'migrated': MATERIAL_MIGRATED,
                    'old': cfg.get('material_rules_old')})


@app.post('/api/material_custom')
def api_material_custom_set():
    rules = body().get('custom')
    if not isinstance(rules, list) or any(not (isinstance(r, list) and len(r) == 2 and r[1] in ('paper', 'vinyl', 'plastic')) for r in rules):
        return jsonify({'ok': False, 'msg': '형식: [["단어", "paper|vinyl|plastic"], ...]'})
    cfg.data['material_custom'] = rules
    cfg.save()
    return jsonify({'ok': True, 'msg': f'팀 규칙 {len(rules)}개 저장 (가장 먼저 적용)'})


@app.post('/api/material_test')
def api_material_test():
    names = [n.strip() for n in str(body().get('names', '')).split(',') if n.strip()]
    rows = [{'name': n, 'material': core.material_of(n, cfg), 'final': category_of(n)} for n in names]
    KO = {'paper': '종이', 'vinyl': '비닐', 'plastic': '플라스틱', None: '모름'}
    return jsonify({'ok': True, 'rows': rows, 'msg': ' · '.join(f"{r['name']} → {KO[r['material']]}"
                                                                 + ('' if r['material'] else f" (기본 {KO.get(r['final'])})") for r in rows)})


@app.get('/api/ov/status')
def api_ov_status():
    ov = detector.ov
    return jsonify({'enabled': cfg['open_vocab'].get('enabled'), 'loaded': ov.model is not None, 'error': ov.error,
                    'ms': round(ov.ms), 'model': cfg['open_vocab']['model'],
                    'prompts': cfg['open_vocab'].get('prompts', {})})


@app.post('/api/ov/test')
def api_ov_test():
    """예비 인식기를 지금 위 카메라 화면에 한 번 실행 (켜지 않아도 시험 가능)"""
    cam = cfg['detect_camera']
    raw = cams[cam].get()
    if raw is None:
        return jsonify({'ok': False, 'msg': '카메라 화면이 없어요'})
    img = calib[cam].undistort(raw)
    ov = detector.ov
    ov.last.pop('test', None)
    try:
        dets = ov.detect(img, 'test')
    except Exception as e:
        return jsonify({'ok': False, 'msg': f'오류: {e}'})
    if ov.model is None:
        return jsonify({'ok': False, 'msg': ov.error or '모델 로드 실패'})
    main = detector._detect(img)
    rows = []
    for d in dets:
        best = max([(core.box_iou(d['box'], m['box']), m) for m in main] or [(0, None)], key=lambda t: t[0])
        rows.append({'name': d['name'], 'conf': round(d['conf'], 2), 'material': d['material'],
                     'main': best[1]['name'] if best[1] is not None and best[0] >= 0.3 else None,
                     'main_conf': round(best[1]['conf'], 2) if best[1] is not None and best[0] >= 0.3 else None})
    return jsonify({'ok': True, 'rows': rows, 'msg': f"예비 인식 {len(rows)}개 ({ov.ms:.0f}ms) — 우리 모델 {len(main)}개"})


@app.post('/api/jointlog/stop')
def api_jointlog_stop():
    r = body().get('result')          # 'success' / 'fail' / 없음
    msg = jointlog.stop({'success': True, 'fail': False}.get(r))
    state_msg(msg)
    return jsonify({'ok': True, 'msg': msg})


@app.post('/api/jointlog/mark')
def api_jointlog_mark():
    msg = jointlog.mark(body().get('event', '실패'), body().get('note', ''))
    state_msg(msg)
    return jsonify({'ok': True, 'msg': msg})


@app.get('/download/jointlog/<name>.zip')
def dl_jointlog(name):
    d = os.path.join(JOINT_LOG_DIR, os.path.basename(name))
    if not os.path.isdir(d):
        return 'not found', 404
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as z:
        for root, _, files in os.walk(d):
            for f in files:
                full = os.path.join(root, f)
                z.write(full, os.path.relpath(full, JOINT_LOG_DIR))
    buf.seek(0)
    return send_file(buf, mimetype='application/zip', as_attachment=True, download_name=f'{name}.zip')


# ---- 12-11 X: 집기 시도 자동 기록 (ik_episodes) 목록·다운로드
IK_EP_DIR = P('ik_episodes')


def _zip_dirs(dirs, base, images=True):
    import tempfile
    tf = tempfile.NamedTemporaryFile(suffix='.zip', delete=False)
    tf.close()
    with zipfile.ZipFile(tf.name, 'w', zipfile.ZIP_STORED) as z:
        for d in dirs:
            for root, _, files in os.walk(d):
                for f in files:
                    if not images and f.lower().endswith(('.jpg', '.png', '.avi', '.mp4')):
                        continue
                    full = os.path.join(root, f)
                    z.write(full, os.path.relpath(full, base))
    return tf.name


@app.get('/download/ik_episodes/<name>.zip')
def dl_ik_episode(name):
    d = os.path.join(IK_EP_DIR, os.path.basename(name))
    if not os.path.isdir(d):
        return 'not found', 404
    return send_file(_zip_dirs([d], IK_EP_DIR), mimetype='application/zip', as_attachment=True, download_name=f'{name}.zip')


@app.get('/download/ik_episodes_all.zip')
def dl_ik_episodes_all():
    images = request.args.get('images', '1') != '0'
    ds = sorted(glob.glob(os.path.join(IK_EP_DIR, 'ep_*')))
    if not ds:
        return 'no episodes', 404
    nm = 'ik_episodes_' + datetime.now().strftime('%m%d_%H%M') + ('' if images else '_csv')
    return send_file(_zip_dirs(ds, IK_EP_DIR, images), mimetype='application/zip', as_attachment=True, download_name=nm + '.zip')


@app.get('/ik_episodes')
def page_ik_episodes():
    import html as _h
    rows = []
    for d in sorted(glob.glob(os.path.join(IK_EP_DIR, 'ep_*')), reverse=True):
        m = load_json(os.path.join(d, 'meta.json'), {})
        at = m.get('attempt') or {}
        n = os.path.basename(d)
        so = m.get('start_obj') or {}
        ok = m.get('success')
        rows.append('<tr>' + ''.join(f'<td>{_h.escape(str(v))}</td>' for v in (
            n, m.get('object'), at.get('method') or m.get('method'), '성공' if ok else ('실패' if ok is False else '저장 중'),
            at.get('stage') or '', at.get('sec') or m.get('seconds'), m.get('frames'), m.get('fps'),
            f"{so.get('x')}, {so.get('y')}" if so else '')) + f'<td><a href="/download/ik_episodes/{_h.escape(n)}.zip">zip</a></td></tr>')
    body_ = ('<html><head><meta charset="utf-8"><title>집기 시도 기록</title><style>body{font-family:sans-serif;margin:16px}'
             'td,th{border:1px solid #ccc;padding:4px 8px;font-size:13px}table{border-collapse:collapse}</style></head><body>'
             f'<h2>집기 시도 기록 (ik_episodes) · {len(rows)}개</h2>'
             '<p><a href="/download/ik_episodes_all.zip">전체 받기 (사진 포함)</a> · '
             '<a href="/download/ik_episodes_all.zip?images=0">전체 받기 (CSV·meta 만, 가벼움)</a></p>'
             '<table><tr><th>이름</th><th>물체</th><th>방식</th><th>결과</th><th>단계</th><th>초</th><th>프레임</th><th>fps</th><th>시작 위치</th><th></th></tr>'
             + ''.join(rows) + '</table></body></html>')
    return Response(body_, mimetype='text/html')



# ---- 설정
@app.get('/api/config')
def api_config_get():
    return jsonify(cfg.data)


@app.post('/api/config')
def api_config_set():
    new = body()
    old_model = cfg['model_path']
    cfg.update(new)
    for c in calib.values():
        c._maps = None
    core.set_jpeg_quality(cfg.get('jpeg_quality', 90))
    if cfg['model_path'] != old_model:
        detector.load()
    return jsonify({'ok': True, 'msg': '설정 저장' + (' + 모델 다시 불러옴' if cfg['model_path'] != old_model else '')})


@app.post('/api/work_area/detect')
def api_work_area_detect():
    """검정 작업판 자동 찾기 (팔은 초기 자세로 비킨 상태) → 꼭짓점을 테이블 cm 로 저장"""
    cal = calib['top']
    if cal.H is None:
        return jsonify({'ok': False, 'msg': '좌표 변환(캘리브레이션 2단계)이 먼저 필요해요'}), 400
    raw = cams['top'].get()
    if raw is None:
        return jsonify({'ok': False, 'msg': '위 카메라 화면이 없어요'}), 400
    img = cal.undistort(raw)
    wa = cfg.get('work_area') or {}
    seeds = [cal.table_to_px(float(a), float(b)) for a, b in (wa.get('seeds_cm') or [[15, 0]])]
    seeds = [q for q in seeds if q is not None]
    poly = find_mat(img, seeds, wa.get('erode_px', 13))
    if poly is None:
        return jsonify({'ok': False, 'msg': '작업판을 못 찾았어요 — 팔을 초기 자세로 비키고, 판 위 물체를 줄이고 다시 (또는 꼭짓점 직접 입력)'})
    pts = [cal.px_to_table(float(u), float(v)) for u, v in poly]
    pts = [[round(p[0], 1), round(p[1], 1)] for p in pts if p is not None]
    if len(pts) < 3:
        return jsonify({'ok': False, 'msg': '작업판 꼭짓점을 테이블 좌표로 못 바꿨어요'})
    area = 0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1])))
    with core.json_lock(cfg.path):
        cfg.data.setdefault('work_area', {})['poly_cm'] = pts
        cfg.save()
    return jsonify({'ok': True, 'poly_cm': pts, 'msg': f'작업판 저장: 꼭짓점 {len(pts)}개, 넓이 {area:.0f}cm² — 위 카메라 화면의 연두색 선이 판 가장자리와 맞는지 확인하세요'})


@app.post('/api/work_area/set')
def api_work_area_set():
    """작업판 꼭짓점 직접 입력 [[x,y],...] (cm) / 빈 값이면 지움 (→ 팔이 닿는 곳 모두)"""
    p = body().get('poly_cm')
    if p:
        try:
            p = [[float(a), float(b)] for a, b in p]
        except (TypeError, ValueError):
            return jsonify({'ok': False, 'msg': '형식: [[x, y], [x, y], ...] (cm, 3개 이상)'}), 400
        if len(p) < 3:
            return jsonify({'ok': False, 'msg': '꼭짓점은 3개 이상'}), 400
    with core.json_lock(cfg.path):
        cfg.data.setdefault('work_area', {})['poly_cm'] = p or None
        cfg.save()
    return jsonify({'ok': True, 'msg': f'작업판 꼭짓점 {len(p)}개 저장' if p else '작업판 지움 → 팔이 닿는 곳 모두 대상'})


@app.post('/api/center_frac/fit')
def api_center_frac_fit():
    """물체 중심 높이 보정: 물체를 자로 잰 자리(x, y)에 두고 → 높이 보정 비율을 거꾸로 계산해 물체별로 저장 (여러 번 = 중앙값)"""
    b = body()
    try:
        i, xt, yt = int(b['index']), float(b['x']), float(b['y'])
    except (KeyError, TypeError, ValueError):
        return jsonify({'ok': False, 'msg': '물체 번호와 자로 잰 x, y 를 넣어 주세요'}), 400
    with vision.lock:
        objs = [dict(o) for o in vision.objects]
    if not (0 <= i < len(objs)) or objs[i].get('is_zone') or not objs[i].get('xy0'):
        return jsonify({'ok': False, 'msg': f'{i}번 물체가 없어요 (색종이 제외, 좌표 변환 필요)'}), 400
    o = objs[i]
    cal = calib['top']
    f = cams['top'].get()
    cam_xy = cal.camera_xy((f.shape[1], f.shape[0])) if f is not None else None
    h = float(o.get('eff_height') or class_cfg(o['name']).get('height', 0))
    Hc = cam_height()
    if cam_xy is None or h < 1.0:
        return jsonify({'ok': False, 'msg': '카메라 기준점이 없거나 물체 높이가 1cm 미만이라 보정할 게 없어요'}), 400
    d0 = np.array(o['xy0']) - np.array(cam_xy)
    dt = np.array([xt, yt]) - np.array(cam_xy)
    if float(d0 @ d0) < 4.0:
        return jsonify({'ok': False, 'msg': '물체가 카메라 바로 아래(2cm 이내)라 비율을 잴 수 없어요 — 가장자리 쪽에 놓고 다시'}), 400
    sc = float(dt @ d0) / float(d0 @ d0)            # 보정 배율 = (Hc - h·f) / Hc
    frac = (1.0 - sc) * Hc / h
    if not (-0.3 <= frac <= 1.5):
        return jsonify({'ok': False, 'msg': f'계산된 비율 {frac:.2f} 이 이상해요 — 자로 잰 값·물체 번호·camera_height_cm 를 확인하세요'}), 400
    smp = dict(cfg.get('center_h_frac_samples') or {})
    lst = (smp.get(o['name']) or [])[-9:] + [round(frac, 3)]
    smp[o['name']] = lst
    by = dict(cfg.get('center_h_frac_by') or {})
    by[o['name']] = round(float(np.median(lst)), 3)
    cfg.update({'center_h_frac_samples': smp, 'center_h_frac_by': by})
    err_before = float(np.hypot(*(np.array([o['x'], o['y']]) - np.array([xt, yt]))))
    return jsonify({'ok': True, 'frac': by[o['name']], 'n': len(lst),
                    'msg': f"{o['name']}: 이번 {frac:.2f} → 저장 {by[o['name']]:.2f} (측정 {len(lst)}번 중앙값) · 보정 전 오차 {err_before:.1f}cm"})


@app.post('/api/center_frac/reset')
def api_center_frac_reset():
    with core.json_lock(cfg.path):           # update 는 사전을 합치기만 해서 비울 수 없음 → 직접 비우고 저장
        cfg.data['center_h_frac_samples'] = {}
        cfg.data['center_h_frac_by'] = {}
        cfg.save()
    return jsonify({'ok': True, 'msg': '물체별 중심 높이 비율 초기화 (기본값 사용)'})


@app.post('/api/model/reload')
def api_model_reload():
    detector.load()
    return jsonify({'ok': not detector.error, 'msg': detector.error or f'모델 로드: {detector.names}'})


# ----------------------------------------------------------------------------- 12-09 시험 화면 녹화
# 자동 분류·모의 시험·집기 시험(auto.running) 동안 위·손목 카메라를 mp4 2개로 녹화 → 끝나면 H.264 로 바꿔 브라우저에서 재생 가능.
# 프레임마다 Pi 시각(runs.jsonl 의 when 과 같은 시계, 0.1초)을 글자로 넣어 로그와 맞춰 봄. 최근 keep(5)회만 남기고 오래된 건 지움.
TESTVID_DIR = P('test_videos')


class TestVideo(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.on, self.sinks, self.name, self.t_idle, self.t_on, self.last = False, {}, None, None, None, None
        self.conv_lock = threading.Lock()

    def _c(self):
        return cfg.get('test_video') or {}

    def _start(self):
        os.makedirs(TESTVID_DIR, exist_ok=True)
        self.name = time.strftime('%Y%m%d_%H%M%S')
        fps = max(2.0, float(self._c().get('fps', 10)))
        self.sinks = {k: core.VideoSink(os.path.join(TESTVID_DIR, f'{self.name}_{k}.tmp.mp4'), codec='mp4v', fps=fps)
                      for k in ('top', 'wrist')}
        self.on, self.t_idle, self.t_on = True, None, time.time()

    def _stop(self):
        sinks, name = self.sinks, self.name
        self.sinks, self.on, self.last = {}, False, name
        for s in sinks.values():
            try:
                s.close()
            except Exception:
                pass
        threading.Thread(target=self._convert, args=(name,), daemon=True).start()

    def _convert(self, name):
        """mp4v(브라우저 재생 안 됨) → H.264 mp4. ffmpeg 없거나 실패하면 원본 이름만 바꿔 둠"""
        import subprocess
        with self.conv_lock:
            for k in ('top', 'wrist'):
                src = os.path.join(TESTVID_DIR, f'{name}_{k}.tmp.mp4')
                dst = os.path.join(TESTVID_DIR, f'{name}_{k}.mp4')
                if not os.path.exists(src) or os.path.getsize(src) < 1000:
                    try:
                        os.remove(src)
                    except OSError:
                        pass
                    continue
                ok = False
                try:
                    r = subprocess.run(['nice', '-n', '15', 'ffmpeg', '-y', '-loglevel', 'error', '-i', src, '-c:v', 'libx264',
                                        '-preset', 'veryfast', '-crf', str(int(self._c().get('crf', 28))), '-pix_fmt', 'yuv420p',
                                        '-movflags', '+faststart', dst], timeout=600)
                    ok = r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 1000
                except Exception:
                    ok = False
                try:
                    if ok:
                        os.remove(src)
                    else:
                        os.replace(src, dst)
                except OSError:
                    pass
            for k in ('top', 'wrist'):
                for f_ in (f'{name}_{k}.tmp_video.json', f'{name}_{k}_video.json'):
                    try:
                        os.remove(os.path.join(TESTVID_DIR, f_))
                    except OSError:
                        pass
            self._prune()

    def _prune(self):
        keep = max(1, int(self._c().get('keep', 5)))
        try:
            fs = [f for f in os.listdir(TESTVID_DIR) if f.endswith('.mp4') and '.tmp.' not in f]
        except OSError:
            return
        names = sorted({f.rsplit('_', 1)[0] for f in fs})
        alls = os.listdir(TESTVID_DIR)
        for n in names[:-keep]:
            for f in alls:
                if f.startswith(n + '_'):
                    try:
                        os.remove(os.path.join(TESTVID_DIR, f))
                    except OSError:
                        pass

    def run(self):
        while True:
            fps = max(2.0, float(self._c().get('fps', 10)))
            try:
                act = bool(self._c().get('enabled', True)) and not args.sim and auto.running
                if act and not self.on:
                    self._start()
                if self.on:
                    if act:
                        self.t_idle = None
                    else:
                        self.t_idle = self.t_idle or time.time()
                    too_long = time.time() - self.t_on > 60.0 * float(self._c().get('max_min', 12))
                    if too_long or (self.t_idle and time.time() - self.t_idle > float(self._c().get('tail_s', 3.0))):
                        self._stop()
                if self.on:
                    now = time.time()
                    stamp = time.strftime('%H:%M:%S', time.localtime(now)) + f'.{int(now * 10) % 10}'
                    for k, s in list(self.sinks.items()):
                        img = cams[k].get()
                        if img is None:
                            continue
                        if img.shape[0] != 480 or img.shape[1] != 640:
                            img = cv2.resize(img, (640, 480))
                        txt = f'{stamp} {k}'
                        cv2.putText(img, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
                        cv2.putText(img, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
                        s.put(img)
            except Exception:
                time.sleep(1.0)
            time.sleep(1.0 / fps)


testvideo = TestVideo()
testvideo.start()


if __name__ == '__main__':
    print(f'대시보드: http://127.0.0.1:{args.port}  (sim={args.sim or arm.sim})')
    state_msg('서버 시작 · 모터 ' + ('활성' if arm.enabled else '정지 (화면에서 활성화)'))
    if cfg.get('move_to_init_on_start') and cfg['init_pose'] in poses() and arm.enabled:
        print(' 초기 자세로 이동:', poses()[cfg['init_pose']])
        arm.write6(poses()[cfg['init_pose']], 2000)
    for e in [arm.error, cams['wrist'].error, cams['top'].error, detector.error]:
        if e:
            print(' !', e)
    app.run(host='127.0.0.1', port=args.port, threaded=True, debug=False)
