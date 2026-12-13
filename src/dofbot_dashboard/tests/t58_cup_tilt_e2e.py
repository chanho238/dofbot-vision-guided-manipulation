# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-01 요플레 비스듬히 잡기 끝-끝 검증: 화면 마스크 → 자세 판정 → pick_one 계획 (입구 위 = 벽, 누움 = 몸통 옆-옆, 그 밖 = 비스듬히)
import sys, os, time, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t58')
os.makedirs(WORK + '/data_t58', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; V = app.vision; A = app.auto; arm = app.arm
V.enabled = False
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(0.8)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
cal = app.calib['top']
cam_xy = cal.camera_xy((640, 480)); cam = (cam_xy[0], cam_xy[1], float(cfg['camera_height_cm']))
g = app.cup_geom('yogurt_cup')
def cup_det(kind, cxy, ang):
    sh = core.cup_shapes(kind, np.array(cxy, float), ang, cam, g)
    lo = np.array(cxy) - 10; m = core._raster_union(sh, lo, np.array([200, 200]), 0.1)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    Pc = cs[0].reshape(-1, 2)[::3] * 0.1 + lo
    px = np.array([cal.table_to_px(float(a), float(b)) for a, b in Pc])
    return {'name': 'yogurt_cup', 'conf': 0.9, 'poly': px.tolist(),
            'box': [float(px[:, 0].min()), float(px[:, 1].min()), float(px[:, 0].max()), float(px[:, 1].max())]}
def img_for(kind, det=None):
    im = np.full((480, 640, 3), 60, np.uint8)
    if det is None or kind == 'lying':
        return im
    P = np.array(det['poly'], np.int32)
    cv2.fillPoly(im, [P], (150, 150, 150))
    rect = cv2.minAreaRect(P.astype(np.float32))
    cv2.circle(im, (int(rect[0][0]), int(rect[0][1])), max(2, int(min(rect[1]) * 0.22)), (110, 110, 110) if kind == 'upright' else (185, 185, 185), -1)
    return im      # 입구 위 = 가운데 어두움(속), 뒤집힘 = 가운데 밝음(바닥)
for cat, (x, y) in {'paper': (14, 14), 'vinyl': (14, -14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
A._begin(False, True, 'test'); A.holding = lambda cc_, g_: True; A.choose_policy = lambda n, excl, rec: None
def run(o):
    return A.pick_one(dict(o), 'bin')
rows = []
for kind in ('upright', 'inverted', 'lying'):
    for cxy in ([17, 4], [21, -7], [13, 8]):
        for ang in (0, 60, 130):
            dd = cup_det(kind, cxy, ang)
            o = V.obj_from_det(dd, img_for(kind, dd), cal, 'top', cam_xy, None, [])
            o['u'], o['v'] = cal.table_to_px(*cxy)
            r = run(o)
            rows.append((kind, tuple(cxy), ang, (o.get('cup') or {}).get('kind'), bool(o.get('lying')), bool(o.get('pose_unsure')), r.get('plan'), r.get('stage')))
def plans(kind, judged=None):
    return [r for r in rows if r[0] == kind and (judged is None or r[3] == judged)]
up = plans('upright'); inv = plans('inverted'); ly = plans('lying')
print('입구 위 판정:', [(r[3], r[5], r[6]) for r in up])
print('뒤집힘 판정:', [(r[3], r[5], r[6]) for r in inv])
print('누움 판정:', [(r[4], r[6]) for r in ly])
# 규칙: 판정이 '입구 위'면 벽, '뒤집힘'·'애매'면 비스듬히(tilt), 누움이면 몸통 옆-옆(tilt 아님)
viol = [r for r in rows if (r[4] and r[6] == 'tilt') or (not r[4] and r[5] and r[6] != 'tilt')
        or (not r[4] and not r[5] and r[3] != 'upright' and r[6] != 'tilt') or (not r[4] and not r[5] and r[3] == 'upright' and r[6] != 'wall')]
chk('1 판정별 계획이 규칙과 일치 (입구 위 확실=벽 / 뒤집힘·정역 미확정·애매=비스듬히 / 누움=옆-옆)', not viol, viol[:3])
chk('2 실제 뒤집힌 컵 9곳 모두 비스듬히 (벽 잡기로 가는 것 없음)', all(r[6] == 'tilt' for r in inv), [(r[3], r[6]) for r in inv])
chk('2b 실제 입구 위 컵 판정 = upright 가 대부분 (벽 잡기)', sum(r[3] == 'upright' and r[6] == 'wall' for r in up) >= 7, [(r[3], r[6]) for r in up])
chk('3 실제 누운 컵은 하나도 비스듬히 아님', all(r[6] != 'tilt' for r in ly), [r[6] for r in ly])
chk('4 실제 입구 위 컵: 비스듬히로 가는 것은 애매 판정뿐', all(r[6] != 'tilt' or r[5] or r[3] == 'inverted' for r in up), [(r[3], r[5], r[6]) for r in up])
print('== 붙어 있는(자세 애매) 요플레')
dd = cup_det('upright', [17, 4], 0)
o = V.obj_from_det(dd, img_for('upright', dd), cal, 'top', cam_xy, None, [])
o['cup'] = dict(o.get('cup') or {}, kind=None)
o2 = dict(o); o2['u'], o2['v'] = cal.table_to_px(17, 4); o2.pop('pose_unsure', None)
r0 = run(o2)
chk('4b 섰는데 정·역방향 미확정(kind 없음) → 벽 대신 비스듬히', r0.get('plan') == 'tilt', r0.get('plan'))
o['pose_unsure'] = {'why': '붙어 있음'}; o['u'], o['v'] = cal.table_to_px(17, 4)
r = run(o)
chk('5 애매 → 비스듬히 + 기록 "자세 애매 → 비스듬히 (요플레)"', r.get('plan') == 'tilt' and (r.get('pose_unsure') or {}).get('plan', '').startswith('비스듬히'), (r.get('plan'), r.get('pose_unsure')))
cfg.update({'tilt_grasp': {'cup_inverted': False}})
r = run(o)
chk('6 규칙 끄면 애매 → 위에서 수직', r.get('plan') == 'base', r.get('plan'))
cfg.update({'tilt_grasp': {'cup_inverted': True}})
A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
