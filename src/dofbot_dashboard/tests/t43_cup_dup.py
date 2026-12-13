# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t43')
os.makedirs(WORK + '/data_t43', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; V = app.vision
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
V.enabled = False
time.sleep(1.0)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
print('== 요플레 자세: 선 컵 = 사각형, 누운 컵 = T자 (원래 비율 화면)')
cal = app.calib['top']
img = np.full((480, 640, 3), 60, np.uint8)
cam_xy = cal.camera_xy((640, 480)); cam = (cam_xy[0], cam_xy[1], float(cfg['camera_height_cm']))
g = app.cup_geom('yogurt_cup')
import cv2
def cup_det(kind, cxy, ang):
    sh = core.cup_shapes(kind, np.array(cxy, float), ang, cam, g)
    lo = np.array(cxy) - 10; m = core._raster_union(sh, lo, np.array([200, 200]), 0.1)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    Pc = cs[0].reshape(-1, 2)[::3] * 0.1 + lo
    px = np.array([cal.table_to_px(float(a), float(b)) for a, b in Pc])
    return {'name': 'yogurt_cup', 'conf': 0.9, 'poly': px.tolist(),
            'box': [float(px[:, 0].min()), float(px[:, 1].min()), float(px[:, 0].max()), float(px[:, 1].max())]}
def angd(a, b): return abs((a - b + 180) % 360 - 180)
bad = []
for cxy in ([17, 4], [22, -8], [14, 9]):
    for ang in (0, 40, 125, 200, 290):
        o = V.obj_from_det(cup_det('lying', cxy, ang), img, cal, 'top', cam_xy, None, [])
        if not (o['lying'] and o.get('lying_cup') and angd(o['axis_table'], ang) <= 10):
            bad.append((cxy, ang, o.get('cup'), o.get('axis_table')))
chk('1 누운 컵 (3곳 × 5방향) → 누운 컵 + 입구→바닥 방향 ±10°', not bad, bad[:2])
o = V.obj_from_det(cup_det('lying', [17, 4], 40), img, cal, 'top', cam_xy, None, [])
gs = o.get('grasp_shift'); rim = None
chk('2 손가락은 컵 축에 수직(옆-옆): 손목 축 = 컵 축', angd(o['axis_table'], 40) <= 10, o['axis_table'])
gx, gy = o['x'] + gs[0], o['y'] + gs[1]
along = (gx - o['x']) * math.cos(math.radians(40)) + (gy - o['y']) * math.sin(math.radians(40))
chk('3 쥐는 점 = 몸통 (입구 테두리에서 바닥 쪽), 높이 = 몸통 가운데', o['eff_grasp_z'] < 3.5 and o['eff_height'] >= 6.5 and o.get('grip_w') and 4.8 < o['grip_w'] < 5.4,
    (o['eff_grasp_z'], o['eff_height'], o.get('grip_w'), gs))
chk('4 벌림 = 거의 최대 (몸통 약 5.1cm > 기본 5.09cm)', o.get('grip_open') == 10.0 and core.grip_geom(10)[0] - o['grip_w'] > 0.5, core.grip_geom(10))
cc_ = dict(app.class_cfg('yogurt_cup'), round=False, height=o['eff_height'], grasp_z=o['eff_grasp_z'])
plan = app.grasp_plan(o, cc_, True)
chk('5 누운 컵은 벽 잡기(wall) 계획 안 씀', plan['id'] != 'wall', plan)
for kind, want in (('upright', 'upright'), ('inverted', 'inverted')):
    okk = True
    for cxy in ([17, 4], [22, -8], [12, 7]):
        for ang in (0, 30, 70):
            o2 = V.obj_from_det(cup_det(kind, cxy, ang), img, cal, 'top', cam_xy, None, [])
            if o2['lying'] or (o2.get('cup') or {}).get('pose') != 'standing':
                okk = False; print('  ', kind, cxy, ang, o2.get('cup'))
    chk(f'6 {kind} 컵 → 서 있음 (누움 아님)', okk)
o3 = V.obj_from_det(cup_det('inverted', [17, 4], 20), img, cal, 'top', cam_xy, None, [])
cc3 = dict(app.class_cfg('yogurt_cup'))
p3 = app.grasp_plan(dict(o3, cup=dict(o3['cup'], kind='inverted')), cc3, False)
chk('7 뒤집힌 컵 → 비스듬히 몸통 옆-옆 (11-30, 실패 시 inv_body), 거의 최대 벌림', p3['id'] == 'tilt' and p3['alts'][1] == 'inv_body' and p3['open'] == 10.0 and p3['grasp_z'] < 5.5, p3)
p3b = app.grasp_plan(dict(o3, cup=dict(o3['cup'], kind='inverted')), cc3, False, ('tilt',))
chk('7b 비스듬히 실패 뒤 → 위쪽 몸통 수직 (inv_body)', p3b['id'] == 'inv_body' and p3b['open'] == 10.0, p3b)
print('== 같은 이름 중복 바로잡기 · 빠진 종류 다시 찾기')
cfg.update({'exam_set': 'full', 'one_each': {'enabled': False}})
mk = lambda nm, x, y, conf, u: {'name': nm, 'category': app.category_of(nm), 'conf': conf, 'x': x, 'y': y, 'u': u, 'v': 240, 'box': [u - 20, 220, u + 20, 260],
                                'aspect': 1.2, 'xy0': [x, y], 'in_workspace': True}
V.last_ctx = (img, app.calib['top'], 'top', cam_xy, None, [])
od0 = app.detector.detect
def low_det(im, conf=None, cam='?', src=None):        # 같은 자리 낮은 문턱 재인식: x>300 자리는 종이공 0.31 (요플레 0.55 에 가려졌던 이름)
    return [{'name': 'yogurt_cup', 'conf': 0.55, 'box': [380, 220, 420, 260], 'alt': [{'name': 'paper_ball', 'conf': 0.31}, {'name': 'carton', 'conf': 0.12}]}]
app.detector.detect = low_det
V.zoom_detect = lambda img, box, conf=None, pad=None: []
six = ['carton', 'snack_wrapper', 'vinyl_bag', 'yakult']
out = [mk('yogurt_cup', 16, 0, 0.9, 200), mk('yogurt_cup', 18, 6, 0.55, 400)] + [mk(n, 14 + i, -8 + 3 * i, 0.8, 50 + 30 * i) for i, n in enumerate(six)]
fx = V.dup_fix(out, img)
chk('7 6개 중 요플레가 2개: 신뢰도 높은 쪽만 요플레, 나머지는 안 나온 이름(종이공) 중 그 자리 신뢰도로', out[0]['name'] == 'yogurt_cup' and out[1]['name'] == 'paper_ball' and out[1]['category'] == 'paper'
    and out[1]['dup_fix']['score'] == 0.31, [(o['name'], o.get('dup_fix')) for o in out[:2]])
app.detector.detect = lambda im, conf=None, cam='?', src=None: []
out = [mk('yogurt_cup', 16, 0, 0.9, 200), mk('yogurt_cup', 18, 6, 0.55, 400)] + [mk(n, 14 + i, -8 + 3 * i, 0.8, 50 + 30 * i) for i, n in enumerate(six)]
V.dup_fix(out, img)
chk('8 근거가 없어도 안 나온 이름이 하나뿐이면 그 이름 (소거법)', out[1]['name'] == 'paper_ball' and '소거법' in out[1]['dup_fix']['by'], out[1].get('dup_fix'))
out = [mk('vinyl_bag', 16, 0, 0.9, 200), mk('vinyl_bag', 18, 6, 0.55, 400), mk('vinyl_bag', 18, -6, 0.5, 100), mk('yakult', 15, 8, 0.8, 300)]
V.dup_fix(out, img)
chk('9 근거 없고 안 나온 이름이 여럿이면 이름은 두고 중복 표시만', [o['name'] for o in out[:3]] == ['vinyl_bag'] * 3 and out[1].get('dup') and out[2].get('dup'))
app.detector.detect = od0
cfg.update({'exam_set': 'small'})
cur = [mk('yakult', 16, 0, 0.9, 200), mk('vinyl_bag', 18, 6, 0.8, 400)]      # 종이가 빠짐 (small: 재질별 1개)
calls = {}
od = app.detector.detect
def fake_detect(im, conf=None, cam='?', src=None):
    calls['conf'] = conf
    return [{'name': 'carton', 'conf': 0.18, 'box': [290, 160, 340, 210], 'poly': [[290, 160], [340, 160], [340, 210], [290, 210]]},
            {'name': 'yakult', 'conf': 0.2, 'box': [180, 220, 220, 260]}]
app.detector.detect = fake_detect
V.zoom_detect = lambda img, box, conf=None, pad=None: [('carton', 0.55, {'name': 'carton', 'conf': 0.55, 'box': box, 'poly': [[290, 160], [340, 160], [340, 210], [290, 210]]})]
add = V.recover_missing(cur, img)
chk('10 빠진 재질(종이)만 낮은 문턱으로 다시 찾아 확대 재검출로 확인', len(add) == 1 and add[0]['name'] == 'carton' and add[0].get('recovered') and calls.get('conf') == 0.1,
    [(a['name'], a.get('recovered')) for a in add])
add2 = V.recover_missing(cur + add, img)
chk('11 시험 수(3)를 채우면 더 안 찾음', add2 == [])
cfg.update({'rules': {'recover_missing': False}})
chk('12 규칙 끄면 안 함', V.recover_missing(cur, img) == [])
app.detector.detect = od
print('== 누운 컵 집기 흐름 (시뮬)')
app.detector.detect = od0
A = app.auto; arm = app.arm
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.ZONES['plastic'] = {'x': 14.0, 'y': -14.0, 'ts': time.time() + 1e6, 'name': 'red_zone', 'len_cm': 5, 'wid_cm': 5}
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True
A.choose_policy = lambda n, excl, rec: None
opens = []
oop = A.open_grip
def og_(openg, ms=400):
    opens.append(openg); return oop(openg, ms)
A.open_grip = og_
cfg.update({'grip_full': {'enabled': False}})      # 11-30 3차 기본(끝까지 닫기)을 끄고 예전 확실히 쥐기 기준 확인
ol = V.obj_from_det(cup_det('lying', [18, 3], 40), img, cal, 'top', cam_xy, None, [])
rec = A.pick_one(dict(ol), 'bin')
chk('8 누운 컵: 손목 보정 뒤 몸통 쥐는 점으로 이동 + 거의 최대 벌림', rec.get('lying_cup') and rec.get('finger_shift') == [round(ol['grasp_shift'][0], 2), round(ol['grasp_shift'][1], 2)]
    and 10.0 in opens and rec.get('ok'), (rec.get('finger_shift'), ol.get('grasp_shift'), opens[:3], rec.get('stage')))
chk('9 확실히 쥐기 기준 = 몸통 지름', (rec.get('grip_auto') or {}).get('why', '').startswith('몸통 지름'), rec.get('grip_auto'))
cfg.update({'grip_full': {'enabled': True}})
# 애매한 컵 → 손목 카메라: T자 → 누운 컵 계획 적용
ou = dict(ol, lying=False, pose_unsure=True, lying_cup=None, grasp_shift=None, grip_open=None, grip_w=None)
def fake_wrist(shape):
    def f(frame, cam=None, src=None):
        if cam != 'wrist':
            return od0(frame, cam=cam, src=src)
        if shape == 'T':
            poly = [[250, 180], [270, 180], [270, 205], [380, 215], [380, 265], [270, 275], [270, 300], [250, 300]]
        else:
            poly = [[260, 180], [380, 180], [380, 300], [260, 300]]
        return [{'name': 'yogurt_cup', 'conf': 0.9, 'box': [250, 180, 380, 300], 'poly': poly}]
    return f
app.detector.detect = fake_wrist('T')
r = A.wrist_pose_check(dict(ou), {})
chk('10 애매한 컵 + 손목에서 T자 → 누운 컵 (몸통 옆-옆 계획)', r['lying'] and r.get('lying_cup') and r.get('grip_open') == 10.0, (r.get('lying'), r.get('lying_cup')))
app.detector.detect = fake_wrist('sq')
r = A.wrist_pose_check(dict(ou), {})
chk('11 애매한 컵 + 손목에서 사각형 → 선 컵', not r['lying'] and not r.get('pose_unsure'))
app.detector.detect = od0
A.open_grip = oop; A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
