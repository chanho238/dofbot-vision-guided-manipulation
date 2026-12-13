# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 11-30: 화면 핑크 선 = 실제 손가락 닫는 방향 / 첫 시도 = 기본 규칙 / 다시 시도해도 방향 그대로
import sys, os, time, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t53')
os.makedirs(WORK + '/data_t53', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; A = app.auto; V = app.vision; arm = app.arm
V.enabled = False
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
cfg.update({'camera_height_cm': 40.0})
time.sleep(1.0)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
cal = app.calib['top']; img = np.full((480, 640, 3), 50, np.uint8); cam_xy = cal.camera_xy((640, 480))
def det(name, poly):
    p = np.array(poly, float)
    return {'name': name, 'conf': 0.9, 'poly': p.tolist(), 'box': [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]}
def rect(cx, cy, w, h, ang):
    return cv2.boxPoints(((cx, cy), (w, h), ang)).tolist()
def closing_from_wrist(o, x, y, cc, gz):
    w, pg = app.grasp_wrist(x, y, o, cc, gz)
    yaw = math.degrees(math.atan2(y, x))
    _, c, _ = core.grip_frame(yaw, pg, w, cfg['kin'])
    return math.degrees(math.atan2(c[1], c[0])) % 180
def dang(a, b):
    return abs(((a - b) + 90) % 180 - 90)
print('== 1 핑크 선 방향 = 손목 명령이 만드는 손가락 방향')
cases = [('vinyl_bag', rect(300, 250, 140, 40, 30)), ('snack_wrapper', rect(360, 200, 120, 50, -50)),
         ('carton', rect(260, 300, 110, 60, 70)), ('yakult', rect(300, 260, 90, 38, 15)), ('yakult', rect(330, 220, 40, 40, 0)),
         ('paper_ball', rect(280, 230, 55, 50, 10))]
worst = 0
for nm, poly in cases:
    o = V.obj_from_det(det(nm, poly), img, cal, 'top', cam_xy, None, [])
    if 'x' not in o:
        continue
    lying = bool(o.get('lying'))
    _, cc = app.pose_of(nm, None)
    if lying:
        cc.update(height=o['eff_height'], grasp_z=o['eff_grasp_z'], round=False)
    gd = app.grip_dir_table(o)
    wd = closing_from_wrist(o, o['x'], o['y'], cc, cc['grasp_z'])
    worst = max(worst, dang(gd, wd)); print('  ', nm, 'lying' if lying else '', 'chord' if o.get('chord') else '', 'pink', gd, 'wrist', round(wd, 1))
chk('1 모든 물체 차이 ≤ 1°', worst <= 1.0, round(worst, 2))
print('== 2 화면에 핑크 선이 그려짐 (모든 물체)')
objs = [V.obj_from_det(det(nm, poly), img, cal, 'top', cam_xy, None, []) for nm, poly in cases]
out = app.draw_overlay(img, 'top', objs)
pink = int(((out[:, :, 0] == 255) & (out[:, :, 1] == 0) & (out[:, :, 2] == 255)).sum())
chk('2 핑크 픽셀 있음', pink > 200, pink)
print('== 3 pick_one: 첫 시도 기본 규칙, 다시 시도해도 방향 그대로')
for cat, (x, y) in {'paper': (14, 14), 'vinyl': (14, -14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True; A.choose_policy = lambda n, excl, rec: None
cfg.update({'use_variants': True})
for nm, poly in cases[:2]:
    o = V.obj_from_det(det(nm, poly), img, cal, 'top', cam_xy, None, [])
    r1 = A.pick_one(dict(o), 'bin')
    base_z = max(float(app.class_cfg(nm)['grasp_z']), float(cfg['grasp_min_z_cm']))   # 11-30: 모든 물체 하한 2cm
    chk(f'3 {nm}: 첫 시도 base · 집는 높이 = 기본 {base_z}', r1.get('variant') == 'base' and abs(r1.get('grasp_z', -9) - base_z) < 1e-6,
        (r1.get('variant'), r1.get('grasp_z')))
    r2 = A.pick_one(dict(o), 'bin', hint={'exclude': ['base']})
    chk(f'4 {nm}: 다시 시도도 손목 90°·옆 이동 없음, 방향 같음', r2.get('variant') not in ('rot90', 'along+', 'along-', 'edge+', 'edge-', 'knot')
        and dang(r2.get('grip_dir', 0), r1.get('grip_dir', 99)) < 1, (r2.get('variant'), r1.get('grip_dir'), r2.get('grip_dir')))
o = V.obj_from_det(det('carton', cases[2][1]), img, cal, 'top', cam_xy, None, [])
r3 = A.pick_one(dict(o), 'bin', hint={'exclude': ['base']})
chk('5 종이팩 다시 시도: 손목 90° 안 함', r3.get('variant') != 'rot90', r3.get('variant'))
cfg.update({'grip_fixed': {'enabled': False, 'base_first': False}})
o = V.obj_from_det(det('vinyl_bag', cases[0][1]), img, cal, 'top', cam_xy, None, [])
r4 = A.pick_one(dict(o), 'bin')
chk('6 규칙 끄면 예전처럼 (비닐 첫 시도 = 눌러 쥐기)', r4.get('variant') == 'press', r4.get('variant'))
cfg.update({'grip_fixed': {'enabled': True, 'base_first': True}})
chk('8 모든 물체 하한 2cm (제외 없음)', cfg['grasp_min_z_skip'] == [] and app.grasp_floor('snack_wrapper') == 2.0, cfg['grasp_min_z_skip'])
chk('7 테이블 닿기 감지 바닥 = 0.3cm', float(cfg['contact_grasp']['min_z']) >= 0.3, cfg['contact_grasp']['min_z'])
print('== 11-30 말랑한 물체: 서보만 빈손이면 옮기다 떨어뜨림 판정 안 함')
A.holding = lambda cc_, g: False
cfg.update({'grasp_verify': {'mode': 'lenient'}})
o = V.obj_from_det(det('vinyl_bag', cases[0][1]), img, cal, 'top', cam_xy, None, [])
r5 = A.pick_one(dict(o), 'bin')
chk('9 비닐: 서보 빈손이어도 완료 (떨어뜨림 아님)', r5.get('stage') != '옮기다 떨어뜨림' and r5.get('carry_soft_skip'), r5.get('stage'))
o = V.obj_from_det(det('carton', rect(300, 250, 70, 50, 30)), img, cal, 'top', cam_xy, None, [])
r6 = A.pick_one(dict(o), 'bin')
chk('10 종이팩(딱딱함): 서보 빈손이면 여전히 떨어뜨림', r6.get('stage') == '옮기다 떨어뜨림', r6.get('stage'))
A.holding = lambda cc_, g: True
A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
