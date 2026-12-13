# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t38')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; arm = app.arm; A = app.auto; c = app.app.test_client()
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)

print('== 1. 시험 세트')
chk('1a 기본 small: 3개, 재질별 1개', app.exam_n() == 3 and app.one_each_quota() == {'paper': 1, 'vinyl': 1, 'plastic': 1}, (app.exam_n(), app.one_each_quota()))
cfg.update({'exam_set': 'full'})
chk('1b full: 6개, 재질별 2개', app.exam_n() == 6 and app.one_each_quota() == {'paper': 2, 'vinyl': 2, 'plastic': 2})
st = c.get('/api/state').get_json()
chk('1c 화면 상태에 세트 표시', st.get('exam_set') == 'full' and st.get('exam_n') == 6)
cfg.update({'exam_set': 'small'})
chk('1d A/B 통계 완주 기준 = 세트 물체 수', app.ab_summary([]).get('full_n') == 3)

print('== 2. 중심 높이 보정')
chk('2a 기본 비율 0.6 (11-27 시뮬레이션 최적)', app.center_frac('yakult') == 0.6)
cfg.update({'center_h_frac_by': {'yakult': 0.7}}); chk('2b 물체별 실측 우선', app.center_frac('yakult') == 0.7)
r = c.post('/api/center_frac/reset').get_json(); chk('2c 초기화', app.center_frac('yakult') == 0.6 and cfg['center_h_frac_by'] == {})
# 높이 보정 공식: 마스크 중심을 높이 h·f 로 보고 카메라 바로 아래 쪽으로 당김 → 실제 위치 (h·f 높이 점의 시차 제거)
Hc = cfg['camera_height_cm']; cam = np.array([20.0, 0.0]); true = np.array([15.0, 10.0]); h = 9.0
for f_true in (0.4, 0.5, 0.65):
    seen = cam + (true - cam) * Hc / (Hc - h * f_true)          # h·f 높이 점이 화면에서 보이는 위치 (높이 0 평면)
    with app.vision.lock:
        app.vision.objects = [{'name': 'yakult', 'category': 'plastic', 'x': 0, 'y': 0, 'xy0': [float(seen[0]), float(seen[1])], 'eff_height': h, 'box': [0, 0, 1, 1]}]
    app.vision.enabled = False
    app.calib['top'].camera_xy = lambda sz, _c=cam: (float(_c[0]), float(_c[1]))
    rr = c.post('/api/center_frac/fit', json={'index': 0, 'x': float(true[0]), 'y': float(true[1])}).get_json()
    c.post('/api/center_frac/reset')
    chk(f'2d 실측 비율 {f_true} 되찾기', rr.get('ok') and abs(rr['frac'] - f_true) < 0.02, rr.get('msg'))
app.vision.enabled = True; del app.calib['top'].camera_xy
# 손목 보정 목표점 = 마스크 중심
poly = [[100, 100], [200, 100], [200, 130], [130, 130], [130, 200], [100, 200]]   # L 자: 박스 중심과 면적 중심이 다름
d = {'name': 'carton', 'box': [100, 100, 200, 200], 'poly': poly, 'conf': 0.9}
hit = app.pick_wrist_target([d], 'carton', (150, 150))
mg = core.mask_geometry(poly)
chk('2e 손목 보정이 박스 중심(150,150) 대신 마스크 중심', abs(hit[1][0] - mg[0]) < 1e-6 and abs(hit[1][1] - mg[1]) < 1e-6 and abs(hit[1][0] - 150) > 5, hit[1])
chk('2f 마스크 없으면 박스 중심', app.pick_wrist_target([{'name': 'x', 'box': [0, 0, 10, 20]}], 'x', (0, 0))[1] == (5.0, 10.0))

print('== 3. 자세·크기별 집기 계획')
gr = cfg['grasp_rules']; W = core.open_width_cm(cfg) - gr['margin_cm']; FL = core.finger_len_cm(cfg)
def P(name, wid, lying=False, y=5.0, excl=(), kind='upright'):
    cc = dict(app.class_cfg(name));
    if lying: cc['round'] = False
    # 12-01: 정·역방향을 못 정한 선 컵은 비스듬히 → 벽 잡기 계획 시험은 '입구 위가 확실한 컵'으로
    o_ = {'name': name, 'wid_cm': wid, 'y': y, 'x': 15}
    if name == 'yogurt_cup' and kind:
        o_['cup'] = {'kind': kind}
    return app.grasp_plan(o_, cc, lying, excl)
h_cup = app.class_cfg('yogurt_cup')['height']; big = 7.0 * Hc / (Hc - h_cup)
p = P('yogurt_cup', big)
chk('3a 넓은 컵(입구 위, 7cm) → 벽 잡기, 반지름만큼 옆으로, 테두리 아래', p['id'] == 'wall' and abs(abs(p['perp']) - 3.5) < 0.05 and abs(p['grasp_z'] - (h_cup - gr['wall_depth_cm'])) < 1e-6, p)
chk('3b 왼쪽 물체는 오른쪽으로(중심선 쪽) 이동', p['perp'] < 0 and P('yogurt_cup', big, y=-5)['perp'] > 0)
chk('3c 좁은 컵(뒤집힌 바닥 등 4cm) → 기본 (감싸 잡기)', P('yogurt_cup', 4.0)['id'] == 'base')
chk('3d 누운 컵 → 기본', P('yogurt_cup', big, lying=True)['id'] == 'base')
cfg.update({'tilt_grasp': {'enabled': False}})
pt = P('yakult', 4.0)
hy = app.class_cfg('yakult')['height']
chk('3e 선 야쿠르트(키 큰 원형, 비스듬히 잡기 끔) → 손가락 길이만큼만 내려가 위쪽', pt['id'] == 'tall' and abs(pt['grasp_z'] - max(app.class_cfg('yakult')['grasp_z'], hy - (FL - 0.5))) < 1e-6, pt)
cfg.update({'tilt_grasp': {'enabled': True}})
chk('3e2 비스듬히 잡기 켜면 tilt 가 먼저 (20cm)', app.grasp_plan({'wid_cm': 4.0, 'y': 0.0, 'x': 20.0, 'name': 'yakult'}, dict(app.class_cfg('yakult')), False)['id'] == 'tilt')
chk('3f 누운 야쿠르트 → 기본', P('yakult', 4.0, lying=True)['id'] == 'base')
chk('3g 넓은 종이팩: open_max 없으면 기본', P('carton', 7.0)['id'] == 'base')
cfg.update({'grasp_rules': {'open_max': 25}})
pw = P('carton', 7.0); chk('3h open_max 있으면 넓은 상자 → 최대로 열기', pw['id'] == 'wide' and pw['open'] == 25, pw)
chk('3i 좁은 종이팩 → 기본', P('carton', 3.5)['id'] == 'base')
pe = P('yogurt_cup', big, excl=('wall',)); chk('3j 실패한 계획은 빼고 기본으로 (다른 자세 가정)', pe['id'] == 'base' and pe.get('from') == 'wall', pe)
cfg.update({'grasp_rules': {'enabled': False}}); chk('3k 끄면 항상 기본', P('yogurt_cup', big)['id'] == 'base')
cfg.update({'grasp_rules': {'enabled': True, 'open_max': None}})

print('== 3-2. 집기에 적용')
for cat, (zx, zy) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': zx, 'y': zy, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 14, 'wid_cm': 12}
cfg.update({'use_variants': False, 'wrist_align': {'enabled': False}})
base_o = None
for _ in range(40):
    with app.vision.lock:
        base_o = next((dict(o) for o in app.vision.objects if o.get('pickable')), None)
    if base_o: break
    time.sleep(0.3)
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True; A.choose_policy = lambda n, excl, rec: None
seen = {}
od = A.descend
def sd(x, y, z_app, z_grasp, *a, **k):
    seen.setdefault('xy', (x, y)); seen.setdefault('zg', z_grasp); return od(x, y, z_app, z_grasp, *a, **k)
A.descend = sd
o = dict(base_o, name='yogurt_cup', category='plastic', lying=False, eff_height=h_cup, eff_grasp_z=app.class_cfg('yogurt_cup')['grasp_z'],
         wid_cm=big, axis_table=None, x=16.0, y=4.0, cup={'kind': 'upright'})
rec = A.pick_one(dict(o), 'bin')
d = math.hypot(seen['xy'][0] - 16.0, seen['xy'][1] - 4.0)
chk('3l 자동 집기: 벽 잡기로 3.5cm 옆에서 테두리 아래 높이', rec.get('plan') == 'wall' and abs(d - 3.5) < 0.3 and abs(seen['zg'] - (h_cup - 1.5)) < 1e-6,
    (rec.get('plan'), round(d, 2), seen.get('zg'), rec.get('stage')))
seen.clear(); rec = A.pick_one(dict(o), 'bin', {'exclude_plan': ['wall']})
d = math.hypot(seen['xy'][0] - 16.0, seen['xy'][1] - 4.0)
chk('3m 재시도(벽 잡기 실패 후): 가운데로', rec.get('plan') == 'base' and rec.get('plan_from') == 'wall' and d < 0.3, (rec.get('plan'), round(d, 2)))
oy = dict(base_o, name='yakult', category='plastic', lying=False, eff_height=hy, eff_grasp_z=app.class_cfg('yakult')['grasp_z'], wid_cm=4.0, axis_table=None)
seen.clear(); rec = A.pick_one(oy, 'bin')
chk('3n 선 야쿠르트: 계획(tilt 또는 tall)의 높이로 집음', rec.get('plan') in ('tall', 'tilt') and abs(seen['zg'] - (rec['tilt']['grasp_z'] if rec.get('plan') == 'tilt' else P('yakult', 4.0)['grasp_z'])) < 1e-6, (rec.get('plan'), seen.get('zg')))
A.descend = od; del A.holding; A.running = False
# [위로] 도 같은 계획
app.vision.enabled = False; time.sleep(1.0)
with app.vision.lock:
    app.vision.objects = [dict(o)]; app.vision.ts = time.time()
cfg.update({'act': {'start_mode': 'free'}})
g = c.post('/api/goto_object', json={'index': 0, 'align': False}).get_json()
chk('3o [위로] 도 벽 잡기 위치로 + 메시지', g.get('ok') and '벽 잡기' in g.get('msg', '') and '손가락 위치 이동' in g.get('msg', ''), g.get('msg'))
app.vision.enabled = True

print('== 4. 작업판')
cfg.update({'work_area': {'mode': 'mat'}})
chk('4a 작업판 미설정 → 팔이 닿는 곳 모두 (11-27: 예전 호 기준 → 회색 문제)', app.in_work_area(15, 0) and app.in_work_area(15, 30) == app.reachable_xy(15, 30, {}) and not app.in_work_area(-5, 10))
c.post('/api/work_area/set', json={'poly_cm': [[8, -20], [30, -20], [30, 20], [8, 20]]})
chk('4b 판 안이고 팔이 닿으면 대상 (호 밖 25cm↑ 이어도)', app.in_work_area(15, 0) and app.in_work_area(12, -18) == app.reachable_xy(12, -18, {}))
chk('4c 판 밖이면 제외', not app.in_work_area(15, 25))
chk('4d 판 안이어도 팔이 안 닿으면 제외', not app.in_work_area(29.5, 19) or app.reachable_xy(29.5, 19, {}))
c.post('/api/work_area/set', json={'poly_cm': None}); chk('4e 지우면 다시 호 기준', app.mat_poly_cm() is None)
cfg.update({'work_area': {'mode': 'arc'}}); chk('4f mode=arc', not app.in_work_area(15, 30))
cfg.update({'work_area': {'mode': 'mat'}})
# 합성 화면에서 검정 판 찾기
img = np.full((480, 640, 3), 235, np.uint8); cv2.rectangle(img, (120, 40), (520, 470), (40, 40, 40), -1)
cv2.rectangle(img, (250, 200), (300, 250), (30, 30, 200), -1)            # 판 위 물체
cv2.rectangle(img, (0, 0), (60, 480), (45, 45, 45), -1)                    # 판과 떨어진 어두운 바닥
pp = app.find_mat(img, [(320, 300)])
xs, ys = (pp[:, 0], pp[:, 1]) if pp is not None else ([0], [0])
chk('4g 합성 화면: 판 찾음 (옆 어두운 바닥은 안 섞임)', pp is not None and min(xs) > 100 and max(xs) < 540 and min(ys) < 60 and max(ys) > 450, (min(xs), max(xs), min(ys), max(ys)))
chk('4h seed 가 판 밖이면 None', app.find_mat(np.full((480, 640, 3), 235, np.uint8), [(320, 300)]) is None)
print('== 5. 호 표시')
im = np.zeros((480, 640, 3), np.uint8)
cfg.update({'show_arc': True}); o1 = app.draw_overlay(im.copy(), 'top', [])
cfg.update({'show_arc': False}); o2 = app.draw_overlay(im.copy(), 'top', [])
chk('5a 호 끄면 안 그림', (o1[:, :, 2] > 200).sum() > (o2[:, :, 2] > 200).sum(), ((o1[:, :, 2] > 200).sum(), (o2[:, :, 2] > 200).sum()))
cfg.update({'show_arc': True})
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
