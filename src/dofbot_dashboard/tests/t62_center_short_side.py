# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-01: 박스가 아닌 모든 물체 — 원근까지 넣은 3차원 모양을 위 카메라로 찍은 마스크 → 중심(바닥 위치) 오차 · 손가락 닫는 방향(짧은 변) 오차
#        + 집기 시험·모의 시험·실제 시험이 같은 함수로 같은 계획을 만드는지
import sys, os, time, math, random
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t62')
os.makedirs(WORK + '/data_t62', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; V = app.vision
V.enabled = False
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
cfg.update({'camera_height_cm': 60.0})
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
cal = app.calib['top']; img = np.full((480, 640, 3), 60, np.uint8); cam = np.array(cal.camera_xy((640, 480)))
Hc = float(cfg['camera_height_cm'])
def proj(P):
    P = np.asarray(P, float)
    g = cam + (P[:2] - cam) * Hc / (Hc - P[2])
    return cal.table_to_px(float(g[0]), float(g[1]))
def hull(points3d):
    px = np.array([proj(p) for p in points3d], np.float32)
    return cv2.convexHull(px).reshape(-1, 2).tolist()
def det(name, poly):
    p = np.array(poly, float)
    return {'name': name, 'conf': 0.9, 'poly': p.tolist(), 'box': [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]}
def circle(cx, cy, z, r, n=36):
    return [(cx + r * math.cos(t), cy + r * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]
def standing_cyl(x, y, r, h):
    return circle(x, y, 0, r) + circle(x, y, h, r)
def lying_cyl(x, y, r, L, phi):
    u = np.array([math.cos(phi), math.sin(phi), 0.0]); n_ = np.array([-math.sin(phi), math.cos(phi), 0.0])
    pts = []
    for s in (-L / 2, L / 2):
        for t in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            q = np.array([x, y, r]) + s * u + r * math.cos(t) * n_ + np.array([0, 0, r * math.sin(t)])
            pts.append(tuple(q))
    return pts
def sphere(x, y, r):
    return [(x + r * math.sin(a) * math.cos(b), y + r * math.sin(a) * math.sin(b), r + r * math.cos(a))
            for a in np.linspace(0, math.pi, 10) for b in np.linspace(0, 2 * math.pi, 18, endpoint=False)]
def slab(x, y, L, W, h, phi):
    u = np.array([math.cos(phi), math.sin(phi)]); n_ = np.array([-math.sin(phi), math.cos(phi)])
    pts = []
    for su in (-L / 2, L / 2):
        for sn in (-W / 2, W / 2):
            for z in (0.0, h):
                q = np.array([x, y]) + su * u + sn * n_
                pts.append((q[0], q[1], z))
    return pts
def dang(a, b):
    return abs(((a - b) + 90) % 180 - 90)

rng = random.Random(7)
spots = [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for r in (13, 17, 21) for a in (-45, -15, 15, 45)]
yk = app.class_cfg('yakult'); R_y, H_y = float(yk.get('diameter_cm', 3.8)) / 2, float(yk.get('height', 7.5))
pb = app.class_cfg('paper_ball'); R_p = float(pb.get('height', 3.5)) / 2
cases = []
for (x, y) in spots:
    phi = rng.uniform(0, math.pi)
    yaw = math.degrees(math.atan2(y, x))
    cases.append(('선 야쿠르트', 'yakult', standing_cyl(x, y, R_y, H_y), x, y, (yaw + 90) % 180, False))
    cases.append(('누운 야쿠르트', 'yakult', lying_cyl(x, y, R_y, H_y, phi), x, y, (math.degrees(phi) + 90) % 180, True))
    cases.append(('종이 뭉치', 'paper_ball', sphere(x, y, R_p), x, y, (yaw + 90) % 180, False))
    cases.append(('비닐봉지', 'vinyl_bag', slab(x, y, 11.0, 5.5, 3.0, phi), x, y, (math.degrees(phi) + 90) % 180, None))
    cases.append(('과자봉지', 'snack_wrapper', slab(x, y, 12.0, 7.0, 1.0, phi), x, y, (math.degrees(phi) + 90) % 180, None))
stat = {}
for lab, nm, pts, x, y, truth, lying in cases:
    o = V.obj_from_det(det(nm, hull(pts)), img, cal, 'top', cam, None, [])
    if 'x' not in o:
        stat.setdefault(lab, []).append((99, 99, False)); continue
    ce = math.hypot(o['x'] - x, o['y'] - y)
    de = dang(app.grip_dir_table(o), truth)
    pose_ok = True if lying is None else (bool(o.get('lying')) == lying)
    stat.setdefault(lab, []).append((ce, de, pose_ok))
print('  물체        중심 오차 평균/최대(cm)   닫는 방향 오차 평균/최대(°)   자세 판정')
for lab, L_ in stat.items():
    ce = [a for a, _, _ in L_]; de = [b for _, b, _ in L_]; po = sum(c for _, _, c in L_)
    print(f'  {lab:8s}  {np.mean(ce):.2f} / {max(ce):.2f}            {np.mean(de):.1f} / {max(de):.1f}               {po}/{len(L_)}')
    chk(f'1 {lab}: 중심 오차 최대 ≤ 0.5cm', max(ce) <= 0.5, round(max(ce), 2))
    chk(f'2 {lab}: 닫는 방향 오차 최대 ≤ 6°', max(de) <= 6.0, round(max(de), 1))
    chk(f'3 {lab}: 자세(섬/누움) 맞음', po == len(L_), f'{po}/{len(L_)}')

# 4) 세 실행 방식이 같은 계획: 집기 시험(_start_test)·모의 시험·실제 시험은 모두 pick_one(o) 하나를 부름 →
#    같은 물체면 grasp_target·grasp_plan·grasp_wrist 가 같은 값 (차이는 '어떤 화면에서 본 물체인가'뿐: 시험·모의 = 새 화면 4장 투표, 집기 시험 = 최근 화면 또는 새로 본 투표)
import inspect
src_run = inspect.getsource(app.AutoSorter._run); src_test = inspect.getsource(app.AutoSorter._start_test)
chk('4 실제·모의 시험 = pick_one 으로 집음', "self.pick_one(o, 'bin', hint)" in src_run)
chk('4b 집기 시험 = 같은 pick_one', 'self.pick_one(o_, place)' in src_test)
o = V.obj_from_det(det('vinyl_bag', hull(slab(17, 5, 11, 5.5, 3.0, 0.6))), img, cal, 'top', cam, None, [])
_, cc = app.pose_of('vinyl_bag', None)
p1 = app.grasp_plan(o, cc, False); p2 = app.grasp_plan(dict(o), dict(cc), False)
w1 = app.grasp_wrist(o['x'], o['y'], o, cc, cc['grasp_z']); w2 = app.grasp_wrist(o['x'], o['y'], dict(o), dict(cc), cc['grasp_z'])
chk('4c 같은 물체 → 같은 계획·손목 (실행 방식과 무관)', p1 == p2 and w1 == w2, (p1['id'], round(w1[0], 1)))
ok = all(res.values())
print(f'\n{sum(res.values())}/{len(res)} PASS')
sys.stdout.flush(); os._exit(0 if ok else 1)
