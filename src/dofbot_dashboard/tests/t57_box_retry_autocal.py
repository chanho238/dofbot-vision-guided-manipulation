# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 11-30: (C) 누운 상자 윗면에 걸리면 옆으로 다시 / 자동 위치 보정: 화면 밖 점 빼기·가장 세운 기울기·비스듬한 마커 인식
import sys, os, math, time
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t57')
os.makedirs(WORK + '/data_t57', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; A = app.auto; arm = app.arm
app.vision.enabled = False
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(0.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
for cat, (x, y) in {'paper': (14, 14), 'vinyl': (14, -14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True; A.choose_policy = lambda n, excl, rec: None
print('== C: 윗면에 걸리면 옆으로 (12-02 기본 끔 → 켰을 때만)')
chk('0 기본은 꺼짐 (실패하면 초기 자세로 돌아가 다시 봄)', not app.cfg['box_grasp'].get('side_retry'))
app.cfg['box_grasp']['side_retry'] = True
_, pc = app.pose_of('carton', 1.65)
o = {'name': 'carton', 'category': 'paper', 'conf': 0.9, 'x': 17.0, 'y': 3.0, 'box_face': 'wide', 'box_grip_w': pc['box_grip_w'], 'axis_table': 20.0,
     'lying': False, 'pose_applied': True, 'eff_height': pc['height'], 'eff_grasp_z': pc['grasp_z'], 'wid_cm': 5.5, 'len_cm': 9.6, 'box': [0, 0, 10, 10], 'u': 320.0, 'v': 240.0}
od = A.descend
calls = []
def fake(seq):
    it = iter(seq)
    def d(x, y, *a, **k):
        calls.append((round(x, 2), round(y, 2)))
        return next(it)
    return d
A.descend = fake(['collision', 'collision', True])
r = A.pick_one(dict(o), 'bin')
sr = r.get('side_retry') or []
cd = app.grip_dir_table(o)
dxy = [(calls[i][0] - calls[0][0], calls[i][1] - calls[0][1]) for i in range(len(calls))]
along = [round(dx * math.cos(math.radians(cd)) + dy * math.sin(math.radians(cd)), 2) for dx, dy in dxy]
chk('1 계획 = box, 걸림 → +0.3 걸림 → -0.3 성공 → 완료', str(r.get('plan')).startswith('box') and [t['ok'] for t in sr] == [False, True] and r.get('ok'), (r.get('plan'), sr, r.get('stage')))
chk('2 옮긴 방향 = 손가락 닫는 방향(상자 폭)으로 +0.3, -0.3', all(abs(a_ - b_) <= 0.02 for a_, b_ in zip(along, [0.0, 0.3, -0.3])) and len(along) == 3, along)
calls.clear(); A.descend = fake(['collision', 'collision', 'collision'])
r = A.pick_one(dict(o), 'bin')
chk('3 세 번 다 걸리면 내려가다 충돌로 실패', r.get('stage') == '내려가다 충돌' and len(r.get('side_retry') or []) == 2, (r.get('stage'), r.get('side_retry')))
calls.clear(); A.descend = fake(['collision'])
o2 = dict(o, name='yakult', category='plastic', box_face=None, pose_applied=False)
r = A.pick_one(o2, 'bin')
chk('4 상자가 아니면 옆으로 다시 안 함', not r.get('side_retry') and r.get('stage') == '내려가다 충돌', r.get('stage'))
A.descend = od
print('== 자동 위치 보정')
pts, sk = app.autocal.grid_points(with_skipped=True)
chk('5 격자: 화면 밖 점은 빼고, 남은 점은 마커가 화면 안', all(app.autocal._marker_px(*p)[1] is not None for p in pts[:5]) and len(pts) > 0, (len(pts), len(sk)))
worst_old = worst_new = 0
for (x, y, z) in pts:
    _, p0 = core.ik_auto(x, y, z, cfg['kin'], cfg['limits'])
    _, p1 = core.steepest_pitch(x, y, z, cfg['kin'], cfg['limits'])
    worst_old = max(worst_old, p0); worst_new = max(worst_new, p1)
chk('6 가장 세운 기울기: 모든 점에서 예전보다 같거나 더 세움', all(core.steepest_pitch(x, y, z, cfg['kin'], cfg['limits'])[1] <= core.ik_auto(x, y, z, cfg['kin'], cfg['limits'])[1] + 1e-6 for x, y, z in pts),
    (worst_old, worst_new))
chk('7 격자 높이 3/7', cfg['aruco']['heights'] == [3.0, 7.0], cfg['aruco']['heights'])
dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
mk = cv2.aruco.generateImageMarker(dic, 0, 300)
card = np.full((400, 400), 255, np.uint8); card[50:350, 50:350] = mk
def scene(side, tilt, rot):
    s = side / 300 * 400; h = s / 2; t = math.radians(tilt)
    q = np.array([[-h, -h], [h, -h], [h, h], [-h, h]], float); q[:, 1] *= math.cos(t)
    rr = math.radians(rot); R = np.array([[math.cos(rr), -math.sin(rr)], [math.sin(rr), math.cos(rr)]]); q = q @ R.T + [320, 240]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [400, 0], [400, 400], [0, 400]]), np.float32(q))
    w = cv2.warpPerspective(card, M, (640, 480), flags=cv2.INTER_AREA, borderValue=40)
    return cv2.GaussianBlur(w, (0, 0), 0.8)
n_new = sum(core.aruco_detect(scene(35, 72, r_)) is not None for r_ in range(0, 180, 9))
c0, i0, _ = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters()).detectMarkers(scene(35, 72, 0))
n_old = sum((lambda ids: ids is not None and 0 in ids.flatten())(cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters()).detectMarkers(scene(35, 72, r_))[1]) for r_ in range(0, 180, 9))
chk('8 비스듬한 마커(35px·72°) 인식: 예전보다 많이', n_new >= n_old and n_new >= 10, (n_old, n_new))
A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
