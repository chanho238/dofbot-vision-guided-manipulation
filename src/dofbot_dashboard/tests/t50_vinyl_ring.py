# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t50')
os.makedirs(WORK + '/data_t50', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; V = app.vision; A = app.auto; arm = app.arm
V.enabled = False
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.0)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
cal = app.calib['top']; cam_xy = cal.camera_xy((640, 480)); img = np.full((480, 640, 3), 60, np.uint8)
def det(name, poly):
    P = np.asarray(poly, float)
    return {'name': name, 'conf': 0.9, 'poly': P.tolist(), 'box': [P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()]}
print('== 벽 잡기는 컵에만')
for nm in ('paper_ball', 'vinyl_bag'):
    o = {'name': nm, 'wid_cm': 7.0, 'x': 18.0, 'y': 2.0}
    p = app.grasp_plan(o, dict(app.class_cfg(nm), round=True, height=3.5), False)
    chk(f'1 {nm}: 폭이 넓어도 벽 잡기 안 함', p['id'] != 'wall', p)
p = app.grasp_plan({'name': 'yogurt_cup', 'wid_cm': 7.5, 'x': 18.0, 'y': 2.0, 'cup': {'kind': 'upright', 'pose': 'standing'}}, dict(app.class_cfg('yogurt_cup')), False)   # 12-01: 입구 위가 확실할 때만 벽
chk('2 요플레(입구 위)는 여전히 벽 잡기', p['id'] == 'wall', p)
print('== 비닐류: 중심을 지나는 가장 짧은 폭')
rect = [[250, 220], [390, 220], [390, 260], [250, 260]]              # 가로 140 · 세로 40 → 세로(90°)로 닫아야
r = core.min_chord(rect)
chk('3 긴 사각형: 짧은 쪽(세로)으로 닫음', abs(r['ang'] - 90) <= 5 and abs(r['len'] - 40) < 3, r)
Lsh = [[250, 200], [290, 200], [290, 300], [400, 300], [400, 340], [250, 340]]   # L자: 면적 중심이 꺾인 안쪽(마스크 밖 근처)
r = core.min_chord(Lsh)
mk = np.zeros((480, 640), np.uint8); cv2.fillPoly(mk, [np.int32(Lsh)], 1)
chk('4 L자: 쥐는 점이 마스크 안 + 그 자리의 짧은 폭(40px 근처)', mk[int(r['pt'][1]), int(r['pt'][0])] == 1 and r['len'] <= 45, r)
o = V.obj_from_det(det('vinyl_bag', rect), img, cal, 'top', cam_xy, None, [])
chk('5 인식 단계: chord 표시 + 손목 축 = 긴 쪽 (손가락은 짧은 쪽으로 닫힘)', o.get('chord') and abs(o['chord']['len_cm'] - 40 / 12) < 0.4, o.get('chord'))
print('== 첫 시도는 정해진 방식 (무작위 손목 90° 없음)')
for cat, (x, y) in {'paper': (14, 14), 'vinyl': (14, -14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True; A.choose_policy = lambda n, excl, rec: None
cfg.update({'use_variants': True})
vs = set()
for k in range(8):
    o2 = V.obj_from_det(det('snack_wrapper', rect), img, cal, 'top', cam_xy, None, [])
    rec = A.pick_one(dict(o2), 'bin'); vs.add(rec.get('variant'))
chk('6 과자 봉지 8번: 첫 시도 방식이 늘 같고 손목 90°·가장자리 아님', len(vs) == 1 and not (vs & {'rot90', 'edge+', 'edge-', 'knot'}), vs)
A.running = False
print('== 야쿠르트 뚜껑 고리')
img2 = np.full((480, 640, 3), 50, np.uint8)
cv2.ellipse(img2, (320, 240), (26, 24), 0, 0, 360, (215, 215, 215), -1)
cv2.ellipse(img2, (320, 240), (13, 12), 0, 0, 360, (150, 150, 150), 2)           # 입구 고리
poly = [[320 + 26 * math.cos(t), 240 + 24 * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
chk('7 고리 있음 → cap_ring > 0.5', core.cap_ring(img2, poly) > 0.5, core.cap_ring(img2, poly))
img3 = np.full((480, 640, 3), 50, np.uint8)
lp = [[260, 225], [380, 225], [380, 255], [260, 255]]
cv2.fillPoly(img3, [np.int32(lp)], (215, 215, 215))
for xx in (290, 320, 350):
    cv2.line(img3, (xx, 228), (xx + 3, 252), (150, 150, 150), 2)                 # 누운 병 주름 (직선)
chk('8 주름만 있음 → cap_ring = 0', core.cap_ring(img3, lp) == 0.0, core.cap_ring(img3, lp))
o3 = V.obj_from_det(det('yakult', lp), img3, cal, 'top', cam_xy, None, [])
# 누운 모양(가로세로 4)인데 고리가 보이면 선 병
o4 = V.obj_from_det(det('yakult', [[260, 228], [380, 228], [380, 252], [260, 252]]), img2.copy(), cal, 'top', cam_xy, None, [])
print('== 물체끼리 붙음')
a = {'name': 'yakult', 'poly': [[300, 200], [340, 200], [340, 280], [300, 280]], 'neck': {'ok': True}, 'neck_table': 0.0}
b = {'name': 'paper_ball', 'poly': [[338, 200], [380, 200], [380, 280], [338, 280]]}
z = {'name': 'blue_zone', 'is_zone': True, 'poly': [[260, 200], [302, 200], [302, 280], [260, 280]]}
app.mark_touching([a, b, z], (480, 640))
chk('9 다른 물체에 붙은 야쿠르트 → 자세 애매 + 세워 놓기 안 함 (색종이는 물체로 안 셈)', a.get('pose_unsure') and not a['neck']['ok'] and a.get('neck_table') is None, a.get('touch'))
c_ = {'name': 'yakult', 'poly': [[300, 200], [340, 200], [340, 280], [300, 280]]}
app.mark_touching([c_, z], (480, 640))
chk('10 색종이에만 닿으면 그대로', not c_.get('pose_unsure'))
print('== 다시 관측할 때 이미 옮긴 자리')
cfg.update({'exam_set': 'small'})
mk = lambda nm, conf, u, **kw: {'name': nm, 'category': app.category_of(nm), 'conf': conf, 'x': 16.0, 'y': (u - 320) / 12, 'u': u, 'v': 240,
                                'box': [u - 20, 220, u + 20, 260], 'aspect': 1.3, 'xy0': [16.0, 0], 'in_workspace': True, **kw}
app.detector.detect = lambda im, conf=None, cam='?', src=None: []
V.zoom_detect = lambda *a, **k: []
V.run_placed = ['paper_ball']                      # 종이를 이미 옮김 (색종이 안에서 안 보임)
objs = [mk('paper_ball', 0.6, 250, name_votes={'paper_ball': 0.6, 'yakult': 0.3}), mk('vinyl_bag', 0.8, 400)]
V.assign_names(objs, img, full=True)
chk('11 이미 옮긴 종이 자리는 찬 것 → 남은 탁자 위 "종이공"(0.6)은 다음 신뢰도 이름(야쿠르트)으로', objs[0]['name'] == 'yakult', [o['name'] for o in objs])
V.run_placed = []
objs = [mk('paper_ball', 0.6, 250, name_votes={'paper_ball': 0.6, 'yakult': 0.3}), mk('vinyl_bag', 0.8, 400)]
V.assign_names(objs, img, full=True)
chk('12 옮긴 게 없으면 그대로 종이공', objs[0]['name'] == 'paper_ball', [o['name'] for o in objs])
src = open(os.path.join(ROOT, 'app.py'), encoding='utf-8').read()
i0 = src.index('    def _run(self):'); seg = src[i0:i0 + 6000]
chk('13 자동 분류: 매 물체마다 관측 자세로 → 새로 투표 인식(analyze_voted) → 이름 다시 정하기 (코드 확인)',
    seg.index('self.go_pose(cp_)') < seg.index('vision.analyze_voted()') < seg.index('rank_candidates('))
print('== 자세 애매 → 기록 + 기본(위에서 수직)')
cfg.update({'stand_check': {'wrist': False}})
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True; A.choose_policy = lambda n, excl, rec: None
cup = {'name': 'yogurt_cup', 'category': 'plastic', 'conf': 0.9, 'x': 18.0, 'y': 2.0, 'u': 320, 'v': 240, 'box': [290, 210, 350, 270],
       'lying': False, 'pose_unsure': True, 'eff_height': 5.5, 'eff_grasp_z': 3.0, 'wid_cm': 7.5, 'cup': {'pose': 'unsure', 'fill': 0.81}, 'axis_table': 0.0}
rec = A.pick_one(dict(cup), 'bin')
chk('14 애매한 요플레: 벽 잡기 대신 비스듬히(11-30 2차) + 기록에 자세 애매·이유', rec.get('plan') == 'tilt' and rec.get('pose_unsure') and '꽉 참' in rec['pose_unsure']['why'],
    (rec.get('plan'), rec.get('pose_unsure')))
yk = {'name': 'yakult', 'category': 'plastic', 'conf': 0.9, 'x': 18.0, 'y': 2.0, 'u': 320, 'v': 240, 'box': [300, 220, 340, 260],
      'lying': False, 'pose_unsure': True, 'touch': 0.3, 'eff_height': 7.5, 'eff_grasp_z': 4.5, 'wid_cm': 3.8, 'axis_table': None}
rec = A.pick_one(dict(yk), 'bin')
chk('15 애매한 야쿠르트(붙음): 비스듬히 쥐기 대신 기본 + 이유 = 붙음', rec.get('plan') == 'base' and '붙음' in rec['pose_unsure']['why'], (rec.get('plan'), rec.get('pose_unsure')))
A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
