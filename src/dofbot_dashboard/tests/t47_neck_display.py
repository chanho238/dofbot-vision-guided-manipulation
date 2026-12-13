# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t47')
os.makedirs(WORK + '/data_t47', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; arm = app.arm; A = app.auto
app.vision.enabled = False
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.0)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)

# 야쿠르트 옆모습 (밑면 t=0 → 입구 t=1) 반지름 비율: 둥근 밑면, 몸통, 허리, 윗몸, 어깨, 목
PROF = [(0.0, 0.80), (0.04, 0.97), (0.10, 1.0), (0.45, 1.0), (0.55, 0.80), (0.68, 0.92), (0.80, 0.90), (0.88, 0.70), (0.93, 0.66), (1.0, 0.64)]
def bottle_poly(cx, cy, ang_deg, Lpx=80.0, Rpx=20.0):
    ts = np.linspace(0, 1, 60)
    r = np.interp(ts, [p[0] for p in PROF], [p[1] for p in PROF]) * Rpx
    e = np.array([math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))]); n = np.array([-e[1], e[0]])
    left = [np.array([cx, cy]) + e * (t - 0.5) * Lpx + n * rr for t, rr in zip(ts, r)]
    right = [np.array([cx, cy]) + e * (t - 0.5) * Lpx - n * rr for t, rr in zip(ts[::-1], r[::-1])]
    return np.array(left + right)
def cosd(a, b): return math.cos(math.radians(a - b))
print('== 1 폭 그래프로 목 찾기 (core.neck_axis)')
bad = []
for ang in range(0, 360, 15):
    r_ = core.neck_axis(bottle_poly(320, 240, ang).tolist())
    if not r_ or cosd(r_['angle'], ang) < 0.95 or r_['taper'] < 0.12:
        bad.append((ang, r_))
chk('1 모든 방향(15°마다)에서 화살표 = 목 쪽, 폭 차이 ≥ 12%', not bad, bad[:3])
# 예전 방식(양 끝 최대폭)은 어깨가 섞여 폭 차이가 작게 나옴 → 새 방식이 더 크게
def old_taper(poly, frac=0.15):
    q = np.asarray(poly, float); c = q.mean(0); w, v = np.linalg.eigh(np.cov((q - c).T)); e = v[:, 1]; nr = np.array([-e[1], e[0]])
    t = (q - c) @ e; u = (q - c) @ nr; L = np.ptp(t); A_ = u[t <= t.min() + frac * L]; B_ = u[t >= t.max() - frac * L]
    wa, wb = np.ptp(A_), np.ptp(B_); return abs(wa - wb) / max(wa, wb)
pp = bottle_poly(320, 240, 30).tolist()
chk('2 새 방식 폭 차이 > 예전 방식 (어깨 섞임 없음)', core.neck_axis(pp)['taper'] > old_taper(np.array(pp)), (core.neck_axis(pp)['taper'], round(old_taper(np.array(pp)), 3)))

print('== 2 입구 구멍 확인')
img = np.full((480, 640, 3), 60, np.uint8)
poly = bottle_poly(320, 240, 0)
cv2.fillPoly(img, [poly.astype(np.int32)], (235, 235, 235))
r0 = core.neck_axis(poly.tolist(), img=img)
chk('3 구멍 없음 → 믿음 (hole_veto 없음)', r0 and not r0['hole_veto'], r0)
img2 = img.copy(); cv2.ellipse(img2, (295, 240), (6, 13), 0, 0, 360, (120, 120, 120), -1)     # 밑면 쪽(목 반대)에 어두운 구멍
r1 = core.neck_axis(poly.tolist(), img=img2)
chk('4 목 반대쪽 끝에만 구멍처럼 어두움 → hole_veto (눕혀 놓기)', r1 and r1['hole_veto'], r1)
img3 = img.copy(); cv2.ellipse(img3, (348, 240), (5, 9), 0, 0, 360, (120, 120, 120), -1)      # 목 쪽 구멍 = 정상 (입구)
r2 = core.neck_axis(poly.tolist(), img=img3)
chk('5 목 쪽 끝 구멍 = 입구 → 그대로 믿음', r2 and not r2['hole_veto'], r2)

print('== 3 인식 → 물체 정보 · 화면 화살표')
det = {'name': 'yakult', 'conf': 0.95, 'box': [float(poly[:, 0].min()), float(poly[:, 1].min()), float(poly[:, 0].max()), float(poly[:, 1].max())],
       'poly': poly.tolist(), 'cls': 8}
cal = app.calib['top']
o = app.vision.obj_from_det(det, img, cal, 'top', cal.camera_xy((640, 480)), None, [])
chk('6 누운 야쿠르트 → neck(화면 각도·폭 차이·ok) + neck_table', o.get('lying') and o.get('neck', {}).get('ok') and o.get('neck_table') is not None, o.get('neck'))
p0, p1 = cal.px_to_table(320, 240), cal.px_to_table(330, 240)
chk('7 neck_table = 화면 화살표를 테이블 좌표로 옮긴 방향', cosd(o['neck_table'], math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))) > 0.99, o['neck_table'])
o_g = app.vision.obj_from_det(det, img, cal, 'top', cal.camera_xy((640, 480)), None, [det['box']])
chk('8 그리퍼가 병을 가리면 → 믿지 않음 (neck_table 없음)', o_g['neck'].get('gripped') and not o_g['neck']['ok'] and o_g.get('neck_table') is None)
base_ov = app.draw_overlay(img, 'top', [{k_: v_ for k_, v_ in o.items() if k_ != 'neck'}])
ov = app.draw_overlay(img, 'top', [o])
yel = (ov[:, :, 2] > 200) & (ov[:, :, 1] > 180) & (ov[:, :, 0] < 60) & (np.abs(ov.astype(int) - base_ov).sum(2) > 0)
ys, xs = np.nonzero(yel)
chk('9 위 카메라 화면에 노랑 화살표가 목 쪽(오른쪽)으로', len(xs) > 30 and np.median(xs) > 330, (len(xs), np.median(xs) if len(xs) else None))
o_u = dict(o, neck=dict(o['neck'], ok=False)); ov2 = app.draw_overlay(img, 'top', [o_u])
yel2 = (ov2[:, :, 2] > 200) & (ov2[:, :, 1] > 180) & (ov2[:, :, 0] < 60) & (np.abs(ov2.astype(int) - base_ov).sum(2) > 0)
chk('10 불확실하면 회색 화살표 (노랑 없음)', yel2.sum() < 5, int(yel2.sum()))

print('== 4 세워 놓기 가능 표시 (upright_status)')
app.ZONES['plastic'] = {'x': 22.0, 'y': -12.0, 'ts': time.time() + 1e6, 'name': 'red_zone', 'len_cm': 5, 'wid_cm': 5}
cfg.update({'zone_teach': {'enabled': True, 'points': {}}})
ob = dict(o, x=22.5 * math.cos(0.3), y=22.5 * math.sin(0.3), category='plastic')
ob['neck_table'] = math.degrees(0.3)                  # 목이 바깥 → 밑면이 로봇 쪽
st = app.upright_status(ob)
chk('11 계획 가능 → 바로 또는 중간 자리', st['mode'] in ('direct', 'stage'), st)
for nb in (0.0, 90.0, 180.0, 270.0):
    ob2 = dict(ob, neck_table=nb); st2 = app.upright_status(ob2)
    pl = app.upright_plan(ob2, dict(app.class_cfg('yakult')), True, ob2['x'], ob2['y'])
    if (st2['mode'] in ('direct', 'stage')) != bool(pl) or (pl and pl['mode'] != st2['mode']):
        chk('12 화면 표시 = 실제 자동 분류 계획', False, (nb, st2, pl and pl['mode'])); break
else:
    chk('12 화면 표시 = 실제 자동 분류 계획 (목 방향 4가지)', True)
chk('13 불확실 → 눕혀 놓음 표시', app.upright_status(dict(ob, neck=dict(ob['neck'], ok=False)))['mode'] == 'unsure')
chk('14 구멍 확인 → 눕혀 놓음 + 이유', '구멍' in app.upright_status(dict(ob, neck=dict(ob['neck'], hole_veto=True, ok=False)))['msg'])
cfg.update({'upright_place': {'enabled': False}})
chk('15 규칙 꺼짐 → 꺼짐 표시', app.upright_status(ob)['mode'] == 'off')
cfg.update({'upright_place': {'enabled': True}})
app.vision.objects = [ob]
app.UPRIGHT_ST.clear()
t0 = time.time()
while time.time() - t0 < 8 and app._upright_key(ob) not in app.UPRIGHT_ST:
    time.sleep(0.2)
st_api = app.app.test_client().get('/api/state').get_json()
oo = [x for x in st_api['objects'] if x.get('neck')]
chk('16 /api/state 물체에 upright_st (배경 계산, 같은 자리는 다시 안 함)', oo and oo[0].get('upright_st') and oo[0]['upright_st']['mode'] == st['mode'],
    oo and oo[0].get('upright_st'))
app.vision.objects = []

print('== 5 인식 투표: 장마다 목 방향이 다르면 믿지 않음')
fr = [dict(ob, neck_table=ob['neck_table'] + (180 if i == 1 else 0), conf=0.9 + 0.01 * i, src=f's{i}') for i in range(4)]
it = iter(range(100))
def fake_analyze(cam=None):
    n_ = next(it); i = n_ % 4
    app.vision.last_src = {'cam': 'top', 'seq': 1000 + n_, 'sig': None, 'src': f's{i}'}
    return [dict(fr[i])], img
oa = app.vision.analyze
app.vision.analyze = fake_analyze
cfg.update({'vote': {'enabled': True, 'frames': 4, 'need': 3}})
cams_top = app.cams['top']
out, _ = app.vision.analyze_voted('top')
yk = [x for x in out if x.get('name') == 'yakult']
chk('17 4장 중 1장이 반대 → neck ok=False, split 표시, neck_table 없음', yk and yk[0]['neck'].get('split') and not yk[0]['neck']['ok'] and yk[0].get('neck_table') is None,
    yk and yk[0].get('neck'))
fr[1] = dict(fr[0], src='s1', conf=0.91)
it = iter(range(100))
out, _ = app.vision.analyze_voted('top')
yk = [x for x in out if x.get('name') == 'yakult']
chk('18 4장 모두 같은 쪽 → 그대로 믿음', yk and yk[0]['neck']['ok'] and yk[0].get('neck_table') is not None, yk and yk[0].get('neck'))
app.vision.analyze = oa

print('== 6 자동 분류 기록')
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True
A.choose_policy = lambda n, excl, rec: None
app.ZONES['plastic'] = {'x': 12.0, 'y': -6.0, 'ts': time.time() + 1e6, 'name': 'red_zone', 'len_cm': 5, 'wid_cm': 5}
oc = dict(ob, x=20.0, y=4.0, lying=True, eff_height=3.8, eff_grasp_z=1.9)
rec = A.pick_one(dict(oc), 'bin')
chk('19 못 세우면 이유가 기록에 (upright_skip) + 평소처럼 놓음', rec.get('plan') != 'upright' and rec.get('upright_skip') and rec.get('ok'), rec.get('upright_skip'))
A.running = False
print('== 7 계획 속도 (중간 자리 탐색)')
cfg.update({'zone_teach': {'enabled': True, 'points': {}}})
app.ZONES['plastic'] = {'x': 18.0, 'y': -10.0, 'ts': time.time() + 1e6, 'name': 'red_zone', 'len_cm': 5, 'wid_cm': 5}
t0 = time.time(); pl = app.upright_plan(dict(ob, neck_table=90.0), dict(app.class_cfg('yakult')), True, ob['x'], ob['y']); dt = time.time() - t0
chk('20 중간 자리 탐색 < 1.5초 (예전 3~4초)', dt < 1.5, f'{dt:.2f}s {pl and pl["mode"]}')
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
