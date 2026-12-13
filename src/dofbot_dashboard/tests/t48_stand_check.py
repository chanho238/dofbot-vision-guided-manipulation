# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t48')
os.makedirs(WORK + '/data_t48', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; arm = app.arm; A = app.auto
cfg.update({'top_camera_only': False})     # 12-01 5차 기본은 보조 카메라만 — 이 시험은 손목 카메라 기능 자체를 시험
app.vision.enabled = False
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
cfg.update({'camera_height_cm': 40.0})
time.sleep(1.0)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
cal = app.calib['top']
img = np.full((480, 640, 3), 60, np.uint8)
cxy = cal.camera_xy((640, 480)); cam = (cxy[0], cxy[1], 40.0)
print('카메라 바로 아래', [round(v, 1) for v in cxy])
def det_from_cm(hull_cm):
    px = np.array([cal.table_to_px(float(a), float(b)) for a, b in hull_cm])
    return {'name': 'yakult', 'conf': 0.95, 'cls': 8, 'poly': px.tolist(),
            'box': [float(px[:, 0].min()), float(px[:, 1].min()), float(px[:, 0].max()), float(px[:, 1].max())]}
def mk(det):
    return app.vision.obj_from_det(det, img, cal, 'top', cxy, None, [])
print('== 1 core.pose_fit (테이블 좌표 그림)')
ok = True
for b in ([22, 8], [28, -6], [18, 12]):
    for z in (40.0, 60.0):
        c_ = (cxy[0], cxy[1], z)
        r1 = core.pose_fit(core.stand_hull(np.array(b, float), c_, 7.5, 1.9), c_)
        rad = math.degrees(math.atan2(b[1] - cxy[1], b[0] - cxy[0]))
        r2 = core.pose_fit(core.lie_hull(np.array(b, float), rad, c_, 7.5, 1.9), c_)
        r3 = core.pose_fit(core.lie_hull(np.array(b, float), rad + 50, c_, 7.5, 1.9), c_)
        if r1['verdict'] != 'standing' or r2['verdict'] != 'lying' or r3['verdict'] != 'lying':
            ok = False; print(b, z, r1, r2, r3)
chk('1 선 병 = standing, 누운 병(방사 방향·비스듬) = lying (3곳 × 카메라 높이 2)', ok)
print('== 2 인식 단계에서 자세 바로잡기')
b = np.array([30.0, 9.0])
o = mk(det_from_cm(core.stand_hull(b, cam, 7.5, 1.9)))
chk('2 먼 곳의 선 병 (가로세로 비율로는 누움) → 섬 (원근)', o['aspect'] >= 1.7 and not o['lying'] and o.get('pose_fix') == 'standing', (o['aspect'], o.get('stand_fit')))
chk('3 선 병이면 목 방향·세워 놓기 대상 아님', o.get('neck') is None and o.get('neck_table') is None)
chk('4 선 병 높이로 위치 보정 (밑면 근처)', math.hypot(o['x'] - b[0], o['y'] - b[1]) < 1.2, (o['x'], o['y']))
rad = math.degrees(math.atan2(b[1] - cxy[1], b[0] - cxy[0]))
o2 = mk(det_from_cm(core.lie_hull(b, rad + 60, cam, 7.5, 1.9)))
chk('5 누운 병 → 그대로 누움', o2['lying'] and not o2.get('pose_unsure'), o2.get('stand_fit'))
bn = np.array([18.0, 2.0])
radn = math.degrees(math.atan2(bn[1] - cxy[1], bn[0] - cxy[0]))
o3 = mk(det_from_cm(core.lie_hull(bn, radn, cam, 7.5, 1.9)))
chk('6 카메라 쪽을 향해 누운 병 → 누움', o3['lying'], (o3['aspect'], o3.get('stand_fit')))
print('== 3 애매 → 손목 카메라 확인')
oa = dict(o2, pose_unsure=True, neck_table=0.0, neck={'ok': True, 'taper': 0.2, 'img': 0.0})
chk('7 애매하면 세워 놓기 계획 없음', app.upright_plan(oa, dict(app.class_cfg('yakult')), True, oa['x'], oa['y']) is None)
chk('8 애매 표시 문구', '손목' in app.upright_status(oa)['msg'])
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True
A.choose_policy = lambda n, excl, rec: None
od = app.detector.detect
def fake_wrist(asp):
    def f(frame, cam=None, src=None):
        if cam != 'wrist':
            return od(frame, cam=cam, src=src)
        h_, w_ = frame.shape[:2]; cx_, cy_ = w_ / 2, h_ / 2; a_, b_ = 40 * asp, 40
        poly = [[cx_ + a_ * math.cos(t), cy_ + b_ * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 40, endpoint=False)]
        return [{'name': 'yakult', 'conf': 0.9, 'box': [cx_ - a_, cy_ - b_, cx_ + a_, cy_ + b_], 'poly': poly}]
    return f
ob = dict(o, lying=True, pose_unsure=True, eff_height=3.8, eff_grasp_z=1.9, x=b[0] - 1.5, y=b[1] - 0.5)
ob['stand_fit'] = dict(o['stand_fit'], verdict='ambiguous')
app.detector.detect = fake_wrist(1.1)
r = A.wrist_pose_check(dict(ob), {})
chk('9 손목에서 원(1.1) → 선 병, 위치 = 선 병 밑면', not r['lying'] and not r['pose_unsure'] and math.hypot(r['x'] - b[0], r['y'] - b[1]) < 1.2, (r['x'], r['y']))
app.detector.detect = fake_wrist(2.0)
r = A.wrist_pose_check(dict(ob), {})
chk('10 손목에서 길쭉(2.0) → 누운 병 (세워 놓기 다시 가능)', r['lying'] and not r['pose_unsure'])
app.detector.detect = fake_wrist(1.55)
rec_ = {}
r = A.wrist_pose_check(dict(ob), rec_)
chk('11 손목에서도 애매(1.55) → 누운 병으로, 세워 놓기 안 함', r['lying'] and r['pose_unsure'] and '모름' in rec_['pose_check']['result'])
chk('12a 손목 확인은 기본 꺼짐 (규칙 탭에서 켤 수 있음)', not cfg['stand_check'].get('wrist') and any(r_[1] == 'stand_check.wrist' for r_ in app.RULES))
cfg.update({'stand_check': {'wrist': True}})
app.detector.detect = fake_wrist(1.1)
app.ZONES['plastic'] = {'x': 22.0, 'y': -12.0, 'ts': time.time() + 1e6, 'name': 'red_zone', 'len_cm': 5, 'wid_cm': 5}
rec = A.pick_one(dict(ob, x=20.0, y=4.0, stand_fit=dict(ob['stand_fit'], base_xy=[20.5, 4.2])), 'bin')
chk('12 자동 분류: 손목 확인 → 선 병으로 집고 기록에 남음', rec.get('pose_check', {}).get('result') == '선 병' and not rec.get('lying') and rec.get('ok'), rec.get('pose_check'))
app.detector.detect = od
A.running = False
cfg.update({'stand_check': {'enabled': False}})
o4 = mk(det_from_cm(core.stand_hull(b, cam, 7.5, 1.9)))
chk('13 규칙 끄면 예전처럼 비율만 (누움)', o4['lying'] and not o4.get('stand_fit'))
cfg.update({'stand_check': {'enabled': True}})
t0 = time.time()
for _ in range(10):
    mk(det_from_cm(core.stand_hull(b, cam, 7.5, 1.9)))
chk('14 계산 시간 (물체 1개) < 60ms', (time.time() - t0) / 10 < 0.06, f'{(time.time() - t0) / 10 * 1000:.0f}ms')
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
