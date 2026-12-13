# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-01 마커로 바로잡기 + 상자 중심 높이 비율: 팔 오차(일정·거리 비례·방향별)에서 손끝이 목표로 가는지
import sys, os, time, math, random
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t60')
os.makedirs(WORK + '/data_t60', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; A = app.auto; arm = app.arm
app.vision.enabled = False
arm.set_enabled(True)
time.sleep(0.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
A.dry_run = False; A.abort_evt = getattr(A, 'abort_evt', None) or __import__('threading').Event()
dz = float(cfg['aruco'].get('dz_cm', 5.0))
def run_case(err_fn, x, y, z=12.0, noise=0.05, seed=0):
    rng = random.Random(seed)
    def fake_measure(pz, tries=6):
        sv = [float(v) for v in arm.cmd[:5]]
        px, py, _ = core.marker_point(sv, cfg['kin'], dz)
        fx, fy, _, _ = core.fk(sv, cfg['kin'])
        ex, ey = err_fn(fx, fy)
        return {'mx': px + ex + rng.gauss(0, noise), 'my': py + ey + rng.gauss(0, noise), 'u': 0, 'v': 0, 'n': 3, 'valid': True}
    app.autocal.measure = fake_measure
    A.go_xyz(x, y, z, app.wrist_neutral(), cfg['gripper_open'], 300)
    mc = A.marker_correct(x, y, z, app.wrist_neutral(), cfg['gripper_open'])
    sv = [float(v) for v in arm.cmd[:5]]
    fx, fy, _, _ = core.fk(sv, cfg['kin'])
    ex, ey = err_fn(fx, fy)
    return math.hypot(fx + ex - x, fy + ey - y), mc
cases = {'일정한 오차 (0.8, -0.5)': lambda fx, fy: (0.8, -0.5),
         '멀수록 짧게 (거리 × 5% 덜 감)': lambda fx, fy: (-0.05 * fx, -0.05 * fy),
         '방향별 (좌우 2%·앞뒤 3%)': lambda fx, fy: (-0.03 * fx + 0.2, 0.02 * fy)}
for nm, f in cases.items():
    before, after = [], []
    for i, (x, y) in enumerate([(14, 6), (18, -4), (21, 8), (16, -10), (22, 0)]):
        e0 = math.hypot(*f(x, y))
        d, mc = run_case(f, x, y, seed=i)
        before.append(e0); after.append(d)
    chk(f'1 {nm}: 손끝 오차 평균 {np.mean(before):.2f} → {np.mean(after):.2f}cm (최대 {max(after):.2f})', max(after) <= 0.25, mc['iters'])
def bad_measure(pz, tries=6):
    return None
app.autocal.measure = bad_measure
mc = A.marker_correct(18, 0, 12, app.wrist_neutral(), cfg['gripper_open'])
chk('2 마커가 안 보이면 안 옮김 (원래 목표 그대로)', not mc['found'] and mc['x'] == 18 and mc['y'] == 0, mc)
def wild(pz, tries=6):
    sv = [float(v) for v in arm.cmd[:5]]; px, py, _ = core.marker_point(sv, cfg['kin'], dz)
    return {'mx': px + 6.0, 'my': py, 'u': 0, 'v': 0, 'n': 3, 'valid': True}
app.autocal.measure = wild
mc = A.marker_correct(18, 0, 12, app.wrist_neutral(), cfg['gripper_open'])
chk('3 차이가 3cm 넘으면 오인식으로 보고 안 옮김', not mc['found'] and mc['x'] == 18, mc['iters'])
chk('4 상자 중심 높이 비율 0.6', abs(app.box_center_frac() - 0.6) < 1e-9)
rows = [r for r in app.RULES if r[1] == 'marker_servo.enabled']
chk('5 규칙 탭 켜기/끄기', len(rows) == 1, rows)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
