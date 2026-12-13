# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 11-30 손목 방향 맞추기: 시험 자세의 손가락 방향(모형) = 화면 핑크 선 방향, 조정 버튼이 offset·sign 을 바꿈
import sys, os, time, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t54')
os.makedirs(WORK + '/data_t54', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; arm = app.arm
app.vision.enabled = False
arm.set_enabled(True)
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(0.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
c = app.app.test_client()
def run(**b):
    return c.post('/api/wrist_cal', json=b).get_json()
def model_dir():
    W = app.WRIST_CAL
    _, pg = core.ik_auto(W['x'], W['y'], W['z'], cfg['kin'], cfg['limits'])
    _, cv, _ = core.grip_frame(0.0, pg, W['wrist'], cfg['kin'])
    return math.degrees(math.atan2(cv[1], cv[0])) % 180
for t, d in (('tan', 90.0), ('diag', 45.0)):
    r = run(test=t)
    chk(f'1 {t}: 이동 성공 + 모형 손가락 방향 = 핑크 선 {d}°', r['ok'] and abs(((model_dir() - d) + 90) % 180 - 90) < 1, (r['msg'], round(model_dir(), 1)))
off0 = cfg['kin'].get('wrist_rot_offset', 0)
r = run(adj=90)
chk('2 +90° → offset +90, 같은 시험 다시', abs(cfg['kin']['wrist_rot_offset'] - off0 - 90) < 1e-6 and app.WRIST_CAL['test'] == 'diag', r['msg'])
run(adj=-90); run(adj=5); run(adj=-5)
chk('3 되돌리면 원래 offset', abs(cfg['kin']['wrist_rot_offset'] - off0) < 1e-6)
s0 = cfg['kin'].get('wrist_rot_sign', 1); run(adj='flip')
chk('4 회전 방향 반대로', cfg['kin']['wrist_rot_sign'] == -s0)
run(adj='flip')
img = np.full((480, 640, 3), 40, np.uint8)
out = app.draw_overlay(img, 'top', [])
pink = int(((out[:, :, 0] == 255) & (out[:, :, 1] == 0) & (out[:, :, 2] == 255)).sum())
chk('5 화면에 시험 핑크 선', pink > 100, pink)
c.post('/api/wrist_cal/off')
out = app.draw_overlay(img, 'top', [])
chk('6 선 끄기', int(((out[:, :, 0] == 255) & (out[:, :, 1] == 0) & (out[:, :, 2] == 255)).sum()) == 0)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
