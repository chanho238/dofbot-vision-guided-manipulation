# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; c = app.app.test_client(); arm = app.arm; A = app.auto
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
app.ZONES['paper'] = {'x': 14, 'y': -14, 'ts': time.time() - 3, 'name': 'red_zone'}      # 시작 3초 전에 봄
A._begin(False, True, 'test'); A.running = False
d = A.drop_at_zone('paper', app.class_cfg('carton'), 15, 120)
chk('1 [집기 시험] 시작 직전에 본 색종이 → 놓을 수 있음 (놓기 실패(이동) 아님)', d['code'] != 'no_zone', d)
app.ZONES['paper']['ts'] = time.time() - 3600
d = A.drop_at_zone('paper', app.class_cfg('carton'), 15, 120)
chk('1b 1시간 전 위치(디스크) → 여전히 안 씀', d['code'] == 'no_zone' and d.get('stale'), d)
chk('2 야쿠르트 조이기 세기 14 (다른 물체 기본 8)', app.class_cfg('yakult').get('grip_squeeze') == 14 and app.class_cfg('carton').get('grip_squeeze') is None)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
