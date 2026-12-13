# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t37')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; arm = app.arm; A = app.auto
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 14, 'wid_cm': 12}
cfg.update({'use_variants': False})
A._begin(False, True, 'test'); A.choose_policy = lambda n, excl, rec: None
A.holding = lambda cc_, g: False                # 말랑한 비닐: 서보로는 '빈손'처럼 보임 (손목 카메라는 시뮬이라 '모름')
def obj():
    with app.vision.lock:
        return dict(next(x for x in app.vision.objects if x.get('pickable')))
chk('1 기본값 = lenient', cfg['grasp_verify']['mode'] == 'lenient')
cfg.update({'grasp_verify': {'mode': 'strict'}}); r = A.pick_one(obj(), 'back')
chk('2 strict: 서보 없음 + 카메라 모름 → 빈손 실패 (예전과 같음)', r.get('stage') == '집기 실패(빈손)', r.get('stage'))
cfg.update({'grasp_verify': {'mode': 'lenient'}}); r = A.pick_one(obj(), 'back')
chk('3 lenient: 서보만 없음 → 실패로 안 끊고 계속', r.get('stage') != '집기 실패(빈손)' and r['verify']['mode'] == 'lenient' and r['verify']['doubt'], (r.get('stage'), r['verify'].get('doubt')))
cfg.update({'grasp_verify': {'mode': 'off'}}); r = A.pick_one(obj(), 'back')
chk('4 off: 판정 안 함 (위 카메라 확인도 안 함)', r.get('stage') != '집기 실패(빈손)' and r['verify']['doubt'] is False, (r.get('stage'), r['verify'].get('doubt')))
cfg.update({'grasp_verify': {'mode': 'lenient'}}); del A.holding; A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
