# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data2')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, numpy as np
cfg = app.cfg; c = app.app.test_client()
app.arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]])
time.sleep(2)
with app.vision.lock: objs = [o for o in app.vision.objects if o.get('pickable')]
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat}
app.MOCK['layout'] = [{'i': k, 'name': o['name'], 'x': o['x'], 'y': o['y'], 'truth': app.truth_of(o['name'])} for k, o in enumerate(objs)]
print('layout', [(i['name'], i['truth']) for i in app.MOCK['layout']])
print(c.post('/api/mock/start').get_json()['msg'])
t0 = time.time()
while app.auto.running and time.time() - t0 < 240: time.sleep(0.5)
L = app.MOCK['last']
print('result', L['correct'], '/', L['max'], L['pct'], '%', 'fail_types', L['fail_types'], 't_return', L['t_return'])
for r in L['rows']: print(' ', r['i'], r['name'], r['score'], r['why'], r['zone_src'], r['t_release'])
print([h['event'] for h in app.auto.history][-8:])
os._exit(0)
