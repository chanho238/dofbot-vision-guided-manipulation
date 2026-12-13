# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg
c = app.app.test_client()
app.arm.set_enabled(True)
time.sleep(1.5)
# 1. material
for n in ['yakult', 'paper cup', 'plastic bag', 'water bottle', 'milk carton', 'chopsticks', 'Snack_Wrapper2']:
    print(' material', n, '->', app.category_of(n))
print(' class_cfg unknown', app.class_cfg('water bottle'))
# 2. ov merge with fake model
class FakeBoxes:
    def __init__(s, cls, conf, xyxy): s.cls, s.conf = __import__('torch').tensor(cls) if False else _T(cls), _T(conf); s.xyxy = _T(xyxy)
class _T(list):
    def tolist(s): return list(s)
    def cpu(s): return s
    def numpy(s): return np.array(s, float)
class FakeR:
    def __init__(s): s.boxes = FakeBoxes([0, 1, 2], [0.6, 0.5, 0.3], [[100,100,160,160],[300,300,360,340],[0,0,600,470]])
class FakeM:
    names = {0: 'plastic cup', 1: 'plastic bag', 2: 'person'}
    def predict(s, *a, **k): return [FakeR()]
ov = app.detector.ov
cfg.update({'open_vocab': {'enabled': True}})
ov.model = FakeM(); ov.names = FakeM.names; ov.key = (cfg['open_vocab']['model'], tuple(sorted(cfg['open_vocab']['prompts'])))
ov.load = lambda: True
main = [{'name': 'yakult', 'conf': 0.3, 'box': [102, 98, 158, 162]}, {'name': 'carton', 'conf': 0.9, 'box': [400, 50, 450, 120]}]
ov.last = {}
m = ov.merge(np.zeros((480, 640, 3), np.uint8), main)
for d in m: print(' merged', d['name'], d.get('material'), d.get('ov_name'), d.get('ov', False))
# 3. width drop + unknown order
objs = [{'name': 'water bottle', 'x': 16, 'y': 0, 'r': 16, 'conf': 0.8, 'category': 'plastic', 'wid_cm': 4},
        {'name': 'yakult', 'x': 16, 'y': 6, 'r': 17, 'conf': 0.8, 'category': 'plastic', 'wid_cm': 4},
        {'name': 'big box', 'x': 16, 'y': -6, 'r': 17, 'conf': 0.8, 'category': 'paper', 'wid_cm': 9},
        {'name': 'plastic bag', 'x': 18, 'y': -2, 'r': 18, 'conf': 0.8, 'category': 'vinyl', 'wid_cm': 9}]
r = app.rank_candidates(objs, objs)
print(' order', [o['name'] for o in r['order']], 'dropped', [(o['name'], w[:20]) for o, w in r['dropped']])
cfg.update({'open_vocab': {'enabled': False}})
# 4. status endpoints
print(' ov status', {k: v for k, v in c.get('/api/ov/status').get_json().items() if k != 'prompts'})
# prompts replace
c.post('/api/config', json={'open_vocab': {'prompts': {'plastic cup': 'plastic'}}}); print(' prompts after replace', cfg['open_vocab']['prompts'])
# 5. record + QA
r = c.post('/api/record/start', json={'object': 'yakult', 'task': 'grasp'}).get_json(); print(' rec start', r['msg'][:60])
time.sleep(2.5)
for k in range(15):
    app.arm.write6([90, 120 - k, 20, 10, 90, 60 + k * 7], 50); time.sleep(0.1)
time.sleep(0.3)
r = c.post('/api/record/stop', json={'success': True}).get_json(); print(' rec stop', r['msg'])
Q = c.get('/api/episodes/qa').get_json(); print(' qa', Q['count'], Q['by_object'], json.dumps({k: v for k, v in Q['episodes'][0].items() if k not in ('name',)}, ensure_ascii=False)[:400])
# 6. act status + bench + map
print(' act status', c.get('/api/act/status').get_json()['light'])
print(' bench', c.post('/api/act/bench', json={}).get_json()['msg'])
app.LOG.append if hasattr(app, 'LOG') else None
with open(app.LOG_FILE, 'a') as f:
    f.write(json.dumps({'event': '시도', 'x0': 15, 'y0': 3, 'ok': False, 'method': 'act', 'obj': 'yakult', 'stage': '못 잡음'}) + '\n')
print(' map outcomes', c.get('/api/episodes/map').get_json()['outcomes'])
# 7. run_act stats with fake policy
class Pol:
    K = 10; hz = 10
    def infer(s, f, cmd): time.sleep(0.03); return np.tile(np.array(cmd, np.float32), (10, 1)) + 1
import threading
for ens in (True, False):
    cfg.update({'act': {'ensemble': ens, 'steps': 12}})
    core.run_act(Pol(), app.cams['wrist'].get, app.arm, cfg['act'], threading.Event())
    print(' act stats', core.ACT_STATS)
pf = c.get('/api/preflight').get_json(); print(' preflight', [(i['name'], i['status'], i['detail'][:50]) for i in pf['items'] if '예비' in i['name'] or 'ACT' in i['name'] or '밝기' in i['name']])
print(' drop_bad', c.post('/api/episodes/drop_bad').get_json()['msg'])
print(' index', c.get('/').status_code)
os._exit(0)
