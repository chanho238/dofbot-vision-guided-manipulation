# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math, threading, shutil
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; c = app.app.test_client()
app.arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.5)
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 14, 'wid_cm': 12}
with app.vision.lock: objs = [o for o in app.vision.objects if o.get('pickable')]
scene0 = [dict(s) for s in app.cams['top'].sim_scene]
print('== C-2 재시도 예산 (리뷰 예시)', app.retry_budget(105, 2, 40, 10, 25))
A = app.auto
real_pick = A.pick_one
calls = []
def pick(o, place='bin', hint=None):
    calls.append(o['name'])
    if o['name'] == 'yakult' and calls.count('yakult') == 1:      # 첫 시도: 40초 걸려 실패한 것으로
        A.aid = getattr(A, 'aid', 0) + 1
        rec = {'obj': o['name'], 'category': o['category'], 'x0': o['x'], 'y0': o['y'], 'aid': A.aid, 't_start': A.rel_t(), 'method': 'rule',
               'stage': '집기 실패(빈손)', 'ok': False, 'place': place, 't_close': A.rel_t(), 'sec': 40.0}
        A.log(event='시도', **rec); return rec
    return real_pick(o, place, hint)
A.pick_one = pick
cfg.update({'time_limit_s': 115})
app.MOCK['layout'] = [{'i': k, 'name': o['name'], 'x': o['x'], 'y': o['y'], 'truth': app.truth_of(o['name'])} for k, o in enumerate(objs)]
print(' ', c.post('/api/mock/new', json={'n': 3}).get_json()['ok'])           # id 만들기
app.MOCK['layout'] = [{'i': k, 'name': o['name'], 'x': o['x'], 'y': o['y'], 'truth': app.truth_of(o['name'])} for k, o in enumerate(objs)]
print(' ', c.post('/api/mock/start').get_json()['msg'])
t0 = time.time()
while A.running and time.time() - t0 < 200: time.sleep(0.3)
print('  시도 순서', calls)
for h in A.history:
    if '재시도 예산' in h.get('event', ''): print('  log:', h['event'])
A.pick_one = real_pick
cfg.update({'time_limit_s': 360})

print('== C-1 판독')
rid = app.MOCK.get('last_run'); rd = app.P('mock_runs', rid)
print('  run', rid, sorted(f for f in os.listdir(rd))[:10])
R = c.get('/api/mock/review').get_json()['result']
print('  before:', 'correct', R['correct'], 'unconfirmed', R['unconfirmed'], 'complete', R['complete'], [(r['i'], r['status'], {k: bool(v) for k, v in r['imgs'].items()}) for r in R['rows']])
items = R['rows']
print(' ', c.post('/api/mock/judge', json={'id': rid, 'i': items[0]['i'], 'result': 'zone', 'zone': items[0]['truth']}).get_json()['msg'])
other = [z for z in ('paper', 'vinyl', 'plastic') if z != items[1]['truth']][0]
print(' ', c.post('/api/mock/judge', json={'id': rid, 'i': items[1]['i'], 'result': 'zone', 'zone': other}).get_json()['msg'])
print(' ', c.post('/api/mock/judge', json={'id': rid, 'i': items[2]['i'], 'result': 'dropped'}).get_json()['msg'])
R = c.get('/api/mock/review').get_json()['result']
print('  after:', [(r['i'], r['status'], r['score'], r['why'][:30]) for r in R['rows']], 'complete', R['complete'])
lines = [json.loads(l) for l in open(app.P('mock_results.jsonl'))]
print('  results lines for run', sum(1 for l in lines if l['id'] == rid), '| last.correct', app.MOCK['last']['correct'])
print(' ', c.post('/api/mock/judge', json={'id': rid, 'i': items[2]['i'], 'result': 'empty'}).get_json()['msg'])
R = c.get('/api/mock/review').get_json()['result']; print('  빈손 판정 →', [(r['i'], r['status'], r['score']) for r in R['rows']][2])

try:
    import torch  # noqa
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    print('SKIP torch 없음 — 이 부분(ACT 학습 코드) 시험 건너뜀')
if _HAS_TORCH:
    print('== C-3 리허설 (백업 ONNX + 새 손목 화면)')
    sys.path.insert(0, _os.path.join(ROOT, 'tests')); import policy_core_dash as pc
    model = pc.Policy(pretrained=False).eval()
    os.makedirs((WORK + '/exp'), exist_ok=True)
    pc.export_onnx(model, np.zeros(6, np.float32), np.ones(6, np.float32), (WORK + '/exp'))
    print('  exported', os.listdir((WORK + '/exp')))
    os.makedirs(app.P('models'), exist_ok=True)
    src_onnx = [f for f in os.listdir((WORK + '/exp')) if f.endswith('.onnx')][0]
    src_meta = [f for f in os.listdir((WORK + '/exp')) if f.endswith('.json')][0]
    shutil.copy(f'{WORK}/exp/{src_onnx}', app.P('models', 'act_yakult.onnx')); shutil.copy(f'{WORK}/exp/{src_meta}', app.P('models', 'act_yakult_meta.json'))
    cfg.update({'act': {'enabled_classes': ['yakult']}})
    c.post('/api/snapshot/save', json={'name': '모델 포함', 'models': True})
    R = c.post('/api/rehearsal', json={}).get_json()
    print('  ', [(i['status'], i['name'], i['detail'][:60]) for i in R['items'] if 'ACT' in i['name']])
    gs = app.cams['wrist'].get_seq
    f0 = gs()
    app.cams['wrist'].get_seq = lambda: (f0[0], f0[1], f0[2])
    R = c.post('/api/rehearsal', json={}).get_json(); print('  멈춘 손목 →', [(i['status'], i['detail'][:40]) for i in R['items'] if 'ACT' in i['name']])
    app.cams['wrist'].get_seq = lambda: (None, 0, 0)
    R = c.post('/api/rehearsal', json={}).get_json(); print('  손목 없음 →', [(i['status'], i['detail'][:40]) for i in R['items'] if 'ACT' in i['name']])
    app.cams['wrist'].get_seq = gs
    c.post('/api/snapshot/save', json={'name': '모델 없음', 'models': False})
    R = c.post('/api/rehearsal', json={}).get_json(); print('  백업에 모델 없음 →', [(i['status'], i['name'], i['detail'][-20:]) for i in R['items'] if 'ACT' in i['name']])
print('index', c.get('/').status_code)
os._exit(0)
