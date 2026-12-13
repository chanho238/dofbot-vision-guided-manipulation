# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; c = app.app.test_client()
app.arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]])
time.sleep(1.5)
A = app.auto
print('== 4-1 같은 구역 두 번째 자리')
z = {'x': 19.0, 'y': 0.0, 'len_cm': 15, 'wid_cm': 12}
cc = {'grasp_z': 1.5}
A.placed = {}
print('  empty ->', [round(v, 1) for v in A.drop_spot('plastic', z, cc)[:2]], A.drop_spot('plastic', z, cc)[2])
A.placed = {'plastic': [(19.0, 0.0)]}
s2 = A.drop_spot('plastic', z, cc); print('  2nd ->', [round(v, 1) for v in s2[:2]], s2[2])
A.placed['plastic'].append(s2[:2])
s3 = A.drop_spot('plastic', z, cc); print('  3rd ->', [round(v, 1) for v in s3[:2]], s3[2], 'dist to 2nd', round(math.hypot(s3[0]-s2[0], s3[1]-s2[1]), 1))
small = {'x': 19.0, 'y': 0.0, 'len_cm': 6, 'wid_cm': 6}
A.placed = {'plastic': [(19.0, 0.0)]}
print('  small paper ->', A.drop_spot('plastic', small, cc)[2])
A.placed = {}

print('== 4-2 A/B + 같은 배치 다시')
with app.vision.lock: objs = [o for o in app.vision.objects if o.get('pickable')]
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 14, 'wid_cm': 12}
print(' ', c.post('/api/mock/ab', json={'A': {}, 'B': {'act': {'ensemble': False}}, 'name_A': '기본', 'name_B': 'ensemble 끔', 'on': True, 'next': 'A'}).get_json()['msg'])
print('  ensemble before', cfg['act']['ensemble'])
def run_once():
    app.cams['top'].sim_scene = None if False else app.cams['top'].sim_scene
    r = c.post('/api/mock/start').get_json(); print('  start:', r['msg'])
    t0 = time.time()
    seen_b = None
    while app.auto.running and time.time() - t0 < 200:
        if seen_b is None: seen_b = cfg['act']['ensemble']
        time.sleep(0.3)
    return seen_b
app.MOCK['layout'] = [{'i': k, 'name': o['name'], 'x': o['x'], 'y': o['y'], 'truth': app.truth_of(o['name'])} for k, o in enumerate(objs)]
app.MOCK['id'] = app.MOCK['layout_id'] = 'mock_test1'; app.MOCK['seed'] = 1
scene0 = [dict(s) for s in app.cams['top'].sim_scene]
during = run_once(); print('  A run: ensemble during', during, 'after', cfg['act']['ensemble'], 'next', app.MOCK['ab']['next'])
print(' ', c.post('/api/mock/repeat').get_json()['msg'])
app.cams['top'].sim_scene[:] = [dict(s) for s in scene0]; time.sleep(1.5)
during = run_once(); print('  B run: ensemble during', during, 'after', cfg['act']['ensemble'], 'next', app.MOCK['ab']['next'])
M = c.get('/api/mock').get_json()
print('  ab_summary', json.dumps(M['ab_summary'], ensure_ascii=False))
L = M['last']; print('  last', L['ab'], L['ab_name'], L['correct'], '/', L['max'], 'slots', [h.get('drop_slot') for h in app.auto.history if h.get('event') == '시도'][:3])

print('== 4-3 백업 + 리허설')
os.makedirs((WORK + '/outside'), exist_ok=True)
open((WORK + '/outside/best.pt'), 'wb').write(b'x' * 1234)
cfg.update({'model_path': (WORK + '/outside/best.pt')})
cv2.imwrite(app.P('wrist_empty_ref.png'), np.zeros((10, 10, 3), np.uint8))
print(' ', c.post('/api/snapshot/save', json={'name': '시험 전 최종'}).get_json()['msg'])
L = c.get('/api/snapshots').get_json(); d = L[0]['dir']; print('  snap', d, L[0].get('ext'))
files = os.listdir(app.P('snapshots', d)); print('  has wrist ref', 'wrist_empty_ref.png' in files, 'ext', os.listdir(app.P('snapshots', d, 'ext')))
os.remove((WORK + '/outside/best.pt')); os.remove(app.P('wrist_empty_ref.png'))
print(' ', c.post('/api/snapshot/restore', json={'dir': d}).get_json()['msg'])
print('  model restored', os.path.exists((WORK + '/outside/best.pt')), os.path.getsize((WORK + '/outside/best.pt')) if os.path.exists((WORK + '/outside/best.pt')) else None, 'wrist ref', os.path.exists(app.P('wrist_empty_ref.png')))
R = c.post('/api/rehearsal', json={}).get_json()
print('  rehearsal', R['snap'], R['count'], 'online', R['online'])
for i in R['items']: print('   ', i['status'], i['name'], '|', i['detail'][:70])
print('index', c.get('/').status_code)
os._exit(0)
