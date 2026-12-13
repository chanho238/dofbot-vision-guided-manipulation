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
# mask geometry: rotated rect 80x20 at 30deg, center (200,150) + irregular points
r = cv2.boxPoints(((200, 150), (80, 20), 30)).tolist()
print('rect', [round(v, 1) for v in core.mask_geometry(r)])
ell = cv2.ellipse2Poly((300, 200), (50, 15), 120, 0, 360, 10).tolist()
print('ellipse', [round(v, 1) for v in core.mask_geometry(ell)])
# L-shape (box would be wrong)
L = [[0,0],[100,0],[100,20],[20,20],[20,60],[0,60]]
print('L', [round(v, 1) for v in core.mask_geometry(L)])
print('wilson', core.wilson(7, 10), core.wilson(0, 5), core.wilson(30, 30), core.wilson(0, 0))
print('health', core.system_health())
# detector poly injection -> analyze uses mask
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]])
orig = app.detector._detect
def fake(img, conf=None):
    poly = cv2.boxPoints(((320, 200), (90, 24), 45)).tolist()
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    return [{'name': 'snack_wrapper', 'conf': 0.9, 'box': [min(xs), min(ys), max(xs), max(ys)], 'poly': poly}]
app.detector._detect = fake
objs, _ = app.vision.analyze()
o = objs[0]; print('analyze mask', o['geom'], round(o['angle_img'], 1), o.get('len_cm'), o.get('wid_cm'), 'box-based would be', round((max(p[0] for p in o['poly'])-min(p[0] for p in o['poly']))/12, 1))
img = np.zeros((480, 640, 3), np.uint8); app.draw_overlay(img, 'top', objs); print('overlay ok')
app.detector._detect = orig
time.sleep(1.5)
# jitter + beep
print(c.post('/api/arm/jitter', json={'sec': 1}).get_json()['msg'])
print(c.post('/api/beep', json={'kind': 'test'}).get_json()['msg']); time.sleep(0.6); print('last_beep', app.arm.last_beep[1])
# phase timing via sim pick
A = app.auto
A._begin(False, True, 'auto')
time.sleep(1.5)
with app.vision.lock: cands = [x for x in app.vision.objects if x.get('pickable')]
if cands:
    app.ZONES[cands[0]['category']] = {'x': 14, 'y': -12, 'ts': time.time(), 'name': 'z'}
    rec = A.pick_one(cands[0], 'bin', {})
    print('pick', rec['stage'], A.phase_summary())
A.running = False
# mock api with phase times
class Fake: pass
f = Fake(); f.t_start = time.time() - 100; f.phase_summary = A.phase_summary
f.history = [{'event': '시도', 'obj': 'yakult', 'ok': True, 'sec': 20}, {'event': '확인 ✅ 맞는 구역', 'obj': 'yakult'}]; f.log = lambda **k: None
app.MOCK['layout'] = [{'i': 0, 'name': 'yakult', 'x': 15, 'y': 0}, {'i': 1, 'name': 'carton', 'x': 18, 'y': 5}]
app.mock_score(f)
cfg.update({'act': {'ensemble': False}}); app.mock_score(f); app.mock_score(f)
M = c.get('/api/mock').get_json(); print('mock', M['overall'], json.dumps(M['groups'], ensure_ascii=False), M['groups_overlap'], M['phase_avg'])
st = c.get('/api/stats').get_json() if c.get('/api/stats').status_code == 200 else None
print('stats ci', st['by_method'][:1] if st else 'no /api/stats')
pf = c.get('/api/preflight').get_json(); print('pf', [(i['name'], i['status'], i['detail'][:40]) for i in pf['items'] if any(k in i['name'] for k in ('전원', '온도', '떨림', 'offset'))])
print('state pt', c.get('/api/state').get_json()['auto'].get('phase_times'))
print('index', c.get('/').status_code)
os._exit(0)
