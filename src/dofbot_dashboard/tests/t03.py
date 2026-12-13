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
cfg = app.cfg
c = app.app.test_client()
app.arm.set_enabled(True)
time.sleep(1.5)
# ---- ③ voting with injected flicker
seq = []
def mk(name, x, y, conf=0.8): return {'name': name, 'x': x, 'y': y, 'conf': conf, 'u': 100+x, 'v': 100+y, 'box': [0,0,10,10], 'category': app.category_of(name), 'in_workspace': True}
frames = [[mk('yakult', 15, 2), mk('carton', 18, -5)],
          [mk('yakult', 15.3, 2.1), mk('carton', 18.2, -5), mk('ghost', 12, 8, 0.5)],
          [mk('yogurt_cup', 15.1, 1.9, 0.5), mk('carton', 17.9, -5.1)],
          [mk('yakult', 14.9, 2.0), mk('snack_wrapper', 20, 6, 0.4)]]
it = iter(frames)
orig = app.vision.analyze
_k=[0]
def _fa(cam=None):
    _k[0]+=1; app.vision.last_src={'seq': 1000+_k[0], 'sig': None, 'src': f'top:{1000+_k[0]}'}
    return [dict(o, src=f'top:{1000+_k[0]}') for o in next(it)], np.zeros((4,4,3),np.uint8)
app.vision.analyze = _fa
r, _ = app.vision.analyze_voted()
print('vote', [(o['name'], o['x'], o['y'], o.get('votes'), o.get('name_votes')) for o in r], app.vision.vote_info)
app.vision.analyze = orig
print('vote test', c.post('/api/vote/test').get_json()['msg'])

# ---- ① contact descent with fake arm
class FakeArm:
    sim = False; enabled = True; torque = True
    def __init__(s): s.cmd = list(app.arm.cmd); s.reads = 0
    def move_and_wait(s, sv, ms, evt=None, settle=0.3): s.cmd = list(sv); return True
    def write(s, i, a, ms): s.cmd[i-1] = a
    def write6(s, v, ms): s.cmd = list(v)
    def read(s, k):
        x, y, z, p = core.fk(s.cmd[:5], cfg['kin'])
        lag = 8 if z < 0.35 else 0          # table "surface" at z=0.35 (height setting was wrong)
        return s.cmd[k-1] - (lag if k == 2 else 0)
real = app.arm
app.arm = FakeArm()
A = app.auto
A.dry_run = False
ok, info = A.descend_contact(16, 0, 9, 0.3, app.wrist_neutral(), 60)
print('contact', ok, info, A.last_descent)
cfg.update({'contact_grasp': {'lag': 20}})     # never detects -> goes to min_z
ok, info = A.descend_contact(16, 0, 9, 0.3, app.wrist_neutral(), 60)
print('contact none', ok, info)
cfg.update({'contact_grasp': {'lag': 6}})
app.arm = real

# ---- ② wrist check
print('no ref', A.wrist_check())
print(c.post('/api/verify/ref', json={'close': True}).get_json()['msg'])
print('empty', {k: v for k, v in A.wrist_check().items() if k != 'roi'})
g0 = app.cams['wrist'].get
def held():
    f = g0().copy(); h, w = f.shape[:2]
    cv2.rectangle(f, (int(w*.35), int(h*.55)), (int(w*.65), int(h*.95)), (230, 230, 230), -1); return f
app.cams['wrist'].get = held
print('holding', {k: v for k, v in A.wrist_check().items() if k != 'roi'})
print(c.post('/api/verify/check').get_json()['msg'])
app.cams['wrist'].get = g0
# top origin
o = mk('yakult', 15, 2)
app.vision.analyze = lambda cam=None: ([mk('yakult', 15.5, 2.3)], None)
print('top still', A.top_origin_check(o))
app.vision.analyze = lambda cam=None: ([mk('carton', 18, -5)], None)
print('top gone', A.top_origin_check(o))
app.vision.analyze = orig
# verify log + stats
for s, lab in [(30, True), (28, True), (35, True), (4, False), (6, False), (5, False)]:
    A._verify_log({'ok': lab, 'stage': '완료' if lab else '집기 실패(빈손)', 'obj': 'x', 'verify': {'lag_ok': not lab or s == 30, 'wrist': {'score': s}}})
st = c.get('/api/verify/stats').get_json(); print('stats', {k: v for k, v in st.items() if k != 'recent'})
print('roi img', c.get('/download/wrist_roi.jpg').status_code)
pf = c.get('/api/preflight').get_json(); print('pf', [(i['name'], i['status']) for i in pf['items'] if '집기 확인' in i['name']])
# ---- full sim pick (smoke)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]])
time.sleep(2)
with app.vision.lock: objs = [o for o in app.vision.objects if o.get('pickable')]
print('pickable', [(o['name'], o['x'], o['y'], o['category']) for o in objs][:4])
if objs:
    o = objs[0]
    app.ZONES[o['category']] = {'x': 14, 'y': -12, 'ts': time.time(), 'name': 'z'}
    rec = A.pick_one(o, 'bin', {})
    print('pick', rec['stage'], rec.get('verify'), rec.get('contact'), rec.get('descent'))
    v = [o2 for o2 in objs if o2['category'] == 'vinyl']
    if v:
        app.ZONES['vinyl'] = {'x': 14, 'y': 12, 'ts': time.time(), 'name': 'z'}
        rec = A.pick_one(v[0], 'bin', {}); print('pick vinyl', rec['stage'], rec.get('contact'), rec.get('descent'))
print('index', c.get('/').status_code)
os._exit(0)
