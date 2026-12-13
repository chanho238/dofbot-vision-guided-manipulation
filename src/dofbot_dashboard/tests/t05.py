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
print('== 1-1 색종이 높이')
cal = app.calib['top']; img = app.cams['top'].get()
cam_xy = cal.camera_xy((img.shape[1], img.shape[0])); print(' camera_xy', cam_xy, 'Hc', cfg['camera_height_cm'])
# pick a pixel whose table point is ~20cm from camera axis
u, v = 80, 100
raw = cal.px_to_table(u, v); print(' raw table pt', [round(t, 2) for t in raw], 'dist from axis', round(math.hypot(raw[0]-cam_xy[0], raw[1]-cam_xy[1]), 2))
orig = app.detector._detect
def fake(im, conf=None):
    return [{'name': 'red_zone', 'conf': 0.9, 'box': [u-15, v-15, u+15, v+15]},
            {'name': 'yakult', 'conf': 0.9, 'box': [300, 300, 344, 320]},    # lying (aspect 2.2)
            {'name': 'yakult', 'conf': 0.9, 'box': [400, 300, 420, 320]}]    # standing
app.detector._detect = fake
objs, _ = app.vision.analyze()
z = [o for o in objs if o['name'] == 'red_zone'][0]
print(' zone xy', z['x'], z['y'], 'eff_height', z['eff_height'], '(raw', round(raw[0], 1), round(raw[1], 1), ')')
for o in objs:
    if o['name'] == 'yakult': print(' yakult lying', o['lying'], 'eff_h', o['eff_height'], 'grasp_z', o['eff_grasp_z'], 'xy', o['x'], o['y'])
app.detector._detect = orig
time.sleep(1.0)
print('== zone check'); app.ZONES['paper'] = {'x': 20.0, 'y': 10.0, 'ts': time.time(), 'name': 'red_zone'}
print(' ', c.post('/api/zone_check', json={'measured': {'paper': [19.2, 10.5], 'vinyl': [1, 1]}}).get_json()['msg'])

print('== 1-2 이동 결과')
A = app.auto; A.dry_run = False; A._begin(False, True, 'auto'); A.running = False
class FakeArm:
    sim = False; enabled = True; torque = True
    def __init__(s, mode): s.cmd = list(app.arm.cmd); s.mode = mode; s.n = 0
    def move_and_wait(s, sv, ms, evt=None, settle=0.3, **k): s.cmd = list(sv); return True
    def write6(s, v, ms): s.cmd = list(v); return True
    def write(s, i, a_, ms): s.cmd[i-1] = a_; s.released = True
    def read(s, k):
        if s.mode == 'noread': return None
        if s.mode == 'blocked' and k == 2: return s.cmd[1] + 15
        if s.mode == 'collision':
            x, y, z, p = core.fk(s.cmd[:5], cfg['kin'])
            if z < 9 and k == 2: return s.cmd[1] - 20
        return s.cmd[k-1]
real = app.arm
cc = {'grasp_z': 1.5, 'height': 5, 'grip_close': 150}
app.ZONES['plastic'] = {'x': 19.0, 'y': 0.0, 'ts': time.time(), 'name': 'blue_zone'}
for mode in ('ok', 'blocked', 'collision', 'noread'):
    app.arm = FakeArm(mode); app.backlash_move.__globals__['arm'] = app.arm
    r = A.drop_at_zone('plastic', cc, 15, 140)
    print(f' {mode:9s} ->', r['code'], r.get('step'), r.get('retried'))
app.arm = FakeArm('ok'); app.ZONES['plastic'] = {'x': 40.0, 'y': 0.0, 'ts': time.time(), 'name': 'blue_zone'}
print(' unreachable ->', A.drop_at_zone('plastic', cc, 15, 140)['code'])
app.ZONES.pop('plastic'); print(' no zone ->', A.drop_at_zone('plastic', cc, 15, 140)['code'])
app.arm = FakeArm('noread'); print(' holding when read fails ->', A.holding(cc, {'contact': True, 'cmd': 140}))
app.arm = real; app.backlash_move.__globals__['arm'] = real

print('== 1-3 마감')
cfg.update({'time_limit_s': 360})
slow_obs = app.vision.analyze_voted
def slow(cam=None):
    time.sleep(1.8); return slow_obs(cam)
app.vision.analyze_voted = slow
A.single = False
A.start_real = A.start
msg = A.start(False, False)
A.t_start = time.time() - (360 - 9.0)     # 9초 남은 상태에서 시작 → 관측 1.8초 + 투표 → 8초 미만
t0 = time.time()
while A.running and time.time() - t0 < 40: time.sleep(0.2)
app.vision.analyze_voted = slow_obs
ev = [h['event'] for h in A.history]
print(' events', [e for e in ev if '시간' in e or e == '시도' or e == '팔 복귀'])

print('== 채점')
class F: pass
f = F(); f.t_start = time.time() - 370; f.log = lambda **k: print('  log', k['event'])
app.MOCK['layout'] = [{'i': 0, 'name': 'yakult', 'x': 15, 'y': 5, 'truth': 'plastic'},
                     {'i': 1, 'name': 'yakult', 'x': 15, 'y': -8, 'truth': 'plastic'},
                     {'i': 2, 'name': 'paper cup', 'x': 20, 'y': 0, 'truth': 'paper', 'seen': True, 'seen_cat': 'plastic'},
                     {'i': 3, 'name': 'carton', 'x': 12, 'y': 12, 'truth': 'paper'},
                     {'i': 4, 'name': 'snack_wrapper', 'x': 22, 'y': -3, 'truth': 'vinyl', 'seen': True},
                     {'i': 5, 'name': 'vinyl_bag', 'x': 18, 'y': 10, 'truth': 'vinyl'}]
f.history = [
  {'event': '시도', 'obj': 'yakult', 'x0': 15.3, 'y0': 5.2, 'ok': True, 'aid': 1, 't_start': 10, 't_close': 15, 't_lift': 16, 't_release': 25, 'category': 'plastic', 'sec': 15},   # 확인 안 됨
  {'event': '시도', 'obj': 'paper_cupX', 'x0': 20.1, 'y0': 0.3, 'ok': True, 'aid': 2, 't_start': 30, 't_close': 35, 't_lift': 36, 't_release': 45, 'category': 'plastic', 'sec': 15},
  {'event': '확인 ✅ 맞는 구역', 'aid': 2, 'confirm': 'zone', 'placed_zone': 'plastic', 't': 50},
  {'event': '시도', 'obj': 'carton', 'x0': 12, 'y0': 12, 'ok': False, 'aid': 3, 't_start': 60, 'stage': '도달 불가', 'sec': 1},
  {'event': '시도', 'obj': 'snack_wrapper', 'x0': 22, 'y0': -3, 'ok': False, 'aid': 4, 't_start': 70, 't_close': 75, 'stage': '집기 실패(빈손)', 'sec': 10},
  {'event': '시도', 'obj': 'snack_wrapper', 'x0': 22.5, 'y0': -3, 'ok': True, 'aid': 5, 't_start': 352, 't_close': 356, 't_lift': 357, 't_release': 362, 'category': 'vinyl', 'sec': 10},
  {'event': '시도', 'obj': 'vinyl_bag', 'x0': 18, 'y0': 10, 'ok': False, 'aid': 6, 't_start': 100, 't_close': 104, 't_lift': 105, 'stage': '옮기다 떨어뜨림', 'sec': 12},
  {'event': '팔 복귀', 't': 368}]
app.mock_score(f)
L = app.MOCK['last']
for r in L['rows']: print(f"  {r['i']} {r['name']:13s} {r['score']} | {r['why']} | {r['fail_type']}")
print('  metrics', {k: L[k] for k in ('correct', 'all_correct', 'untried', 'retry_sec', 't_last_release', 't_last_confirm', 't_return', 'fail_types')})
print('== API')
print(' new', c.post('/api/mock/new', json={'n': 3, 'source': 'tune'}).get_json()['msg'])
print(' reg', c.post('/api/mock/registry', json={'registry': {'종이컵': {'category': 'paper', 'set': 'tune'}, '플라스틱컵': {'category': 'plastic', 'set': 'final'}, '이상한컵': {}}}).get_json()['msg'])
print(' reg', c.post('/api/mock/registry', json={'registry': {'종이컵': {'category': 'paper', 'set': 'tune'}, '플라스틱컵': {'category': 'plastic', 'set': 'final'}}}).get_json()['msg'])
r = c.post('/api/mock/new', json={'n': 4, 'source': 'mix', 'seed': 7}).get_json(); print(' mix', r['msg'], [(i['name'], i['truth']) for i in r['layout']])
r2 = c.post('/api/mock/new', json={'n': 4, 'source': 'mix', 'seed': 7}).get_json(); print(' same seed same layout', [(i['x'], i['y']) for i in r['layout']] == [(i['x'], i['y']) for i in r2['layout']])
app.MOCK['layout'].append({'i': 9, 'name': '새물체', 'x': 14, 'y': 0, 'truth': None})
print(' start w/o truth', c.post('/api/mock/start').get_json()['msg'])
print(' truth', c.post('/api/mock/truth', json={'i': 9, 'category': 'vinyl', 'remember': True}).get_json()['msg'], '-> registry', c.get('/api/mock/registry').get_json().get('새물체'))
print(' index', c.get('/').status_code)
os._exit(0)
