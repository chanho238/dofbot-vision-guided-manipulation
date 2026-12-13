# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math, threading, csv
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; c = app.app.test_client()
print('== 재질 규칙 이전', app.MATERIAL_MIGRATED, '| steel tumbler ->', core.material_of('steel tumbler', cfg), '| egg tray ->', core.material_of('egg tray', cfg), '| has old key', 'material_rules' in cfg.data)
app.arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]])
time.sleep(1.5)
A = app.auto
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 14, 'wid_cm': 12}
def pickable():
    with app.vision.lock: return [o for o in app.vision.objects if o.get('pickable')]
yak = [o for o in pickable() if o['name'] == 'yakult'][0]

print('== 1. 도착 unknown → 그리퍼 열기 전 확인')
A._begin(False, True, 'auto'); A.running = False
orig_drop, orig_arr, orig_col = A.drop_at_zone, A.arrive_check, A.zone_color_check
A.drop_at_zone = lambda cat, cc, zc, g: {'code': 'unknown', 'where': '구역 (22, -12)', 'z': 5}
A.arrive_check = lambda *a, **k: 'unknown'
A.zone_color_check = lambda cat: {'ok': False, 'frac': {'paper': 0.01, 'vinyl': 0.0, 'plastic': 0.02}, 'dominant': 'plastic'}
rec = A.pick_one(dict(yak), 'bin', {})
print('  색 확인 실패 →', rec['stage'], 'ok', rec['ok'], '| arrived', rec['drop_move'].get('arrived'), 'retry', rec['drop_move'].get('retry'), '| released', rec.get('released'))
A.zone_color_check = lambda cat: {'ok': True, 'frac': {'plastic': 0.4}, 'dominant': 'plastic'}
rec = A.pick_one(dict(yak), 'bin', {})
print('  색 확인 성공 →', rec['stage'], 'ok', rec['ok'], '| confirmed_by', rec['drop_move'].get('confirmed_by'))
A.drop_at_zone, A.arrive_check, A.zone_color_check = orig_drop, orig_arr, orig_col
# real colour check function on synthetic wrist frames
class FakeSimOff: pass
A2 = app.auto
orig_sim = app.arm.sim
app.arm.sim = False; A.dry_run = False
g0 = app.cams['wrist'].get
blue = np.zeros((480, 640, 3), np.uint8); blue[:] = (200, 60, 20)
red = np.zeros((480, 640, 3), np.uint8); red[:] = (30, 30, 210)
app.cams['wrist'].get = lambda: blue.copy(); print('  colour fn: blue paper for plastic ->', A.zone_color_check('plastic')['ok'], '| for paper ->', A.zone_color_check('paper')['ok'])
app.cams['wrist'].get = lambda: red.copy(); print('  colour fn: red paper for paper ->', A.zone_color_check('paper')['ok'])
app.cams['wrist'].get = g0; app.arm.sim = orig_sim

print('== 2. 들기 명령 vs 확인')
orig_h = A.holding
A.holding = lambda cc, grip: False
rec = A.pick_one(dict(yak), 'bin', {})
print('  서보 빈손 →', rec['stage'], 't_close', rec.get('t_close'), 't_lift_cmd', rec.get('t_lift_cmd'), 't_lift', rec.get('t_lift'))
A.holding = orig_h
rec_ok = A.pick_one(dict(yak), 'bin', {}); print('  정상 →', rec_ok['stage'], 't_lift', rec_ok.get('t_lift'), 'lift_by', rec_ok.get('lift_by'))

print('== 3. 채점: 6개 모두 놓았지만 확인 못 함')
class F: pass
f = F(); f.t_start = time.time() - 300; f.log = lambda **k: print('  log', k['event'])
app.MOCK['layout'] = [{'i': i, 'name': f'o{i}', 'x': 12 + i * 2, 'y': (-1) ** i * 5, 'truth': 'plastic'} for i in range(6)]
f.history = [{'event': '시도', 'obj': f'o{i}', 'x0': 12 + i * 2, 'y0': (-1) ** i * 5, 'ok': True, 'aid': 10 + i, 't_start': 10 + 40 * i,
              't_close': 15 + 40 * i, 't_lift': 16 + 40 * i, 't_release': 30 + 40 * i, 'released': True, 'category': 'plastic', 'sec': 20} for i in range(6)]
f.history += [{'event': '확인 — 구역에서 안 보임', 'aid': 10 + i, 'confirm': 'unseen'} for i in range(6)]
app.mock_score(f); L = app.MOCK['last']
print('  correct', L['correct'], 'unconfirmed', L['unconfirmed'], 'complete', L['complete'], 'all_correct', L['all_correct'], 'pct', L['pct'])
f.history.append({'event': '확인 ✅', 'aid': 10, 'confirm': 'zone', 'placed_zone': 'plastic'})
f.history.append({'event': '확인 ❌', 'aid': 11, 'confirm': 'zone', 'placed_zone': 'paper'})
f.history.append({'event': '시도', 'obj': 'oX', 'x0': 12, 'y0': 5, 'ok': False, 'aid': 99, 't_start': 300, 't_close': 305, 't_lift_cmd': 306, 'stage': '집기 실패(빈손)', 'sec': 5})
app.mock_score(f); L = app.MOCK['last']
print('  1 확인정답+1 다른구역 → correct', L['correct'], 'unconfirmed', L['unconfirmed'], 'complete', L['complete'], [(r['i'], r['status'], r['score']) for r in L['rows']][:3])
print('  ab_summary uses confirmed:', app.ab_summary([dict(L, ab='A', layout_id='x')])['by']['A']['correct_avg'])

print('== 4. 중복 실행')
app.MOCK['layout'] = [{'i': k, 'name': o['name'], 'x': o['x'], 'y': o['y'], 'truth': app.truth_of(o['name'])} for k, o in enumerate(pickable())]
res = []
ths = [threading.Thread(target=lambda: res.append(c.post('/api/mock/start').get_json()['msg'])) for _ in range(2)]
[t.start() for t in ths]; [t.join() for t in ths]
print('  두 번 동시에 →', res)
time.sleep(1.0)
seen_before = [it.get('seen') for it in app.MOCK['layout']]
print('  실행 중 다시 →', c.post('/api/mock/start').get_json()['msg'], '| 발견 기록 유지', seen_before == [it.get('seen') for it in app.MOCK['layout']])
print('  실행 중 새 배치 →', c.post('/api/mock/new', json={'n': 3}).get_json()['msg'])
c.post('/api/auto/stop'); t0 = time.time()
while app.auto.running and time.time() - t0 < 30: time.sleep(0.2)
core.find_act_policy = lambda name: ('/tmp/x.onnx', {})
class FP:
    K = 10; hz = 10
    def __init__(s, *a): pass
    def infer(s, f, cmd): time.sleep(0.05); return np.tile(np.array(cmd, np.float32), (10, 1))
core.ActPolicy = FP
cfg.update({'act': {'steps': 20}})
res = []
ths = [threading.Thread(target=lambda: res.append(c.post('/api/act/test', json={'name': 'yakult'}).get_json()['msg'])) for _ in range(2)]
[t.start() for t in ths]; [t.join() for t in ths]
print('  ACT 시험 두 번 →', res)
time.sleep(3)
print('  ACT 시험 끝 후 running', app.ACT_TEST['running'])

print('== 5. 성공 확인 화면 위 카메라 영상 번호')
orig_put = core.VideoSink.put
cnt = {'n': 0}
def flaky(self, img):
    if 'top' in os.path.basename(self.path):
        cnt['n'] += 1
        if cnt['n'] == 3: self.dropped += 1; return None
    return orig_put(self, img)
core.VideoSink.put = flaky
c.post('/api/record/start', json={'object': 'yakult', 'task': 'grasp', 'format': 'video'}); time.sleep(2.0)
for k in range(10): app.arm.write6([90, 120 - k, 20, 10, 90, 60 + k * 9], 50); time.sleep(0.08)
c.post('/api/record/stop', json={'success': True}); core.VideoSink.put = orig_put
ep = sorted(d for d in os.listdir(app.P('episodes')) if d.startswith('ep_'))[-1]
km = app.episode_keymoments(app.P('episodes', ep))
print('  vid_rows top 매핑 예', list(km['vid_rows']['top'].items())[:5], '| wrist', list(km['vid_rows']['wrist'].items())[:3])
print('  keyframes', c.get(f'/api/episodes/{ep}/keyframes.jpg').status_code)
print('  CAT_COLOR', app.CAT_COLOR)
print('index', c.get('/').status_code)
os._exit(0)
