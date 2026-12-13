# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math, threading
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; c = app.app.test_client(); arm = app.arm; A = app.auto
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 14, 'wid_cm': 12}
with app.vision.lock: objs = [dict(o) for o in app.vision.objects if o.get('pickable')]
zs_cfg = cfg['act']['start_z_cm']
tip_z = lambda: core.fk(arm.cmd[:4], cfg['kin'])[2]

print('== 시작 높이 계산')
z, why = app.act_start_z(17, 0, {'height': 6.0})
chk('1 고정 모드 → 바닥에서 start_z_cm', z == zs_cfg and why is None, (z, why))
z, why = app.act_start_z(17, 0, {'height': zs_cfg - 1})
chk('1b 시작 높이에 가까운 큰 물체 → ACT 안 씀(규칙 집기)', z is None and '규칙 집기' in why, why)

print('== [위로] = ACT 시작 자세')
app.TEACH.clear()
r = c.post('/api/goto_object', json={'index': next(i for i, o in enumerate(app.vision.objects) if o.get('pickable')), 'align': False}).get_json()
chk('2 [위로] → 바닥 기준 고정 높이로 이동·시작 위치 기록', r['ok'] and app.TEACH.get('start_z') == zs_cfg and abs(tip_z() - zs_cfg) < 0.6,
    (r['msg'][:70], app.TEACH.get('start_z'), round(tip_z(), 1)))

print('== 자동 분류에서 ACT 로 넘어가는 높이')
seen = {}
class FakePol: K, hz = 10, 10
orun = core.run_act
def fake_run(pol, gf, arm_, ac, stop, guard=None):
    seen['z'] = tip_z(); core.ACT_STATS.clear(); core.ACT_STATS.update(why='test'); return 'invalid'
core.run_act = fake_run
A.choose_policy = lambda name, excl, rec: FakePol() if 'act' not in excl else None
A._begin(False, True, 'test')
A.holding = lambda cc, g: True
rec = A.pick_one(dict(objs[0]), 'bin')
chk('3 ACT 전환 직전 그리퍼 높이 = 시연 시작 높이', abs(seen.get('z', -99) - zs_cfg) < 0.6 and rec.get('act_start_z') == zs_cfg, (round(seen.get('z', -99), 1), rec.get('act_start_z')))
seen.clear()
cls = objs[0]['name']; old_h = cfg['classes'][cls]['height']
cfg['classes'][cls]['height'] = zs_cfg - 0.5
o2 = dict(objs[0]); o2.pop('eff_height', None)
rec = A.pick_one(o2, 'bin')
cfg['classes'][cls]['height'] = old_h
chk('3b 시작 높이보다 큰 처음 보는 물체 → ACT 안 부르고 규칙 집기', 'z' not in seen and rec.get('act_skip') and rec.get('method') == 'rule', (rec.get('act_skip'), rec.get('method')))
del A.holding; A.running = False; core.run_act = orun

print('== 시연 길이')
rec_ = app.recorder
cfg.update({'act': {'steps': 20, 'hz': 10}})                   # ACT 2초
c.post('/api/record/start', json={'obj': cls, 'hz': 0, 'task': 'grasp'}); time.sleep(0.5)
st = c.get('/api/state').get_json()['recorder']
chk('4 녹화 중 화면에 경과 시간 / ACT 실행 시간 표시', st['running'] and st['sec'] is not None and st['act_sec'] == 2.0, st)
time.sleep(2.2)
m = c.post('/api/record/stop', json={'success': True}).get_json()['msg']
chk('4b 시연이 ACT 실행 시간보다 길면 경고 + 권장 steps', '⚠ 시연' in m and 'act.steps' in m, m[-90:])
cfg.update({'act': {'steps': 60}})
time.sleep(0.5)
c.post('/api/record/start', json={'obj': cls, 'hz': 0, 'task': 'grasp'}); time.sleep(1.0)
m = c.post('/api/record/stop', json={'success': True}).get_json()['msg']
chk('4c 짧은 시연 → 안 ✅', 'ACT 실행' in m and '✅' in m, m[-50:])
print('index', c.get('/').status_code)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
