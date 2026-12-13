# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t31')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; c = app.app.test_client(); arm = app.arm; A = app.auto
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
tip = lambda: core.fk(arm.cmd[:4], cfg['kin'])[:2]

print('== 계산')
chk('1 기본값 = 이동 없음 (모든 물체)', all(core.finger_shift(cfg, n, 17, 3, None, True) == (0.0, 0.0) for n in cfg['classes']))
chk('1b 키 없는 예전 설정도 이동 없음', core.finger_shift({'classes': {'yogurt_cup': {}}}, 'yogurt_cup', 17, 0, None, True) == (0.0, 0.0))
cc = {'classes': {'yogurt_cup': {'finger_offset_cm': [0, 2.5]}}}
dx, dy = core.finger_shift(cc, 'yogurt_cup', 17, 0, None, True)
chk('2 정면 물체 좌우 +2.5 → 로봇 왼쪽(+y) 2.5cm', abs(dx) < 1e-6 and abs(dy - 2.5) < 1e-6, (dx, dy))
dx, dy = core.finger_shift({'classes': {'yogurt_cup': {'finger_offset_cm': [1.0, 0]}}}, 'yogurt_cup', 0, 17, None, True)
chk('2b 앞뒤 +1 → 로봇에서 멀어지는 쪽', abs(dx) < 1e-6 and abs(dy - 1.0) < 1e-6, (dx, dy))
chk('2c 잘못된 값은 무시', core.finger_shift({'classes': {'yogurt_cup': {'finger_offset_cm': 'x'}}}, 'yogurt_cup', 17, 0, None, True) == (0.0, 0.0))

cfg['act']['start_mode'] = 'free'
chk('2d 누운 물체는 이동 없음', core.finger_shift(cc, 'yogurt_cup', 17, 0, None, True, lying=True) == (0.0, 0.0))
chk('2e 너무 큰 값은 6cm 로 제한', abs(core.finger_shift({'classes': {'yogurt_cup': {'finger_offset_cm': [0, 50]}}}, 'yogurt_cup', 17, 0, None, True)[1] - 6.0) < 1e-6)
name = 'carton'                                     # 시뮬에서 자리가 고정된 물체 (목록 순서는 바뀜 → 매번 이름으로 찾기)
def idx():
    with app.vision.lock:
        return next(k for k, o in enumerate(app.vision.objects) if o['name'] == name)
def obj():
    with app.vision.lock:
        return dict(next(o for o in app.vision.objects if o['name'] == name))
print('== [위로]', name, 'lying' if obj().get('lying') else 'standing')
app.TEACH.clear()
r0 = c.post('/api/goto_object', json={'index': idx(), 'align': False}).get_json(); p0 = tip()
cfg['classes'][name]['finger_offset_cm'] = [0, 2.0]
r1 = c.post('/api/goto_object', json={'index': idx(), 'align': False}).get_json(); p1 = tip()
o = obj(); ex = core.finger_shift(cfg, name, p0[0], p0[1], o.get('axis_table'), cfg['classes'][name].get('round', True))
d = (p1[0] - p0[0], p1[1] - p0[1])
chk('3 [위로] 도 같은 만큼 옮겨서 감 (시연 시작 = 자동 시작)', r0['ok'] and r1['ok'] and math.hypot(d[0] - ex[0], d[1] - ex[1]) < 0.4 and '손가락 위치 이동' in r1['msg'],
    (round(d[0], 2), round(d[1], 2), ex, r1['msg'][-40:]))

print('== 시연 학습: 이동분은 빼고 저장')
core.save_json(core.GRASP_FILE, {})
r = c.post('/api/grasp/teach', json={'ok': True}).get_json()
smp = core.grasp_data().get(name, [{}])[-1]
chk('4 학습값에 손가락 이동이 섞이지 않음', r['ok'] and abs(smp.get('perp', 9)) < 0.6 and abs(smp.get('along', 9)) < 0.6, (smp.get('along'), smp.get('perp'), r.get('msg')))

print('== 자동 집기 (규칙)')
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True
A.choose_policy = lambda n, excl, rec: None
seen = []
og = A.go_xyz
def spy(x, y, z, *a, **k):
    seen.append((round(x, 2), round(y, 2))); return og(x, y, z, *a, **k)
A.go_xyz = spy
rec = A.pick_one(obj(), 'bin')
chk('5 자동 집기에 finger_shift 기록·적용', rec.get('finger_shift') is not None and math.hypot(*rec['finger_shift']) > 1.9, (rec.get('finger_shift'), rec.get('stage')))
cfg['classes'][name]['finger_offset_cm'] = [0, 0]
seen.clear(); rec2 = A.pick_one(obj(), 'bin')
chk('5b 0 이면 예전과 같음 (기록 없음)', rec2.get('finger_shift') is None, rec2.get('finger_shift'))
A.go_xyz = og; del A.holding; A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
