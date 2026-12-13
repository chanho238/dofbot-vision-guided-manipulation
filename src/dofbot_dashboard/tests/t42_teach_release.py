# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t42')
os.makedirs(WORK + '/data_t42', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; arm = app.arm; A = app.auto
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
k = cfg['kin']
c = app.app.test_client()
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
cfg.update({'use_variants': False, 'ik_correction': True})
core.save_json(core.IKCORR_FILE, [{'x': 16, 'y': -12, 'ex': 1.0, 'ey': -0.8}])   # 보정표가 있어도 가르친 위치엔 안 씀
print('== 팔로 구역 위치 가르치기')
sv, _ = core.ik_auto(17.0, -10.0, 4.0, k, cfg['limits'])
arm.write6(sv + [90, 150], 100); time.sleep(0.3)
r = c.post('/api/zone_teach', json={'cat': 'plastic'}).get_json()
p = cfg['zone_teach']['points'].get('plastic')
chk('1 지금 그리퍼 끝 위치 저장 (팔 좌표)', r['ok'] and p and abs(p['x'] - 17.0) < 0.05 and abs(p['y'] + 10.0) < 0.05, r.get('msg'))
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True
A.choose_policy = lambda n, excl, rec: None
seen = {'lines': []}
ol, og = A.line, A.go_xyz_checked
def sl(x, y, z0, z1, *a, **kw):
    seen['lines'].append((round(x, 2), round(y, 2), round(z0, 2), round(z1, 2), kw.get('collide', True), kw.get('raw', False))); return ol(x, y, z0, z1, *a, **kw)
A.line = sl
o = {'name': 'paper_ball', 'category': 'plastic', 'conf': 0.9, 'x': 18.0, 'y': 6.0, 'u': 300, 'v': 200, 'box': [280, 180, 320, 230],
     'lying': False, 'eff_height': 3.5, 'eff_grasp_z': 2.0, 'axis_table': None, 'wid_cm': 3.5, 'len_cm': 3.6}
rec = A.pick_one(dict(o), 'bin')
ds = rec.get('drop_slot') or {}
chk('2 놓을 때 가르친 위치 사용 (카메라 위치 22,-12 아님)', ds.get('taught') and abs(ds['x'] - 17.0) < 0.05 and abs(ds['y'] + 10.0) < 0.05, ds)
dl = [l for l in seen['lines'] if abs(l[0] - 17.0) < 0.05 and l[3] < l[2]]
chk('3 가르친 위치는 보정표를 안 씀 (raw)', dl and all(l[5] for l in dl), dl)
tip = core.fk(arm.cmd[:4], k)
chk('4 실제 명령 위치 = 가르친 위치', abs(tip[0] - 17.0) < 0.2 and abs(tip[1] + 10.0) < 0.2, [round(v, 2) for v in tip])
up = [l for l in seen['lines'] if abs(l[0] - 17.0) < 0.05 and l[3] > l[2]]
lift = cfg['release']['lift_cm']
chk('5 놓은 뒤 수직으로 위로 빠짐 (release.lift_cm)', up and abs((up[-1][3] - up[-1][2]) - lift) < 0.3, up)
print('== 해로운 규칙 끄기 (시험 모드)')
app.rules_preset('exam')
seen['lines'].clear()
rec = A.pick_one(dict(o), 'bin')
dd = [l for l in seen['lines'] if l[3] < l[2]]
chk('6 시험 모드: 놓을 때·집을 때 충돌 감지 안 함', dd and not any(l[4] for l in dd), dd)
# 도착 확인 실패(각도 차이) 흉내 → 시험 모드에서는 그대로 놓음
oac = A.arrive_check
A.arrive_check = lambda target=None, tol=None: 'blocked'
rec = A.pick_one(dict(o), 'bin')
chk('7 도착 확인 끔: 각도 차이가 나도 색종이에 놓음 (제자리로 안 돌아감)', rec.get('ok') and rec.get('released') and rec['stage'] == '완료', rec.get('stage'))
app.rules_preset('restore')
rec = A.pick_one(dict(o), 'bin')
chk('8 도착 확인 켬(예전): 각도 차이 → 놓지 않음', not rec.get('ok') and rec.get('stage') == '놓기 실패(이동)', rec.get('stage'))
A.arrive_check = oac
# 오래된 색종이 위치 (이번 판에 못 봄)
cfg.update({'zone_teach': {'enabled': False}})
app.ZONES['plastic']['ts'] = 0
rec = A.pick_one(dict(o), 'bin')
chk('9 이번 판에 못 본 색종이(규칙 켬) → 놓지 않음', rec.get('stage') == '놓기 실패(이동)', rec.get('stage'))
cfg.update({'rules': {'zone_fresh': False}})
rec = A.pick_one(dict(o), 'bin')
chk('10 규칙 끔(시험) → 마지막으로 본 위치에 놓음', rec.get('ok'), rec.get('stage'))
print('== 매번 돌아갈 자세 · 집는 순서')
cfg.update({'cycle_pose': 'init'})
chk('11 cycle_pose=init → 초기 자세', app.cycle_pose_name() == 'init')
cfg.update({'cycle_pose': 'home'})
chk('12 cycle_pose=home → 관측 자세', app.cycle_pose_name() == 'home')
objs = [dict(o, name='yakult', category='plastic', x=16.0, y=0.0, tid='#1', eff_height=7.5, eff_grasp_z=4.5),
        dict(o, name='carton', category='paper', x=16.0, y=8.0, tid='#2', eff_height=6.0, eff_grasp_z=2.5),
        dict(o, name='vinyl_bag', category='vinyl', x=16.0, y=-8.0, tid='#3', eff_height=3.0, eff_grasp_z=1.0)]
r = c.post('/api/pick_order', json={'enabled': True, 'order': ['vinyl', 'carton', 'bogus']}).get_json()
od = app.rank_candidates([dict(x) for x in objs], objs)['order']
chk('13 순서 지정: 비닐(재질) → 종이팩(이름) → 나머지', [x['name'] for x in od] == ['vinyl_bag', 'carton', 'yakult'] and cfg['pick_order']['order'] == ['vinyl', 'carton'],
    [x['name'] for x in od])
od = app.rank_candidates([dict(x) for x in objs], objs, deferred={'#3'})['order']
chk('14 미룬 물체는 순서 지정이어도 맨 뒤', od[-1]['name'] == 'vinyl_bag', [x['name'] for x in od])
c.post('/api/pick_order', json={'enabled': False})
A.line = ol; del A.holding; A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
