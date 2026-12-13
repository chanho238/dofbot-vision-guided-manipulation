# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-01 5차: 그리퍼 닫기 조절(공통·물체·자세) · 위치 보정 실시간/조절 · 색종이는 사람이 치움 · 보조 카메라만 · 실패 뒤 새 위치로 다시 집기
import sys, os, time, math, random
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t67')
os.makedirs(WORK + '/data_t67', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; A = app.auto; V = app.vision; arm = app.arm; c = app.app.test_client()
V.enabled = False
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(0.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
def eff(key):
    r = next(r for r in c.get('/api/grip_tune').get_json()['rows'] if r['key'] == key)
    return r['effective']['close'], r['effective']['squeeze']

print('== 1 그리퍼 닫기 조절: 자세 → 물체 → 공통 순서')
d0 = eff('yakult.standing'); dv = eff('vinyl_bag')
chk('1a 기본값(12-07 그리퍼 최대 180): 야쿠르트 180·조이기 14, 비닐 180', d0 == (180.0, 14.0) and dv[0] == 180.0, (d0, dv))
c.post('/api/grip_tune/set', json={'key': '*', 'field': 'close', 'value': 170})
chk('1b 공통 170 → 모든 물체 170', eff('yakult.standing')[0] == 170 and eff('vinyl_bag')[0] == 170 and eff('carton.wide')[0] == 170)
c.post('/api/grip_tune/set', json={'key': 'yakult', 'field': 'close', 'value': 172})
c.post('/api/grip_tune/set', json={'key': 'yakult.standing', 'field': 'close', 'value': 175})
c.post('/api/grip_tune/set', json={'key': 'yakult.lying', 'field': 'squeeze', 'value': 20})
chk('1c 야쿠르트 172, 선 병만 175, 누운 병 조이기 20 (다른 물체는 공통 170)',
    eff('yakult.standing') == (175.0, 14.0) and eff('yakult.lying') == (172.0, 20.0) and eff('carton.wide')[0] == 170, (eff('yakult.standing'), eff('yakult.lying')))
r = c.post('/api/grip_tune/set', json={'key': 'yakult', 'field': 'close', 'value': 30}).get_json()
chk('1d 범위 밖(30°) 거절', r.get('ok') is False, r)
c.post('/api/grip_tune/set', json={'key': '*', 'field': 'close', 'value': ''})
c.post('/api/grip_tune/set', json={'key': 'yakult', 'field': 'close', 'value': None})
chk('1e 비우면 기본값으로', eff('carton.wide')[0] == 180 and eff('yakult.lying')[0] == 180 and eff('yakult.standing')[0] == 175)
# 실제 집기에 적용되는지 (시뮬 팔)
for cat, (zx, zy) in {'paper': (14, 14), 'vinyl': (14, -14), 'plastic': (20, -10)}.items():
    app.ZONES[cat] = {'x': zx, 'y': zy, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
A._begin(False, True, 'test'); A.holding = lambda cc_, g_: True; A.choose_policy = lambda n, excl, rec: None
o = {'name': 'yakult', 'category': 'plastic', 'conf': 0.9, 'x': 17.0, 'y': 3.0, 'r': 17.3, 'box': [0, 0, 40, 40], 'u': 300, 'v': 200,
     'lying': False, 'axis_table': None, 'in_workspace': True}
rec = A.pick_one(dict(o), 'bin')
chk('1f 집기에 적용: 선 야쿠르트 닫는 각도 175 (자세 값)', (rec.get('grip_tune') or {}).get('close') == 175 and rec['grip_full']['cmd'] == 175, rec.get('grip_tune'))
# 조이기 값이 close_grip 에 쓰이는지 (서보 모형)
class Servo:
    def __init__(self, blk): self.pos, self.blk = 60.0, blk
    def write(self, sid, a, ms=0):
        if sid == 6: self.pos = min(float(a), self.blk)
    def read(self, sid): return self.pos
sv = Servo(core.grip_servo_for_width(3.8)); arm.sim = False; A.dry_run = False
ow, orr = arm.write, arm.read; arm.write, arm.read = sv.write, sv.read; _s = app.time.sleep; app.time.sleep = lambda *_: None
try:
    g = A.close_grip(dict(app.class_cfg('yakult'), grip_close=176.0, squeeze_tune=20.0), cfg['gripper_open'])
finally:
    arm.write, arm.read = ow, orr; arm.sim = True; app.time.sleep = _s
chk('1g 조이기 20 → 멈춘 각도 + 20 으로 유지', g['contact'] and abs(g['cmd'] - (g['at'] + 20)) < 1.0, (g['at'], g['cmd']))
c.post('/api/grip_tune/set', json={'key': 'yakult.standing', 'field': 'close', 'value': None})
c.post('/api/grip_tune/set', json={'key': 'yakult.lying', 'field': 'squeeze', 'value': None})

print('== 2 위치 보정 실시간·조절')
core.save_json(core.IKCORR_FILE, [{'x': 15.0, 'y': 0.0, 'ex': 0.3, 'ey': -0.2, 'src': 'auto'}, {'x': 20.0, 'y': 5.0, 'ex': 0.5, 'ey': 0.1, 'src': 'auto'}])
cfg.update({'ik_correction': True})
j = c.get('/api/corr_live?x=15&y=0').get_json()
chk('2a 보정점 2개 · 누른 자리(15,0) → 보정표대로 반대로 옮겨 보냄 (−3mm, +2mm)', j['n'] == 2 and j['probe']['shift_mm'] == [-3.0, 2.0], j['probe'])
j = c.post('/api/corr_live/set', json={'bias_mm': [1.5, -1.0]}).get_json()
j2 = c.get('/api/corr_live?x=15&y=0').get_json()
chk('2b 전체 이동 앞 +1.5 · 왼 −1.0mm → 모든 자리에 더해짐', j['ok'] and j2['probe']['shift_mm'] == [-1.5, 1.0], j2['probe'])
j = c.post('/api/corr_live/set', json={'bias_mm': [40, 0]}).get_json()
chk('2c 너무 큰 전체 이동(40mm) 거절', j['ok'] is False)
j = c.post('/api/corr_live/set', json={'mount_mm': [2.5, -1.5]}).get_json()
chk('2d 마커 어긋남 직접 조절 → 계산에 바로 쓰임', app.marker_off() == [0.25, -0.15], app.marker_off())
A._begin(False, True, 'test'); A.holding = lambda cc_, g_: True; A.choose_policy = lambda n, excl, rec: None
rec = A.pick_one(dict(o, x=15.0, y=0.0), 'bin')
L = c.get('/api/corr_live').get_json()['last']
chk('2e 집으면 마지막 집기의 보정이 바로 보임 (목표·보정표·전체 이동·마커 어긋남·보낸 위치)',
    L and L['target'] == [15.0, 0.0] and L['table_mm'] == [-1.5, 1.0] and L['mount_mm'] == [2.5, -1.5] and L['sent'] == [14.85, 0.1], L)
c.post('/api/corr_live/set', json={'bias_mm': [0, 0], 'mount_mm': [0, 0], 'on': False})
core.save_json(core.IKCORR_FILE, [])

print('== 3 보조 카메라만 (손목 카메라 접근 0번)')
cnt = {'get': 0, 'det': 0}
og_get, og_fresh, og_seq, og_det = app.cams['wrist'].get, app.cams['wrist'].fresh_after_now, app.cams['wrist'].get_seq, app.detector.detect
def wget(*a, **k): cnt['get'] += 1; return og_get(*a, **k)
def wfresh(*a, **k): cnt['get'] += 1; return og_fresh(*a, **k)
def wseq(*a, **k): cnt['get'] += 1; return og_seq(*a, **k)
def wdet(img, cam='top', *a, **k):
    if cam == 'wrist': cnt['det'] += 1
    return og_det(img, cam, *a, **k)
app.cams['wrist'].get, app.cams['wrist'].fresh_after_now, app.cams['wrist'].get_seq, app.detector.detect = wget, wfresh, wseq, wdet
cfg.update({'save_failures': True, 'wrist_align': {'enabled': True, 'J': [[1, 0], [0, 1]]}, 'grasp_verify': {'wrist': True}})
A._begin(False, True, 'test'); A.holding = lambda cc_, g_: True; A.choose_policy = app.AutoSorter.choose_policy.__get__(A)
for oo in (dict(o, conf=0.4), dict(o, name='vinyl_bag', category='vinyl', conf=0.4, x=18.0, y=-6.0, round=True)):
    A.pick_one(oo, 'bin')
arm.sim = False; A.dry_run = False
try:
    r1 = A.wrist_check('yakult'); r2 = A.zone_color_check('plastic'); r3 = A.knot_shift('vinyl_bag', 18, -6, 10); r4 = A.align('yakult', 17, 3, 10)
finally:
    arm.sim = True
app.cams['wrist'].get, app.cams['wrist'].fresh_after_now, app.cams['wrist'].get_seq, app.detector.detect = og_get, og_fresh, og_seq, og_det
chk('3a 집기 2번 + 손목 기능들(쥠 확인·색종이 색·주름·정렬) 직접 불러도 손목 카메라 화면 0번·손목 인식 0번', cnt == {'get': 0, 'det': 0}, cnt)
chk('3b 손목 쥠 확인 = "보조 카메라만 사용" (판정은 서보 + 위 카메라)', r1['verdict'] == 'unknown' and '보조' in r1['why'], r1)
chk('3c 색종이 도착은 서보 각도로만 (손목 색 확인 안 함)', r2.get('off') is True, r2)

print('== 4 실제 시험: 놓은 물체는 사람이 치움 (색종이 늘 빔)')
A._begin(False, False, 'auto')
A.placed = {'plastic': [(20.0, -10.0), (21.0, -9.0)]}
zx, zy, sl = A.drop_spot('plastic', app.ZONES['plastic'], {'grasp_z': 4.0})
chk('4a 색종이에 이미 놓은 기록이 있어도 늘 가운데에 놓음', (zx, zy) == (20, -10) and sl.get('cleared'), sl)
A._done_list, A._unseen_pending = [], []
v = {'name': 'paper_ball', 'category': 'paper', 'x0': 17.0, 'y0': 2.0, 'aid': 1, 'zone_before': [], 'ok': True,
     'rec': {'rid': 1, 'ok': True, 'released': True, 'drop_move': {'code': 'ok'}}}
A.history = [{'event': '시도', 'rid': 1, 'ok': True, 'obj': 'paper_ball', 'stage': '완료'}]
A.verify_place(v, [])
chk('4b 색종이 안에 안 보여도(치워짐) "색종이 위에서 놓음 + 원래 자리 빔" → 완료로 셈', A._done_list == ['paper_ball'], A._done_list)
v2 = dict(v, name='yakult', category='plastic', aid=2, rec={'rid': 2, 'ok': True, 'released': True, 'drop_move': {'code': 'ok'}})
A.history.append({'event': '시도', 'rid': 2, 'ok': True, 'obj': 'yakult', 'stage': '완료'})
A.verify_place(dict(v2, x0=20.0, y0=4.0), [{'name': 'yakult', 'category': 'plastic', 'x': 20.1, 'y': 4.2, 'conf': 0.9}])
chk('4c 원래 자리에 그대로 있으면(못 집음) 안 셈', A._done_list == ['paper_ball'], A._done_list)
A.running = False

print('== 5 집기 실패 뒤 물체가 밀리면 새 위치로 다시 집음')
world = [{'name': 'vinyl_bag', 'category': 'vinyl', 'conf': 0.9, 'x': 17.0, 'y': 3.0, 'r': 17.3, 'in_workspace': True, 'pickable': True,
          'box': [0, 0, 10, 10], 'u': 300, 'v': 200}]
calls = []
def wpick(o_, place='bin', hint=None):
    calls.append((round(o_['x'], 1), round(o_['y'], 1)))
    A.log(event='시도', obj=o_['name'], rid=len(calls), ok=len(calls) > 1, stage='빈손' if len(calls) == 1 else '완료')
    if len(calls) == 1:
        world[0] = dict(world[0], x=19.5, y=6.0)              # 첫 시도: 못 집고 밀어 버림
        return {'obj': o_['name'], 'category': 'vinyl', 'rid': 1, 'ok': False, 'stage': '빈손', 'sec': 4, 'released': False}
    world[0] = dict(world[0], x=24.0, y=2.0, in_zone='vinyl', pickable=False)
    return {'obj': o_['name'], 'category': 'vinyl', 'rid': 2, 'ok': True, 'stage': '완료', 'sec': 4, 'released': True,
            't_lift': 1.0, 'drop_move': {'code': 'ok', 'arrived': True}}
A_pick, A_go, A_av = A.pick_one, A.go_pose, V.analyze_voted
A.pick_one = wpick; A.go_pose = lambda *a_, **k_: True
V.analyze_voted = lambda cam=None: ([dict(w) for w in world], None)
app.ZONES['vinyl'] = {'x': 24.0, 'y': 2.0, 'ts': time.time() + 1e6, 'name': 'vinyl', 'len_cm': 5, 'wid_cm': 5}
cfg.update({'exam_set': 'custom', 'time_limit_s': 60}); app.exam_n = lambda: 1
A.start(); t0 = time.time()
while A.running and time.time() - t0 < 40: time.sleep(0.1)
A.pick_one, A.go_pose, V.analyze_voted = A_pick, A_go, A_av
chk('5 두 번째 시도는 다시 본 새 위치 (19.5, 6.0) 로 (처음 자리 아님)', calls[:2] == [(17.0, 3.0), (19.5, 6.0)], calls)
ok = all(res.values())
print(f'\n{sum(res.values())}/{len(res)} PASS')
sys.stdout.flush(); os._exit(0 if ok else 1)
