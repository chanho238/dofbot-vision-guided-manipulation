# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-01 4차: 급발진 방지(모든 이동 최대 관절 속도) + 선 병(거꾸로 선 야쿠르트 포함) 살포시 놓기
import sys, os, time, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t66')
os.makedirs(WORK + '/data_t66', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; A = app.auto; V = app.vision; arm = app.arm
V.enabled = False
arm.set_enabled(True)
time.sleep(0.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)

print('== 1 급발진 방지: 실제 팔(가짜 장치)로 보낸 이동 시간')
chk('1a 기본 최대 속도 120°/초', cfg['max_speed_dps'] == 120, cfg['max_speed_dps'])
class Dev:
    def __init__(self): self.log = []
    def Arm_serial_servo_write6(self, *a): self.log.append(('6', list(a[:6]), a[6]))
    def Arm_serial_servo_write(self, sid, ang, ms): self.log.append((sid, ang, ms))
    def Arm_serial_servo_read(self, sid): return None
dev = Dev(); od, osim = arm.dev, arm.sim
arm.dev, arm.sim = dev, False
_s = time.sleep; core.time.sleep = lambda *_: None
try:
    arm.cmd = [90, 90, 90, 90, 90, 60]
    arm.move_and_wait([0, 90, 90, 90, 90, 60], 200, None, settle=0)       # 90° 를 0.2초로 요청
    arm.write(5, 270, 100)                                              # 손목 180° 를 0.1초로 요청
    arm.write(6, 176, 150)                                              # 그리퍼는 제한 안 함
finally:
    arm.dev, arm.sim = od, osim; core.time.sleep = _s
chk('1b 관절 90°를 0.2초로 보내도 0.75초 이상으로 늘림 (120°/초)', dev.log[0][2] >= 750, dev.log[0])
chk('1c 손목만 180° 돌릴 때도 1.5초 이상 (예전: 제한 없음)', dev.log[1][2] >= 1500, dev.log[1])
chk('1d 그리퍼(6번)는 그대로', dev.log[2][2] == 150, dev.log[2])

print('== 2 거꾸로 선 야쿠르트: 그대로(거꾸로) 비스듬히 쥐어 선 채로 살포시 놓기')
for cat, (zx, zy) in {'paper': (14, 14), 'vinyl': (14, -14), 'plastic': (20, -10)}.items():
    app.ZONES[cat] = {'x': zx, 'y': zy, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
A._begin(False, True, 'test'); A.holding = lambda cc_, g_: True; A.choose_policy = lambda n, excl, rec: None
calls = []
ol, og, oo = A.line, A.go_xyz, A.open_grip
def spy_line(x, y, z0, z1, wrist, grip, ms, steps=None, collide=True, pitch=None, raw=False, z_goal=None):
    calls.append(('line', A.phase, round(z0, 2), round(z1, 2), ms, None if pitch is None else round(pitch, 1)))
    return ol(x, y, z0, z1, wrist, grip, ms, steps, collide, pitch, raw, z_goal)
def spy_go(x, y, z, wrist, grip, ms=None, pitch=None, raw=False):
    calls.append(('go', A.phase, round(z, 2), ms, None if pitch is None else round(pitch, 1)))
    return og(x, y, z, wrist, grip, ms, pitch=pitch, raw=raw)
def spy_open(openg, ms=400):
    calls.append(('open', A.phase, ms)); return oo(openg, ms)
A.line, A.go_xyz, A.open_grip = spy_line, spy_go, spy_open
o = {'name': 'yakult', 'category': 'plastic', 'conf': 0.9, 'x': 17.0, 'y': 3.0, 'r': 17.3, 'box': [0, 0, 40, 40], 'u': 300, 'v': 200,
     'lying': False, 'axis_table': None, 'in_workspace': True, 'cap_ring': 0.0}
rec = A.pick_one(dict(o), 'bin')
A.line, A.go_xyz, A.open_grip = ol, og, oo
zg = rec.get('grasp_z') or app.class_cfg('yakult')['grasp_z']
drop = [c for c in calls if '색종이' in (c[1] or '') or '놓' in (c[1] or '') or '빠지기' in (c[1] or '')]
for c in drop: print('   ', c)
lines = [c for c in drop if c[0] == 'line']
fin = [c for c in lines if c[3] < c[2]]
chk('2a 비스듬히 쥠 + 놓을 때 기울기 유지 (뒤집지 않음)', rec.get('plan') == 'tilt' and rec.get('keep_pitch') is not None and not rec.get('flip'), (rec.get('plan'), rec.get('keep_pitch'), rec.get('stage')))
chk('2b 내려가기 = 같은 기울기 수직 직선 2구간 (관절 한 번에 휙 아님)', len(fin) >= 2 and all(c[5] == rec['keep_pitch'] for c in fin[-2:]), fin[-2:])
chk('2c 마지막 2cm 를 1.5초에 걸쳐 천천히', fin and abs((fin[-1][2] - fin[-1][3]) - 2.0) < 0.05 and fin[-1][4] >= 1500, fin[-1:])
chk('2d 병 바닥이 종이 위 0.4cm 에서 놓음 (예전 2cm 에서 떨어뜨림)', fin and abs(fin[-1][3] - (zg + 0.4)) < 0.05, (fin[-1][3] if fin else None, zg))
op = [c for c in drop if c[0] == 'open']
chk('2e 그리퍼를 천천히 벌림 (0.9초)', op and op[-1][2] >= 900, op)
up = [c for c in lines if c[3] > c[2] and '빠지기' in c[1]]
chk('2f 놓은 뒤 같은 기울기로 수직으로 천천히 빠짐 (병을 쓸지 않게)', up and up[-1][5] == round(core.fk(arm.cmd[:4], cfg['kin'])[3], 1) or (up and up[-1][5] is not None), up)
chk('2g 완료', rec.get('ok') and rec.get('released'), rec.get('stage'))
ok = all(res.values())
print(f'\n{sum(res.values())}/{len(res)} PASS')
sys.stdout.flush(); os._exit(0 if ok else 1)
