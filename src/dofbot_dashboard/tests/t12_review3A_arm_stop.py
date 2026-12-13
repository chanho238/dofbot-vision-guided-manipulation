# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, threading
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; c = app.app.test_client(); arm = app.arm; A = app.auto
arm.set_enabled(True); time.sleep(1.0)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)

W = {'n': 0, 'last': None}
orig_w6, orig_w = arm.write6, arm.write
def w6(a, ms): W['n'] += 1; W['last'] = list(a); return orig_w6(a, ms)
def w1(s, ang, ms): W['n'] += 1; W['last'] = (s, ang); return orig_w(s, ang, ms)
arm.write6, arm.write = w6, w1

print('== 10 정지 후 전송')
ev = threading.Event(); ev.set(); W['n'] = 0
r = arm.move_and_wait([90, 90, 90, 90, 90, 90], 300, ev)
chk('10 정지 켜진 뒤 move_and_wait 전송 0회', r is False and W['n'] == 0, (r, W['n']))
arm.enabled = False; W['n'] = 0
r = arm.move_and_wait([90, 90, 90, 90, 90, 90], 300, None); arm.enabled = True
chk('10b 모터 꺼짐 전송 0회', r is False and W['n'] == 0, W['n'])

print('== 11 go_xyz 실패 전파 + 실패 뒤 하강 0회')
A.stop(); W['n'] = 0
ok, _ = A.go_xyz(18, 0, 8, 90, 60)
chk('11 정지 중 go_xyz → 실패 반환·전송 0', ok is False and W['n'] == 0 and A.last_go == 'aborted', (ok, W['n'], A.last_go))
A.stop_evt.clear(); A.abort_evt.clear()
# pick_one: 손목 돌리기(두 번째 go_xyz)가 거절되는 경우 → 하강 호출 0
calls = {'descend': 0, 'contact': 0, 'go': 0}
od, odc, og = A.descend, A.descend_contact, A.go_xyz
def g2(*a, **k):
    calls['go'] += 1
    if calls['go'] == 2:
        A.last_go = 'blocked'; return False, None
    return og(*a, **k)
A.go_xyz = g2
A.descend = lambda *a, **k: (calls.__setitem__('descend', calls['descend'] + 1), True)[1]
A.descend_contact = lambda *a, **k: (calls.__setitem__('contact', calls['contact'] + 1), (True, None))[1]
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); time.sleep(1.5)
with app.vision.lock: objs = [o for o in app.vision.objects if o.get('pickable')]
print('  objs', [x['name'] for x in objs]); o = dict(objs[0]); A.t_start = time.time()
cfg['act']['enabled_classes'] = []
rec = A.pick_one(o)
chk('11b 손목 돌리기 실패 → 하강 0회', calls['descend'] == 0 and calls['contact'] == 0 and '이동 실패' in rec['stage'], (rec['stage'], calls))
A.go_xyz, A.descend, A.descend_contact = og, od, odc

print('== 12 접촉 하강: 관절 안 읽힘 / 이동 거절')
arm_sim = arm.sim; arm.sim = False
save_w6 = arm.write6
def fw6(a, ms):
    arm.cmd = list(a); return True
arm.write6 = fw6
oread = arm.read; arm.read = lambda sid: None
r, info = A.descend_contact(18, 0, 8, 0.5, 90, 60)
chk('12 관절 0개 읽힘 → 측정값(-0.9) 안 씀, 설정 높이로', r == 'fallback' and info['z'] == 0.5 and info.get('unmeasured'), (r, info))
cfg['contact_grasp']['unmeasured'] = 'fail'
r, info = A.descend_contact(18, 0, 8, 0.5, 90, 60)
chk('12b unmeasured=fail → 쥐기 안 함', r == 'unmeasured' and info['z'] == 1.5, (r, info))
cfg['contact_grasp']['unmeasured'] = 'fallback'
arm.read = oread
omw = arm.move_and_wait; cnt = {'n': 0}
def mw(*a, **k):
    cnt['n'] += 1
    return cnt['n'] <= 3          # 하강 시작(직선 이동)까지는 되고, 접촉 단계 이동은 거절
arm.move_and_wait = mw
r, info = A.descend_contact(18, 0, 8, 0.5, 90, 60)
chk('12c 이동 거절 → 성공 아님', r is False, (r, info))
arm.move_and_wait = omw
# 정상 측정: 1.0cm 에서 밀림 → found
def rd(sid):
    return (arm.cmd[sid - 1] + (10 if A_low['z'] else 0))
A_low = {'z': False}
def mw2(a, ms, stop=None, **k):
    sv = a; return orig_w6(a, ms) is not False
arm.move_and_wait = omw; arm.sim = arm_sim; arm.write6 = save_w6

print('== 13·16 ACT 보호')
chk('13 정기구학 오류 → 막음', app.act_guard([float('nan')] * 6) is False and app.act_guard(None) is False)
class FakePol:
    K, hz = 10, 20
    def infer(self, f, q):
        t = np.array(q, np.float32).copy(); t[4] += 30; t[1] -= 60   # 손목 +30, 테이블 아래로
        return np.tile(t, (10, 1))
k = {'i': 0}
def gf():
    k['i'] += 1; return np.zeros((48, 64, 3), np.uint8) + (k['i'] % 200), k['i']
arm.write6, arm.write = orig_w6, orig_w
arm.write6([90, 90, 90, 90, 90, 60], 200); time.sleep(0.3)
w0 = arm.cmd[4]
r = core.run_act(FakePol(), gf, arm, {**cfg['act'], 'steps': 40, 'hz': 20, 'query_every': 2}, threading.Event(), guard=lambda c: False)
chk('16 40스텝 전부 막힘 → 손목 그대로 + 무효', abs(arm.cmd[4] - w0) < 0.01 and r == 'invalid' and '보호' in (core.ACT_STATS.get('why') or ''),
    (w0, arm.cmd[4], r, core.ACT_STATS.get('why')))
r = core.run_act(FakePol(), gf, arm, {**cfg['act'], 'steps': 10, 'hz': 20, 'query_every': 2}, threading.Event(), guard=lambda c: 1 / 0)
chk('16b 보호 검사 예외 → 막음', r == 'invalid' and core.ACT_STATS['guard_block'] == core.ACT_STATS['acted'], core.ACT_STATS.get('guard_block'))

print('== 30 재연결 중 대체 화면')
cw = app.cams['wrist']; cw.fallback = True
f, key = app.wrist_fresh_frame()
chk('30 손목 대체 화면 → 새 화면 아님', f is None)
cw.fallback = False
ct = app.cams[cfg['detect_camera']]; ct.fallback = True
o_, im = app.vision.analyze()
chk('30b 위 카메라 대체 화면 → 물체 0·화면 없음 (투표에서 새 화면 부족)', o_ == [] and im is None)
ct.fallback = False

print('== 15·52 동시 조작')
W['n'] = 0; arm.write6, arm.write = w6, w1
A.running = True
r = c.post('/api/verify/ref', json={'close': True})
chk('15 자동 분류 중 닫고 기준 저장 → 거절·그리퍼 명령 0', r.status_code == 409 and W['n'] == 0, (r.status_code, W['n'], r.get_json()['msg'][:40]))
for u, j in [('/api/gripper', {'action': 'close', 'angle': 170}), ('/api/servo', {'id': 6, 'angle': 170}), ('/api/arm/jitter', {'sec': 0.2})]:
    r = c.post(u, json=j)
    chk(f'15b 자동 분류 중 {u} 거절', r.status_code == 409 and W['n'] == 0, (r.status_code, W['n']))
A.running = False
# 보조 동작(떨림 시험) 중 시작 버튼 → 거절
done = {}
def jit(): done['r'] = app.app.test_client().post('/api/arm/jitter', json={'sec': 1.5}).get_json()
th = threading.Thread(target=jit); th.start(); time.sleep(0.4)
r = c.post('/api/auto/start', json={}).get_json()
chk('15c 떨림 시험 중 자동 분류 시작 거절', '떨림 시험' in r['msg'] and not A.running, r['msg'][:50])
r = c.post('/api/gripper', json={'action': 'open'})
chk('15d 떨림 시험 중 그리퍼 버튼 거절', r.status_code == 409)
th.join(); time.sleep(0.2)
chk('15e 떨림 시험 끝나면 잠금 풀림', app.MANUAL['what'] is None and c.post('/api/gripper', json={'action': 'open'}).status_code == 200)
arm.write6, arm.write = orig_w6, orig_w

print('== 52 사진 저장 실패')
oim = cv2.imwrite; cv2.imwrite = lambda *a, **k: False
r = c.post('/api/verify/ref', json={}).get_json()
chk('52 저장 실패 → 실패 표시', r['ok'] is False and '실패' in r['msg'], r['msg'][:40])
cv2.imwrite = oim
r = c.post('/api/verify/ref', json={}).get_json()
chk('52b 정상 저장', r['ok'] and os.path.exists(app.P('wrist_empty_ref.png')))

print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
