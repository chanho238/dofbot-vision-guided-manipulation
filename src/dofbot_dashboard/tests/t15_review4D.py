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
time.sleep(1.2)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)

print('== 07·41 같은 컵 채점')
lay = [{'i': 0, 'name': 'cup', 'x': 15.0, 'y': 0.0, 'truth': 'plastic'}, {'i': 1, 'name': 'cup', 'x': 22.0, 'y': 0.0, 'truth': 'plastic'}]
H = [{'event': '시도', 'obj': 'cup', 'category': 'plastic', 'x0': 15.0, 'y0': 0.0, 'aid': 1, 'tid': '#1', 't_start': 10, 't_close': 15, 'sec': 8, 'stage': '집기 실패', 'ok': False},
     {'event': '시도', 'obj': 'cup', 'category': 'plastic', 'x0': 21.0, 'y0': 0.0, 'aid': 2, 'tid': '#1', 't_start': 30, 't_lift': 34, 't_close': 33, 't_release': 40, 'sec': 10, 'stage': '성공', 'ok': True}]
R = app.mock_score(run={'history': H, 'layout': lay, 'meta': {'id': 't', 'limit': 360}})
chk('07·41 밀린 1번 컵 재시도 → 1번 2회 / 2번 0회', [r['attempts'] for r in R['rows']] == [2, 0], [r['attempts'] for r in R['rows']])
H2 = H + [{'event': '시도', 'obj': 'cup', 'category': 'plastic', 'x0': 22.0, 'y0': 0.0, 'aid': 3, 'tid': '#2', 't_start': 50, 'sec': 5, 'stage': '집기 실패', 'ok': False}]
R = app.mock_score(run={'history': H2, 'layout': lay, 'meta': {'id': 't', 'limit': 360}})
chk('07·41b 2번 컵(#2) 시도는 2번 자리로', [r['attempts'] for r in R['rows']] == [2, 1], [r['attempts'] for r in R['rows']])

print('== 07 두 번째 컵을 첫 컵 바로 옆에')
A.history = []
v = {'name': 'cup', 'category': 'plastic', 'x0': 15, 'y0': 6, 'rec': {'aid': 9, 'drop_slot': {'x': 23.5, 'y': -12.0}},
     'zone_before': [(22.0, -12.0, 'cup', 'plastic')]}
A.verify_place(v, [{'name': 'cup', 'category': 'plastic', 'x': 22.0, 'y': -12.0, 'in_zone': 'plastic'}])
chk('07 먼저 넣은 컵만 → 확인 안 함', A.history[-1].get('confirm') != 'zone', A.history[-1]['event'])
A.verify_place(v, [{'name': 'cup', 'category': 'plastic', 'x': 22.0, 'y': -12.0, 'in_zone': 'plastic'},
                   {'name': 'cup', 'category': 'plastic', 'x': 22.0, 'y': -10.6, 'in_zone': 'plastic'}])     # 1.4cm 옆
chk('07b 첫 컵 1.4cm 옆에 놓은 두 번째 컵 → 확인', A.history[-1].get('confirm') == 'zone', A.history[-1]['event'])
A.verify_place(v, [{'name': 'cup', 'category': 'plastic', 'x': 22.0, 'y': -12.0, 'in_zone': 'plastic'},
                   {'name': 'bottle', 'category': 'plastic', 'x': 23.3, 'y': -11.8, 'in_zone': 'plastic'}])  # 이름이 다르게 보임
chk('07c 이름이 달리 보여도 놓은 자리에서 수가 늘면 확인', A.history[-1].get('confirm') == 'zone', A.history[-1]['event'])
A.verify_place(v, [{'name': 'cup', 'category': 'plastic', 'x': 22.0, 'y': -12.0, 'in_zone': 'plastic'},
                   {'name': 'cup', 'category': 'paper', 'x': 14.0, 'y': -14.0, 'in_zone': 'paper'}])
chk('07d 다른 색종이에서 수가 늘면 다른 구역', '다른 구역' in A.history[-1]['event'], A.history[-1]['event'])

print('== 39 마감 시각')
A._begin(True, True, 'test'); A.running = False
t1 = A.rel_t(); time.sleep(0.037); t2 = A.rel_t()
chk('39 채점 시각이 0.1초 반올림 아님 (ms 단위)', abs((t2 - t1) - 0.037) < 0.015 and t2 != round(t2, 1) or abs(t2 - round(t2, 1)) > 0, (t1, t2))
def sc(tr):
    H = [{'event': '시도', 'obj': 'carton', 'category': 'paper', 'x0': 20, 'y0': 0, 'aid': 1, 't_start': 340, 't_lift': 350, 't_close': 349,
          't_release': tr, 'sec': 20, 'stage': '성공', 'ok': True}, {'event': '확인', 'aid': 1, 'confirm': 'zone', 'placed_zone': 'paper', 't': 365}]
    return app.mock_score(run={'history': H, 'layout': [{'i': 0, 'name': 'carton', 'x': 20, 'y': 0, 'truth': 'paper'}], 'meta': {'id': 'x', 'limit': 360}})['rows'][0]['score']
s = [sc(359.99), sc(360.0), sc(360.04)]
chk('39b 359.99 / 360.00 / 360.04 → 1.0 / 1.0 / 0.6', s == [1.0, 1.0, 0.6], s)

print('== 02 열기 명령 거절')
arm.enabled = False
class O: pass
rec = {'stage': None, 'ok': False}
# pick_one 끝부분만: 직접 쓰기 거절 확인
r_ = arm.write(6, 60, 400); arm.enabled = True
chk('02 모터 꺼짐 → write False (놓음 기록 안 하는 근거)', r_ is False)

print('== 14 ACT 건너뛰기')
W = {'n': 0, 'after': 0, 'skip_t': None}
ow6 = arm.write6
def w6(a_, ms):
    W['n'] += 1
    if W['skip_t'] is not None: W['after'] += 1
    return ow6(a_, ms)
arm.write6 = w6
class Pol:
    K, hz = 10, 20
    def infer(self, f, q): return np.tile(np.array(q, np.float32) + 1, (10, 1))
k = {'i': 0}
def gf():
    k['i'] += 1; return np.zeros((48, 64, 3), np.uint8) + (k['i'] % 200), k['i']
stop, abort = threading.Event(), threading.Event()
out = {}
th = threading.Thread(target=lambda: out.update(r=core.run_act(Pol(), gf, arm, {**cfg['act'], 'steps': 200, 'hz': 20, 'query_every': 2}, app.AnyEvent(stop, abort), guard=app.act_guard)))
th.start(); time.sleep(0.4)
abort.set(); W['skip_t'] = time.time(); th.join(3)
chk('14 ACT 중 건너뛰기 → 이후 서보 명령 0·정지로 끝남', out.get('r') is False and W['after'] == 0 and W['n'] > 2, (out.get('r'), W))
arm.write6 = ow6
# 정지 뒤 복귀 안 함
real_av = app.vision.analyze_voted
def slow_av(cam=None):
    time.sleep(0.5); app.vision.vote_info = {'frames': 4, 'fresh': 4}; return [], None
app.vision.analyze_voted = slow_av
A.start(False, False); time.sleep(0.8)
W2 = {'n': 0}
arm.write6 = lambda a_, ms: (W2.__setitem__('n', W2['n'] + 1), ow6(a_, ms))[1]
A.stop(); t0 = time.time()
while A.running and time.time() - t0 < 10: time.sleep(0.1)
arm.write6 = ow6; app.vision.analyze_voted = real_av
chk('14b 정지 뒤 팔 복귀 명령 0회', W2['n'] == 0 and any('복귀 안 함' in h['event'] for h in A.history), (W2, [h['event'] for h in A.history][-2:]))

print('== 15 자동 보정 중 비상 정지')
core.aruco_detect = lambda img, mid: {'u': 320.0, 'v': 240.0}
cfg.update({'aruco': {'settle_s': 0.3, 'grid': 3}})
r = c.post('/api/autocal/start', json={'kind': 'grid'}).get_json(); print('  ', r['msg'])
time.sleep(1.5)
running_before = app.autocal.running
W3 = {'n': 0}
c.post('/api/estop')
t_e = time.time()
arm.write6 = lambda a_, ms: (W3.__setitem__('n', W3['n'] + 1), ow6(a_, ms))[1]
t0 = time.time()
while app.autocal.running and time.time() - t0 < 10: time.sleep(0.1)
arm.write6 = ow6
res_ = app.autocal.result
arm.set_enabled(True)
msg = app.autocal.apply_table()
chk('15 비상 정지 → 자동 보정도 끝남·이후 명령 0', running_before and not app.autocal.running and W3['n'] == 0, (running_before, W3, round(time.time() - t_e, 1)))
chk('15b 중단된 격자는 보정표에 안 씀', res_.get('complete') is False and '중단된' in msg, msg)

print('== 31 마지막 사진 쓰기')
wr = core.ImageWriter(workers=1)
oim = core.cv2.imwrite
def slow(p, img, params=None):
    time.sleep(0.6); return oim(p, img, params or [])
core.cv2.imwrite = slow
wr.put((WORK + '/last.jpg'), np.zeros((10, 10, 3), np.uint8))
time.sleep(0.05)                                # 작업자가 큐에서 꺼낸 뒤 (큐는 비었지만 쓰는 중)
t0 = time.time(); ok = wr.flush(5); dt = time.time() - t0
core.cv2.imwrite = oim
chk('31 큐가 비어도 쓰는 중이면 기다림 → 파일 생긴 뒤 반환', ok and dt > 0.4 and os.path.exists((WORK + '/last.jpg')), round(dt, 2))

print('== 46 동시 저장')
p = (WORK + '/x.json'); errs = []
def w(k):
    for i in range(40):
        try: core.save_json(p, {'k': k, 'i': i})
        except Exception as e: errs.append(repr(e))
ths = [threading.Thread(target=w, args=(k,)) for k in range(4)]
[t.start() for t in ths]; [t.join() for t in ths]
chk('46 같은 파일 동시 저장 예외 0', not errs and json.load(open(p)), errs[:2])
def up(key, val):
    for i in range(30): cfg.update({key: val + i})
t1_ = threading.Thread(target=up, args=('jitter_warn_deg', 100)); t2_ = threading.Thread(target=up, args=('end_margin_s', 200))
t1_.start(); t2_.start(); t1_.join(); t2_.join()
d = json.load(open(app.P('config.json')))
chk('46b 서로 다른 항목 동시 변경 → 둘 다 남음', d['jitter_warn_deg'] == 129 and d['end_margin_s'] == 229, (d['jitter_warn_deg'], d['end_margin_s']))
print('index', c.get('/').status_code)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
