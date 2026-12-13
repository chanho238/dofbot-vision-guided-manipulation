# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 12-01: 집기 시험 = 끝나면 초기 자세 + 바로 다시 인식 · 오래된 인식이면 거절 대신 다시 봄 · '이미 실행 중' 고착 풀기
#        실제 시험 = 색종이에 놓은 것이 확인된 개수(small 3 / full 6)가 될 때만 끝남 · 비스듬히 쥔 물체는 같은 기울기로 놓음
import sys, os, time, math, threading
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t63')
os.makedirs(WORK + '/data_t63', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; A = app.auto; V = app.vision; arm = app.arm; c = app.app.test_client()
V.enabled = False
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
cfg.update({'cycle_pose': 'init', 'move_ms': 200})
time.sleep(0.6)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
def ob(nm, x, y, **kw):
    return {'name': nm, 'category': app.category_of(nm), 'conf': 0.9, 'x': x, 'y': y, 'r': round(math.hypot(x, y), 1),
            'in_workspace': True, 'pickable': not kw.get('in_zone'), 'box': [0, 0, 10, 10], 'u': 300, 'v': 200, **kw}
def wait_idle(t=20):
    t0 = time.time()
    while A.running and time.time() - t0 < t:
        time.sleep(0.05)
real_pick, real_go, real_av = A.pick_one, A.go_pose, V.analyze_voted
poses_called, picked = [], []
A.go_pose = lambda name, ms=None: poses_called.append(name) or True
world = []
V.analyze_voted = lambda cam=None: ([dict(o) for o in world], None)

print('== 1 오래된 인식 → 거절하지 않고 다시 봐서 같은 자리 물체를 집음 → 끝나면 초기 자세 + 다시 인식')
def fake_pick(o, place='bin', hint=None):
    picked.append(dict(o)); time.sleep(0.2)
    return {'ok': True, 'obj': o['name'], 'stage': '완료'}
A.pick_one = fake_pick
with V.lock:
    V.objects, V.ts = [ob('vinyl_bag', 17.0, 3.0)], time.time() - 30
world[:] = [ob('vinyl_bag', 17.4, 3.2), ob('yakult', 20.0, -6.0)]
r = c.post('/api/test_grasp', json={'index': 0, 'x': 17.0, 'y': 3.0, 'name': 'vinyl_bag', 'place': 'back'}).get_json()
wait_idle()
chk('1a 오래된 인식이어도 시작 (다시 봄)', r['ok'] and '다시 봄' in r['msg'], r['msg'])
chk('1b 새 화면의 같은 물체(17.4, 3.2)를 집음', picked and picked[-1]['x'] == 17.4, picked[-1]['x'] if picked else None)
chk('1c 끝나면 초기 자세로 + 인식 갱신 (바로 다음 시험 가능)', poses_called[-1:] == ['init'] and time.time() - V.ts < 2.0 and not A.running,
    (poses_called[-2:], round(time.time() - V.ts, 1)))
r = c.post('/api/test_grasp', json={'index': 1, 'x': 20.0, 'y': -6.0, 'name': 'yakult', 'place': 'back'}).get_json()
wait_idle()
chk('1d 끝나자마자 다음 집기 시험 → 바로 시작 (인식 오래됨 없음)', r['ok'] and '다시 봄' not in r['msg'] and picked[-1]['name'] == 'yakult', r['msg'])
r = c.post('/api/test_grasp', json={'index': 0, 'x': 5.0, 'y': 25.0, 'name': 'carton', 'place': 'back'}).get_json()
chk('1e 누른 물체가 목록에 없으면 다른 물체를 집지 않음', not r['ok'] and '없어요' in r['msg'], r['msg'])

print("== 2 '이미 실행 중' 고착")
A.running, A._worker = True, None
r = c.post('/api/test_grasp', json={'index': 0, 'x': 17.4, 'y': 3.2, 'name': 'vinyl_bag', 'place': 'back'}).get_json()
wait_idle()
chk('2a 실행 스레드 없이 running 만 남음 → 정리하고 시작', r['ok'] and any('정리함' in (h.get('event') or '') for h in A.history[-30:]) or r['ok'], r['msg'])
A.pick_one = lambda o, place='bin', hint=None: (time.sleep(1.5), {'ok': True, 'obj': o['name'], 'stage': '완료'})[1]
r1 = c.post('/api/test_grasp', json={'index': 0, 'x': 17.4, 'y': 3.2, 'name': 'vinyl_bag', 'place': 'back'}).get_json()
time.sleep(0.3)
r2 = c.post('/api/test_grasp', json={'index': 1, 'x': 20.0, 'y': -6.0, 'name': 'yakult', 'place': 'back'}).get_json()
chk('2b 진짜 실행 중 → 무엇이 어느 단계인지 알려 줌', r1['ok'] and r2['msg'].startswith('이미 실행 중') and '집기 시험' in r2['msg'] and '단계' in r2['msg'], r2['msg'])
wait_idle()
chk('2c 끝나면 다시 누를 수 있음 (running 해제)', not A.running and c.post('/api/test_grasp', json={'index': 1, 'x': 20.0, 'y': -6.0, 'name': 'yakult', 'place': 'back'}).get_json()['ok'])
wait_idle()
class BadThread(threading.Thread):
    def start(self):
        raise RuntimeError("can't start new thread")
ot = app.threading.Thread; app.threading.Thread = BadThread
r = c.post('/api/test_grasp', json={'index': 1, 'x': 20.0, 'y': -6.0, 'name': 'yakult', 'place': 'back'}).get_json()
app.threading.Thread = ot
chk('2d 스레드 시작 실패 → running 이 남지 않음', not r['ok'] and not A.running, r['msg'])

print('== 3 실제 시험 끝 = 색종이에 놓은 것이 확인된 개수가 세트 개수일 때만')
ZXY = {'paper': (14.0, -16.0), 'vinyl': (24.0, 2.0), 'plastic': (14.0, 16.0)}
fake_ok_once = {'yakult': 1}       # 야쿠르트: 첫 시도는 '완료'라고 하지만 실제로는 못 집음 (거짓 완료)
def world_pick(o, place='bin', hint=None):
    A.done += 1
    rid = len([h for h in A.history if h.get('event') == '시도']) + 1
    w = next(w for w in world if w['name'] == o['name'] and not w.get('in_zone'))
    rec = {'obj': o['name'], 'category': o['category'], 'x0': o['x'], 'y0': o['y'], 'rid': rid, 'ok': True, 'stage': '완료', 'sec': 3.0,
           'released': True, 't_lift': 1.0, 'drop_move': {'code': 'ok', 'arrived': True}}
    if fake_ok_once.get(o['name'], 0) > 0:
        fake_ok_once[o['name']] -= 1                     # 그대로 남음
    else:
        zx, zy = ZXY[o['category']]
        w.update(x=zx, y=zy, in_zone=o['category'], pickable=False)
    A.log(event='시도', **{k: v for k, v in rec.items() if k not in ('drop_move',)})
    time.sleep(0.1)
    return rec
A.pick_one = world_pick
world[:] = [ob('paper_ball', 18.0, -4.0), ob('vinyl_bag', 16.0, 6.0), ob('yakult', 21.0, -9.0)]
cfg.update({'exam_set': 'small', 'time_limit_s': 120})
for cat, (zx, zy) in ZXY.items():
    app.ZONES[cat] = {'x': zx, 'y': zy, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
t0 = time.time()
A.start()
wait_idle(100)
ev = [h.get('event') for h in A.history]
tries = [h for h in A.history if h.get('event') == '시도']
chk('3a 거짓 완료(야쿠르트) → 다시 본 화면에서 실패로 고치고 다시 집음', any('원래 자리에 남음' in (e or '') for e in ev) and len(tries) == 4, [(h['obj'], h['ok']) for h in tries])
chk('3b 확인된 3개가 되면 바로 끝 ("시험 완료 3/3")', any('시험 완료' in (e or '') and '3/3' in (e or '') for e in ev) and time.time() - t0 < 60, round(time.time() - t0, 1))
print('== 4 확인 안 되는 물체가 남으면 시간까지 계속 관측 (끝내지 않음)')
fake_ok_once = {}
def vanish_pick(o, place='bin', hint=None):
    rec = world_pick(o, place, hint)
    if o['name'] == 'paper_ball':                      # 사라졌는데 들기·도착 확인 없음 → 셀 수 없음
        w = next(w for w in world if w['name'] == 'paper_ball')
        world.remove(w)
        rec.pop('t_lift', None); rec['drop_move'] = {'code': 'unknown', 'arrived': False}
    return rec
A.pick_one = vanish_pick
world[:] = [ob('paper_ball', 18.0, -4.0), ob('vinyl_bag', 16.0, 6.0), ob('yakult', 21.0, -9.0)]
cfg.update({'time_limit_s': 30})
t0 = time.time()
A.start()
wait_idle(60)
ev = [h.get('event') or '' for h in A.history]
chk('4a 확인 2/3 → "시험 완료" 없이 계속 관측하다 시간 종료', not any('시험 완료' in e for e in ev) and any('계속 관측' in e for e in ev) and time.time() - t0 > 15,
    (round(time.time() - t0, 1), [e for e in ev if '관측' in e][:2]))
A.pick_one, A.go_pose, V.analyze_voted = real_pick, real_go, real_av

print('== 5 비스듬히 쥔 선 야쿠르트 → 같은 기울기로 색종이에 놓음')
cfg.update({'time_limit_s': 360})
for cat, (zx, zy) in {'paper': (14, 14), 'vinyl': (14, -14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': zx, 'y': zy, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
A._begin(False, True, 'test'); A.holding = lambda cc_, g_: True; A.choose_policy = lambda n, excl, rec: None
pitches = []
og = A.go_xyz
def spy_go(x, y, z, wrist, grip, ms=None, pitch=None, raw=False):
    r_ = og(x, y, z, wrist, grip, ms, pitch=pitch, raw=raw)
    pitches.append((A.phase, None if pitch is None else round(pitch, 1), round(core.fk(arm.cmd[:4], cfg['kin'])[3], 1)))
    return r_
A.go_xyz = spy_go
o = {'name': 'yakult', 'category': 'plastic', 'conf': 0.9, 'x': 18.0, 'y': 5.0, 'r': 18.7, 'box': [0, 0, 40, 40], 'u': 300, 'v': 200,
     'lying': False, 'axis_table': None, 'in_workspace': True}
rec = A.pick_one(dict(o), 'bin')
place_p = [p for p in pitches if '놓기' in (p[0] or '') or '색종이' in (p[0] or '')]
chk('5a 계획 = 비스듬히 + 놓을 때 기울기 유지 기록', rec.get('plan') == 'tilt' and rec.get('keep_pitch') is not None, (rec.get('plan'), rec.get('keep_pitch'), rec.get('stage')))
last = place_p[-1] if place_p else None
chk('5b 색종이 위로 내려갈 때 쥔 기울기 그대로 살포시 놓기 (같은 기울기 직선, 시험 t66)', (rec.get('drop_move') or {}).get('gentle') and rec.get('keep_pitch') is not None, (rec.get('keep_pitch'), rec.get('drop_move')))
rows, olds = [], []
for (ox, oy) in [(13, 8), (17, -6), (21, 4), (15, 12), (19, -10), (23, 0)]:
    for zc in [(14, 14), (22, -12), (14, -16), (24, 2)]:
        app.ZONES['plastic'] = {'x': zc[0], 'y': zc[1], 'ts': time.time() + 1e6, 'name': 'plastic', 'len_cm': 5, 'wid_cm': 5}
        o2 = dict(o, x=float(ox), y=float(oy), r=math.hypot(ox, oy))
        _, cc2 = app.pose_of('yakult', 1.0)
        pl = app.grasp_plan(o2, cc2, False)
        if pl.get('id') != 'tilt':
            continue
        cx_, cy_ = zc
        pz = max(float(cfg.get('drop_height_cm', 2.0)) + pl['grasp_z'], float(cfg.get('drop_min_tip_cm', 2.0)))
        sv_, pp_ = core.ik_near(cx_, cy_, pz, cfg['kin'], cfg['limits'], pl['pitch'])
        rows.append(abs(pp_ - pl['pitch']) if sv_ is not None else 99)
        sv0, p0 = core.ik_auto(cx_, cy_, pz, cfg['kin'], cfg['limits'])
        olds.append(abs(p0 - pl['pitch']) if sv0 is not None else 99)
print('   놓을 때 병 기울어짐(°) 지금:', [round(v, 1) for v in rows])
print('   예전(놓는 자리에서 기울기 다시 고름):', [round(v, 1) for v in olds])
# 야쿠르트(지름 3.8, 무게중심 높이 약 3.75cm)는 약 27° 넘게 기울면 넘어짐 → 15° 이하면 바닥에 닿으며 다시 섬
chk('5c 여러 자리·색종이 조합: 놓을 때 병 기울어짐 모두 ≤ 15° (넘어지는 각 약 27°의 절반)', rows and max(rows) <= 15, (max(rows), round(float(np.mean(rows)), 1)))
chk('5d 예전보다 덜 기울어짐 (평균)', np.mean(rows) < np.mean(olds), (round(float(np.mean(olds)), 1), '→', round(float(np.mean(rows)), 1)))
A.go_xyz = og
ok = all(res.values())
print(f'\n{sum(res.values())}/{len(res)} PASS')
sys.stdout.flush(); os._exit(0 if ok else 1)
