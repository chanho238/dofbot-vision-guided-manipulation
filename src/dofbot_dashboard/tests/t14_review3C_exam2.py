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

print('== 24 색종이 경계')
zone = {'name': 'red_zone', 'category': 'paper', 'box': [100, 100, 200, 160], 'x': 20, 'y': 0, 'conf': 0.9}
def ob(u, v): return {'name': 'carton', 'category': 'paper', 'u': u, 'v': v, 'x': 15, 'y': 2, 'in_workspace': True, 'conf': 0.9}
o_out, o_in, o_far = ob(208, 130), ob(150, 130), ob(260, 130)
app.vision._mark_zones([dict(zone), o_out, o_in, o_far])
chk('24 색종이 밖 8px 종이 → 분류됨 아님·후보', o_out['in_zone'] is None and o_out.get('zone_edge') == 'paper' and o_out['pickable'], (o_out['in_zone'], o_out.get('zone_edge')))
chk('24b 색종이 안 → 분류됨', o_in['in_zone'] == 'paper' and not o_in['pickable'])
chk('24c 멀리 → 경계 표시 없음', o_far['in_zone'] is None and not o_far.get('zone_edge'))

print('== 07 배치점 1:1')
app.MOCK['layout'] = [{'i': 0, 'name': 'cup', 'x': 18.0, 'y': -3.0}, {'i': 1, 'name': 'cup', 'x': 18.0, 'y': 3.0}]
app.mock_mark_seen([{'name': 'cup', 'x': 18.0, 'y': 0.0, 'category': 'plastic'}])
chk('07 두 배치점 중간 물체 하나 → 한 자리만 발견', sum(bool(it.get('seen')) for it in app.MOCK['layout']) == 1, [it.get('seen') for it in app.MOCK['layout']])

print('== 27 이번 판 물체 번호')
A.tracks, A._tid_n = [], 0
o1 = [{'name': 'cup', 'x': 15.0, 'y': -6.0}, {'name': 'cup', 'x': 15.0, 'y': 6.0}]
A.assign_tids(o1)
o2 = [{'name': 'cup', 'x': 15.5, 'y': 6.5}, {'name': 'cup', 'x': 14.0, 'y': -5.0}]     # 순서 바뀌고 조금 움직임
A.assign_tids(o2)
chk('27 같은 이름 두 물체 → 다른 번호, 다음 관측에서도 유지', o1[0]['tid'] != o1[1]['tid'] and o2[1]['tid'] == o1[0]['tid'] and o2[0]['tid'] == o1[1]['tid'],
    [o['tid'] for o in o1 + o2])
o3 = [{'name': 'bag', 'x': 21.0, 'y': -6.0}]          # 6cm 밀렸지만 이름이 다르면 새 번호
A.assign_tids(o3)
chk('27b 멀고 이름 다르면 새 번호', o3[0]['tid'] not in (o1[0]['tid'], o1[1]['tid']), o3[0]['tid'])

# 실제 _run: 같은 이름(yakult) 2개, 1번만 계속 실패 → 1번만 미룸·포기, 2번은 따로 시도
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 14, 'wid_cm': 12}
real_av = app.vision.analyze_voted
state = {'placed': set(), 'calls': []}
two = [{'name': 'yakult', 'category': 'plastic', 'x': 17.0, 'y': -2.0, 'u': 300, 'v': 200, 'conf': 0.9, 'pickable': True, 'in_workspace': True, 'box': [290, 190, 310, 210]},
       {'name': 'yakult', 'category': 'plastic', 'x': 17.0, 'y': 6.0, 'u': 330, 'v': 200, 'conf': 0.9, 'pickable': True, 'in_workspace': True, 'box': [320, 190, 340, 210]}]
def fake_av(cam=None):
    app.vision.vote_info = {'frames': 4, 'fresh': 4}
    return [dict(o) for o in two if (o['x'], o['y']) not in state['placed']], None
app.vision.analyze_voted = fake_av
real_pick = A.pick_one
def pick(o, place='bin', hint=None):
    A.aid = getattr(A, 'aid', 0) + 1
    state['calls'].append((o['tid'], o['y']))
    ok = o['y'] > 0                          # 오른쪽(y=6) yakult 만 성공
    rec = {'obj': o['name'], 'category': o['category'], 'x0': o['x'], 'y0': o['y'], 'aid': A.aid, 'tid': o.get('tid'), 't_start': A.rel_t(),
           'method': 'rule', 'stage': '성공' if ok else '집기 실패(빈손)', 'ok': ok, 'place': place, 'sec': 3.0}
    if ok:
        state['placed'].add((o['x'], o['y']))
    A.log(event='시도', **rec); return rec
A.pick_one = pick
cfg.update({'max_retries': 1, 'exam_set': 'full', 'expected_objects': 2, 'empty_recheck': {'max': 0}})
A.dry_run = False
msg = A.start(False, False); t0 = time.time()
while A.running and time.time() - t0 < 60: time.sleep(0.2)
tids = [t for t, _ in state['calls']]
left_tid = next(t for t, y in state['calls'] if y < 0); right_tid = next(t for t, y in state['calls'] if y > 0)
ev = [h['event'] for h in A.history if h.get('event', '').startswith(('미룸', '재시도 한도'))]
chk('27c 실패한 1번 yakult 만 미룸·포기, 2번 yakult 는 따로 1번에 성공', tids.count(right_tid) == 1 and left_tid != right_tid and any('포기' in e for e in ev),
    (tids, ev))

A.stop()                                    # 12-01: 확인 개수가 안 차면 시간까지 계속 시도하므로 위 판을 멈춤
t0 = time.time()
while A.running and time.time() - t0 < 30: time.sleep(0.2)
print('== 29 남은 물체 없음 조기 종료')
cfg.update({'exam_set': 'full', 'expected_objects': 6, 'empty_recheck': {'max': 2, 'conf_scale': 0.7, 'diff_th': 35, 'min_area_px': 400}})
_tl = cfg['time_limit_s']; cfg.update({'time_limit_s': 30})
seen_scale = []
def empty_av(cam=None):
    seen_scale.append(app.detector.conf_scale)
    app.vision.vote_info = {'frames': 4, 'fresh': 4}
    return [], None
app.vision.analyze_voted = empty_av
A.start(False, False); t0 = time.time()
while A.running and time.time() - t0 < 60: time.sleep(0.2)
ev = [h['event'] for h in A.history if '후보 없음' in h.get('event', '') or '남은 물체 없음' in h.get('event', '')]
cfg.update({'time_limit_s': _tl})
# 12-01: 확인된 개수가 세트 개수가 될 때까지 끝내지 않음 → 문턱 낮춰 2번 다시 본 뒤에도 시간까지 계속 관측
chk('29 후보 없음 → 문턱 낮춰 2번 다시 관측 → 그 뒤에도 시간까지 계속 관측 (끝내지 않음)', len([e for e in ev if '다시 관측 (' in e]) == 2 and any('계속 관측' in e for e in ev) and not A.running, ev[:4])
chk('29b 다시 관측 때 인식 문턱 ×0.7', seen_scale[:3] == [1.0, 0.7, 0.7] and app.detector.conf_scale == 1.0, seen_scale)
app.vision.analyze_voted = real_av; A.pick_one = real_pick
# 빈 테이블 비교
time.sleep(0.5)
r = c.post('/api/table_ref').get_json(); print(' ', r['msg'][:30])
cam = app.cams['top']; og = cam.get
def get_with_obj():
    f = og()
    if f is not None:
        f = f.copy(); cv2.rectangle(f, (40, 40), (90, 90), (255, 255, 255), -1)
    return f
cam.get = get_with_obj
ch = app.table_changes([])
cam.get = og
chk('29c 빈 테이블과 비교 → 인식 안 된 달라진 곳 찾음', ch['ref'] and len(ch['blobs']) >= 1, ch['blobs'][:2])

print('== 41 같은 이름: 채점·확인을 번호로')
lay = [{'i': 0, 'name': 'cup', 'x': 15.0, 'y': -6.0, 'truth': 'plastic'}, {'i': 1, 'name': 'cup', 'x': 15.0, 'y': 6.0, 'truth': 'plastic'}]
H = [{'event': '시도', 'obj': 'cup', 'category': 'plastic', 'x0': 15.0, 'y0': -6.0, 'aid': 1, 'tid': '#1', 't_start': 10, 't_close': 15, 'sec': 8, 'stage': '집기 실패', 'ok': False},
     {'event': '시도', 'obj': 'cup', 'category': 'plastic', 'x0': 25.0, 'y0': -2.0, 'aid': 2, 'tid': '#1', 't_start': 30, 't_lift': 34, 't_close': 33, 't_release': 40, 'sec': 10, 'stage': '성공', 'ok': True},
     {'event': '확인', 'aid': 2, 'confirm': 'zone', 'placed_zone': 'plastic', 't': 45}]
R = app.mock_score(run={'history': H, 'layout': lay, 'meta': {'id': 't', 'limit': 360}})
rows = {r['i']: r for r in R['rows']}
chk('41 밀려 멀어진 1번 컵 시도 → 1번 자리로 (2번 컵에 안 섞임)', rows[0]['attempts'] == 2 and rows[0]['status'] == 'correct' and rows[1]['attempts'] == 0,
    (rows[0]['attempts'], rows[0]['status'], rows[1]['attempts']))
# verify_place: 다른 컵이 이미 색종이 안 → 이번 컵 확인으로 안 침
A.history = []
v = {'name': 'cup', 'category': 'plastic', 'x0': 15, 'y0': 6, 'rec': {'aid': 9}, 'zone_before': [(22.0, -12.0)]}
objs = [{'name': 'cup', 'category': 'plastic', 'x': 22.0, 'y': -12.0, 'in_zone': 'plastic'}]
A.verify_place(v, objs)
chk('41b 먼저 넣은 다른 컵만 보이면 맞는 구역 확인 안 함', A.history[-1].get('confirm') != 'zone', A.history[-1]['event'])
objs.append({'name': 'cup', 'category': 'plastic', 'x': 23.5, 'y': -9.0, 'in_zone': 'plastic'})
A.verify_place(v, objs)
chk('41c 새로 들어온 컵이 보이면 확인', A.history[-1].get('confirm') == 'zone', A.history[-1]['event'])
v2 = {'name': 'cup', 'category': 'plastic', 'x0': 15, 'y0': 6, 'rec': {'aid': 10}, 'zone_before': []}
A.verify_place(v2, [{'name': 'cup', 'category': 'plastic', 'x': 28.0, 'y': -12.0, 'in_zone': None, 'zone_edge': 'plastic'}])
chk('41d 가장자리 밖 → edge (들어간 것 아님)', A.history[-1].get('confirm') == 'edge', A.history[-1]['event'])
print('index', c.get('/').status_code)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
