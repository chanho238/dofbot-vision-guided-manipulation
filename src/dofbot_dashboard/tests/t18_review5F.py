# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math, threading, shutil, glob, csv, inspect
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
cfg['act']['enabled_classes'] = []
with app.vision.lock: objs = [o for o in app.vision.objects if o.get('pickable')]

print('======== F-1')
src = inspect.getsource(app.AutoSorter.pick_one)
chk('01 pick_one 안에 그리퍼 직접 열기(arm.write(6, openg)) 0곳', 'arm.write(6, openg' not in src, src.count('arm.write(6'))
o = dict(objs[0]); A._begin(False, True, 'test')
W = {'n': 0}; ow = arm.write
def w(sid, ang, ms):
    if sid == 6 and A.stop_evt.is_set(): W['n'] += 1
    return ow(sid, ang, ms)
arm.write = w
def hold_then_stop(cc, g):
    A.stop(); return False
A.holding = hold_then_stop
rec = A.pick_one(o, 'bin')
arm.write = ow; del A.holding; A.running = False; A.stop_evt.clear(); A.abort_evt.clear()
chk('01b 들기 확인 중 정지 → 빈손 분기에서도 열기 명령 0회', W['n'] == 0, (rec['stage'], W))
# 02
calls = []
ovu, ogl = core.variant_update, core.grasp_add
core.variant_update = lambda *a, **k: calls.append(('variant', a[2] if len(a) > 2 else None))
core.grasp_add = lambda *a, **k: calls.append(('learn', k.get('ok')))
A._begin(False, True, 'test')
A.holding = lambda cc, g: None
cfg['grasp_verify']['top'] = False
rec = A.pick_one(dict(objs[1]), 'bin')
del A.holding; A.running = False
chk('02 들기 확인 없이 놓음 → t_lift 비움·집기 학습 보류', rec.get('t_lift') is None and rec.get('lift_unconfirmed') and not calls
    and rec['aid'] in A.pending_learn and rec['evidence']['grasp'] is None, (rec.get('stage'), rec.get('t_lift'), calls, rec.get('evidence')))
v = {'name': rec['obj'], 'category': rec['category'], 'x0': rec['x0'], 'y0': rec['y0'], 'rec': rec, 'zone_before': []}
z = app.ZONES[rec['category']]
A.verify_place(v, [{'name': rec['obj'], 'category': rec['category'], 'x': z['x'], 'y': z['y'], 'in_zone': rec['category']}])
chk('02b 위 카메라가 구역에서 확인 → 그때 학습 반영(성공)', ('learn', True) in calls and rec['aid'] not in A.pending_learn, calls)
core.variant_update, core.grasp_add = ovu, ogl
# 21
ac = app.autocal
ac.result = {'kind': 'grid', 'complete': True, 'kin': {**cfg['kin'], 'a2': cfg['kin']['a2'] + 0.5},
             'samples': [{'tx': 14 + i, 'ty': 0, 'z': 4.0, 'found': True, 'valid': True, 'ex': 0.3, 'ey': 0.1} for i in range(5)]}
before = app.load_json(core.IKCORR_FILE, [])
msg = ac.apply_table()
chk('21 예전 팔 치수로 잰 격자 → 보정표 적용 거절', '예전 팔 치수' in msg and app.load_json(core.IKCORR_FILE, []) == before, msg[:60])
ac.result = {'kind': 'grid', 'complete': True, 'kin': dict(cfg['kin']), 'fit_kin': {k: cfg['kin'][k] for k in ('a2', 'a3', 'a4', 'offset')},
             'samples': [{'tx': 14 + i, 'ty': 0, 'z': 4.0, 'found': True, 'valid': True, 'ex': 0.3, 'ey': 0.1} for i in range(5)]}
ac.apply_fit()
msg = ac.apply_table()
chk('21b 팔 치수 적용 직후, 다시 측정 안 하고 적용 → 거절', '예전 팔 치수' in msg and not any(p.get('src') == 'auto' for p in app.load_json(core.IKCORR_FILE, [])), msg[:60])
# 22
cam = cfg['detect_camera']; V = app.vision
app.save_ref_image(cam); time.sleep(0.05)
V._check_drift(force=True)
d = dict(V.drift); d.update(px=5.0, M=[[1, 0, -5], [0, 1, 0]], inliers=100)
V.drift = d
H0 = app.calib[cam].H.copy()
osave = app.save_image; app.save_image = lambda p, img, params=None: False
ok, msg = V.fix_drift(force=True)
app.save_image = osave
chk('22 기준 사진 저장 실패 → 보정 실패·좌표 변환 그대로', ok is False and np.allclose(app.calib[cam].H, H0), msg[:50])
V.drift = dict(d)
ok, msg = V.fix_drift(force=True)
H1 = app.calib[cam].H.copy()
chk('22b 정상 → 한 번 반영', ok and not np.allclose(H1, H0), msg[:40])
V.drift = dict(d)                                       # 같은 밀림을 다시 입력
ok2, msg2 = V.fix_drift(force=True)
chk('22c 같은 밀림 재입력 → 두 번 반영 안 함 (−5 → −10px 안 됨)', ok2 is False and np.allclose(app.calib[cam].H, H1), msg2[:50])
# 23
ct = app.calib[cam]
ct.H_space = 'ud:fisheye:deadbeef'
xy = ct.px_to_table(300, 200); err = A._check_ready()
chk('23 좌표계가 보정 때와 다름 → 좌표 안 냄·자동 시작 막음', xy is None and err and '좌표계' in err, err)
ct.H_space = ct.space()

print('======== F-2')
def score(H, judge, lim=360):
    return app.mock_score(run={'history': H, 'layout': [{'i': 0, 'name': 'carton', 'x': 20, 'y': 0, 'truth': 'paper', 'judge': judge}], 'meta': {'id': 'x', 'limit': lim}})['rows'][0]
r1 = score([{'event': '시도', 'obj': 'carton', 'category': 'paper', 'x0': 20, 'y0': 0, 'aid': 1, 't_start': 359, 't_close': 361, 't_lift_cmd': 362, 't_lift': 362, 'sec': 5, 'stage': '옮기다 떨어뜨림', 'ok': False}], {'result': 'dropped'})
r2 = score([{'event': '시도', 'obj': 'carton', 'category': 'paper', 'x0': 20, 'y0': 0, 'aid': 1, 't_start': 350, 't_close': 354, 't_lift_cmd': 355, 't_lift': 355, 't_release': 361, 'sec': 12, 'stage': '성공', 'ok': True}], {'result': 'dropped'})
r3 = score([{'event': '시도', 'obj': 'carton', 'category': 'paper', 'x0': 20, 'y0': 0, 'aid': 1, 't_start': 350, 't_close': 358, 't_lift_cmd': 361, 'sec': 12, 'stage': '옮기다 떨어뜨림', 'ok': False}], {'result': 'dropped'})
chk('03·40 359 시작·361 닫기·362 들기 + 떨어뜨림 → 0.6 아님', (r1['score'] or 0) < 0.6, (r1['score'], r1['status']))
chk('03·40b 355 들기·361 놓기 + 떨어뜨림 → 0.6 유지', r2['score'] == 0.6, (r2['score'], r2['status']))
chk('03·40c 358 닫기·361 들기 → 0.3 (360초 안엔 닫기까지만)', r3['score'] == 0.3, (r3['score'], r3['status']))
# 04
app.MOCK['layout'] = [{'i': 0, 'name': 'carton', 'x': 20, 'y': 0, 'truth': 'paper'}]
app.MOCK['id'] = 'mock_layoutX'; app.MOCK['layout_id'] = 'mock_layoutX'
ost = A.start; A.start = lambda *a, **k: '자동 분류 시작'
c.post('/api/mock/start'); id1 = app.MOCK['id']; time.sleep(0.01)
c.post('/api/mock/repeat'); c.post('/api/mock/start'); id2 = app.MOCK['id']
A.start = ost; A.mock = False
chk('04 같은 배치 다시 하기 → 판마다 새 실행 번호, 배치 번호는 같음', id1 != id2 and id1.startswith('run_') and app.MOCK['layout_id'] == 'mock_layoutX', (id1, id2))
# 43
rid = 'run_test43'; rd = app.P('mock_runs', rid); os.makedirs(rd, exist_ok=True)
for aid in (1, 2):
    for k in ('pre', 'lift', 'post'):
        cv2.imwrite(os.path.join(rd, f'aid{aid}_{k}.jpg'), np.zeros((8, 8, 3), np.uint8))
H = [{'event': '시도', 'obj': 'carton', 'category': 'paper', 'x0': 20, 'y0': 0, 'aid': 1, 't_start': 359, 't_close': 359.5, 'sec': 1, 'stage': '집기 실패', 'ok': False},
     {'event': '시도', 'obj': 'carton', 'category': 'paper', 'x0': 20, 'y0': 0, 'aid': 2, 't_start': 361, 't_close': 362, 'sec': 1, 'stage': '집기 실패', 'ok': False}]
app.save_json(os.path.join(rd, 'run.json'), {'history': H, 'layout': [{'i': 0, 'name': 'carton', 'x': 20, 'y': 0, 'truth': 'paper'}], 'meta': {'id': rid, 'limit': 360}})
R = c.get(f'/api/mock/review?id={rid}').get_json()
row = R['result']['rows'][0]
chk('43 판독: 시도별 사진·시각, 기본 = 마감 전 시도', len(row['attempts']) == 2 and row['sel'] == 1 and 'aid1_' in row['imgs']['pre']
    and row['attempts'][1]['in_time'] is False, (row['sel'], [(a_['aid'], a_['in_time']) for a_ in row['attempts']]))
# 42
hist = []
for k, lab in enumerate(['A', 'B', 'A', 'B']):
    hist.append({'id': f'r{k}', 'ab': lab, 'ab_name': lab, 'layout_id': 'L1', 'correct': [4, 5, 3, 6][k], 'max': 6, 'unconfirmed': 0})
hist.append({'id': 'p1', 'ab': 'A', 'layout_id': 'L2', 'correct': 1, 'max': 1, 'all_correct': True, 'unconfirmed': 0})
S = app.ab_summary(hist)
chk('42 같은 배치 A→B 두 번(4판) → 2쌍', S['pairs_n'] == 2, S['pairs'])
chk('42b 1개 연습 전부 성공 판은 6개 완주와 따로', S['by']['A']['runs'] == 2 and S['by']['A']['practice_runs'] == 1, S['by']['A'])

print('======== F-3')
# 09
c.post('/api/snapshot/save', json={'name': 'ACT끔'})
cfg.update({'act': {'enabled_classes': ['yakult']}})
R = c.post('/api/rehearsal', json={}).get_json()
items = [(i['status'], i['name'], i['detail'][:30]) for i in R['items'] if 'ACT' in i['name'] or '백업 설정' in i['name']]
chk('09 백업에서 ACT 꺼짐 → 지금 Pi 가 켜져 있어도 ACT 검사 안 함', not any('ACT 추론' in n or 'ACT 모델' in n for _, n, _ in items)
    and any('꺼짐' in d_ for _, n, d_ in items if '백업 설정' in n), items)
cfg.update({'act': {'enabled_classes': []}})
# 50
ov2 = core.OpenVocab({'open_vocab': {**cfg['open_vocab'], 'model': 'yoloe-11s-seg.pt'}})
ok = ov2.load(models_dir=(WORK + '/empty_models'), offline=True)
chk('50 백업에 예비 인식기 가중치 없음 → 오프라인 로드 실패로 표시', ok is False and '가중치' in ov2.error, ov2.error[:60])
# 48
os.makedirs(app.P('models'), exist_ok=True)
open(app.P('models', 'act_keep.onnx'), 'wb').write(b'A')
c.post('/api/snapshot/save', json={'name': '모델백업', 'models': True})
snap = c.get('/api/snapshots').get_json()[0]['dir']
open(app.P('models', 'act_later.onnx'), 'wb').write(b'B')        # 백업 뒤에 생긴 모델
odl = app.detector.load; app.detector.load = lambda: None
r = c.post('/api/snapshot/restore', json={'dir': snap}).get_json()
app.detector.load = odl
pre = [s for s in c.get('/api/snapshots').get_json() if '자동_백업' in s['dir']]
pre_has = pre and os.path.exists(app.P('snapshots', pre[0]['dir'], 'models', 'act_later.onnx'))
chk('48 전체 모델 백업 복원 → models/ 교체(백업 뒤 모델 사라짐) + 복원 전 자동 백업에 모델 보관',
    not os.path.exists(app.P('models', 'act_later.onnx')) and os.path.exists(app.P('models', 'act_keep.onnx')) and pre_has, r['msg'][-60:])
# 28
with app.vision.lock:
    app.vision.objects[0]['eff_height'] = 3.0; app.vision.objects[0]['eff_grasp_z'] = 1.0
    app.vision.ts = time.time()
app.TEACH.clear()
r = c.post('/api/goto_object', json={'index': 0, 'align': False}).get_json()
chk('28 누운 물체 → 그 높이로 이동, 도착 뒤에만 시작 위치 기록', r['ok'] and app.TEACH.get('eff_height') == 3.0, (r['msg'][:60], app.TEACH.get('eff_height')))
with app.vision.lock:
    app.vision.objects[0]['x'], app.vision.objects[0]['y'] = 80.0, 0.0; app.vision.ts = time.time()
r = c.post('/api/goto_object', json={'index': 0, 'align': False}).get_json()
chk('28b 닿지 않는 위치 → 실패, 시작 위치 기록 지움', r['ok'] is False and not app.TEACH, r['msg'][:40])
# 32
rec_ = app.recorder; rec_.stop_wait_s = 0.5
oflush = core.WRITER.flush
core.WRITER.flush = lambda t=15: (time.sleep(2.5), True)[1]
m1 = rec_.start(app.cams, arm, 'yakult', 0, save_top=False)
time.sleep(0.6)
m2 = rec_.stop(True)
m3 = rec_.start(app.cams, arm, 'yakult', 0, save_top=False)
ep1 = rec_.ep_dir
chk('32 대용량 마무리 중 → "저장 중" 표시·새 녹화 거절', m2.startswith('저장 중') and '저장 중' in m3, (m2[:30], m3[:30]))
t0 = time.time()
while rec_.saving() and time.time() - t0 < 10: time.sleep(0.1)
time.sleep(0.2)
mt = app.load_json(os.path.join(ep1, 'meta.json'), {})
core.WRITER.flush = oflush
chk('32b 저장 끝나면 meta 에 성공·저장 완료 기록', mt.get('saved') and mt.get('success') is True and not mt.get('saving'), {k: mt.get(k) for k in ('saved', 'success', 'saving')})
# 35 duplicates via fixed Hz faster than camera
m1 = rec_.start(app.cams, arm, 'yakult', 120, save_top=False); time.sleep(1.2); rec_.stop(True)
t0 = time.time()
while rec_.saving() and time.time() - t0 < 10: time.sleep(0.1)
ep2 = rec_.ep_dir; time.sleep(0.3)
rows = list(csv.DictReader(open(os.path.join(ep2, 'data.csv'))))
mt = app.load_json(os.path.join(ep2, 'meta.json'), {})
chk('35 고정 Hz 가 카메라보다 빠름 → 같은 사진 줄 dup=1 표시·개수 기록', 'dup' in rows[0] and sum(r['dup'] == '1' for r in rows) > 0 and mt.get('dup_rows', 0) > 0,
    (len(rows), sum(r['dup'] == '1' for r in rows), mt.get('dup_rows')))
qa = core.episode_qa(ep2, cfg.data)
chk('35b 시연 검사에 중복 비율 표시', any('같은 손목 사진' in s for s in qa.get('issues', [])), qa.get('issues', [])[:3])
# 34
ep3 = (WORK + '/ep_vid'); os.makedirs(ep3, exist_ok=True)
vw = cv2.VideoWriter(os.path.join(ep3, 'wrist.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
for i in range(10):
    vw.write(np.full((48, 64, 3), i * 20, np.uint8))
vw.release()
oim = cv2.imwrite; cnt = {'n': 0}
def flaky(p, img, params=None):
    cnt['n'] += 1
    return False if cnt['n'] > 6 else oim(p, img, params or [])
cv2.imwrite = flaky
k1 = core.video_to_frames(ep3, 'wrist', 'frames')
cv2.imwrite = oim
c1 = core.frames_complete(ep3, 'frames')
k2 = core.video_to_frames(ep3, 'wrist', 'frames')
chk('34 저장 공간 부족(4장 실패) → 덜 뽑힘(음수)·완료 아님 → 다시 하면 빠진 것만 채워 완료', k1 == -6 and not c1 and k2 == 10 and core.frames_complete(ep3, 'frames'), (k1, c1, k2))
# 06 notebook gap
sys.path.insert(0, _os.path.join(ROOT, 'tests')); import importlib, policy_core_dash as pc; importlib.reload(pc)
ep4 = (WORK + '/ep_gap'); os.makedirs(ep4 + '/frames', exist_ok=True)
ts_ = [round(0.1 * i, 2) for i in range(6)] + [round(2.6 + 0.1 * i, 2) for i in range(5)]   # 원본 11장, 중간 2초 공백
with open(ep4 + '/data.csv', 'w', newline='') as f:
    wr = csv.writer(f); wr.writerow(['idx', 't'] + [f'a{k}' for k in range(1, 7)] + ['img_ok', 'joint_ok'])
    for i, t in enumerate(ts_):
        wr.writerow([i, t] + [90 + i] * 6 + [1, 1]); cv2.imwrite(f'{ep4}/frames/{i:06d}.jpg', np.full((48, 64, 3), i * 20, np.uint8))
segs = pc.load_episode_segments(ep4, 10, 0.0)
tot = sum(len(s[1]) for s in segs)
chk('06 2초 공백 → 경계 사진이 21칸으로 늘지 않음, 공백에서 조각 나눔', len(segs) == 2 and tot <= 12, (len(segs), [len(s[1]) for s in segs]))
# 38
open(app.P('grasp_verify.jsonl'), 'w').close()
with open(app.P('grasp_verify.jsonl'), 'a') as f:
    for s in (40, 41, 39): f.write(json.dumps({'score': s, 'label': 'empty', 'by': 'human'}) + '\n')
    for s in (3, 2, 4): f.write(json.dumps({'score': s, 'label': 'holding', 'by': 'human'}) + '\n')
S = c.get('/api/verify/stats').get_json()
chk('38 빈손 40점·쥠 3점 (방향 반대) → 추천 보류 + 기준 사진·roi 재설정 안내', S['suggest_thr'] is None and '반대' in (S['no_suggest_why'] or ''), S['no_suggest_why'])
# 18
class FakeCap:
    def __init__(s): s.v = {}
    def set(s, p, v): return False
    def get(s, p): return 0.0
cm = app.cams['wrist']; osim, ocap, opic = cm.sim, getattr(cm, '_cap', None), getattr(cm, '_picam', None)
cm.sim, cm._cap, cm._picam = False, FakeCap(), None
r_ = cm._apply_ctrl('lock', {'exposure': 100, 'wb': 4500})
cm.sim, cm._cap, cm._picam = osim, ocap, opic
chk('18 드라이버가 노출·색 설정 모두 거부 → 실패·고정값 저장 안 함', r_['ok'] is False and len(r_['failed']) >= 3 and not r_.get('values'), r_['msg'][:60])
# 51
r = c.get('/download/episodes.zip?success_only=0')
nfiles = int(r.headers.get('X-Files', 0)); body_ = r.data; r.close()
time.sleep(0.2)
chk('51 시연 묶음 → 임시 파일로 보내고 지움 (메모리 ZIP 아님)', r.status_code == 200 and nfiles > 0 and len(body_) > 0 and not glob.glob(app.P('tmp', 'episodes_*.zip')),
    (r.status_code, nfiles, glob.glob(app.P('tmp', '*'))))
print('index', c.get('/').status_code)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
