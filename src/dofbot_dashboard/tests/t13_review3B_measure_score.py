# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math, itertools, random, csv, shutil, threading
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; c = app.app.test_client(); arm = app.arm
arm.set_enabled(True); time.sleep(1.0)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)

print('== 17·19~22 자동 보정 유효 측정')
core.aruco_detect = lambda img, mid: {'u': 320.0, 'v': 240.0}
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]])
cam = app.cams['top']; gs = cam.get_seq
f0 = gs()
cam.get_seq = lambda: (f0[0], f0[1], f0[2])          # 멈춘 화면
m = app.autocal.measure(4.0)
chk('17 같은 정지 화면 → 측정 1회·무효', m and m['n'] == 1 and m['valid'] is False, m)
cam.get_seq = gs
m = app.autocal.measure(4.0)
chk('17b 새 화면 여러 장 → 유효', m and m['n'] >= 2 and m['valid'], m and (m['n'], m['valid']))
# 보정표: 기존 자동 점 5개 + 오차 25cm 점 1개만 있는 결과 → 기존 유지
old = [{'x': 15 + i, 'y': 0, 'ex': 0.5, 'ey': -0.3, 'src': 'auto'} for i in range(5)] + [{'x': 18, 'y': 5, 'ex': 1, 'ey': 1}]
app.save_json(core.IKCORR_FILE, old)
app.autocal.result = {'samples': [{'tx': 18, 'ty': 0, 'z': 4.0, 'found': True, 'valid': True, 'ex': 25.0, 'ey': 0.0}]}
msg = app.autocal.apply_table()
chk('19 오차 25cm 점 하나 → 기존 자동 보정표 유지', app.load_json(core.IKCORR_FILE, []) == old, msg)
app.autocal.result = {'samples': [{'tx': 14 + i, 'ty': 0, 'z': 4.0, 'found': True, 'valid': True, 'ex': 0.4, 'ey': 0.2} for i in range(5)]
                      + [{'tx': 19, 'ty': 3, 'z': 4.0, 'found': True, 'valid': True, 'ex': 4.5, 'ey': 0.0}]}
msg = app.autocal.apply_table()
pts = app.load_json(core.IKCORR_FILE, [])
chk('20 유효 5점 적용 + 동떨어진 점(4.5cm) 제외 + 손 입력 점 유지',
    sum(p.get('src') == 'auto' for p in pts) == 5 and any(p.get('src') != 'auto' for p in pts), msg)
oread = arm.read; arm.read = lambda sid: None
r = c.post('/api/arm/jitter', json={'sec': 0.5}).get_json()
chk('21 서보 측정값 없음 → 떨림 시험 실패', r['ok'] is False and '읽지 못함' in r['msg'], r['msg'][:50])
arm.read = oread
r = c.post('/api/arm/jitter', json={'sec': 0.5}).get_json()
chk('21b 정상 측정 → 통과', r['ok'] is True, r['msg'][:40])

print('== 03·04·39~43 360초 경계 채점')
lim = 360.0
layout = [{'i': 0, 'name': 'carton', 'x': 20.0, 'y': 0.0, 'truth': 'paper'}]
T_START = [100.0, 358.0, 362.0, None, '362']
T_LIFT = [None, 359.0, 361.0]
T_REL = [None, 359.0, 361.0, 'x']
JUDGE = [None, {'result': 'zone', 'zone': 'paper'}, {'result': 'zone', 'zone': 'vinyl'}, {'result': 'dropped'},
         {'result': 'empty'}, {'result': 'zone', 'zone': None}, 'bad']
CONF = [None, 'paper', 'left']
XY = [(20.0, 0.0), (None, None)]
combos = list(itertools.product(T_START, T_LIFT, T_REL, JUDGE, CONF, XY))
random.Random(1).shuffle(combos)
combos = combos[:128]
errs, late_point, first_late, bad = [], 0, 0, []
for ts, tl, tr, jd, cf, (x0, y0) in combos:
    H = [{'event': '시도', 'obj': 'carton', 'category': 'paper', 'x0': x0, 'y0': y0, 'aid': 1, 't_start': ts,
          't_lift': tl, 't_close': (tl - 1 if isinstance(tl, float) else None), 't_release': tr, 'sec': None if ts == '362' else 20,
          'stage': '성공', 'ok': True}]
    if cf:
        H.append({'event': '확인', 'aid': 1, 'confirm': 'left' if cf == 'left' else 'zone', 'placed_zone': cf if cf != 'left' else None, 't': 365})
    lay = [dict(layout[0], judge=jd)]
    try:
        R = app.mock_score(run={'history': H, 'layout': lay, 'meta': {'id': 'f', 'limit': lim}})
    except Exception as e:
        errs.append((ts, tl, tr, jd, cf, repr(e))); continue
    row = R['rows'][0]
    t_ok_rel = isinstance(tr, float) and tr <= lim
    st_ok = ts is None or (isinstance(ts, float) and ts <= lim) or ts == '362' and False
    ts_f = float(ts) if ts not in (None,) else None
    sec_ = None if ts == '362' else 20
    if (row['score'] or 0) >= 0.8 and not (t_ok_rel or (not t_ok_rel and not (isinstance(tr, float) and tr > lim) and ts_f is not None and sec_ and ts_f + sec_ <= lim)):
        late_point += 1; bad.append(('late', ts, tl, tr, jd, cf, row['score']))
    if R['first_lift_ok'] and ts_f is not None and ts_f > lim:
        first_late += 1; bad.append(('first', ts, tl, tr, jd, cf))
chk('39 경계 입력 128개 채점 예외 0', not errs, errs[:2])
chk('40 마감 뒤 놓은 물체에 0.8~1점 0건', late_point == 0, bad[:3])
chk('41 362초 시작 시도는 첫 집기 성공에 안 셈', first_late == 0, [b for b in bad if b[0] == 'first'][:2])
# 대표 사례
H = [{'event': '시도', 'obj': 'carton', 'category': 'paper', 'x0': 20, 'y0': 0, 'aid': 1, 't_start': 340, 't_lift': 350, 't_close': 349,
      't_release': 363, 'sec': 23, 'stage': '성공', 'ok': True}]
R = app.mock_score(run={'history': H, 'layout': [dict(layout[0], judge={'result': 'zone', 'zone': 'paper'})], 'meta': {'id': 'f', 'limit': 360}})
chk('42 사람이 구역 안이라 판정해도 363초에 놓았으면 1점 아님', R['rows'][0]['score'] == 0.6 and '360초 뒤' in R['rows'][0]['why'],
    (R['rows'][0]['score'], R['rows'][0]['why']))

print('== 54 A/B 실험 설정은 설정 파일에 저장 안 함')
orig_ms = cfg['move_ms']
cfg.apply_overlay({'move_ms': 999}, {'move_ms': orig_ms})
cfg.update({'jitter_warn_deg': 2.5})                       # 판 도중 다른 설정을 바꿔도
on_disk = app.load_json(app.P('config.json'), {})
chk('54 판 도중 파일 = 원래 값 (재부팅 대비)', cfg['move_ms'] == 999 and on_disk['move_ms'] == orig_ms and on_disk['jitter_warn_deg'] == 2.5,
    (cfg['move_ms'], on_disk['move_ms']))
cfg.clear_overlay()
chk('54b 판 끝나면 메모리도 원래 값', cfg['move_ms'] == orig_ms and not cfg.overlay_active())
# 실제 모의 시험 시작 경로
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]}); time.sleep(1.0)
c.post('/api/mock/new', json={'n': 3})
for it in app.MOCK['layout']: it['truth'] = it.get('truth') or 'paper'
c.post('/api/mock/ab', json={'A': {'move_ms': 777}, 'on': True, 'next': 'A'})
r = c.post('/api/mock/start').get_json(); time.sleep(0.5)
on_disk = app.load_json(app.P('config.json'), {})
chk('54c 모의 시험 A 설정 → 메모리만', cfg['move_ms'] == 777 and on_disk['move_ms'] == orig_ms, (r['msg'][:30], cfg['move_ms'], on_disk['move_ms']))
app.auto.stop(); t0 = time.time()
while app.auto.running and time.time() - t0 < 30: time.sleep(0.2)
chk('54d 판 끝나면 원래 값', cfg['move_ms'] == orig_ms and app.load_json(app.P('config.json'), {})['move_ms'] == orig_ms)
c.post('/api/mock/ab', json={'on': False})

print('== 45~50 백업 복원')
os.makedirs((WORK + '/m'), exist_ok=True); mp = (WORK + '/m/best.pt')
open(mp, 'wb').write(b'A' * 1000)
oldmp = app._detect_model_path; app._detect_model_path = lambda: mp
app.save_json(app.P('autocal.json'), {'kind': 'grid', 'mean_cm': 1.1}); app.autocal.result = {'kind': 'grid', 'mean_cm': 1.1}
app.MOCK['ab'].update({'A': {'move_ms': 500}, 'names': {'A': 'old', 'B': 'B'}}); app.save_json(app.P('mock_ab.json'), app.MOCK['ab'])
c.post('/api/snapshot/save', json={'name': 'B테스트'})
snap = c.get('/api/snapshots').get_json()[0]['dir']
open(mp, 'wb').write(b'B' * 1000)                         # 같은 크기, 다른 내용
app.save_json(app.P('autocal.json'), {'kind': 'grid', 'mean_cm': 9.9}); app.autocal.result = {'kind': 'grid', 'mean_cm': 9.9}
app.MOCK['ab']['A'] = {'move_ms': 111}; app.save_json(app.P('mock_ab.json'), app.MOCK['ab'])
app.save_json(app.P('zone_check.json'), {'later': True})  # 백업 뒤에 생긴 파일
odl = app.detector.load; app.detector.load = lambda: None
r = c.post('/api/snapshot/restore', json={'dir': snap}).get_json()
app.detector.load = odl
chk('45 같은 크기·다른 내용 검출 모델도 복원', open(mp, 'rb').read() == b'A' * 1000, r['msg'][-60:])
chk('46 복원 뒤 메모리 자동 보정 = 백업 값', app.autocal.result.get('mean_cm') == 1.1, app.autocal.result)
chk('47 복원 뒤 메모리 A/B = 백업 값', app.MOCK['ab']['A'] == {'move_ms': 500} and app.MOCK['ab']['names']['A'] == 'old', app.MOCK['ab']['A'])
chk('48 백업 뒤 생긴 파일은 치움', not os.path.exists(app.P('zone_check.json')))
app._detect_model_path = oldmp

print('== 28 녹화 안 된 줄 → 다른 줄 영상 안 나옴')
ep = (WORK + '/ep_x'); os.makedirs(ep, exist_ok=True)
vw = cv2.VideoWriter(os.path.join(ep, 'wrist.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
colors = {}
vid_of = {0: 0, 1: 1, 2: 2, 4: 3, 5: 4, 6: 5}          # 3번 줄은 녹화 안 됨
for row, v in vid_of.items():
    fr = np.zeros((48, 64, 3), np.uint8); fr[:] = (row * 35, 0, 0); vw.write(fr); colors[row] = row * 35
vw.release()
vr = {row: v for row, v in vid_of.items()}
f, used = app._episode_frame(ep, 'wrist', 3, vr, near=0)
chk('28 3번 줄(녹화 안 됨) → 영상 없음', f is None and used is None)
f, used = app._episode_frame(ep, 'wrist', 3, vr)
chk('28b 가까운 줄로 표시하면 그 줄 번호를 알려 줌', f is not None and used in (2, 4) and abs(int(f[..., 0].mean()) - colors[used]) < 15,
    (used, None if f is None else int(f[..., 0].mean())))
f, used = app._episode_frame(ep, 'wrist', 4, vr)
chk('28c 4번 줄 → 4번 줄 화면 (영상 3번째)', used == 4 and abs(int(f[..., 0].mean()) - colors[4]) < 15, int(f[..., 0].mean()))

print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
