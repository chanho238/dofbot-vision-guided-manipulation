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
cfg.update({'top_camera_only': False})     # 12-01 5차 기본은 보조 카메라만 — 이 시험은 손목 카메라 기능 자체를 시험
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
top, wr = app.cams['top'], app.cams['wrist']

print('== 정상 화면 (새 프레임이 옴)')
tc = A.top_origin_check(objs[0])
chk('0 위 카메라 정상 → 판정함 (있음/없음)', tc.get('still_there') in (True, False) and not tc.get('stale'), tc)
cv2.imwrite(app.P('wrist_empty_ref.png'), wr.get())
wc = A.wrist_check()
chk('0b 손목 카메라 정상 → 판정함', wc['verdict'] in ('holding', 'empty', 'unsure') and not wc.get('stale'), wc.get('verdict'))

print('== 화면은 있는데 번호·시각이 멈춤')
r = c.post('/api/cam/freeze', json={'cam': 'top', 'mode': 'now', 'sec': 3}).get_json()
f_, s0, t0_ = top.get_seq(); time.sleep(0.3); f1, s1, t1_ = top.get_seq()
chk('1 멈춤 시험: 마지막 화면은 남고 번호·시각 그대로', f1 is not None and s1 == s0 and t1_ == t0_, (s0, s1))
tc = A.top_origin_check(objs[0])
chk('1b 멈춘 위 카메라 → 확인 불가 (사라짐=들었음 아님)', tc.get('still_there') is None and tc.get('stale'), tc)
c.post('/api/cam/freeze', json={'cam': 'top', 'mode': 'off'}); time.sleep(0.3)
chk('1c 해제하면 다시 새 화면', top.get_seq()[1] > s1)
r = c.post('/api/cam/freeze', json={'cam': 'wrist', 'mode': 'now', 'sec': 3}).get_json()
wc = A.wrist_check()
chk('2 멈춘 손목 카메라 → 빈손·쥠 판정 안 함', wc['verdict'] == 'unknown' and wc.get('stale'), wc)
c.post('/api/cam/freeze', json={'cam': 'wrist', 'mode': 'off'})

print('== 다음 집기 확인 때 멈춤 → 빈손 집기')
r = c.post('/api/cam/freeze', json={'cam': 'top', 'mode': 'next', 'sec': 4}).get_json(); print(' ', r['msg'][:40])
cfg['grasp_verify']['top'] = True
A._begin(False, True, 'test')
A.holding = lambda cc, g: None                       # 서보 불명 (빈손이지만 모름)
rec = A.pick_one(dict(objs[0]), 'bin')
del A.holding; A.running = False
ev = [h['event'] for h in A.history if '새로 안 찍힘' in h.get('event', '')]
chk('3 빈손 + 확인 순간 위 카메라 멈춤 → 들기 미확인 (들기 성공 안 뜸)', rec.get('t_lift') is None and rec.get('lift_by') is None and ev,
    (rec['stage'], rec.get('t_lift'), ev[:1]))
chk('3b 예약은 한 번만 쓰이고 지워짐', not getattr(top, 'freeze_next', 0))

print('== 저절로 풀림 · 모의 시험 중 거절')
c.post('/api/cam/freeze', json={'cam': 'top', 'mode': 'now', 'sec': 0.5}); time.sleep(1.0)
s_a = top.get_seq()[1]; time.sleep(0.3)
chk('4 시간이 지나면 저절로 풀림', top.get_seq()[1] > s_a)
A.running, A.mock = True, True
r = c.post('/api/cam/freeze', json={'cam': 'top', 'mode': 'now', 'sec': 3})
A.running, A.mock = False, False
chk('4b 모의 시험 중에는 멈춤 시험 거절', r.status_code == 409, r.get_json()['msg'])
c.post('/api/cam/freeze', json={'cam': 'top', 'mode': 'next', 'sec': 4})
app.MOCK['layout'] = [{'i': 0, 'name': 'carton', 'x': 20, 'y': 0, 'truth': 'paper'}]; app.MOCK['id'] = 'L'
ost = A.start; A.start = lambda *a, **k: '자동 분류 시작'
c.post('/api/mock/start'); A.start = ost; A.mock = False
chk('4c 모의 시험을 시작하면 남은 멈춤 예약 지움', not getattr(top, 'freeze_next', 0))
print('index', c.get('/').status_code)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
