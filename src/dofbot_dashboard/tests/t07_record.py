# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math, csv, shutil
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2, threading
cfg = app.cfg; c = app.app.test_client()
app.arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]])
time.sleep(1.5)
print('== 3-1 run_act 기록')
class Pol:
    K = 10; hz = 10
    def __init__(s, fail=False): s.fail = fail
    def infer(s, f, cmd):
        if s.fail: raise RuntimeError('onnx 입력 크기 오류')
        return np.tile(np.array(cmd, np.float32), (10, 1)) + 1
cfg.update({'act': {'steps': 8}})
for label, pol, gf in [('영상 없음', Pol(), lambda: None), ('추론 오류', Pol(True), app.cams['wrist'].get), ('정상', Pol(), app.cams['wrist'].get)]:
    r = core.run_act(pol, gf, app.arm, cfg['act'], threading.Event())
    s = core.ACT_STATS
    print(f'  {label}: 반환 {r} | 유효영상 {s["frames_valid"]}/{s["frames_asked"]} 추론 {s["infer"]} 오류 {s["infer_err"]} 전송 {s["sent"]} | valid {s["valid"]} why {s["why"]}')

print('== 3-1 ACT 무효 → 규칙 집기 / 손목 재인식 → 정책 다시')
A = app.auto; A.dry_run = False; A._begin(False, True, 'auto'); A.running = False
with app.vision.lock: objs = [o for o in app.vision.objects if o.get('pickable')]
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat}
yak = [o for o in objs if o['name'] == 'yakult'][0]
A.choose_policy = lambda name, excl, rec: (Pol() if name == 'yakult' and 'act' not in excl else None)
real_run = core.run_act
def fake_invalid(*a, **k):
    core.ACT_STATS.clear(); core.ACT_STATS.update(valid=False, why='손목 영상이 한 장도 없음', hz_ok=True); return 'invalid'
core.run_act = fake_invalid
rec = A.pick_one(dict(yak), 'bin', {})
print('  invalid ->', rec['stage'], 'method', rec['method'], 'act_invalid', rec.get('act_invalid'))
core.run_act = real_run
# rename: low conf yakult, wrist sees yogurt_cup with higher conf
orig_det = app.detector.detect
def det(img, conf=None, cam='?', src=None):
    if cam == 'wrist':
        h, w = img.shape[:2]; return [{'name': 'yogurt_cup', 'conf': 0.92, 'box': [w/2-30, h/2-30, w/2+30, h/2+30]}]
    return orig_det(img, conf, cam, src)
app.detector.detect = det
calls = []
def fake_ok(*a, **k):
    calls.append(1); core.ACT_STATS.clear(); core.ACT_STATS.update(valid=True, hz_ok=True); return True
core.run_act = fake_ok
y2 = dict(yak, conf=0.4)
rec = A.pick_one(y2, 'bin', {})
print('  rename ->', rec.get('renamed'), 'method', rec['method'], 'ACT 실행 횟수', len(calls), 'stage', rec['stage'], 'category', rec['category'])
app.detector.detect = orig_det; core.run_act = real_run

print('== 3-2 녹화 정합성 (영상, 2번째 프레임 넣기 실패)')
orig_put = core.VideoSink.put
cnt = {'n': 0}
def flaky(self, img):
    if 'wrist' in self.path:
        cnt['n'] += 1
        if cnt['n'] == 2:
            self.dropped += 1; return None
    return orig_put(self, img)
core.VideoSink.put = flaky
print(' ', c.post('/api/record/start', json={'object': 'yakult', 'task': 'grasp', 'format': 'video'}).get_json()['msg'][:40])
time.sleep(2.0)
for k in range(10):
    app.arm.write6([90, 120 - k, 20, 10, 90, 60 + k * 9], 50); time.sleep(0.08)
for k in range(10):
    app.arm.write6([90, 110 + k*2, 20 - k*2, 10, 90, 150], 50); time.sleep(0.08)
print(' ', c.post('/api/record/stop', json={'success': True}).get_json()['msg'][:120])
core.VideoSink.put = orig_put
ep = sorted(os.listdir(app.P('episodes')))[-1]; epd = app.P('episodes', ep)
rows = list(csv.DictReader(open(os.path.join(epd, 'joints.csv'))))
print('  rows', len(rows), 'img/vid of first 4:', [(r['idx'], r['img_wrist'], r['vid_wrist']) for r in rows[:4]])
print('  video json', json.load(open(os.path.join(epd, 'wrist_video.json'))))
integ = core.episode_integrity(epd); print('  integrity', {k: v for k, v in integ.items()})
# old format: strip vid column + make counts differ
old = os.path.join(app.P('episodes'), 'ep_old'); shutil.copytree(epd, old)
dr = list(csv.DictReader(open(os.path.join(old, 'data.csv'))))
with open(os.path.join(old, 'data.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=[k for k in dr[0] if k != 'vid']); w.writeheader()
    for r in dr: r.pop('vid'); w.writerow(r)
print('  old-format', core.episode_integrity(old)['issues'])
# notebook loader
try:
    import torch  # noqa
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    print('SKIP torch 없음 — 이 부분(ACT 학습 코드) 시험 건너뜀')
if _HAS_TORCH:
    sys.path.insert(0, _os.path.join(ROOT, 'tests')); import policy_core_dash as pc
    im, ac = pc.load_episode_dash(epd, 10, 0.0); print('  loader new-format ->', im.shape, ac.shape)
    im, ac = pc.load_episode_dash(old, 10, 0.0); print('  loader old-format mismatch ->', im.shape)
    n = core.video_to_frames(epd, 'wrist', 'x_frames'); fs = sorted(os.listdir(os.path.join(epd, 'x_frames')))[:4]
    print('  video_to_frames decoded', n, 'files', fs, '(1번 줄은 빠진 프레임이라 없음)' if '000001.jpg' not in fs else '')

    print('== 3-3 성공 확인 화면')
    r = c.get(f'/api/episodes/{ep}/keyframes.jpg'); print('  keyframes', r.status_code, r.mimetype, len(r.data))
    print('  km', {k: v for k, v in app.episode_keymoments(epd).items() if k != 'vid_rows'})
    print(' ', c.post('/api/episodes/label', json={'name': ep, 'success': True}).get_json()['msg'])
    Q = c.get('/api/episodes/qa').get_json(); e = [x for x in Q['episodes'] if x['name'] == ep][0]
    print('  qa', e['level'], e['checked'], e['issues'], Q['by_object'])
    # jpg recording with a silently failed write
    print('== jpg 저장 실패')
    orig_wput = core.WRITER.put
    k2 = {'n': 0}
    def wput(path, img):
        k2['n'] += 1
        if k2['n'] == 3 and 'frames' not in path and 'wrist' in path: return True    # 넣었다고 했는데 실제로는 안 씀
        return orig_wput(path, img)
    core.WRITER.put = wput
    c.post('/api/record/start', json={'object': 'yakult', 'task': 'grasp', 'format': 'jpg'}); time.sleep(2.0)
    for k in range(8): app.arm.write6([90, 120 - k, 20, 10, 90, 60 + k * 12], 50); time.sleep(0.08)
    print(' ', c.post('/api/record/stop', json={'success': True}).get_json()['msg'][:150])
    core.WRITER.put = orig_wput
    ep2 = sorted(d for d in os.listdir(app.P('episodes')) if d.startswith('ep_2'))[-1]
    m = json.load(open(app.P('episodes', ep2, 'meta.json'))); print('  frames_missing', m.get('frames_missing'))
    im, ac = pc.load_episode_dash(app.P('episodes', ep2), 10, 0.0); print('  loader', im.shape)
print('index', c.get('/').status_code)
os._exit(0)
