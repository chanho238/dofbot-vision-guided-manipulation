# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; c = app.app.test_client()
app.arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]])
time.sleep(1.5)
print('== 재질 규칙')
for n in ['paper bag', 'plastic box', 'plastic bag', 'paper cup', 'water bottle', 'carpet', 'snack wrapper', 'milk carton',
          'chopsticks', 'Paper_Bag', 'box', 'bag', 'yakult', 'ziploc bag', 'plastic cup lid', 'paper plate', 'PET bottle']:
    print(f'  {n:16s} -> {core.material_of(n, cfg)}')
print(' ', c.post('/api/material_test', json={'names': 'paper bag, plastic box, chopsticks'}).get_json()['msg'])

print('== 애매 구간 + 불일치 기록')
class _T(list):
    def tolist(s): return list(s)
    def cpu(s): return s
    def numpy(s): return np.array(s, float)
class FB:
    def __init__(s, cls, conf, xyxy): s.cls, s.conf, s.xyxy = _T(cls), _T(conf), _T(xyxy)
calls = []
class FR:
    def __init__(s): s.boxes = FB([0, 1], [0.6, 0.5], [[100,100,160,160],[300,300,360,340]]); s.masks = None
class FM:
    names = {0: 'plastic cup', 1: 'plastic bag'}
    def predict(s, *a, **k): calls.append(1); return [FR()]
app.vision.enabled = False; time.sleep(1.0)       # 화면 검출 루프가 같은 가짜 검출기로 검토 기록을 먼저 가져가는 경쟁 방지 (예전부터 가끔 실패)
ov = app.detector.ov
cfg.update({'open_vocab': {'enabled': True, 'review_every_s': 0}})
ov.model = FM(); ov.names = FM.names; ov.load = lambda: True
orig = app.detector._detect
seen_lo = []
def fake_detect(img, conf=None):
    seen_lo.append(conf)
    return [{'name': 'yakult', 'conf': 0.30, 'box': [102, 98, 158, 162]},      # 애매 + YOLOE 겹침 -> 살림, 재질=YOLOE(plastic)
            {'name': 'carton', 'conf': 0.35, 'box': [500, 50, 540, 90]},       # 애매 + 안 겹침 -> 버림
            {'name': 'paper_ball', 'conf': 0.85, 'box': [298, 302, 362, 338]}] # 자신 있음 + 재질 다름(종이 vs 비닐) -> 기록만
app.detector._detect = fake_detect
img = np.zeros((480, 640, 3), np.uint8)
d = app.detector.detect(img, cam='top', src='top:1')
print('  predict conf used', seen_lo[-1])
for x in d: print('  ', x['name'], x['conf'], 'material', x.get('material'), 'uncertain', x.get('uncertain'), 'disagree', x.get('ov_disagree'), 'ov', x.get('ov', False))
print('  counts', ov.counts)
R = c.get('/api/ov/review').get_json(); print('  review files', R['n'], R['kinds'])
for r in R['rows'][:3]: c.post('/api/ov/review/label', json={'file': r['file'], 'label': 'yoloe'})
print('  labeled', c.get('/api/ov/review').get_json()['labeled'], 'img', c.get('/ov_review/' + R['rows'][0]['file']).status_code)

app.vision.enabled = True
print('== YOLOE 캐시 카메라별')
n0 = len(calls); ov.last = {}
ov.detect(img, 'top', 'top:1'); ov.detect(img, 'wrist', 'wrist:7'); ov.detect(img, 'top', 'top:2')
print('  model calls', len(calls) - n0, '(top, wrist 각각 1번, top 재사용) cached srcs', {k: v[2] for k, v in ov.last.items()})
app.detector._detect = orig
cfg.update({'open_vocab': {'enabled': False}})

print('== 투표: 멈춘 카메라')
cam = app.cams['top']; g = cam.get_seq
f0, s0, t0 = g()
cfg.update({'vote': {'sig_check_sim': True}}); cam.get_seq = lambda: (f0.copy(), s0, t0)
r, _ = app.vision.analyze_voted(); print('  frozen seq ->', app.vision.vote_info.get('msg'), 'objs', len([o for o in r if not o.get('is_zone')]))
k = [0]
def same_pixels():
    k[0] += 1; return (f0.copy(), s0 + k[0], time.time())     # 번호는 바뀌는데 화면은 똑같음
cam.get_seq = same_pixels
r, _ = app.vision.analyze_voted(); print('  same pixels ->', app.vision.vote_info.get('msg'))
cam.get_seq = g; cfg.update({'vote': {'sig_check_sim': False}})
r, _ = app.vision.analyze_voted(); print('  normal ->', app.vision.vote_info, [(o['name'], o.get('votes')) for o in r if 'x' in o and not o.get('is_zone')])

print('== 실행 중 재관측')
orig_v = app.vision.analyze_voted
def stalled(cam=None):
    app.vision.vote_info = {'insufficient': True, 'msg': '새 화면을 1/3장밖에 못 받음 (카메라 멈춤?)'}; return [], None
app.vision.analyze_voted = stalled
A = app.auto
print(' ', A.start(False, False))
t1 = time.time()
while A.running and time.time() - t1 < 30: time.sleep(0.2)
print('  events', [h['event'][:40] for h in A.history if '관측' in h['event'] or '카메라' in h['event'] or '남은 물체' in h['event']])
app.vision.analyze_voted = orig_v
print('index', c.get('/').status_code)
os._exit(0)
