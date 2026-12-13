# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
# 연속 기록 왜곡 보정 저장 + YOLO 데이터셋 내보내기 (중복 제거 · 묶음 분할 · 사전 라벨)
import sys, os, time, json, glob, zipfile
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
app.JOINT_LOG_DIR = WORK + '/joint_logs'; os.makedirs(app.JOINT_LOG_DIR, exist_ok=True)
app.jointlog.root = app.JOINT_LOG_DIR
app.DATA_DIR = WORK + '/photos'
c = app.app.test_client()
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
time.sleep(1.0)
# 1) 연속 기록: 왜곡 보정 변환이 실제로 불리는지
calls = []
orig = app.calib['top'].undistort
app.calib['top'].undistort = lambda im: (calls.append(1), orig(im))[1]
r = c.post('/api/jointlog/start', json={'hz': 5, 'cams': ['top'], 'undistort': True, 'label': 'und'}).get_json()
time.sleep(1.5); c.post('/api/jointlog/stop', json={})
d = sorted(glob.glob(app.JOINT_LOG_DIR + '/log_*'))[-1]
m = json.load(open(d + '/meta.json'))
chk('1 연속 기록 왜곡 보정: meta 기록 + 저장 전 변환 호출', m.get('undistort') is True and len(calls) >= 3 and glob.glob(d + '/top/*.jpg'), (m.get('undistort'), len(calls), r['msg'][-12:]))
app.calib['top'].undistort = orig
import shutil; shutil.rmtree(d)          # 1번 기록은 내보내기 시험에서 뺌
# 2) 내보내기용 가짜 데이터: 묶음 5개(연속 기록), 각 묶음에 거의 같은 사진 다수 + 다른 사진
rng = np.random.default_rng(0)
for gi in range(5):
    gd = os.path.join(app.JOINT_LOG_DIR, f'log_2026112{gi}_120000', 'top'); os.makedirs(gd, exist_ok=True)
    json.dump({'undistort': True}, open(os.path.dirname(gd) + '/meta.json', 'w'))
    for k in range(4):
        base = (rng.random((48, 64, 3)) * 255).astype(np.uint8)
        base = cv2.resize(base, (640, 480), interpolation=cv2.INTER_NEAREST)
        for rep in range(3):               # 같은 장면 3장 (약간의 노이즈) → 1장만 남아야 함
            im = np.clip(base.astype(int) + rng.integers(-2, 3, base.shape), 0, 255).astype(np.uint8)
            cv2.imwrite(os.path.join(gd, f'{k * 3 + rep:06d}.jpg'), im)
raw = os.path.join(app.JOINT_LOG_DIR, 'log_20261101_000000', 'top'); os.makedirs(raw, exist_ok=True)
json.dump({}, open(os.path.dirname(raw) + '/meta.json', 'w'))
cv2.imwrite(raw + '/000000.jpg', np.zeros((480, 640, 3), np.uint8))
# 사전 라벨: 가짜 모델
app.detector.model = object()
app.detector.names = {0: 'blue_zone', 1: 'carton', 2: 'gripper'}
app.detector._detect = lambda img, conf=None: [
    {'name': 'carton', 'conf': 0.9, 'box': [100, 100, 200, 160], 'poly': [[100, 100], [200, 100], [200, 160], [100, 160]]},
    {'name': 'gripper', 'conf': 0.7, 'box': [300, 380, 360, 470]}]
r = c.post('/api/dataset/export', json={'src': 'logs', 'cam': 'top', 'prelabel': True}).get_json()
for _ in range(200):
    st = c.get('/api/dataset/status').get_json()
    if not st['running']:
        break
    time.sleep(0.1)
s = st.get('summary') or {}
print('  ', st['msg'])
chk('2 중복 제거: 묶음당 12장 → 4장 (5묶음 20장)', s.get('images') == 20 and s.get('duplicates_removed') == 40, (s.get('images'), s.get('duplicates_removed')))
chk('3 왜곡 보정 없는 예전 기록 제외', s.get('skipped_raw_logs') == 1, s.get('skipped_raw_logs'))
z = zipfile.ZipFile(app.P('yolo_export.zip'))
nl = z.namelist()
splits = {sp: {n.split('/')[-1].split('__')[0] for n in nl if n.startswith(sp + '/images/')} for sp in ('train', 'valid', 'test')}
inter = (splits['train'] & splits['valid']) | (splits['train'] & splits['test']) | (splits['valid'] & splits['test'])
chk('4 묶음 단위 분할: 같은 녹화가 두 분할에 섞이지 않음, valid 존재', not inter and splits['valid'], {k: len(v) for k, v in splits.items()})
lab = [n for n in nl if '/labels/' in n]
txt = z.read(lab[0]).decode().strip().split('\n') if lab else []
ok_fmt = len(txt) == 2 and txt[0].startswith('1 ') and len(txt[0].split()) == 9 and txt[1].startswith('2 ') and all(0 <= float(v) <= 1 for v in txt[0].split()[1:])
chk('5 사전 라벨 YOLO 분할 형식 (carton 다각형, gripper 박스→4점)', ok_fmt, txt[:1])
y = z.read('data.yaml').decode()
chk('6 data.yaml 이름 = 모델 순서', "names: ['blue_zone', 'carton', 'gripper']" in y and 'nc: 3' in y, y.splitlines()[-1])
chk('7 다운로드', c.get('/download/yolo_dataset.zip').status_code == 200)
print(f'\nSUMMARY {sum(res.values())} / {len(res)}')
os._exit(0)
