# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math, threading, shutil, glob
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

print('== 01 운반 재시도 중 정지 → 열기 0회')
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 14, 'wid_cm': 12}
with app.vision.lock: objs = [o for o in app.vision.objects if o.get('pickable')]
o = dict(objs[0]); cfg['act']['enabled_classes'] = []
A._begin(False, True, 'test')
calls = {'n': 0}
real_dz, real_ca = A.drop_at_zone, A.confirm_arrival
def dz(cat, cc, zc, g):
    calls['n'] += 1
    if calls['n'] == 1:
        return {'code': 'unknown', 'where': '구역'}
    A.stop(); return {'code': 'aborted', 'where': '구역'}
A.drop_at_zone = dz; A.confirm_arrival = lambda code, cat: (False, 'unknown')
A.holding = lambda cc, g: True
W = {'open_after_stop': 0}
ow = arm.write
def w(sid, ang, ms):
    if sid == 6 and A.stop_evt.is_set(): W['open_after_stop'] += 1
    return ow(sid, ang, ms)
arm.write = w
rec = A.pick_one(o, 'bin')
arm.write = ow; A.drop_at_zone, A.confirm_arrival = real_dz, real_ca; del A.holding
chk('01 재이동 중 정지 → 그리퍼 열기 명령 0회·놓음 기록 없음', W['open_after_stop'] == 0 and not rec.get('released') and '정지' in rec['stage'], (rec['stage'], W))
A.running = False; A.stop_evt.clear(); A.abort_evt.clear()

print('== 05 ACT 추론 실패')
k = {'i': 0}
def gf():
    k['i'] += 1; return np.zeros((48, 64, 3), np.uint8) + (k['i'] % 200), k['i']
class P1:
    K, hz = 10, 20
    def __init__(s, ok_first=1, fail_after=True): s.n = 0; s.ok_first = ok_first
    def infer(s, f, q):
        s.n += 1
        if s.n <= s.ok_first: return np.tile(np.array(q, np.float32) + 0.5, (10, 1))
        raise RuntimeError('boom')
ac = {**cfg['act'], 'steps': 40, 'hz': 40, 'query_every': 2}
r = core.run_act(P1(1), gf, arm, {**ac, 'max_infer_fail': 100}, threading.Event(), guard=lambda c_: True)
st = dict(core.ACT_STATS)
chk('05 새 화면 20장에 추론 1번 성공·19번 실패 → 정상 아님', r == 'invalid' and st['infer'] == 1, (r, st.get('infer'), st.get('infer_err'), st.get('why')))
chk('05b 오래된 예측 폐기 → 끊긴 뒤 팔 명령 거의 없음', st['sent'] <= 6 and st.get('held', 0) > 20, (st['sent'], st.get('held')))
r = core.run_act(P1(1), gf, arm, ac, threading.Event(), guard=lambda c_: True)
st = dict(core.ACT_STATS)
chk('05c 연속 3번 실패 → 일찍 중단·무효', r == 'invalid' and st.get('infer_abort') and st['steps'] < 15 and '연속' in st['why'], (st['steps'], st.get('why')))

print('== 08 모의 배치 = 실제 후보 도달 조건')
names = [n for n in cfg['classes'] if not n.endswith('_zone')][:6]
bad = 0
for seed in range(40):
    lay = app.gen_layout(6, names, seed=seed)
    cands = [{'name': it['name'], 'x': it['x'], 'y': it['y'], 'category': app.category_of(it['name']), 'conf': 0.9, 'r': math.hypot(it['x'], it['y'])} for it in lay]
    rk = app.rank_candidates(cands, cands, {}, set())
    bad += len(rk['dropped'])
chk('08 배치 40판 × 6개 중 후보에서 빠진 것 0', bad == 0, bad)

print('== 09 리허설: 백업의 ACT 설정 기준')
sys.path.insert(0, _os.path.join(ROOT, 'tests')); import policy_core_dash as pc
model = pc.Policy(pretrained=False).eval(); os.makedirs((WORK + '/exp'), exist_ok=True)
pc.export_onnx(model, np.zeros(6, np.float32), np.ones(6, np.float32), (WORK + '/exp'))
so = [f for f in os.listdir((WORK + '/exp')) if f.endswith('.onnx')][0]; sm = [f for f in os.listdir((WORK + '/exp')) if f.endswith('.json')][0]
os.makedirs(app.P('models'), exist_ok=True)
shutil.copy(f'{WORK}/exp/{so}', app.P('models', 'act_yakult.onnx')); shutil.copy(f'{WORK}/exp/{sm}', app.P('models', 'act_yakult_meta.json'))
cfg.update({'act': {'enabled_classes': ['yakult']}})
c.post('/api/snapshot/save', json={'name': 'ACT켬', 'models': True})
cfg.update({'act': {'enabled_classes': []}})          # 지금 설정은 ACT 꺼짐
R = c.post('/api/rehearsal', json={}).get_json()
items = [(i['status'], i['name']) for i in R['items'] if 'ACT' in i['name']]
chk('09 지금 ACT 꺼져 있어도 백업에 켜진 yakult 모델을 검사', any('백업 모델 (yakult)' in n and s == 'ok' for s, n in items), items)

print('== 37 ACT 모델 업로드 검증')
import io
before = open(app.P('models', 'act_yakult.onnx'), 'rb').read()
r = c.post('/api/act/upload', data={'name': 'yakult', 'onnx': (io.BytesIO(b'garbage'), 'p.onnx'), 'meta': (io.BytesIO(open(f'{WORK}/exp/{sm}', 'rb').read()), 'm.json')},
           content_type='multipart/form-data').get_json()
chk('37 깨진 ONNX 업로드 → 거절·기존 모델 그대로', r['ok'] is False and open(app.P('models', 'act_yakult.onnx'), 'rb').read() == before
    and not glob.glob(app.P('models', '.up_*')), r['msg'][:50])
r = c.post('/api/act/upload', data={'name': 'yakult', 'onnx': (io.BytesIO(open(f'{WORK}/exp/{so}', 'rb').read()), 'p.onnx'), 'meta': (io.BytesIO(open(f'{WORK}/exp/{sm}', 'rb').read()), 'm.json')},
           content_type='multipart/form-data').get_json()
chk('37b 정상 업로드 → 검증 추론 통과 후 교체', r['ok'] and os.path.exists(app.P('models', 'act_yakult.onnx.prev')), r['msg'][:60])

print('== 25 지난 색종이 위치')
app.ZONES['paper'] = {'x': 14, 'y': -14, 'ts': time.time() - 3600, 'name': 'red_zone'}
A.t_start = time.time(); A.dry_run = False
d_ = A.drop_at_zone('paper', app.class_cfg('carton'), 15, 120)
chk('25 이번 판에 안 본 색종이(1시간 전 위치) → 안 씀', d_['code'] == 'no_zone' and d_.get('stale'), d_)
app.ZONES['paper']['ts'] = time.time() + 1

print('== 26 투표: 같은 화면 반복 가산·마지막 화면 가림')
V = app.vision
seq = {'i': 0}
frames_ = []
spec = [('cup', 0.9, True, 's0'), ('cup', 0.9, True, 's0'), ('bottle', 0.5, False, 's2'), ('bottle', 0.5, False, 's3')]   # 1번 화면은 0번 예비 인식 재사용
for i, (nm_, cf, ov_, src_) in enumerate(spec):
    objs_ = [{'name': nm_, 'x': 18.0, 'y': 2.0, 'u': 300, 'v': 200, 'conf': cf, 'category': 'plastic', 'src': src_, 'ov': ov_}]
    if i < 3:
        objs_.append({'name': 'red_zone', 'x': 14.0, 'y': -14.0 + 0.1 * i, 'u': 100, 'v': 100, 'conf': 0.9, 'category': 'paper',
                      'box': [60, 60, 140, 140], 'is_zone': True})
    frames_.append(objs_)
def fake_an(cam=None):
    i = seq['i']; seq['i'] += 1
    V.last_src = {'seq': 1000 + i, 'sig': 5000 + i, 'src': f's{i}'}
    return [dict(o) for o in frames_[min(i, 3)]], np.zeros((10, 10, 3), np.uint8)
oan = V.analyze; V.analyze = fake_an
cfg.update({'vote': {'frames': 4, 'need': 3}})
out, _ = V.analyze_voted()
V.analyze = oan
nm = [o['name'] for o in out if not o.get('is_zone')]
zn = [o for o in out if o.get('is_zone')]
chk('26 재사용한 예비 인식 결과(cup 0.9×2, 같은 화면) 1표만 → bottle(0.5×2)', nm == ['bottle'], (nm, [o.get('name_votes') for o in out if not o.get('is_zone')]))
chk('26b 마지막 화면에서 가린 색종이도 유지 (창 전체)', len(zn) == 1 and zn[0]['seen_frames'] == 3, [(z['name'], z.get('seen_frames')) for z in zn])

print('== 44 실패를 ok=False 로')
arm.set_enabled(False)
r = c.post('/api/auto/start', json={}).get_json()
chk('44 모터 정지 상태 시작 → ok False', r['ok'] is False, r['msg'][:40])
arm.set_enabled(True)
app.autocal.result = {}
r = c.post('/api/autocal/apply_table', json={}).get_json()
chk('44b 결과 없는 보정표 적용 → ok False', r['ok'] is False, r['msg'][:40])

print('== 53 성공률 = 실제 분류 결과')
open(app.LOG_FILE, 'w').close()
with open(app.LOG_FILE, 'a') as f:
    f.write(json.dumps({'event': '시도', 'obj': 'ztest', 'aid': 901, 'ok': True, 'mode': 'test', 'place': 'hold', 'sec': 5, 't_lift': 2}) + '\n')
    f.write(json.dumps({'event': '시도', 'obj': 'ztest', 'aid': 902, 'ok': True, 'mode': 'auto', 'place': 'bin', 'category': 'plastic', 'sec': 9}) + '\n')
    f.write(json.dumps({'event': '확인', 'obj': 'ztest', 'aid': 902, 'confirm': 'left'}) + '\n')
cs = app.class_success()['ztest']
chk('53 단독 들기 시험 1 + 제자리에 남은 자동 시도 1 → 배치 성공 0/1, 들기 시험은 따로', cs['n'] == 1 and abs(cs['p'] - 1 / 3) < 1e-6 and cs['lift_test'] == {'n': 1, 'ok': 1}, cs)

print('== 45 설정 파일 깨짐')
d45 = (WORK + '/cfgbroken'); os.makedirs(d45, exist_ok=True)
oldP = core.P
core.P = lambda *a: os.path.join(d45, *a)
json.dump({'move_ms': 777, 'kin': {'d1': 9.9}}, open(os.path.join(d45, 'config.json.bak'), 'w'))
open(os.path.join(d45, 'config.json'), 'w').write('{"move_ms": 12')       # 저장 중 끊긴 파일
cc_ = core.Config()
core.P = oldP
br = glob.glob(os.path.join(d45, 'config.json.broken-*'))
chk('45 깨진 설정 → 원본 보존 + 직전 정상본으로 복구 (기본값으로 덮어쓰지 않음)',
    br and open(br[0]).read() == '{"move_ms": 12' and cc_['move_ms'] == 777 and cc_.recovered and cc_.recovered['from'].endswith('.bak'),
    (cc_['move_ms'], cc_.recovered))
print('index', c.get('/').status_code)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
