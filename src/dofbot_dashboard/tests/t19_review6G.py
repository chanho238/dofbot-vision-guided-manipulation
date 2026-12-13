# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math, threading, shutil, glob, io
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

print('== 1 (02) 위 카메라 끊김')
oan = app.vision.analyze
app.vision.analyze = lambda cam=None: ([], None)
tc = A.top_origin_check(objs[0])
chk('1 위 카메라 화면 없음 → "원래 자리에 없음"이 아니라 확인 불가', tc.get('still_there') is None and tc.get('no_frame'), tc)
cfg['grasp_verify']['top'] = True
A._begin(False, True, 'test')
A.holding = lambda cc, g: None                  # 서보 불명
rec = A.pick_one(dict(objs[0]), 'bin')
del A.holding; A.running = False
chk('1b 서보·손목 불명 + 위 카메라 끊김 → 들기 미확인 (화면에 들기 성공 안 뜸)', rec.get('t_lift') is None and (rec.get('verify') or {}).get('top_unknown')
    and rec.get('lift_by') != '위 카메라', (rec['stage'], rec.get('t_lift'), rec.get('lift_by'), (rec.get('verify') or {}).get('top')))
# 정상 화면 + 원래 자리 비어 있음 → 들기 확인
def _an_ok(cam=None):
    app.vision.last_src = {'cam': 'top', 'seq': 10 ** 9}      # 실제 analyze 처럼 '방금 찍은 화면' 번호 기록
    return [], np.zeros((10, 10, 3), np.uint8)
app.vision.analyze = _an_ok
tc = A.top_origin_check(objs[0])
chk('1c 정상 화면에서 원래 자리 비어 있음 → 사라짐(들었음)과 구분', tc.get('still_there') is False, tc)
app.vision.analyze = oan

print('== 2 (05) ACT 서보 전송 실패')
k = {'i': 0}
def gf():
    k['i'] += 1; return np.zeros((48, 64, 3), np.uint8) + (k['i'] % 200), k['i']
class Pol:
    K, hz = 10, 20
    def __init__(s, hook=None): s.hook = hook
    def infer(s, f, q):
        if s.hook: s.hook()
        return np.tile(np.array(q, np.float32) + 0.5, (10, 1))
ow6 = arm.write6; W = {'n': 0}
def w6_first_only(a_, ms):
    W['n'] += 1
    return ow6(a_, ms) if W['n'] == 1 else False
arm.write6 = w6_first_only
ac = {**cfg['act'], 'steps': 20, 'hz': 40, 'query_every': 1, 'max_send_fail': 100}
r = core.run_act(Pol(), gf, arm, ac, threading.Event(), guard=lambda c_: True)
st = dict(core.ACT_STATS)
chk('2 추론 20번 정상·서보 전송 1번만 성공 → invalid', r == 'invalid' and st['sent'] == 1 and '전송' in (st.get('why') or ''), (r, st['sent'], st['send_fail'], st.get('why')))
W['n'] = 0
r = core.run_act(Pol(), gf, arm, {**ac, 'max_send_fail': 3}, threading.Event(), guard=lambda c_: True)
st = dict(core.ACT_STATS)
chk('2b 연속 3번 거절 → 일찍 중단·무효', r == 'invalid' and st.get('send_abort') and st['steps'] < 8, (st['steps'], st.get('why')))
arm.write6 = ow6

print('== 3 (14) 추론 중 건너뛰기')
stop = threading.Event(); W2 = {'after': 0}
def w6c(a_, ms):
    if stop.is_set(): W2['after'] += 1
    return ow6(a_, ms)
arm.write6 = w6c
cnt = {'n': 0}
def hook():
    cnt['n'] += 1
    if cnt['n'] == 3: stop.set()               # 3번째 추론 도중 취소
r = core.run_act(Pol(hook), gf, arm, {**ac, 'steps': 30}, stop, guard=lambda c_: True)
arm.write6 = ow6
chk('3 추론 함수 안에서 취소 → 신호 뒤 전송 0회', r is False and W2['after'] == 0, (r, W2))

print('== 4 (07·41) 다른 번호가 한 배치점에')
lay = [{'i': 0, 'name': 'cup', 'x': 15.0, 'y': 0.0, 'truth': 'plastic'}, {'i': 1, 'name': 'cup', 'x': 22.0, 'y': 0.0, 'truth': 'plastic'}]
H = [{'event': '시도', 'obj': 'cup', 'category': 'plastic', 'x0': 15.0, 'y0': 0.0, 'aid': 1, 'tid': '#1', 't_start': 10, 't_close': 12, 'sec': 4, 'stage': '집기 실패', 'ok': False},
     {'event': '시도', 'obj': 'cup', 'category': 'plastic', 'x0': 15.2, 'y0': 0.1, 'aid': 2, 'tid': '#2', 't_start': 20, 't_close': 22, 'sec': 4, 'stage': '집기 실패', 'ok': False},
     {'event': '시도', 'obj': 'cup', 'category': 'plastic', 'x0': 18.5, 'y0': 0.0, 'aid': 3, 'tid': '#1', 't_start': 30, 't_close': 32, 'sec': 4, 'stage': '집기 실패', 'ok': False}]
R = app.mock_score(run={'history': H, 'layout': lay, 'meta': {'id': 't', 'limit': 360}})
att = [r['attempts'] for r in R['rows']]
chk('4 #1·#2 를 모두 첫 컵 자리에 → 첫 컵엔 #1 시도만(2회), #2 는 매칭 불명', att == [2, 0] and len(R['unmatched']) == 1 and R['unmatched'][0]['tid'] == '#2',
    (att, R['unmatched']))

print('== 5 (37) 최초 업로드 중간 실패')
sys.path.insert(0, _os.path.join(ROOT, 'tests')); import policy_core_dash as pc
model = pc.Policy(pretrained=False).eval(); os.makedirs((WORK + '/exp'), exist_ok=True)
pc.export_onnx(model, np.zeros(6, np.float32), np.ones(6, np.float32), (WORK + '/exp'))
so = [f for f in os.listdir((WORK + '/exp')) if f.endswith('.onnx')][0]; sm = [f for f in os.listdir((WORK + '/exp')) if f.endswith('.json')][0]
ob, mb = open(f'{WORK}/exp/{so}', 'rb').read(), open(f'{WORK}/exp/{sm}', 'rb').read()
def up(name):
    return c.post('/api/act/upload', data={'name': name, 'onnx': (io.BytesIO(ob), 'p.onnx'), 'meta': (io.BytesIO(mb), 'm.json')},
                  content_type='multipart/form-data').get_json()
orep = app._replace; n_ = {'k': 0}
def rep_fail_second(s, d):
    n_['k'] += 1
    if n_['k'] == 2: raise OSError('디스크 가득 (시험용)')
    return orep(s, d)
app._replace = rep_fail_second
r = up('newcls')
app._replace = orep
fo, fm = app.P('models', 'act_newcls.onnx'), app.P('models', 'act_newcls_meta.json')
chk('5 처음 올리다 메타 교체 실패 → 최종 경로에 두 파일 모두 없음', r['ok'] is False and not os.path.exists(fo) and not os.path.exists(fm)
    and not glob.glob(app.P('models', '.up_*')), (r['msg'][:50], os.path.exists(fo), os.path.exists(fm)))
r = up('upd'); assert r['ok'], r
fo, fm = app.P('models', 'act_upd.onnx'), app.P('models', 'act_upd_meta.json')
o0, m0 = open(fo, 'rb').read(), open(fm, 'rb').read()
mb_new = json.dumps({**json.loads(mb), 'note': 'new'}).encode()
n_['k'] = 0; app._replace = rep_fail_second
r = c.post('/api/act/upload', data={'name': 'upd', 'onnx': (io.BytesIO(ob + b''), 'p.onnx'), 'meta': (io.BytesIO(mb_new), 'm.json')},
           content_type='multipart/form-data').get_json()
app._replace = orep
chk('5b 기존 모델 갱신 중 실패 → 이전 정상 ONNX·메타 한 쌍 그대로', r['ok'] is False and open(fo, 'rb').read() == o0 and open(fm, 'rb').read() == m0, r['msg'][:50])
print('index', c.get('/').status_code)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
