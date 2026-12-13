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
cfg = app.cfg; c = app.app.test_client()
app.arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]])
time.sleep(1.5)
print('== B-1 ACT 멈춘 손목 화면')
class Pol:
    K = 10; hz = 10
    def infer(s, f, cmd): return np.tile(np.array(cmd, np.float32), (10, 1)) + 1
cfg.update({'act': {'steps': 40}})
img = (np.random.default_rng(0).random((480, 640, 3)) * 255).astype(np.uint8)
frozen = lambda: (img, hash(cv2.resize(img, (80, 60), interpolation=cv2.INTER_NEAREST).tobytes()))
r = core.run_act(Pol(), frozen, app.arm, cfg['act'], threading.Event()); s = core.ACT_STATS
print(f"  같은 사진만 → {r} | 새 화면 {s['frames_valid']}/{s['frames_asked']} 같은 화면 {s['frames_stale']} 추론 {s['infer']} | {s['why']}")
r = core.run_act(Pol(), lambda: img, app.arm, cfg['act'], threading.Event()); s = core.ACT_STATS
print(f"  (키 없는 예전 방식이면) → {r} 추론 {s['infer']}")
r = core.run_act(Pol(), app.wrist_fresh_frame, app.arm, cfg['act'], threading.Event()); s = core.ACT_STATS
print(f"  시뮬 손목(번호 증가) → {r} | 새 화면 {s['frames_valid']}/{s['frames_asked']} 추론 {s['infer']}")
cfg.update({'vote': {'sig_check_sim': True}})
r = core.run_act(Pol(), app.wrist_fresh_frame, app.arm, cfg['act'], threading.Event()); s = core.ACT_STATS
print(f"  시뮬 손목 + 픽셀 서명 확인(시뮬 화면은 매번 똑같음) → {r} | {s['why']}")
cfg.update({'vote': {'sig_check_sim': False}})

print('== B-2 YOLOE 단독 후보')
class _T(list):
    def tolist(s): return list(s)
    def cpu(s): return s
    def numpy(s): return np.array(s, float)
class FB:
    def __init__(s, cls, conf, xyxy): s.cls, s.conf, s.xyxy = _T(cls), _T(conf), _T(xyxy)
class FR:
    def __init__(s, show): s.boxes = FB([0], [0.6], [[60, 380, 110, 430]]) if show else FB([], [], []); s.masks = None
calls = {'n': 0}
class FM:
    names = {0: 'plastic cup'}
    def __init__(s, only_first): s.only_first = only_first
    def predict(s, *a, **k):
        calls['n'] += 1
        return [FR(not s.only_first or calls['n'] == 1)]
ov = app.detector.ov
cfg.update({'open_vocab': {'enabled': True, 'review_every_s': 999, 'every_s': 100.0}})   # 캐시가 오래가도 투표는 강제로 새로 돌림
ov.load = lambda: True
for only_first, label in ((True, '한 번만 보임'), (False, '두 번 독립으로 보임')):
    calls['n'] = 0; ov.model = FM(only_first); ov.names = FM.names; ov.last = {}
    objs, _ = app.vision.analyze_voted()
    ovo = [o for o in objs if o.get('ov') and 'x' in o]
    print(f"  {label}: YOLOE 실행 {calls['n']}번 → 단독 후보 {[(o['name'], o.get('votes')) for o in ovo]}")
cfg.update({'open_vocab': {'enabled': False}})

print('== B-3 틀린 색종이')
zone = {'name': 'red_zone', 'category': 'paper', 'conf': 0.9, 'box': [100, 100, 220, 200], 'u': 160, 'v': 150, 'x': 20, 'y': 5, 'in_workspace': True}
def ob(name, u, v, conf=0.85, **k):
    return {'name': name, 'category': app.category_of(name), 'conf': conf, 'u': u, 'v': v, 'x': 20, 'y': 5, 'in_workspace': True, 'box': [u-5, v-5, u+5, v+5], **k}
objs = [dict(zone), ob('yakult', 160, 150), ob('carton', 165, 150), ob('yakult', 218, 150, name2='edge'), ob('yogurt_cup', 150, 140, conf=0.4)]
app.vision._mark_zones(objs)
for o in objs[1:]:
    print(f"  {o['name']:11s} 위치({o['u']},{o['v']}) conf {o['conf']} → in_zone {o['in_zone']} pickable {o['pickable']} resort {o.get('resort', False)} 재관측 {o.get('resort_check', False)}")

print('== B-4 누운 물체 도달 검사')
found = None
for x, y in [(xx, yy) for xx in np.arange(5, 30, 0.5) for yy in np.arange(-20, 20.5, 1.0)]:
    x, y = float(x), float(y)
    s17 = core.reach_z(x, y, 9 + cfg['approach_height'], 9 + 2, cfg['kin'], cfg['limits'])
    s11 = core.reach_z(x, y, 3 + cfg['approach_height'], 3 + 2, cfg['kin'], cfg['limits'])
    if s17 is None and s11 is not None and core.ik_auto(x, y, 1.5, cfg['kin'], cfg['limits'])[0] is not None:
        found = (x, y); break
print('  서 있으면 안 닿고 누우면 닿는 거리', found, 'approach_height', cfg['approach_height'])
if found:
    lying = {'name': 'yakult', 'x': found[0], 'y': found[1], 'r': math.hypot(*found), 'conf': 0.9, 'category': 'plastic', 'eff_height': 3.0, 'eff_grasp_z': 1.5, 'lying': True, 'pickable': True}
    standing = dict(lying, eff_height=9.0, eff_grasp_z=5.0, lying=False)
    for o, lab in ((lying, '누움'), (standing, '서 있음')):
        rr = app.rank_candidates([o], [o])
        print(f"  {lab}: 후보 {[q['name'] for q in rr['order']]} 제외 {[w for _, w in rr['dropped']]}")
print('index', c.get('/').status_code)
os._exit(0)
