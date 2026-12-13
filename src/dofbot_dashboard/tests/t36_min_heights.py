# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t36')
os.makedirs(WORK + '/data_t36', exist_ok=True)
json.dump({'drop_height_cm': 4.0}, open(WORK + '/data_t36/config.json', 'w'))     # 예전 기본값으로 저장된 설정
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; arm = app.arm; A = app.auto
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
print('== 설정')
chk('1 예전 기본 놓는 높이 4cm → 2cm 로 한 번 바뀜', cfg['drop_height_cm'] == 2.0 and cfg.get('heights_v1'), cfg['drop_height_cm'])
chk('1b 새 기본값: 집기 최소 2cm, 놓기 끝 최소 2cm', cfg['grasp_min_z_cm'] == 2.0 and cfg['drop_min_tip_cm'] == 2.0)
cfg.update({'drop_height_cm': 3.0}); c2 = core.Config(); chk('1c 직접 바꾼 값은 그대로', c2['drop_height_cm'] == 3.0, c2['drop_height_cm'])
cfg.update({'drop_height_cm': 2.0})
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 14, 'wid_cm': 12}
cfg.update({'use_variants': False, 'grasp_rules': {'enabled': False}})   # 자세 계획·실패 후 다른 집기 방식(낮게 누르기 등)이 섞이지 않게
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True
A.choose_policy = lambda n, excl, rec: None
seen = {}
od, odc, olc = A.descend, A.descend_contact, A.line_checked
def sd(x, y, z_app, z_grasp, *a, **k): seen.setdefault('zg', z_grasp); return od(x, y, z_app, z_grasp, *a, **k)
def sdc(x, y, z_app, z_grasp, w, g, floor=None): seen.setdefault('zc', (z_grasp, floor)); return odc(x, y, z_app, z_grasp, w, g, floor=floor)
def slc(x, y, z0, z1, *a, **k): seen.setdefault('drop', []).append(z1); return olc(x, y, z0, z1, *a, **k)
A.descend, A.descend_contact, A.line_checked = sd, sdc, slc
def obj(name):
    with app.vision.lock:
        o = next((dict(x) for x in app.vision.objects if x.get('pickable')), None)
    o.update(name=name, category=app.category_of(name), lying=False, eff_height=cfg['classes'][name]['height'], eff_grasp_z=cfg['classes'][name]['grasp_z'])
    return o
print('== 집기')
rec = A.pick_one(obj('paper_ball'), 'bin')        # grasp_z 1.5
chk('2 집는 높이 1.5 → 최소 2cm 로', abs(seen.get('zg', -9) - 2.0) < 1e-6 and rec.get('grasp_floor', {}).get('to') == 2.0, (seen.get('zg'), rec.get('grasp_floor')))
seen.clear(); rec = A.pick_one(obj('yakult'), 'bin')     # grasp_z 5.0
chk('3 이미 2cm 이상이면 그대로', abs(seen.get('zg', -9) - cfg['classes']['yakult']['grasp_z']) < 1e-6 and 'grasp_floor' not in rec, seen.get('zg'))
chk('4a 기본값(11-30): 모든 물체 하한 2cm — 제외 없음', cfg['grasp_min_z_skip'] == [], cfg['grasp_min_z_skip'])
cfg.update({'grasp_min_z_skip': []})
seen.clear(); rec = A.pick_one(obj('snack_wrapper'), 'bin')   # 비닐 → 닿기 감지 집기
chk('4 (제외 목록이 비면) 닿기 감지 집기(비닐)도 2cm 아래로 안 감', seen.get('zc') == (2.0, 2.0), seen.get('zc'))
cfg.update({'grasp_min_z_skip': ['snack_wrapper']})
seen.clear(); rec = A.pick_one(obj('snack_wrapper'), 'bin')
chk('5 제외 목록 물체는 원래 높이', seen.get('zc') == (cfg['classes']['snack_wrapper']['grasp_z'], None), seen.get('zc'))
cfg.update({'grasp_min_z_skip': []})
print('== 놓기')
seen.clear(); rec = A.pick_one(obj('yakult'), 'bin')
dz = seen.get('drop', [])
chk('6 놓는 높이 = 물체 바닥 2cm (끝 2cm 이상)', dz and min(dz) >= 2.0 - 1e-6 and abs(dz[-1] - (2.0 + cfg['classes']['yakult']['grasp_z'])) < 1.01, dz)
cfg.update({'drop_height_cm': 0.0})
seen.clear(); rec = A.pick_one(obj('paper_ball'), 'bin')
dz = seen.get('drop', [])
chk('7 놓는 높이를 아주 낮게 해도 끝은 2cm 아래로 안 감', dz and min(dz) >= 2.0 - 1e-6, dz)
A.descend, A.descend_contact, A.line_checked = od, odc, olc; del A.holding; A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
