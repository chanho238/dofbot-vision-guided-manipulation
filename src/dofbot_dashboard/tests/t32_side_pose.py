# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t32')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; c = app.app.test_client(); arm = app.arm; A = app.auto
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.5)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
sp = cfg['classes']['carton']['side_pose']
cfg['classes']['carton']['box_dims']['enabled'] = False      # 11-30 상자 치수 판정이 켜지면 그쪽이 우선 → 예전 side_pose 시험은 끄고
print('== 판정')
chk('1 기본: 꺼짐(표시만)', sp['enabled'] is False and sp['min_aspect'] == 1.85)
l, pc = app.pose_of('carton', 2.2)
chk('2 비율 2.2 → 옆면 판정, 높이는 그대로 (꺼짐)', not l and pc.get('pose_name') == 'side' and not pc.get('pose_applied') and pc['height'] == cfg['classes']['carton']['height'], pc)
l, pc = app.pose_of('carton', 1.5)
chk('3 비율 1.5 (넓은 면) → 판정 없음', pc.get('pose_name') is None and pc['height'] == cfg['classes']['carton']['height'])
l, pc = app.pose_of('carton', None)
chk('3b 비율 모름 → 판정 없음', pc.get('pose_name') is None)
sp.update(enabled=True, height=4.4, grasp_z=2.0)
l, pc = app.pose_of('carton', 2.2)
chk('4 켜면 옆면 높이·집는 높이 사용', pc.get('pose_applied') and pc['height'] == 4.4 and pc['grasp_z'] == 2.0, pc)
l, pc = app.pose_of('yakult', 2.2)
chk('5 둥근 물체(야쿠르트)는 기존 누움 판정 그대로', l and pc.get('pose_name') is None)
l, pc = app.pose_of('snack_wrapper', 3.0)
chk('5b side_pose 없는 물체는 그대로', pc.get('pose_name') is None)

print('== 자동 집기: 옆면이면 그 높이로 내려감')
with app.vision.lock: o = dict(next(x for x in app.vision.objects if x['name'] == 'carton'))
o.update(lying=False, pose_name='side', pose_applied=True, eff_height=4.4, eff_grasp_z=2.0)
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True
A.choose_policy = lambda n, excl, rec: None
seen = {}
od = A.descend
def spy(x, y, z_app, z_grasp, *a, **k):
    seen.setdefault('zg', z_grasp); return od(x, y, z_app, z_grasp, *a, **k)
A.descend = spy
rec = A.pick_one(o, 'bin')
chk('6 자동 집기 기록에 자세·옆면 집는 높이', rec.get('pose') == 'side' and seen.get('zg') is not None and abs(seen['zg'] - 2.0) < 1.01, (rec.get('pose'), seen.get('zg'), rec.get('stage')))
seen.clear(); o2 = dict(o); o2.update(pose_name=None, pose_applied=False, eff_height=6.0, eff_grasp_z=2.5)
rec2 = A.pick_one(o2, 'bin')
chk('6b 넓은 면이면 기본 높이 (기록 없음)', rec2.get('pose') is None and seen.get('zg') is not None and abs(seen['zg'] - 2.5) < 1.01, (rec2.get('pose'), seen.get('zg')))
A.descend = od; del A.holding; A.running = False
sp.update(enabled=False)

print('== 인식 결과·화면')
time.sleep(1.2)
st = c.get('/api/state').get_json()
chk('7 물체 목록에 pose_name·aspect 필드', all('pose_name' in x and 'aspect' in x for x in st['objects'] if not x.get('is_zone') and 'x' in x), [(x['name'], x.get('pose_name'), x.get('aspect')) for x in st['objects']][:4])
html = c.get('/').get_data(as_text=True)
chk('8 화면에 옆면 표시 코드', "const POSE=" in html and '${o.name}${POSE(o)}' in html)
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
