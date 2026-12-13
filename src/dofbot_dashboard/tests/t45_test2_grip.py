# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t45')
os.makedirs(WORK + '/data_t45', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np
cfg = app.cfg; V = app.vision; A = app.auto; arm = app.arm
V.enabled = False
arm.set_enabled(True)
app.save_json(app.POSES, {'home': [90, 130, 15, 2, 85, 60], 'init': [90, 150, 10, 10, 90, 60]})
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.0)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
c = app.app.test_client()
img = np.zeros((480, 640, 3), np.uint8)
print('== 시험 세트는 small(재질별 1개)·full(6개)만')
cfg.update({'exam_set': 'custom'})
r = c.post('/api/exam_quota', json={'paper': 1, 'vinyl': 2, 'plastic': 0})
chk('1 예전 custom 값은 small 로, 재질별 개수 직접 기능 없음', app.exam_set_name() == 'small' and app.exam_n() == 3
    and app.one_each_quota() == {'paper': 1, 'vinyl': 1, 'plastic': 1} and r.status_code in (404, 405))
cfg.update({'exam_set': 'small', 'one_each': {'enabled': True}})   # 예전 재질별 개수 규칙 (dup_fix 를 끄면 쓰임)
mk = lambda nm, conf, u, **kw: {'name': nm, 'category': app.category_of(nm), 'conf': conf, 'x': 16.0, 'y': (u - 320) / 12, 'u': u, 'v': 240,
                                'box': [u - 20, 220, u + 20, 260], 'aspect': 1.3, 'xy0': [16.0, 0], 'in_workspace': True, **kw}
V.last_ctx = (img, app.calib['top'], 'top', None, None, [])
app.detector.detect = lambda im, conf=None, cam='?', src=None: []
V.zoom_detect = lambda *a, **k: []
# ① small: 과자 + 비닐 + 종이처럼 비닐이 2개로 보이면 → 덜 확실한 비닐이 모자란 플라스틱으로 (재질별 1개)
objs = [mk('paper_ball', 0.85, 150), mk('snack_wrapper', 0.7, 320), mk('vinyl_bag', 0.45, 480, name_votes={'vinyl_bag': 0.45, 'yakult': 0.2})]
n = app.one_each_assign(objs)
chk('2 small 에서 비닐 2개로 보임 → 덜 확실한 쪽이 플라스틱 (과자·비닐·종이 조합은 없음)', n == 1 and [o['category'] for o in objs] == ['paper', 'vinyl', 'plastic'],
    [(o['name'], o['category']) for o in objs])
# ② 서로 다른 재질 3개면 그대로
objs = [mk('paper_ball', 0.85, 150), mk('snack_wrapper', 0.7, 320), mk('yakult', 0.45, 480)]
n = app.one_each_assign(objs)
chk('3 재질 3개가 다 다르면 그대로', n == 0 and [o['category'] for o in objs] == ['paper', 'vinyl', 'plastic'], [(o['name'], o['category']) for o in objs])
# ③ 종이공 2개 → 덜 확실한 쪽이 모자란 재질로
objs = [mk('paper_ball', 0.85, 150), mk('vinyl_bag', 0.7, 320), mk('paper_ball', 0.4, 480, name_votes={'paper_ball': 0.4, 'yogurt_cup': 0.15})]
n = app.one_each_assign(objs)
chk('4 종이공 2개 → 덜 확실한 쪽이 플라스틱 (모자란 재질)', [o['category'] for o in objs] == ['paper', 'vinyl', 'plastic'], [(o['name'], o['category']) for o in objs])
# ④ 실제로 놓는 색종이 = 재질
for cat, (x, y) in {'paper': (14, -14), 'vinyl': (14, 14), 'plastic': (22, -12)}.items():
    app.ZONES[cat] = {'x': x, 'y': y, 'ts': time.time() + 1e6, 'name': cat, 'len_cm': 5, 'wid_cm': 5}
A._begin(False, True, 'test'); A.holding = lambda cc_, g: True
A.choose_policy = lambda n, excl, rec: None
rec = A.pick_one({**mk('snack_wrapper', 0.7, 320), 'x': 18.0, 'y': 2.0, 'lying': False, 'eff_height': 1.0, 'eff_grasp_z': 0.3, 'axis_table': 20.0,
                  'wid_cm': 6.0, 'len_cm': 9.0}, 'bin')
ds = rec.get('drop_slot') or {}
chk('5 과자 봉지로 봐도 비닐 색종이에 놓음', rec.get('ok') and abs(ds.get('x', 0) - 14) < 0.1 and abs(ds.get('y', 0) - 14) < 0.1, ds)
c.post('/api/rules/set', json={'path': 'exam_set', 'value': 'small'})
chk('6 small 로 되돌리면 재질별 1개', app.exam_n() == 3 and app.one_each_quota() == {'paper': 1, 'vinyl': 1, 'plastic': 1})
print('== 확실히 쥐기 (grip_auto)')
cc = dict(app.class_cfg('yakult'))
g = app.grip_auto_min({'name': 'yakult', 'wid_cm': 4.4}, cc, False, {'id': 'tilt'})
chk('7 선 야쿠르트: 지름 3.8 - 1.0 = 2.8cm 틈까지 반드시 닫음', g and abs(g['target_gap_cm'] - 2.8) < 1e-6 and abs(core.grip_geom(g['servo'])[0] - 2.8) < 0.03, g)
ccc = dict(app.class_cfg('carton'))
g = app.grip_auto_min({'name': 'carton', 'wid_cm': 5.0}, ccc, False, {'id': 'base'})
chk('8 종이팩: 잰 폭(원근 보정) - 0.6cm', g and g['width_cm'] < 5.0 and abs(g['target_gap_cm'] - (g['width_cm'] - 0.6)) < 1e-6, g)
g = app.grip_auto_min({'name': 'vinyl_bag', 'wid_cm': 5.0}, dict(app.class_cfg('vinyl_bag')), False, {'id': 'base'})
chk('9 비닐·종이공·과자: 끝까지 닫음', g and g['servo'] == float(app.class_cfg('vinyl_bag')['grip_close']), g)
seen = {}
ocg = A.close_grip
def cg(cc_, start, extra_squeeze=0):
    seen['cc'] = dict(cc_); return ocg(cc_, start, extra_squeeze)
A.close_grip = cg
cfg.update({'grip_full': {'enabled': False}})       # 11-30 3차: 예전 방식(물체별 각도 + 확실히 쥐기)을 끈 상태에서 확인
cfg.update({'classes': {**cfg['classes'], 'carton': {**cfg['classes']['carton'], 'grip_close': 90}}})
rec = A.pick_one({**mk('carton', 0.9, 320), 'x': 18.0, 'y': 2.0, 'lying': False, 'eff_height': 6.0, 'eff_grasp_z': 2.5, 'axis_table': 20.0,
                  'wid_cm': 5.0, 'len_cm': 7.0}, 'bin')
chk('10 물체별 닫는 각도가 헐거우면(90°) 잰 폭 기준으로 더 닫음', rec.get('grip_auto') and seen['cc']['grip_close'] == rec['grip_auto']['servo'] > 90
    and seen['cc']['grip_min'] == rec['grip_auto']['servo'], (rec.get('grip_auto'), seen['cc'].get('grip_close')))
cfg.update({'grip_full': {'enabled': True}})
rec = A.pick_one({**mk('carton', 0.9, 320), 'x': 18.0, 'y': 2.0, 'lying': False, 'eff_height': 6.0, 'eff_grasp_z': 2.5, 'axis_table': 20.0,
                  'wid_cm': 5.0, 'len_cm': 7.0}, 'bin')
chk('11 기본(끝까지 닫기): 닫기 명령 = 180, 최소 각도 강제 없음', seen['cc']['grip_close'] == 180.0 and 'grip_min' not in seen['cc'] and rec.get('grip_full'),
    (seen['cc'].get('grip_close'), seen['cc'].get('grip_min'), rec.get('grip_full')))
A.close_grip = ocg; del A.holding; A.running = False
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
