# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t49')
os.makedirs(WORK + '/data_t49', exist_ok=True)
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg; V = app.vision
V.enabled = False
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
time.sleep(1.0)
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
mk = lambda nm, conf, x, y, **kw: {'name': nm, 'category': app.category_of(nm), 'conf': conf, 'x': x, 'y': y, 'r': math.hypot(x, y), 'tid': nm + str(x),
                                   'wid_cm': 3.5, 'in_workspace': True, **kw}
print('== 집는 순서 = 인식 신뢰도 높은 물체부터')
objs = [mk('paper_ball', 0.62, 14, 0), mk('yakult', 0.95, 20, 8), mk('vinyl_bag', 0.81, 17, -5), mk('mystery', 0.99, 15, 3)]
r = app.rank_candidates(objs, objs, {'paper_ball': {'p': 1.0, 'sec': 5}, 'yakult': {'p': 0.2, 'sec': 60}})
chk('1 신뢰도 순 (성공률·거리보다 우선), 처음 보는 물체는 뒤', [o['name'] for o in r['order']] == ['yakult', 'vinyl_bag', 'paper_ball', 'mystery'], [o['name'] for o in r['order']])
r = app.rank_candidates(objs, objs, {}, deferred={'yakult20'})
chk('2 미룬 물체는 맨 뒤', r['order'][-1]['name'] == 'yakult', [o['name'] for o in r['order']])
cfg.update({'pick_order': {'enabled': True, 'order': ['paper']}})
r = app.rank_candidates(objs, objs, {})
chk('3 집는 순서 지정을 켜면 그 목록이 우선 (기본은 꺼짐)', r['order'][0]['name'] == 'paper_ball')
cfg.update({'pick_order': {'enabled': False, 'order': []}})
print('== small 세트')
cfg.update({'exam_set': 'small'})
chk('4 small = 종이·비닐·플라스틱 각 1개 (3개)', app.exam_n() == 3 and app.one_each_quota() == {'paper': 1, 'vinyl': 1, 'plastic': 1})
st = app.app.test_client().get('/api/rules').get_json()
rr = [x for x in st.get('rules', st if isinstance(st, list) else []) if isinstance(x, dict) and x.get('path') == 'exam_set']
chk('5 세트 선택지는 small·full 만', not rr or 'custom' not in json.dumps(rr[0], ensure_ascii=False), rr[:1])
html = open(os.path.join(ROOT, 'static', 'index.html'), encoding='utf-8').read()
chk('6 화면에서 재질별 개수 직접 입력 없음', 'value="custom"' not in html and 'qSet(' not in html)
print('== 화면의 + = 팔이 집으러 가는 곳')
cal = app.calib['top']
img = np.full((480, 640, 3), 60, np.uint8)
cam_xy = cal.camera_xy((640, 480)); cam = (cam_xy[0], cam_xy[1], float(cfg['camera_height_cm']))
g = app.cup_geom('yogurt_cup')
sh = core.cup_shapes('inverted', np.array([24.0, 9.0]), 20, cam, g)
lo = np.array([14.0, -1.0]); m = core._raster_union(sh, lo, np.array([200, 200]), 0.1)
cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
px = np.array([cal.table_to_px(float(a), float(b)) for a, b in cs[0].reshape(-1, 2)[::3] * 0.1 + lo])
det = {'name': 'yogurt_cup', 'conf': 0.9, 'poly': px.tolist(), 'box': [float(px[:, 0].min()), float(px[:, 1].min()), float(px[:, 0].max()), float(px[:, 1].max())]}
img = np.full((480, 640, 3), 60, np.uint8); cv2.fillPoly(img, [px.astype(np.int32)], (170, 170, 170))
rr_ = cv2.minAreaRect(px.astype(np.float32)); cv2.circle(img, (int(rr_[0][0]), int(rr_[0][1])), int(min(rr_[1]) * 0.25), (225, 225, 225), -1)   # 뒤집힌 컵 = 가운데 밝음
o = V.obj_from_det(det, img, cal, 'top', cam_xy, None, [])
cfg.update({'lying_cup': {'enabled': False}}); o_old = V.obj_from_det(dict(det), img, cal, 'top', cam_xy, None, []); cfg.update({'lying_cup': {'enabled': True}})
bxy = cal.px_to_table(float(np.mean([det['box'][0], det['box'][2]])), float(np.mean([det['box'][1], det['box'][3]])))
chk('7 뒤집힌 컵: 집으러 가는 곳 = 모양 맞추기로 찾은 컵 축 (예전 면적 중심+높이 보정보다 가까움)', o.get('xy_from') == 'cup_fit' and math.hypot(o['x'] - 24, o['y'] - 9) < 0.35
    and math.hypot(o['x'] - 24, o['y'] - 9) < math.hypot(o_old['x'] - 24, o_old['y'] - 9), (o['x'], o['y'], o_old['x'], o_old['y']))
ov0 = app.draw_overlay(img, 'top', [{k: v for k, v in o.items() if k not in ('x', 'y')}])
ov = app.draw_overlay(img, 'top', [o])
tq = app.proj_px(cal, o['x'], o['y'], float(app.class_cfg('yogurt_cup')['height']) - 1.6)   # 뒤집힌 컵: 손가락이 닫히는 높이에서 본 자리
diff = np.abs(ov.astype(int) - ov0).sum(2) > 0
chk('8 위 카메라 화면에 + 표시 (손가락이 닫히는 높이에서 본 자리)', diff[int(tq[1]) - 2:int(tq[1]) + 3, int(tq[0]) - 2:int(tq[0]) + 3].any(), tq)
det2 = dict(det); ov2 = app.draw_overlay(img, 'top', [dict(o, box=[0, 0, 639, 479])])
dd = np.abs(ov2.astype(int) - ov).sum(2) > 0
chk('9 마스크가 있으면 박스(바닥 포함 사각형) 대신 마스크 윤곽만 그림 (박스 아래·오른쪽 변에 선 없음)', not dd[470:, :].any() and not dd[:, 630:].any())
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
