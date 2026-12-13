# --- 자동 생성 머리말: 대시보드 폴더(ROOT)와 임시 작업 폴더(WORK) ---
import os as _os, sys as _sys, tempfile as _tf
ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
WORK = _os.environ.get('DOFBOT_TEST_WORK') or _tf.mkdtemp(prefix='dofbot_test_')
_os.makedirs(WORK, exist_ok=True)
_sys.path.insert(0, _os.path.join(ROOT, 'tests'))
# ---
import sys, os, time, json, math
os.environ['DOFBOT_DASH_DIR'] = (WORK + '/data_t34')
sys.argv = ['app.py', '--sim']; sys.path.insert(0, ROOT); os.chdir(ROOT)
import app, core, numpy as np, cv2
cfg = app.cfg
app.calib['top'].H = np.array([[0, -1/12, 35], [-1/12, 0, 320/12], [0, 0, 1.0]]); app.calib['top'].save()
res = {}
def chk(name, cond, info=''):
    res[name] = bool(cond); print(('PASS ' if cond else 'FAIL ') + name, info)
dd = lambda a, b: abs(((a - b) + 90) % 180 - 90)
def box_poly(cx, cy, L, W, deg, cut=0.0):
    a = math.radians(deg); u = np.array([math.cos(a), math.sin(a)]); v = np.array([-u[1], u[0]])
    c = np.array([cx, cy]); pts = [c + u*L/2 + v*W/2, c - u*L/2 + v*W/2, c - u*L/2 - v*W/2, c + u*L/2 - v*W/2]
    if cut:   # 한 모서리를 크게 잘라 냄 (가려짐) → PCA 는 기울고 사각형 변은 그대로
        p0 = pts[0]; pts = [p0 - u*cut, *pts[1:], p0 - v*cut]
    return [[float(x), float(y)] for x, y in pts]
print('== 회전 사각형 긴 변')
for deg in (0, 30, 75, 120, 170):
    a = core.rect_long_angle(box_poly(300, 200, 90, 60, deg))
    chk(f'1 {deg}° 상자 → 긴 변 {deg}°', a is not None and dd(a, deg) < 1.0, round(a, 1))
p = box_poly(300, 200, 80, 60, 30, cut=35)
chk('2 모서리가 가려진 상자: 사각형 변이 PCA 보다 정확', dd(core.rect_long_angle(p), 30) < dd(core.mask_geometry(p)[2], 30), (round(core.rect_long_angle(p), 1), round(core.mask_geometry(p)[2], 1)))
chk('3 점 2개 이하 → None', core.rect_long_angle([[0, 0], [1, 1]]) is None)
chk('4 기본 대상 = 종이팩만', cfg.get('axis_rect_classes') == ['carton'])
print('== 인식 경로')
poly = box_poly(320, 240, 80, 60, 30, cut=35)
fake = [{'name': 'carton', 'conf': 0.9, 'box': [min(x for x, y in poly), min(y for x, y in poly), max(x for x, y in poly), max(y for x, y in poly)], 'poly': poly}]
app.detector.detect = lambda img, conf=None, cam='?', src=None: [dict(f) for f in fake]
for _ in range(10):
    objs, _img = app.vision.analyze('top')
    if objs: break
    time.sleep(0.3)
o = next((x for x in objs if x['name'] == 'carton'), None)
chk('5 종이팩: 화면 각도 = 회전 사각형 긴 변', o is not None and dd(o['angle_img'], core.rect_long_angle(poly)) < 0.5, (o or {}).get('angle_img'))
fake[0]['name'] = 'snack_wrapper'
objs, _ = app.vision.analyze('top'); o = next((x for x in objs if x['name'] == 'snack_wrapper'), None)
chk('6 과자봉지(목록 밖): 예전처럼 PCA', o is not None and dd(o['angle_img'], core.mask_geometry(poly)[2]) < 0.5, (o or {}).get('angle_img'))
print('\nSUMMARY', sum(res.values()), '/', len(res))
os._exit(0)
